"""T1 stage C: the last model against Stable, segment by segment, to one verdict.

    measure-stable -> screening -> screening-verdict -> main-1 ... main-n -> main-verdict

Two plans are sealed: `StablePlan` before the first game here, `MainPlan` after the
screening said how many blocks the main comparison has and before its first game. As in
`t1c_rounds`, `state` names the only segment that may come next, and `perform` does it.

Points are added up only in the two verdict segments, over every block of the plan. A
segment of games leaves records, and says how many hanchans it played and how long.
"""

import json
import time
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lisjong.action_vocabulary import decode_action
from lisjong.policy_contract import Seat
from lisjong_arena.heuristic_candidate_engine_aabb.kyoku_record import (
    ROLE_CANDIDATE,
    ROLE_INCUMBENT,
    canonical_line,
)
from lisjong_arena.miai_teacher import stable_games
from lisjong_arena.miai_teacher.block import PLACEMENTS
from lisjong_arena.miai_teacher.stable_games import StableGames, StableGameSpec
from lisjong_arena.riichilab_source_pilot.materialization import action_family

from scripts import t1c_games as tg
from scripts import t1c_plan as plan
from scripts import t1c_policy as tp
from scripts import t1c_rounds as rounds
from scripts import t1c_store as store
from scripts import t1c_verdict as tv

PLAN_SCHEMA = "lisjong-155-t1c-stable-plan-v1"
MAIN_SCHEMA = "lisjong-155-t1c-main-plan-v1"
MEASURE, SCREENING = "measure-stable", "screening"
SCREENING_VERDICT, MAIN_VERDICT = "screening-verdict", "main-verdict"

RoundStop = rounds.RoundStop
_digest, _key, _read = rounds._digest, rounds._key, rounds._read


# -- the plans -------------------------------------------------------------------------


@dataclass(frozen=True)
class Sizes:
    """The numbers of ticket v3. Only a synthetic test has others."""

    measured: int = 2
    screening: int = plan.SCREENING_BLOCKS
    least: int = 200
    most: int = 500
    segment: int = plan.SEGMENT_BLOCKS
    workers: int = plan.WORKERS


def _seeds(seeds: tuple[int, ...], count: int) -> None:
    if (
        len(seeds) != count
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != count
    ):
        raise RoundStop("not that many different seeds")


@dataclass(frozen=True)
class StablePlan:
    asking: str  # digest of the plan of the rounds, which names the seeds they used
    asked: str  # what `t1c_rounds.confirmations` says of the finished rounds
    model: Mapping[str, str]  # the last model of the rounds
    measured: tuple[int, ...]  # known development seeds, for the time only
    screening: tuple[int, ...]
    stable: Mapping
    arena_revision: str
    environment: str
    sizes: Sizes = field(default_factory=Sizes)

    def __post_init__(self) -> None:
        _seeds(self.measured, self.sizes.measured)
        _seeds(self.screening, self.sizes.screening)
        if set(self.measured) & set(self.screening):
            raise RoundStop("a seed has two uses")

    @property
    def digest(self) -> str:
        return _digest({**asdict(self), "schema": PLAN_SCHEMA})


@dataclass(frozen=True)
class MainPlan:
    before: str  # digest of the stable plan
    screening: str  # digest of the confirmation of the screening's verdict
    seeds: tuple[int, ...]  # K of them, in the order of the segments

    def __post_init__(self) -> None:
        _seeds(self.seeds, len(self.seeds))

    @property
    def digest(self) -> str:
        return _digest({**asdict(self), "schema": MAIN_SCHEMA})


@dataclass(frozen=True)
class Run:
    plan: StablePlan
    asked: rounds.Run  # the finished rounds, in the same root and journal
    wheel_path: str
    main: MainPlan | None = None
    around: Callable[[], AbstractContextManager] = nullcontext

    def __post_init__(self) -> None:
        other = self.asked.plan
        used = {s for seeds in other.rounds for s in seeds}
        mine = {*self.plan.measured, *self.plan.screening}
        if mine & used or set(self.plan.screening) & set(other.measured):
            raise RoundStop("a seed of the rounds")
        if canonical_line(dict(self.plan.stable)) != canonical_line(dict(other.stable)):
            raise RoundStop("the opponent is not the parent of the networks")
        if self.main is not None and set(self.main.seeds) & {
            *mine,
            *used,
            *other.measured,
        }:
            raise RoundStop("a seed of the main comparison was used before")

    @property
    def root(self) -> Path:
        return self.asked.root

    @property
    def work(self) -> Path:
        return self.asked.work


# -- names -----------------------------------------------------------------------------


def _main(number: int) -> str:
    return f"main-{number}"


def games_of(run: Run) -> dict[str, tuple[int, ...]]:
    """Segment of games -> its seeds, as far as the plans say. Blocks stay whole."""
    found = {MEASURE: run.plan.measured, SCREENING: run.plan.screening}
    if run.main is not None:
        seeds = run.main.seeds
        for number, size in enumerate(
            plan.segments(len(seeds), run.plan.sizes.segment), 1
        ):
            found[_main(number)], seeds = seeds[:size], seeds[size:]
    return found


def _repeats(segment: str) -> tuple[int, ...]:
    if segment == MEASURE:
        return (rounds.FIRST, rounds.SECOND)
    return (rounds.FIRST,)


def expected(run: Run, segment: str) -> list[str]:
    if segment in (SCREENING_VERDICT, MAIN_VERDICT):
        return ["diagnostics", "times", "verdict"]
    games = games_of(run)
    if segment not in games:
        raise RoundStop("an unknown segment")
    return [
        _key(kind, *hanchan, n)
        for hanchan in rounds.hanchans(games[segment])
        for n in _repeats(segment)
        for kind in ("game", "logs")
    ] + ["times"]


def plan_of(run: Run, segment: str) -> str:
    """The digest of the plan that a segment belongs to."""
    if segment in (MEASURE, SCREENING, SCREENING_VERDICT):
        return run.plan.digest
    if run.main is None:
        raise RoundStop("the main comparison is not sealed")
    return run.main.digest


# -- where the comparison is -----------------------------------------------------------


@dataclass(frozen=True)
class State:
    after: str
    next: str | None
    seal: int | None = None  # K, while the plan of the main comparison is missing
    verdict: str | None = None  # of the whole comparison


def state(run: Run) -> State:
    """Everything that is confirmed, checked against the plans of now."""
    if run.asked.plan.digest != run.plan.asking:
        raise RoundStop("another plan of the rounds")
    if rounds.confirmations(run.asked) != run.plan.asked:
        raise RoundStop("other rounds than those of the plan")
    marks: list = [run.plan.asked]

    def done(segment: str) -> store.Attempt | None:
        path = run.root / segment / "confirmed.json"
        if not path.exists():
            return None
        one = rounds._last(run, segment)
        _require_own(run, one, State(_digest(marks), segment))
        store.confirmed(run.root, segment, rounds.canonical, expected(run, segment))
        marks.append([segment, store.digest(path.read_bytes())])
        return one

    def now(following: str | None, **more) -> State:
        return State(_digest(marks), following, **more)

    for segment in (MEASURE, SCREENING):
        if done(segment) is None:
            return now(segment)
    if (one := done(SCREENING_VERDICT)) is None:
        if run.main is not None:
            raise RoundStop("a main comparison before the screening")
        return now(SCREENING_VERDICT)
    found = _judged(run, one)
    if found["verdict"] == tv.NO_GO:
        if run.main is not None:
            raise RoundStop("a main comparison after NO-GO")
        return now(None, verdict=tv.NO_GO)
    if run.main is None:
        return now(None, seal=found["next_blocks"])
    given = (run.main.before, run.main.screening, len(run.main.seeds))
    if given != (run.plan.digest, marks[-1][1], found["next_blocks"]):
        raise RoundStop("the main comparison does not follow from the screening")
    for number in range(1, len(games_of(run)) - 1):
        if done(_main(number)) is None:
            return now(_main(number))
    if (one := done(MAIN_VERDICT)) is None:
        return now(MAIN_VERDICT)
    return now(None, verdict=_judged(run, one)["verdict"])


def seal_main(run: Run, seeds: tuple[int, ...]) -> MainPlan:
    """The plan of the main comparison, for the seeds that were reserved after K."""
    at = state(run)
    if at.seal is None:
        raise RoundStop("nothing to seal now")
    _seeds(seeds, at.seal)
    path = run.root / SCREENING_VERDICT / "confirmed.json"
    return MainPlan(run.plan.digest, store.digest(path.read_bytes()), seeds)


def identity(run: Run, at: State) -> dict[str, str]:
    """`inputs` and `plan` of the attempt that `t1c_store.begin` records."""
    inputs = [at.next, at.after, dict(run.plan.model)]
    return {"inputs": _digest(inputs), "plan": plan_of(run, at.next)}


def _require_own(run: Run, one: store.Attempt, at: State) -> None:
    if {"inputs": one.inputs, "plan": one.plan} != identity(run, at):
        raise RoundStop("the attempt was recorded for something else")


# -- the games -------------------------------------------------------------------------


def _spec(run: Run, segment: str, seed: int) -> StableGameSpec:
    """The opponent and the parent of the networks come from the same document."""
    return StableGameSpec(
        seed=seed,
        own=canonical_line(tg.own_document(run.plan.model, run.plan.stable)),
        stable=canonical_line(dict(run.plan.stable)),
        arena_revision=run.plan.arena_revision,
        environment=run.plan.environment,
        plan_digest=plan_of(run, segment),
    )


def _play(run: Run, here: rounds._Here, seed: int, repeat: int) -> float:
    """The six hanchans of a block. Returns their seconds, and nothing of the points."""
    began = time.monotonic()
    models = tp.Models(here.files, run.plan.model)
    player = tg.Player(
        StableGames,
        _spec(run, here.one.segment, seed),
        tg.Seat(models, run.plan.stable, compare=True),
        wheel_path=run.wheel_path,
        check=rounds._check,
    )
    for placement in PLACEMENTS:
        game, logs = player.play(placement, rounds.run_id(here.one))
        here.save(run, _key("game", seed, placement, repeat), game)
        here.save(run, _key("logs", seed, placement, repeat), logs)
    return time.monotonic() - began


def _earlier(run: Run, one: store.Attempt, seed: int, placement: int, repeat: int):
    """Read what an attempt that stopped had finished of this hanchan."""
    folder = one.folder(run.root) / "results"
    game, logs = (folder / _key(k, seed, placement, repeat) for k in ("game", "logs"))
    spec, number = _spec(run, one.segment, seed), rounds.run_id(one)
    if not game.exists():
        if logs.exists():
            raise RoundStop("logs without their game")
    elif logs.exists():
        tg.read_stable(game.read_bytes(), logs.read_bytes(), spec, placement, number)
    else:
        stable_games.read_stable_hanchan(game.read_bytes(), spec, placement, number)


def _known(run: Run, one: store.Attempt) -> dict[str, str]:
    """What a retry has to repeat, from every earlier attempt of the segment."""
    keys = expected(run, one.segment)
    games = [k.split("-")[1:] for k in keys if k.startswith("game-")]
    jobs = [
        (a, *map(int, numbers))
        for a in store.journal(run.root)
        if a.segment == one.segment
        and a.number < one.number
        and a.folder(run.root).exists()
        for numbers in games
    ]
    if jobs:
        rounds._pool(run, _earlier, jobs)
    return store.finished_before(run.root, one, rounds.canonical, keys)


def _files(run: Run) -> dict[str, bytes]:
    """The last model, from the last round that was confirmed."""
    number = max(
        n
        for n in range(1, plan.ROUNDS + 1)
        if (run.root / rounds.back(n) / "confirmed.json").exists()
    )
    one = rounds._last(run, rounds.back(number))
    files = {h: _read(run, one, f"model-{h}") for h in tp.HEADS}
    tp.Models(files, run.plan.model)
    return files


def _games(run: Run, here: rounds._Here, clock: rounds._Clock) -> dict:
    segment = here.one.segment
    if segment == MEASURE:  # read all of the rounds once, before anything is played
        at = clock.of("rounds", rounds.state, run.asked)
        if (at.next, at.after, dict(at.models[-1])) != (
            None,
            run.plan.asked,
            dict(run.plan.model),
        ):
            raise RoundStop("the rounds did not end with this model")
    seeds = games_of(run)[segment]
    jobs = [(here, seed, n) for n in _repeats(segment) for seed in seeds]
    blocks = clock.of("games", rounds._pool, run, _play, jobs)
    clock.seconds["slowest_block"] = max(blocks)
    if segment == MEASURE:
        for kind in ("game", "logs"):
            names = [(kind, *h) for h in rounds.hanchans(seeds)]
            rounds._same_twice(run, here.one, names)
    return {"hanchans": len(jobs) * len(PLACEMENTS)}


# -- the verdicts ----------------------------------------------------------------------


def _segments_of(run: Run, verdict: str) -> list[str]:
    if verdict == SCREENING_VERDICT:
        return [SCREENING]
    return [name for name in games_of(run) if name not in (MEASURE, SCREENING)]


def _summary(run: Run, verdict: str) -> tuple[dict, list[tuple]]:
    """Every hanchan of the plan, added up once. One that is missing stops it.

    The conditions are made again from the plan, never read from the records.
    """
    games, specs, given, jobs = games_of(run), [], {}, []
    for segment in _segments_of(run, verdict):
        if not (run.root / segment / "confirmed.json").exists():
            raise RoundStop("not every segment is there")
        one = rounds._last(run, segment)
        specs += [_spec(run, segment, seed) for seed in games[segment]]
        for hanchan in rounds.hanchans(games[segment]):
            data = _read(run, one, _key("game", *hanchan, rounds.FIRST))
            given[hanchan] = (data, rounds.run_id(one))
            jobs.append((one, *hanchan))
    return stable_games.summarize(specs, given), jobs


def _network(run: Run, one: store.Attempt, seed: int, placement: int) -> Counter:
    """What the networks decided in a hanchan, from the logs of the own seats."""
    game, logs = (
        _read(run, one, _key(kind, seed, placement, rounds.FIRST))
        for kind in ("game", "logs")
    )
    spec = _spec(run, one.segment, seed)
    found = tg.read_stable(game, logs, spec, placement, rounds.run_id(one))
    count: Counter = Counter()
    for seat, log in found.items():
        for item in log.decisions:
            count["decisions"] += 1
            count["removed"] += bool(item.get("removed"))
            if "head" in item:
                family = action_family(decode_action(item["chosen"], Seat(seat)))
                count["network"] += 1
                count["other"] += not item["as_parent"]
                count["network", family] += 1
                count["other", family] += not item["as_parent"]
    return count


def _ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def choice_rates(row: Mapping[str, int]) -> dict[str, float | None]:
    """The rates of section 5 for one side. None where nothing was offered."""
    calls, called = row["calls_continuable"], row["chi_chosen"] + row["pon_chosen"]
    formed = row["chi_formed"] + row["pon_formed"]
    return {
        "riichi": _ratio(row["riichi_declared"], row["riichi_offered"]),
        "riichi_as_network": _ratio(
            row["riichi_declared_by_nn"], row["riichi_offered_to_nn"]
        ),
        "pass": _ratio(row["calls_passed"], calls),
        "chi": _ratio(row["calls_chi"], calls),
        "pon": _ratio(row["calls_pon"], calls),
        "formed": _ratio(formed, called),
        "lost_to_others": _ratio(called - formed, called),
    }


def _diagnostics(run: Run, summary: Mapping, jobs: list[tuple]) -> dict:
    total: Counter = Counter()
    for count in rounds._pool(run, _network, jobs):
        total.update(count)
    decided = summary["choices"][ROLE_CANDIDATE]["decisions"]
    if total["decisions"] != decided:
        raise RoundStop("the logs have another number of decisions")
    families = sorted(k[1] for k in total if type(k) is tuple and k[0] == "network")
    return {
        "choices": summary["choices"],
        "metrics": summary["metrics"],
        "network": {
            "by_action": {
                name: {
                    "decisions": total["network", name],
                    "other_than_stable": total["other", name],
                    "ratio": _ratio(total["other", name], total["network", name]),
                }
                for name in families
            },
            "decided": _ratio(total["network"], total["decisions"]),
            "decisions": total["decisions"],
            "network": total["network"],
            "other_than_stable": _ratio(total["other"], total["network"]),
            "with_a_call_removed": total["removed"],
        },
        "rates": {
            side: choice_rates(summary["choices"][role])
            for side, role in (
                ("candidate", ROLE_CANDIDATE),
                ("stable", ROLE_INCUMBENT),
            )
        },
        "schema": rounds.DIAGNOSTICS,
    }


def _judge(run: Run, segment: str, differences: list[int]) -> dict:
    if segment == MAIN_VERDICT:
        return tv.main(differences)
    sizes = run.plan.sizes
    return tv.screening(differences, sizes.least, sizes.most)


def _verdict(run: Run, here: rounds._Here, clock: rounds._Clock) -> dict:
    segment = here.one.segment
    summary, jobs = clock.of("summary", _summary, run, segment)
    differences = summary["differences_internal"]
    document = {
        "differences_internal": differences,
        "judged": _judge(run, segment, differences),
        "schema": rounds.STABLE_VERDICT,
        "segment": segment,
    }
    found = clock.of("diagnostics", _diagnostics, run, summary, jobs)
    here.save(run, "diagnostics", rounds._json(found))
    here.save(run, "verdict", rounds._json(document))
    return {"blocks": len(differences)}


def _judged(run: Run, one: store.Attempt) -> dict:
    """A confirmed verdict, judged again from its differences."""
    fields = {"differences_internal", "judged", "segment"}
    found = rounds._document(_read(run, one, "verdict"), rounds.STABLE_VERDICT, fields)
    games = games_of(run)
    blocks = sum(len(games[name]) for name in _segments_of(run, one.segment))
    differences = found["differences_internal"]
    if (
        found["segment"] != one.segment
        or len(differences) != blocks
        or found["judged"] != _judge(run, one.segment, differences)
    ):
        raise RoundStop("the verdict does not follow from the differences")
    return found["judged"]


def perform(run: Run, one: store.Attempt) -> dict:
    """The segment of the last attempt, up to its confirmation.

    Returns counts and seconds. A verdict is read after this, with `state`.
    """
    at = state(run)
    if store.journal(run.root)[-1:] != (one,) or one.segment != at.next:
        raise RoundStop("not the attempt of the next segment")
    _require_own(run, one, at)
    rounds._work(run, one).mkdir(parents=True)
    clock = rounds._Clock()
    with run.around():
        known = clock.of("earlier", _known, run, one)
        here = rounds._Here(one, known, (run.plan.model,), _files(run))
        judging = one.segment in (SCREENING_VERDICT, MAIN_VERDICT)
        counts = (_verdict if judging else _games)(run, here, clock)
    times = {"counts": counts, "schema": rounds.TIMES, "seconds": clock.seconds}
    here.save(run, "times", rounds._json(times))
    store.confirm(run.root, one, rounds.canonical, expected(run, one.segment))
    state(run)
    return {"counts": counts, "seconds": clock.seconds, "segment": one.segment}


def result(run: Run) -> dict:
    """The verdict and the diagnostics, once the whole comparison is over."""
    at = state(run)
    if at.verdict is None:
        raise RoundStop("the comparison is not over")
    segment = SCREENING_VERDICT if run.main is None else MAIN_VERDICT
    one = rounds._last(run, segment)
    return {
        "diagnostics": json.loads(_read(run, one, "diagnostics")),
        "judged": _judged(run, one),
    }
