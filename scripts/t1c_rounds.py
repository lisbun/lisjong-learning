"""T1 stage C: the segments of asking again, from the sealed plan to a confirmed result.

    measure -> repeat-m0 -> round-1-front -> round-1-back -> round-2-front -> ...

`state` reads the confirmed segments, checks that each follows from the one before, and
names the only one that may come next. `perform` does that one in an attempt that
`t1c_store.begin` recorded, and confirms it. What is expected (seeds, seats, models)
always comes from the plan and the confirmed records, never from the results themselves.
Nothing here prints a result; `perform` returns counts and seconds only.
"""

import json
import multiprocessing
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path

from lisjong_arena.heuristic_candidate_engine_aabb.kyoku_record import (
    canonical_line,
    placement_roles,
)
from lisjong_arena.miai_teacher import own_games, stable_games
from lisjong_arena.miai_teacher.block import PLACEMENTS, ROLE_POLICY
from lisjong_arena.miai_teacher.errors import TeacherStop
from lisjong_arena.miai_teacher.log_answers import analyzing
from lisjong_arena.miai_teacher.own_games import OwnGames, OwnGameSpec
from lisjong_arena.miai_teacher.sandbox import (
    ExternalBot,
    SandboxedBot,
    own_scope,
    teacher_units,
)

from scripts import t1b_fit as fit
from scripts import t1b_run as tr
from scripts import t1c_games as tg
from scripts import t1c_plan as plan
from scripts import t1c_policy as tp
from scripts import t1c_store as store
from scripts import t1c_teach as tt

PLAN_SCHEMA = "lisjong-155-t1c-asking-plan-v1"
SETS, VERDICT, COMPARISON, TIMES = (
    f"lisjong-155-t1c-{name}-v1" for name in ("sets", "verdict", "comparison", "times")
)
# Of the comparison with Stable (`t1c_stable`), which shares the root and the journal.
STABLE_VERDICT = "lisjong-155-t1c-stable-verdict-v1"
DIAGNOSTICS = "lisjong-155-t1c-diagnostics-v1"
_AS_IT_IS = (tg.LOGS_SCHEMA, tt.ANSWERS_SCHEMA, SETS, VERDICT, COMPARISON)
_AS_IT_IS += (STABLE_VERDICT, DIAGNOSTICS)
MEASURE, REPEAT = "measure", "repeat-m0"
FIRST, SECOND = 1, 2  # asking, or playing in `measure`


class RoundStop(RuntimeError):
    """A segment does not follow from the plan. There is no way around it."""


# -- the plan --------------------------------------------------------------------------


@dataclass(frozen=True)
class Sizes:
    """The numbers of ticket v3. Only a synthetic test has others."""

    seeds: int = plan.SEEDS
    measured: int = 2
    asked_twice: int = plan.ASKED - plan.SEATS
    workers: int = plan.WORKERS
    widths: Mapping[str, int] = field(default_factory=lambda: dict(tt.WIDTHS))
    epochs: Mapping[str, int] = field(default_factory=lambda: dict(plan.EPOCHS))


@dataclass(frozen=True)
class Plan:
    """Sealed before the first game. No path is part of it."""

    measured: tuple[int, ...]  # known development seeds, for the time only
    rounds: tuple[tuple[int, ...], ...]
    m0: Mapping[str, str]
    stage_b: Mapping[str, str]  # file -> SHA-256
    stable: Mapping
    teacher: str  # digest of the teacher as it answers with its candidates
    arena_revision: str
    environment: str
    sizes: Sizes = field(default_factory=Sizes)

    def __post_init__(self) -> None:
        every = [*self.measured, *(s for seeds in self.rounds for s in seeds)]
        if (
            len(self.measured) != self.sizes.measured
            or [len(s) for s in self.rounds] != [self.sizes.seeds] * plan.ROUNDS
            or any(type(s) is not int or s < 0 for s in every)
            or len(set(every)) != len(every)
        ):
            raise RoundStop("not the seeds of three rounds, each once")

    @property
    def digest(self) -> str:
        return _digest({**asdict(self), "schema": PLAN_SCHEMA})


@dataclass(frozen=True)
class Run:
    """The plan and where things are on this computer."""

    plan: Plan
    root: Path  # of `t1c_store`
    work: Path  # the data as files, and what a stop leaves; nothing is read from it
    m0: Path  # HEAD.bin
    stage_b: Path
    bot: ExternalBot
    wheel_path: str
    # Synthetic tests replace the walls and the teacher in every process with this.
    around: Callable[[], AbstractContextManager] = nullcontext

    def __post_init__(self) -> None:
        if _digest(analyzing(self.bot).to_document()) != self.plan.teacher:
            raise RoundStop("another teacher than in the plan")


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def _digest(value) -> str:
    return sha256(_json(value)).hexdigest()


# -- names -----------------------------------------------------------------------------


def front(number: int) -> str:
    return f"round-{number}-front"


def back(number: int) -> str:
    return f"round-{number}-back"


def own_seats(placement: int) -> tuple[int, ...]:
    roles = placement_roles(placement)
    return tuple(n for n, role in enumerate(roles) if role == ROLE_POLICY)


def hanchans(seeds) -> list[tuple[int, int]]:
    """(seed, placement), in the order of the plan. Nothing else gives an order."""
    return [(seed, placement) for seed in seeds for placement in PLACEMENTS]


def _seats(seeds) -> list[tuple[int, int, int]]:
    return [(s, p, n) for s, p in hanchans(seeds) for n in own_seats(p)]


def _twice(run: Run, number: int) -> list[tuple[int, int, int]]:
    seats = [(number, *seat) for seat in _seats(run.plan.rounds[number - 1])]
    return [s[1:] for s in tt.asked_twice(seats, run.plan.sizes.asked_twice)]


def _key(kind: str, *numbers: int) -> str:
    return "-".join([kind, *map(str, numbers)])


def expected(run: Run, segment: str) -> list[str]:
    """Every result that the segment has to leave, from the plan alone."""
    if segment == REPEAT:
        return ["times", "verdict"]
    if segment in [back(n) for n in range(1, plan.ROUNDS + 1)]:
        return ["comparison", *(f"model-{h}" for h in tp.HEADS), "times", "verdict"]
    if segment == MEASURE:
        seeds, repeats, twice = run.plan.measured, (FIRST, SECOND), []
    else:
        number = _number(segment)
        seeds, repeats = run.plan.rounds[number - 1], (FIRST,)
        twice = _twice(run, number)
    games = [
        _key(kind, *hanchan, n)
        for hanchan in hanchans(seeds)
        for n in repeats
        for kind in ("game", "logs")
    ]
    seats = _seats(seeds)
    asked = [_key("answers", *s, FIRST) for s in seats]
    asked += [_key("answers", *s, SECOND) for s in twice]
    lessons = [_key("lesson", *s) for s in seats]
    return [*games, *asked, *lessons, "sets", "times"]


def _number(segment: str) -> int:
    for number in range(1, plan.ROUNDS + 1):
        if segment == front(number):
            return number
    raise RoundStop("an unknown segment")


# -- results ---------------------------------------------------------------------------


def canonical(data: bytes) -> bytes:
    """What has to be the same in a retry: no run, usage or seconds."""
    if data.startswith(fit.MODEL.encode()):
        try:
            fit.from_bytes(data)
        except fit.FitError as error:
            raise ValueError("not a whole model") from error
        return data
    if b"\n" in data and _schema(data.split(b"\n", 1)[0]) == tt.LESSON_SCHEMA:
        try:
            tt.read_lesson(data)
        except tt.TeachStop as error:
            raise ValueError("not a whole lesson") from error
        return data
    schema = _schema(data)
    if schema == own_games.SCHEMA:
        return own_games.comparable(data)
    if schema == stable_games.SCHEMA:
        return stable_games.comparable(data)
    if schema == TIMES:
        return _json({**json.loads(data), "seconds": None})
    if schema in _AS_IT_IS:
        return data
    raise ValueError("an unknown result")


def _schema(data: bytes):
    value = json.loads(data)
    return value.get("schema") if type(value) is dict else None


def run_id(one: store.Attempt) -> str:
    """Of all games of an attempt. A game cannot be moved to another attempt."""
    return one.digest[:32]


def _last(run: Run, segment: str) -> store.Attempt:
    return [a for a in store.journal(run.root) if a.segment == segment][-1]


def _confirmed(run: Run, segment: str) -> store.Attempt | None:
    """The attempt that counts, with every result checked against its receipt."""
    found = store.confirmed(run.root, segment, canonical, expected(run, segment))
    return None if found is None else _last(run, segment)


def _read(run: Run, one: store.Attempt, key: str) -> bytes:
    """A result whose raw bytes are those of its receipt."""
    folder = one.folder(run.root)
    data = (folder / "results" / key).read_bytes()
    receipt = json.loads((folder / "receipts" / key).read_bytes())
    if receipt["key"] != key or receipt["raw"] != store.digest(data):
        raise RoundStop("a result differs from its receipt")
    return data


def _document(data: bytes, schema: str, fields: set[str]) -> dict:
    value = json.loads(data)
    if set(value) != {*fields, "schema"} or value["schema"] != schema:
        raise RoundStop("a result with other fields")
    return value


# -- where the rounds are --------------------------------------------------------------


@dataclass(frozen=True)
class State:
    models: tuple[Mapping[str, str], ...]  # M0 and every model after it
    learned: plan.Learned
    updated: tuple[int, ...]  # the rounds whose lessons are in the data
    after: str  # digest of the confirmations so far
    next: str | None  # None: the last model is fixed


def _model(digests: Mapping[str, str]) -> str:
    return _digest(dict(digests))


def _base(run: Run) -> tt.Data:
    return tt.stage_b_data(run.stage_b, run.plan.stage_b)


def state(run: Run) -> State:
    models: list[Mapping[str, str]] = [dict(run.plan.m0)]
    base = tt.Data(run.stage_b, dict(run.plan.stage_b), frozenset())
    learned = plan.Learned(frozenset(), base.digest, _model(models[0]))
    updated: list[int] = []
    marks: list = []

    def now(following: str | None) -> State:
        return State(tuple(models), learned, tuple(updated), _digest(marks), following)

    def done(segment: str) -> store.Attempt | None:
        """The attempt that confirmed it, if it was made for this plan and state."""
        if not (run.root / segment / "confirmed.json").exists():
            return None
        one = _last(run, segment)
        _require_own(run, one, now(segment))  # before `marks` knows the segment
        if _confirmed(run, segment) != one:
            raise RoundStop("another attempt was confirmed")
        path = run.root / segment / "confirmed.json"
        marks.append([segment, store.digest(path.read_bytes())])
        return one

    if done(MEASURE) is None:
        return now(MEASURE)
    if (one := done(REPEAT)) is None:
        return now(REPEAT)
    repeated = _document(_read(run, one, "verdict"), VERDICT, {"data", "models"})
    if (repeated["data"], repeated["models"]) != (learned.data, models[0]):
        raise RoundStop("M0 was not repeated")
    for number in range(1, plan.ROUNDS + 1):
        if (one := done(front(number))) is None:
            return now(front(number))
        candidates = _candidates(run, number, one)
        if (one := done(back(number))) is None:
            return now(back(number))
        after, model, more = _judged(run, number, one, candidates, models, learned)
        if after != learned:
            models.append(model)
            updated.append(number)
        learned = after
        if not more:
            break
    return now(None)


def confirmations(run: Run) -> str:
    """`State.after` from the confirmations alone, without reading any result.

    `state` has to have accepted them once. A changed or missing one shows here.
    """
    halves = [f(n) for n in range(1, plan.ROUNDS + 1) for f in (front, back)]
    paths = [(s, run.root / s / "confirmed.json") for s in (MEASURE, REPEAT, *halves)]
    return _digest([[s, store.digest(p.read_bytes())] for s, p in paths if p.exists()])


def _candidates(run: Run, number: int, one: store.Attempt) -> frozenset[plan.Key]:
    """The keys in the lessons of a confirmed front, which has to have seen them all."""
    keys = []
    for seat in _seats(run.plan.rounds[number - 1]):
        found = tt.read_lesson(_read(run, one, _key("lesson", *seat)))
        own = [key for head in tp.HEADS for key in found.keys[head]]
        if any(key[:4] != (number, *seat) for key in own):
            raise RoundStop("a lesson of another seat")
        keys += own
    document = _document(_read(run, one, "sets"), SETS, _SETS)
    if (document["round"], document["keys"]) != (number, _keys_digest(keys)):
        raise RoundStop("the lessons are not those that were compared")
    return plan.front_half(number, keys, keys, keys)


def _keys_digest(keys) -> str:
    return _digest(sorted(map(list, keys)))


_VERDICT = {"added", "agreed", "by_family", "data", "keys", "models", "new", "old"}
_VERDICT |= {"round", "update"}


def _judged(run, number, one, candidates, models, learned):
    """(state after the round, its model, does another round follow)."""
    verdict = _document(_read(run, one, "verdict"), VERDICT, _VERDICT)
    rows = _rows(_read(run, one, "comparison"), number)
    before = models[number - 2] if number > 1 else None
    if (verdict["round"], verdict["new"], verdict["old"]) != (
        number,
        models[number - 1],
        before,
    ):
        raise RoundStop("other models were compared")
    # The decision is made again from the saved rows.
    given = None if rows is None else [row[:3] for row in rows]
    update = plan.decide(number, candidates, given)
    if verdict["update"] is not update or verdict["agreed"] != _agreed(rows):
        raise RoundStop("the verdict does not follow from the comparison")
    model = {h: sha256(_read(run, one, f"model-{h}")).hexdigest() for h in tp.HEADS}
    added = candidates if update else frozenset()
    if (verdict["models"], verdict["added"], verdict["keys"]) != (
        model,
        len(added),
        _keys_digest(added),
    ):
        raise RoundStop("the verdict names other models or decisions")
    after = plan.Learned(learned.added | added, verdict["data"], _model(model))
    more = plan.back_half(number, update, candidates, added, learned, after)
    return after, model, more


def _agreed(rows) -> list[int] | None:
    return None if rows is None else [sum(row[n] for row in rows) for n in (1, 2)]


def _rows(data: bytes, number: int):
    found = _document(data, COMPARISON, {"round", "rows"})
    if found["round"] != number:
        raise RoundStop("a comparison of another round")
    if found["rows"] is None:
        return None
    return [(plan.Key(*key), *rest) for key, *rest in found["rows"]]


def identity(run: Run, at: State) -> dict[str, str]:
    """`inputs` and `plan` of the attempt that `t1c_store.begin` records."""
    inputs = [at.next, at.after, at.models, at.learned.data]
    return {"inputs": _digest(inputs), "plan": run.plan.digest}


def _require_own(run: Run, one: store.Attempt, at: State) -> None:
    if {"inputs": one.inputs, "plan": one.plan} != identity(run, at):
        raise RoundStop("the attempt was recorded for something else")


# -- in many processes -----------------------------------------------------------------

_STOP = None


def _child(stop) -> None:
    global _STOP
    _STOP = stop
    tr.forbid_network()
    fit.one_thread()


def _check() -> None:
    if _STOP is not None and _STOP.is_set():
        raise TeacherStop("cancelled", "another process stopped")


def _task(function, run: Run, job):
    try:
        with run.around():
            return function(run, *job)
    except BaseException:
        if _STOP is not None:
            _STOP.set()  # from here, so that the others see it at once
        raise


def _pool(run: Run, function, jobs: list) -> list:
    """The results in the order of the jobs, whichever ends first. New processes.

    The first failure stops every other process at its next line.
    """
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    with ProcessPoolExecutor(
        run.plan.sizes.workers, context, initializer=_child, initargs=(stop,)
    ) as pool:
        futures = [pool.submit(_task, function, run, job) for job in jobs]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            stop.set()
            pool.shutdown(cancel_futures=True)
            raise
        return [future.result() for future in futures]


@dataclass(frozen=True)
class _Here:
    """What a process of an attempt has to know besides its job."""

    one: store.Attempt
    known: Mapping[str, str]
    models: tuple[Mapping[str, str], ...]
    files: Mapping[str, bytes]  # of the last model

    def save(self, run: Run, key: str, data: bytes) -> None:
        own = store.save(self.one.folder(run.root), key, data, canonical)
        store.require_known(self.known, key, own)

    def seat(self, run: Run) -> tg.Seat:
        models = tp.Models(self.files, self.models[-1])
        return tg.Seat(models, run.plan.stable, compare=False)


def _spec(run: Run, seed: int, model: Mapping[str, str]) -> OwnGameSpec:
    return OwnGameSpec(
        seed=seed,
        teacher=run.bot,
        own=canonical_line(tg.own_document(model, run.plan.stable)),
        arena_revision=run.plan.arena_revision,
        environment=run.plan.environment,
        plan_digest=run.plan.digest,
    )


def _pairs(run: Run, one: store.Attempt, model, seed: int, placement: int, repeat=1):
    """The own seats of a saved hanchan, checked again."""
    game, logs = (
        _read(run, one, _key(kind, seed, placement, repeat))
        for kind in ("game", "logs")
    )
    spec = _spec(run, seed, model)
    return tg.read_own(game, logs, spec, placement, run_id(one))


def _play(run: Run, here: _Here, seed: int, repeat: int) -> float:
    """The six hanchans of a seed. Returns the seconds of the whole block."""
    began = time.monotonic()
    player = tg.Player(
        OwnGames,
        _spec(run, seed, here.models[-1]),
        here.seat(run),
        wheel_path=run.wheel_path,
        check=_check,
    )
    for placement in PLACEMENTS:
        game, logs = player.play(placement, run_id(here.one))
        here.save(run, _key("game", seed, placement, repeat), game)
        here.save(run, _key("logs", seed, placement, repeat), logs)
    return time.monotonic() - began


def _teacher(run: Run, seat: int, _record) -> AbstractContextManager:
    return SandboxedBot(analyzing(run.bot), seat, own_scope())


def _game_name(run: Run, seed: int, placement: int) -> str:
    return f"{run.plan.digest[:16]}-{seed}-{placement}"


def _ask(run: Run, here: _Here, seed: int, placement: int, seat: int, nth: int) -> None:
    pairs = _pairs(run, here.one, here.models[-1], seed, placement)
    record = next(r for r, _ in pairs if r.seat == seat)
    key, limits = _key("answers", seed, placement, seat, nth), run.bot.limits
    try:
        with _teacher(run, seat, record) as bot:
            data = tt.ask(
                record,
                bot,
                game=_game_name(run, seed, placement),
                teacher=run.plan.teacher,
                start_seconds=limits.start_seconds,
                reply_seconds=limits.reply_seconds,
                check=_check,
            )
    except TeacherStop as error:
        if error.reason != "cancelled":  # why, for this computer only
            note = {"context": error.context, "detail": error.detail}
            _note(run, here.one, key, {**note, "reason": error.reason})
        raise
    here.save(run, key, data)


def _work(run: Run, one: store.Attempt) -> Path:
    return run.work / f"attempt-{one.number:06d}"


def _note(run: Run, one: store.Attempt, key: str, value: dict) -> None:
    store.commit(_work(run, one) / f"stop-{key}.json", _json(value))


def _joined(run: Run, one, model, number, seed: int, placement: int) -> list[tuple]:
    """[(seat, record, log, played, asked, candidates)] of a saved hanchan."""
    out = []
    for record, log in _pairs(run, one, model, seed, placement):
        answers = tt.read_answers(
            _read(run, one, _key("answers", seed, placement, record.seat, FIRST)),
            record,
            game=_game_name(run, seed, placement),
            teacher=run.plan.teacher,
        )
        sets = tt.joined((number, seed, placement), record, log, answers)
        out.append((record.seat, record, log, *sets))
    return out


def _again(run: Run, here: _Here, number: int, seed: int, placement: int) -> list:
    """Decide every saved decision again, and make the three sets of each seat."""
    seat, out = here.seat(run), []
    found = _joined(run, here.one, here.models[-1], number, seed, placement)
    for index, record, log, played, asked, items in found:
        if tg.replay(record, log, seat) != len(played):
            raise RoundStop("another number of decisions when they were repeated")
        data = tt.lesson(items, 0)
        here.save(run, _key("lesson", seed, placement, index), data)
        reasons = Counter(d.get("reason", d.get("head")) for d in log.decisions)
        out.append(
            (
                (seed, placement, index),
                played,
                asked,
                [item.key for item in items],
                dict(reasons),
            )
        )
    return out


def _compare(run: Run, one, number, seed, placement, digests, files) -> list:
    """The rows of one hanchan. `digests` and `files` are (new, old)."""
    new, old = (tp.Models(f, d) for f, d in zip(files, digests, strict=True))
    out = []
    for index, *_, items in _joined(run, one, digests[0], number, seed, placement):
        if tt.lesson(items, 0) != _read(
            run, one, _key("lesson", seed, placement, index)
        ):
            raise RoundStop("the saved lesson is not what the games and answers give")
        out += tt.compared(items, new, old)
    return out


def _earlier(run: Run, one: store.Attempt, model, seed, placement, repeat) -> None:
    """Read what an attempt that stopped had finished of this hanchan."""
    folder = one.folder(run.root) / "results"

    def data(kind: str, *numbers: int) -> bytes | None:
        path = folder / _key(kind, seed, placement, *numbers)
        return path.read_bytes() if path.exists() else None

    game, logs = data("game", repeat), data("logs", repeat)
    if game is None:
        if logs is not None:
            raise RoundStop("logs without their game")
        return
    spec = _spec(run, seed, model)
    found = own_games.read_own_hanchan(game, spec, placement, run_id(one))
    if logs is not None:
        tg.read_own(game, logs, spec, placement, run_id(one))
    if repeat != FIRST:
        return
    for record in found.own_seats:
        for nth in (FIRST, SECOND):
            saved = data("answers", record.seat, nth)
            if saved is not None:
                tt.read_answers(
                    saved,
                    record,
                    game=_game_name(run, seed, placement),
                    teacher=run.plan.teacher,
                )


# -- the segments ----------------------------------------------------------------------


def _files_of(run: Run, digests: Mapping[str, str], at: State) -> dict[str, bytes]:
    """A model by its digests: M0 from its folder, the others from their round."""
    if dict(digests) == dict(run.plan.m0):
        files = {h: (run.m0 / f"{h}.bin").read_bytes() for h in tp.HEADS}
    else:
        number = at.updated[list(at.models).index(digests) - 1]
        one = _last(run, back(number))
        files = {h: _read(run, one, f"model-{h}") for h in tp.HEADS}
    tp.Models(files, digests)
    return files


def _known(run: Run, one: store.Attempt, model) -> dict[str, str]:
    """What a retry has to repeat. The earlier games and answers are read first."""
    keys = expected(run, one.segment)
    earlier = [
        a
        for a in store.journal(run.root)
        if a.segment == one.segment and a.number < one.number
    ]
    games = [k.split("-")[1:] for k in keys if k.startswith("game-")]
    jobs = [
        (a, model, *map(int, numbers))
        for a in earlier
        if a.folder(run.root).exists()
        for numbers in games
    ]
    if jobs:
        _pool(run, _earlier, jobs)
    return store.finished_before(run.root, one, canonical, keys)


class _Clock:
    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    def of(self, name: str, function: Callable, *given):
        began = time.monotonic()
        found = function(*given)
        self.seconds[name] = time.monotonic() - began
        return found


_SETS = {"asked_twice", "counts", "keys", "round", "seats"}


def _front(run: Run, here: _Here, clock: _Clock) -> dict:
    """Play, ask, decide again and compare the three sets. No agreement is counted."""
    segment = here.one.segment
    if segment == MEASURE:
        number, seeds, twice = 1, run.plan.measured, []
        repeats = (FIRST, SECOND)
    else:
        number = _number(segment)
        seeds, twice = run.plan.rounds[number - 1], _twice(run, number)
        repeats = (FIRST,)
    blocks = [(here, s, n) for n in repeats for s in seeds]
    clock.seconds["slowest_block"] = max(clock.of("games", _pool, run, _play, blocks))
    if segment == MEASURE:
        _same_twice(run, here.one, [("game", *h) for h in hanchans(seeds)])
        _same_twice(run, here.one, [("logs", *h) for h in hanchans(seeds)])
    seats = _seats(seeds)
    jobs = [(here, *s, FIRST) for s in seats] + [(here, *s, SECOND) for s in twice]
    clock.of("asking", _pool, run, _ask, jobs)
    _same_twice(run, here.one, [("answers", *s) for s in twice])
    clock.of("sets", _sets, run, here, number, seeds, len(twice))
    return {"hanchans": len(blocks) * len(PLACEMENTS), "asked": len(jobs)}


def _same_twice(run: Run, one: store.Attempt, names) -> None:
    for name in names:
        first, second = (canonical(_read(run, one, _key(*name, n))) for n in (1, 2))
        if first != second:
            raise RoundStop("the second time gives something else")


def _sets(run: Run, here: _Here, number: int, seeds, twice: int) -> None:
    jobs = [(here, number, *h) for h in hanchans(seeds)]
    found = [row for rows in _pool(run, _again, jobs) for row in rows]
    # A whole seat missing from all three sets would not show in them.
    if [row[0] for row in found] != _seats(seeds):
        raise RoundStop("not the seats of the plan")
    played, asked, keys = ([k for row in found for k in row[n]] for n in (1, 2, 3))
    plan.front_half(number, played, asked, keys)
    document = {
        "asked_twice": twice,
        "counts": dict(Counter(key.head for key in keys)),
        "keys": _keys_digest(keys),
        "round": number,
        "schema": SETS,
        "seats": [[*row[0], row[4]] for row in found],
    }
    here.save(run, "sets", _json(document))


def _learn(run: Run, data: tt.Data, clock: _Clock) -> dict[str, bytes]:
    """One head after the other, as stage B did, in this process."""
    sizes = run.plan.sizes
    return {
        head: clock.of(
            f"fit_{head}",
            lambda h=head: tt.relearn(
                data, h, width=sizes.widths[h], epochs=sizes.epochs[h]
            ),
        )
        for head in tp.HEADS
    }


def _repeat(run: Run, here: _Here, clock: _Clock) -> dict:
    """M0 again from the data of stage B, and the time of comparing two models."""
    base = _base(run)
    models = _learn(run, base, clock)
    for head in tp.HEADS:
        tt.require_m0(base, head, run.plan.m0[head], lambda _data, h: models[h])
    one, m0 = _last(run, MEASURE), here.models[0]
    rows = clock.of("compare", _compare_all, run, one, 1, (m0, m0), (here.files,) * 2)
    verdict = {"data": base.digest, "models": m0, "schema": VERDICT}
    here.save(run, "verdict", _json(verdict))
    return {"compared": len(rows)}


def _compare_all(run: Run, one, number: int, digests, files) -> list:
    seeds = run.plan.measured
    if one.segment != MEASURE:
        seeds = run.plan.rounds[number - 1]
    jobs = [(one, number, *h, digests, files) for h in hanchans(seeds)]
    return [row for rows in _pool(run, _compare, jobs) for row in rows]


def _back(run: Run, here: _Here, clock: _Clock, at: State) -> dict:
    """Compare (not in round 1), decide, and learn again only if it is an update."""
    numbers = range(1, plan.ROUNDS + 1)
    number = next(n for n in numbers if back(n) == here.one.segment)
    one = _last(run, front(number))
    candidates = _candidates(run, number, one)
    new, old, rows = at.models[number - 1], None, None
    if number > 1:
        old = at.models[number - 2]
        if new == old:
            raise RoundStop("two different models are needed")
        files = (here.files, _files_of(run, old, at))
        rows = clock.of("compare", _compare_all, run, one, number, (new, old), files)
    given = None if rows is None else [row[:3] for row in rows]
    update = plan.decide(number, candidates, given)
    models, digest, added = here.files, at.learned.data, frozenset()
    if update:
        folder = _work(run, here.one) / "data"
        data = tt.with_lessons(_base(run), _lessons(run, [*at.updated, number]), folder)
        added = data.keys - at.learned.added
        plan.back_half(
            number,
            True,
            candidates,
            added,
            at.learned,
            plan.Learned(data.keys, data.digest, "not yet known"),
        )
        models, digest = _learn(run, data, clock), data.digest
    document = {
        "added": len(added),
        "agreed": _agreed(rows),
        "by_family": None if rows is None else tt.by_family(rows),
        "data": digest,
        "keys": _keys_digest(added),
        "models": {h: sha256(models[h]).hexdigest() for h in tp.HEADS},
        "new": new,
        "old": old,
        "round": number,
        "schema": VERDICT,
        "update": update,
    }
    comparison = {"round": number, "rows": rows, "schema": COMPARISON}
    here.save(run, "comparison", _json(comparison))
    for head in tp.HEADS:
        here.save(run, f"model-{head}", models[head])
    here.save(run, "verdict", _json(document))
    return {"compared": len(rows or [])}


def _lessons(run: Run, numbers: list[int]) -> Iterator[bytes]:
    """Round by round in the order of the plan, whatever order they were made in."""
    for number in numbers:
        one = _last(run, front(number))
        for seat in _seats(run.plan.rounds[number - 1]):
            yield _read(run, one, _key("lesson", *seat))


def perform(run: Run, one: store.Attempt) -> dict:
    """The segment of the last attempt, up to its confirmation.

    Returns what may be shown before a review: counts and seconds, no result.
    """
    at = state(run)
    if store.journal(run.root)[-1:] != (one,) or one.segment != at.next:
        raise RoundStop("not the attempt of the next segment")
    _require_own(run, one, at)
    _work(run, one).mkdir(parents=True)
    clock = _Clock()
    with run.around():
        model = at.models[-1]
        known = clock.of("earlier", _known, run, one, model)
        here = _Here(one, known, at.models, _files_of(run, model, at))
        if one.segment == REPEAT:
            counts = _repeat(run, here, clock)
        elif one.segment.endswith("-back"):
            counts = _back(run, here, clock, at)
        else:
            counts = _front(run, here, clock)
        if teacher_units():
            raise RoundStop("a teacher is still there")
    times = {"counts": counts, "schema": TIMES, "seconds": clock.seconds}
    here.save(run, "times", _json(times))
    store.confirm(run.root, one, canonical, expected(run, one.segment))
    state(run)  # the confirmed result is one that the next segment accepts
    return {"counts": counts, "seconds": clock.seconds, "segment": one.segment}
