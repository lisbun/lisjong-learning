"""lisjong-project #155 T0: the cost of restoring every seat of an archived game.

    python -B -m scripts.t0_restore check SOURCE S2_RESULT --learning-revision R
    python -B -m scripts.t0_restore run SOURCE S2_RESULT OUT --learning-revision R
    python -B -m scripts.t0_restore verify SOURCE S2_RESULT OUT

Arm A replays the 140 TRAIN games of S2 for their 161 teacher seats, arm B the same games
for all 560 seats. Both call Arena's `materialize_game` unchanged, one after the other, in
two fresh processes on one core. A must give the counts of S2 and B the very decisions of
A. The raw logs of the 36 SELECT games are never opened, not even to hash them. No row is
stored, nothing is fitted or scored and no teacher is chosen from B. Every stop is final;
see docs/t0-restore-cost.md.
"""

import argparse
import json
import multiprocessing
import os
import resource
import stat
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from hashlib import sha256
from pathlib import Path

import lisjong_engine
from lisjong.action_vocabulary import encode_action
from lisjong.policy_contract import Seat
from lisjong_arena.riichilab_source_pilot import materialization
from lisjong_arena.riichilab_source_pilot.materialization import action_family

from adapters.games import Game, _collect
from adapters.run import (
    PLAN,
    ROOT,
    Stop,
    _check_output,
    _create,
    _file_digest,
    _json_digest,
    _strict,
    _tree_digest,
    require_content,
)
from scripts import compare_s2 as s2
from scripts import s2_data as data
from scripts import t0_stats as stats
from scripts.diagnose_ukeire import _git
from scripts.initial10 import events_for

SCHEMA = "lisjong-learning-t0-restore-v1"
ARMS = ("a", "b")
COUNTS = ("decisions", "forced", "ordinary_discards", "unresolved")
# What only the seats added in B can bring about. A already restored every game, so any
# other reason contradicts it.
ONLY_IN_B = frozenset(
    {"policy_input_materialization_failed", "replay_decision_alignment_failed"}
)
WARMUP = "t0-warmup"


@dataclass(frozen=True)
class Config:
    expected: s2.Expected = field(default_factory=s2.Expected)
    data: data.DataPlan = field(default_factory=data.DataPlan)
    limits: s2.Limits = field(default_factory=s2.Limits)
    rule: stats.Rule = field(default_factory=stats.Rule)
    s2_result: str = "35dbf87b4dbe2cf17cefe7596ff63e541edeecebff09fdbb49cbdb380c62ca4d"
    # lisjong-engine 91af75e3aa11520c3b0543719dc74bb4c517ee06, Arena's own pin.
    engine_tree: str = (
        "e78ee429f7111d5127cd2b2cdf9fdea89ffd69d552e18c69b2d377b06428677c"
    )
    max_output_bytes: int = 16 << 20

    def digest(self) -> str:
        return _json_digest(asdict(self))


CONFIG = Config()
UNVERIFIED = (
    "the day hours are scenarios: usable seats and games of that day are unknown",
    "not measured: true hands and waits (HB0), candidate features, training, inference",
    "B is a diagnosis: 399 of its 560 seats are not selected teachers",
    "bot versions are unknown, also where the operator is known",
    "answers to a concealed kan are not restored; a robbed kan counts as ron",
    "the support values are a first screen, not a proof of accuracy or strength",
)


# -- inputs ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    """One TRAIN game: who sat where, and which seats S2 had selected."""

    game: Game  # with the selected teachers
    bots: tuple[int, int, int, int]
    categories: tuple[str, str, str, str]

    def seats(self, arm: str) -> dict[Seat, int]:
        if arm == "a":
            return dict(self.game.teachers)
        return {Seat(n): bot for n, bot in enumerate(self.bots)}


def _plain(status: os.stat_result) -> None:
    if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
        raise Stop("a TRAIN log is a link or no regular file; it stays closed")


class Raws:
    """The only reader of raw logs. It knows the TRAIN games and refuses the rest.

    A TRAIN name could be another name of a SELECT log. So the directory is entered from
    the root without following a link, and a file must be regular with a single name
    before it is opened, and again on the descriptor that is read.
    """

    def __init__(self, directory: Path, tables: list[Table]):
        self._names = {t.game.game_id: f"{t.game.game_id}.jsonl.gz" for t in tables}
        if not directory.is_absolute() or ".." in directory.parts:
            raise Stop("the directory of the raw logs is not a plain absolute path")
        flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW
        self._folder = os.open("/", flags)
        try:
            for part in directory.parts[1:]:
                inner = os.open(part, flags, dir_fd=self._folder)
                os.close(self._folder)
                self._folder = inner
        except OSError as error:
            os.close(self._folder)
            raise Stop("the directory of the raw logs is missing or a link") from error

    def __enter__(self):
        return self

    def __exit__(self, *_):
        os.close(self._folder)

    def _closed(self, name: str) -> None:
        """Look at a name without opening it."""
        _plain(os.stat(name, dir_fd=self._folder, follow_symlinks=False))

    def check(self) -> None:
        """Every TRAIN log is there under its own single name. Opens none of them."""
        for name in self._names.values():
            self._closed(name)

    def read(self, game: Game) -> bytes:
        if game.game_id not in self._names:
            raise Stop("this is not a TRAIN game; its raw log stays closed")
        name = self._names[game.game_id]
        self._closed(name)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with open(os.open(name, flags, dir_fd=self._folder), "rb") as handle:
            _plain(os.fstat(handle.fileno()))
            return require_content(game, handle.read())


def tables(parent: bytes, plan: data.DataPlan, split: str = data.TRAIN) -> list[Table]:
    """The games of one split of S2 in its order, with all four bots of each."""
    manifest = data.convert_manifest(parent, plan)
    raw = {
        g["game_id"]: g["seats"]
        for g in json.loads(parent, object_pairs_hook=_strict)["games"]
    }
    known = {bot for bot, _ in plan.teachers}
    out = []
    for entry in manifest["games"]:
        if entry["split"] != split:
            continue
        game = data.game_of(entry)
        by_seat = {s["seat"]: s["bot_id"] for s in raw[game.game_id]}
        if sorted(by_seat) != [0, 1, 2, 3] or any(
            type(b) is not int for b in by_seat.values()
        ):
            raise Stop("a table without four identified seats")
        selected = {int(s) for s, _ in game.teachers}
        if any(by_seat[int(s)] != bot for s, bot in game.teachers):
            raise Stop("a selected seat belongs to another bot")
        bots = tuple(by_seat[n] for n in range(4))
        out.append(
            Table(
                game,
                bots,
                tuple(
                    stats.SELECTED
                    if n in selected
                    else stats.KNOWN
                    if bot in known
                    else stats.OTHER
                    for n, bot in enumerate(bots)
                ),
            )
        )
    return out


def s2_counts(encoded: bytes, found: list[Table], config: Config) -> dict[str, dict]:
    """The recorded counts of the TRAIN games; nothing else of S2 is taken."""
    if sha256(encoded).hexdigest() != config.s2_result:
        raise Stop("the S2 result is not the fixed one")
    records = [
        r
        for r in json.loads(encoded, object_pairs_hook=_strict)["games"]
        if r["split"] == data.TRAIN
    ]
    if [r["game_id"] for r in records] != [t.game.game_id for t in found]:
        raise Stop("the S2 result has other TRAIN games")
    if any(r["supported"] is not True for r in records):
        raise Stop("S2 did not restore every TRAIN game")
    return {r["game_id"]: {k: r[k] for k in COUNTS} for r in records}


def half_games(found: list[Table], plan: data.DataPlan) -> set[str]:
    """M1h of S2 for its first order. S2 excluded no game, so the order is the salt's."""
    ids = [t.game.game_id for t in found]
    ids.sort(key=lambda g: data.salted(f"{plan.order_salt}1", g))
    return set(ids[: plan.half_games])


# -- one game --------------------------------------------------------------------------


def canonical(value):
    """A type-tagged form for a digest. A type it does not know is a STOP, not a guess."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return ["float", value.hex()]
    if isinstance(value, Enum):
        return [type(value).__name__, value.name]
    if type(value) in (tuple, list):
        return [canonical(v) for v in value]
    if is_dataclass(value):
        named = [[f.name, canonical(getattr(value, f.name))] for f in fields(value)]
        return [type(value).__name__, *named]
    raise Stop(f"no canonical form for {type(value).__name__}")


def _clock() -> tuple[float, float]:
    """Real time on the RAW clock: the usual one can lag under WSL2 (Arena #637)."""
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW), time.process_time()


def _since(start) -> dict:
    return {k: b - a for k, a, b in zip(stats.CLOCKS, start, _clock(), strict=True)}


def replay(materialize, events: list, game_id: str, seats: dict):
    """The measured call. The observer only keeps references; all analysis comes later."""
    seen = []
    start = _clock()
    result = materialize(
        events,
        game_id=game_id,
        target_seats=seats,
        game_mode=PLAN.game_mode,
        decision_observer=seen.append,
    )
    return result, seen, _since(start)


def contradictions(unresolved) -> set[str]:
    """The reasons that S2 calls a contradiction, and every reason it does not know."""
    found = {reason for reason, n in unresolved if n}
    return found - data.TOLERATED_ROW - data.EXCLUDABLE_ROW


def refused(result, arm: str) -> str | None:
    """The reason of an exclusion that B allows. Anything else unsupported is a STOP."""
    if result.supported is not True:
        reason = getattr(result.unsupported_reason, "value", None)
        if arm == "b" and reason in ONLY_IN_B:
            return reason
        raise Stop(f"arm {arm} cannot restore a game that S2 restored: {reason}")
    fatal = contradictions(result.unresolved_reasons)
    if fatal:
        raise Stop(f"a decision contradicts its legal set: {min(fatal)}")
    return None


def seat_records(result, seen: list, seats: dict, hashed: set[int]) -> dict[int, dict]:
    """Per seat: counts, and for `hashed` seats one digest over its decisions in order.

    The number of a decision counts within its seat, because `decision_ordinal` runs over
    all target seats. A choice row must be the observation next to it, action by action.
    """
    out = {
        int(s): {
            "choices": 0,
            "forced": 0,
            "explicit_passes": 0,
            "replayed_passes": 0,
            "support": {},
            "forced_by_family": {},
        }
        for s in seats
    }
    digests = {n: sha256() for n in hashed}
    rows = iter(result.rows)
    for o in seen:
        n, legal = int(o.actor_seat), o.decision.legal_actions
        if (
            o.game_id != result.game_id
            or seats.get(o.actor_seat) != o.bot_id
            or o.decision.input.self_seat is not o.actor_seat
            or len(legal) != o.legal_action_count
        ):
            raise Stop("a decision of another game, seat or bot")
        mine = out[n]
        chosen = action_family(o.teacher_action)
        indices = [encode_action(a) for a in legal]
        index = encode_action(o.teacher_action)
        if o.teacher_action not in legal or index not in indices:
            raise Stop("a recorded action outside its legal set")
        row = None
        if len(legal) < 2:
            mine["forced"] += 1
            by = mine["forced_by_family"]
            by[chosen] = by.get(chosen, 0) + 1
        else:
            row = next(rows, None)
            if (
                row is None
                or (row.game_id, row.actor_seat, row.bot_id) != (o.game_id, n, o.bot_id)
                or row.decision_kind is not o.decision_kind
                or row.legal_action_count != len(legal)
                or row.teacher_action_index != index
                or row.teacher_action_family != chosen
                or [i for i, bit in enumerate(row.legal_mask_payload) if bit]
                != sorted(indices)
            ):
                raise Stop("a row does not match the decision that was observed")
            mine["choices"] += 1
            for family in {action_family(a) for a in legal}:
                offered, selected = mine["support"].get(family, (0, 0))
                mine["support"][family] = (offered + 1, selected + (family == chosen))
            if chosen == "pass":
                key = "replayed_passes" if row.implicit_pass else "explicit_passes"
                mine[key] += 1
        if n in digests:
            entry = [
                mine["choices"] + mine["forced"],
                o.decision_kind.name,
                o.is_open_hand,
                o.is_riichi_declared,
                indices,
                index,
                canonical(o.teacher_action),
                canonical(o.decision),
                None
                if row is None
                else [
                    row.round_ordinal,
                    row.implicit_pass,
                    sha256(row.feature_payload).hexdigest(),
                    sha256(row.legal_mask_payload).hexdigest(),
                ],
            ]
            digests[n].update(json.dumps(entry).encode() + b"\n")
    if next(rows, None) is not None:
        raise Stop("a row without an observed decision")
    if sum(r["forced"] for r in out.values()) != result.forced_rows:
        raise Stop("forced decisions were not all observed")
    for n, h in digests.items():
        out[n]["digest"] = h.hexdigest()
    return out


def counts_as_s2(game: Game, result, seen: list) -> dict:
    """S2's own `_collect` over what was seen, without a second replay."""

    def again(_game, observe):
        for o in seen:
            observe(o)
        return result

    _, summary = _collect(game, again, "t0")
    return {
        "decisions": summary.decisions,
        "forced": summary.forced,
        "ordinary_discards": summary.model_rows,
        "unresolved": [list(u) for u in summary.unresolved],
    }


def measure(table: Table, arm: str, raws: Raws, materialize) -> dict:
    """One game in one arm. The clocks stop before anything is compared or hashed."""
    game, seats = table.game, table.seats(arm)
    start = _clock()
    events = events_for(game.game_id, raws.read(game))
    load = _since(start)
    result, seen, spent = replay(materialize, events, game.game_id, seats)
    reason = refused(result, arm)
    selected = {int(s) for s, _ in game.teachers}
    record = {
        "game_id": game.game_id,
        "supported": reason is None,
        "reason": reason,
        "events": len(events),
        "rounds": result.rounds,
        "opportunities": result.decision_opportunities,
        "unresolved": [list(u) for u in result.unresolved_reasons],
        "load": load,
        "materialize": spent,
    }
    found = {} if reason else seat_records(result, seen, seats, selected)
    if arm == "a":
        record["s2"] = counts_as_s2(game, result, seen)
    record["seats"] = [
        {
            "seat": int(s),
            "bot": bot,
            "category": table.categories[int(s)],
            **found.get(int(s), {}),  # nothing at all for an excluded game
        }
        for s, bot in seats.items()
    ]
    return record


# -- comparisons -----------------------------------------------------------------------


def same_as_s2(record: dict, expected: dict) -> None:
    if record["s2"] != expected:
        raise Stop("arm A does not give the counts of S2")


def same_as_a(b: dict, a: dict) -> None:
    """The selected seats decide the same in both arms; an excluded game proves nothing."""
    if a["game_id"] != b["game_id"]:
        raise Stop("the arms are not in the same order")
    if not b["supported"]:
        return
    if (a["rounds"], a["events"]) != (b["rounds"], b["events"]):
        raise Stop("the arms replayed different events")
    of_b = {s["seat"]: s for s in b["seats"]}
    keys = ("bot", "category", "choices", "forced", "digest")
    for s in a["seats"]:
        if any(s[k] != of_b[s["seat"]].get(k) for k in keys):
            raise Stop("a selected seat differs between the arms")
    more = dict(b["unresolved"])
    if any(more.get(reason, 0) < n for reason, n in a["unresolved"]):
        raise Stop("an unresolved decision of arm A is missing in arm B")


class Losses:
    """The exclusions of B: at most 8 games and 5 seats of one teacher, as in S2."""

    def __init__(self, plan: data.DataPlan):
        self.plan, self.games, self.seats = plan, 0, Counter()

    def add(self, record: dict) -> None:
        if record["supported"]:
            return
        self.games += 1
        self.seats.update(
            s["bot"] for s in record["seats"] if s["category"] == stats.SELECTED
        )
        if self.games > self.plan.max_unsupported:
            raise Stop("too many excluded games")
        if max(self.seats.values()) > self.plan.max_lost_seats_per_teacher:
            raise Stop("the excluded games concentrate on one teacher")


# -- the run ---------------------------------------------------------------------------


def _bytes(out: Path) -> int:
    return sum(p.stat().st_size for p in out.iterdir())


def confine(config: Config) -> None:
    """One core, and no single file beyond the output limit. Children inherit both."""
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (config.max_output_bytes, hard))


def _one_core() -> int:
    cores = os.sched_getaffinity(0)
    if len(cores) != 1:
        raise Stop("not confined to one core")
    return min(cores)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def warm_up(materialize) -> None:
    """One synthetic game for all four seats, outside every count and clock."""
    from scripts.s2_fixture import game_log

    raw = game_log(WARMUP, WARMUP, 1)
    seats = {Seat(n): 900 + n for n in range(4)}
    result, seen, _ = replay(materialize, events_for(WARMUP, raw), WARMUP, seats)
    if refused(result, "a") or not seat_records(result, seen, seats, {0, 1, 2, 3}):
        raise Stop("the synthetic game was not restored")


def arm(name: str, source: Path, s2_result: Path, out: Path, config, materialize=None):
    """One whole arm in its own process. A stop leaves its reason and exit status 1."""
    materialize = materialize or materialization.materialize_game
    try:
        _one_core()
        found = tables((source / "manifest.json").read_bytes(), config.data)
        expected = s2_counts(s2_result.read_bytes(), found, config)
        losses = Losses(config.data)
        earlier = _lines(out / "a.jsonl") if name == "b" else [None] * len(found)
        warm_up(materialize)
        with (
            Raws(source / "raw/games", found) as raws,
            open(out / f"{name}.jsonl", "xb") as handle,
        ):
            for table, before in zip(found, earlier, strict=True):
                record = measure(table, name, raws, materialize)
                if name == "a":
                    same_as_s2(record, expected[table.game.game_id])
                else:
                    same_as_a(record, before)
                    losses.add(record)
                handle.write(json.dumps(record, sort_keys=True).encode() + b"\n")
                handle.flush()
                if _bytes(out) > config.max_output_bytes:
                    raise Stop("output limit exceeded")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        _create(
            out / f"{name}.done.json",
            json.dumps(
                {
                    "peak_rss_bytes": usage.ru_maxrss * 1024,
                    "cpu_seconds": usage.ru_utime + usage.ru_stime,
                }
            ).encode(),
        )
    except BaseException as error:
        text = str(error) if isinstance(error, Stop) else type(error).__name__
        (out / "stopped.json").write_text(json.dumps({"arm": name, "reason": text}))
        raise


def identities(source: Path, s2_result: Path, learning_revision, config) -> dict:
    """Everything fixed in advance. Opens no raw log and writes nothing."""
    parent = (source / "manifest.json").read_bytes()
    real = sha256(parent).hexdigest() == data.DataPlan().parent_manifest
    if real != (config == CONFIG):
        raise Stop("the real games need the fixed config, and nothing else uses it")
    commit, dirty = _git(ROOT, "rev-parse", "HEAD"), _git(ROOT, "status", "--porcelain")
    if real and (dirty or commit != learning_revision):
        raise Stop("Learning is not the clean fixed revision")
    if _tree_digest(lisjong_engine) != config.engine_tree:
        raise Stop("lisjong-engine differs from the pinned one")
    found = tables(parent, config.data)
    s2_counts(s2_result.read_bytes(), found, config)
    with Raws(source.absolute() / "raw/games", found) as raws:
        raws.check()
    return {
        "learning": {"commit": commit, "clean": not dirty},
        "environment": s2.check_environment(config.expected, materialization),
        "engine_tree": config.engine_tree,
        "parent_manifest": config.data.parent_manifest,
        "s2_result": config.s2_result,
        "train_games": len(found),
        "train_seats": sum(len(t.game.teachers) for t in found),
        "config": config.digest(),
    }


def run(
    source: Path,
    s2_result: Path,
    out: Path,
    *,
    learning_revision: str | None = None,
    config: Config = CONFIG,
    materialize=None,
    check_cgroup: bool = True,
) -> dict:
    """A, then B, then the result. Runs once into a new directory; nothing is retried."""
    source = Path(source).absolute()  # links stay visible, for `Raws` to refuse
    s2_result, out = Path(s2_result).resolve(), Path(out).resolve()
    _check_output(out)
    cgroup = s2.own_cgroup(config.limits) if check_cgroup or config == CONFIG else None
    fixed = identities(source, s2_result, learning_revision, config)
    confine(config)
    out.mkdir()
    spawn = multiprocessing.get_context("spawn")  # a fresh interpreter for each arm
    started, resources = _clock(), {}
    for name in ARMS:
        begin = _clock()
        child = spawn.Process(
            target=arm, args=(name, source, s2_result, out, config, materialize)
        )
        child.start()
        child.join()
        if child.exitcode != 0 or not (out / f"{name}.done.json").is_file():
            raise Stop(f"arm {name} did not finish; see stopped.json")
        resources[name] = {
            "wall_seconds": _since(begin)["wall"],
            **json.loads((out / f"{name}.done.json").read_bytes()),
        }
    found = tables((source / "manifest.json").read_bytes(), config.data)
    result = {
        "schema": SCHEMA,
        "status": "completed",
        "identities": fixed,
        **derived(out, found, config),
        "resources": {
            "arms": resources,
            "wall_seconds": _since(started)["wall"],
            "core": _one_core(),
            "cgroup": cgroup,
            "cgroup_peak": s2.cgroup_peak(cgroup),
        },
        "files": {f"{n}.jsonl": _file_digest(out / f"{n}.jsonl") for n in ARMS},
        "raw_logs_of_select_opened": False,
        "unverified": list(UNVERIFIED),
    }
    _create(out / "result.json", json.dumps(result, indent=2, sort_keys=True).encode())
    if _bytes(out) > config.max_output_bytes:
        raise Stop("output limit exceeded")
    return result


def derived(out: Path, found: list[Table], config: Config) -> dict:
    a, b = (_lines(out / f"{n}.jsonl") for n in ARMS)
    for records in (a, b):
        if [r["game_id"] for r in records] != [t.game.game_id for t in found]:
            raise Stop("the records are not the TRAIN games")
    return {
        "compared": {
            "a_with_s2": len(a),
            "b_with_a": sum(r["supported"] for r in b),
            "b_excluded": sum(not r["supported"] for r in b),
        },
        # The JSON form, so that `verify` compares like with like.
        "judgement": json.loads(
            json.dumps(
                stats.judge(
                    a,
                    b,
                    half_games(found, config.data),
                    config.data.teachers,
                    config.rule,
                )
            )
        ),
    }


def verify(source: Path, s2_result: Path, out: Path, *, config=CONFIG) -> dict:
    """Every comparison and number again, from the records. Opens no raw log."""
    found = tables((source / "manifest.json").read_bytes(), config.data)
    expected = s2_counts(s2_result.read_bytes(), found, config)
    encoded = (out / "result.json").read_bytes()
    result = json.loads(encoded, object_pairs_hook=_strict)
    if (out / "stopped.json").exists() or result["status"] != "completed":
        raise Stop("not a completed run")
    if result["schema"] != SCHEMA or result["identities"]["config"] != config.digest():
        raise Stop("a result of another config")
    a, b = (_lines(out / f"{n}.jsonl") for n in ARMS)
    losses = Losses(config.data)
    for table, x, y in zip(found, a, b, strict=True):
        for name, record in (("a", x), ("b", y)):
            seats = [(s["seat"], s["bot"], s["category"]) for s in record["seats"]]
            if seats != [
                (int(s), bot, table.categories[int(s)])
                for s, bot in table.seats(name).items()
            ]:
                raise Stop("a record of other seats")
        for record, reasons in ((x, {None}), (y, {None, *ONLY_IN_B})):
            if record["reason"] not in reasons or record["supported"] is not (
                record["reason"] is None
            ):
                raise Stop("an exclusion that is not allowed")
            if contradictions(record["unresolved"]):
                raise Stop("an unresolved decision that is not allowed")
        same_as_s2(x, expected[table.game.game_id])
        same_as_a(y, x)
        losses.add(y)
    again = {
        **derived(out, found, config),
        "files": {f"{n}.jsonl": _file_digest(out / f"{n}.jsonl") for n in ARMS},
    }
    if any(result[k] != v for k, v in again.items()):
        raise Stop("the result does not follow from its records")
    if _bytes(out) > config.max_output_bytes:
        raise Stop("output limit exceeded")
    return {"verified": True, "result_sha256": sha256(encoded).hexdigest()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run", "verify"):
        p = commands.add_parser(name)
        p.add_argument("source", type=Path)
        p.add_argument("s2_result", type=Path)
        if name != "check":
            p.add_argument("out", type=Path)
        if name != "verify":
            p.add_argument("--learning-revision", required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        done = identities(args.source, args.s2_result, args.learning_revision, CONFIG)
    elif args.command == "run":
        result = run(
            args.source,
            args.s2_result,
            args.out,
            learning_revision=args.learning_revision,
        )
        done = {"status": result["status"], "compared": result["compared"]}
    else:
        confine(CONFIG)
        done = verify(args.source, args.s2_result, args.out)
    print(json.dumps(done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
