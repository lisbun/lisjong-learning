"""T1 stage C: what every attempt used, and whether the next segment may still start.

    ROOT/starts/000001.json    what it took to prepare the attempt, and what it runs under
    ROOT/ends/000001.json      how the launcher ended the attempt: its last word
    ROOT/judged/000001.json    the cause of a stop that came from outside, and the seconds

Ticket v3, sections 7 and 8. An attempt is settled when it was confirmed and ended in
good order, or when its stop was judged. Nothing starts before every attempt is settled.
The estimate is made again each time, from the confirmed records alone.
"""

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from scripts import t1c_plan as plan
from scripts import t1c_store as store

STORED_BYTES = 20 * 10**9
DAYS = 14 * 86_400  # since the first round began
ASKING, STABLE = "asking", "stable"
LIMITS = {ASKING: plan.RELEARN_SECONDS, STABLE: plan.STABLE_SECONDS}
FIRST_ROUND = "round-1-front"
_ASKING = re.compile(r"measure|repeat-m0|round-[1-3]-(front|back)")
_STABLE = re.compile(
    r"measure-stable|screening|screening-verdict|main-verdict|main-\d+"
)
_VERDICTS = ("screening-verdict", "main-verdict")


class LimitStop(RuntimeError):
    """A limit is reached, or would be. The next segment does not start."""


class NotSettled(RuntimeError):
    """The last attempt stopped, and nobody judged it yet."""


def part(segment: str) -> str:
    """Asking again and the games against Stable have limits of their own."""
    if _ASKING.fullmatch(segment):
        return ASKING
    if _STABLE.fullmatch(segment):
        return STABLE
    raise store.Broken("an unknown segment")


# -- the end of an attempt -------------------------------------------------------------


@dataclass(frozen=True)
class Start:
    """Written before any process of the attempt runs."""

    attempt: int
    attempt_digest: str
    prepared_seconds: float  # for the checks before the attempt was recorded
    allowed_seconds: float
    windows_boot: float  # as the watcher says
    config: str
    bindings: Mapping[str, Mapping]  # to the ledger, by split


@dataclass(frozen=True)
class End:
    """`t1c_retry.Stop`, and what the next attempt has to count."""

    attempt: int
    attempt_digest: str
    time: float
    elapsed: float  # of a clock that goes on during a sleep
    stored_bytes: int  # of the whole stage
    reasons: tuple[str, ...] = ()  # empty: it ended in good order
    before_a_step: bool = False
    jump: tuple[float, float] | None = None


@dataclass(frozen=True)
class Judged:
    attempt: int
    attempt_digest: str
    cause: str
    used_seconds: float


def _path(root: Path, folder: str, one: store.Attempt) -> Path:
    return root / folder / f"{one.number:06d}.json"


def _write(root: Path, folder: str, one: store.Attempt, record) -> None:
    path = _path(root, folder, one)
    path.parent.mkdir(exist_ok=True)
    store._sync_folder(root)
    store.commit(path, store._encode(asdict(record)))
    if _read(root, folder, one, type(record)) != record:
        raise store.Broken("a record did not come back as it was written")


def _read(root: Path, folder: str, one: store.Attempt, kind: type):
    """The record of this attempt, or None."""
    path = _path(root, folder, one)
    if not path.exists():
        return None
    value, _ = store._load(path)
    if value.keys() != kind.__dataclass_fields__.keys():
        raise store.Broken("a record with other fields")
    found = _checked_end(value) if kind is End else kind(**value)
    if (found.attempt, found.attempt_digest) != (one.number, one.digest):
        raise store.Broken("a record of another attempt")
    if kind is Judged and not (
        store._text(found.cause) and store._amount(found.used_seconds)
    ):
        raise store.Broken("a judgement with a value of another kind")
    if kind is Start and not (
        all(map(store._amount, (found.prepared_seconds, found.allowed_seconds)))
        and store._amount(found.windows_boot)
        and store._text(found.config)
        and type(found.bindings) is dict
    ):
        raise store.Broken("a start with a value of another kind")
    return found


def _checked_end(value: dict) -> End:
    reasons, jump = value["reasons"], value["jump"]
    if not (
        type(reasons) is list
        and all(map(store._text, reasons))
        and type(value["before_a_step"]) is bool
        and all(map(store._amount, (value["time"], value["elapsed"])))
        and store._whole_number(value["stored_bytes"], 0)
        and (
            jump is None
            or (type(jump) is list and len(jump) == 2 and all(map(store._amount, jump)))
        )
    ):
        raise store.Broken("an end with a value of another kind")
    return End(**value | {"reasons": tuple(reasons), "jump": jump and tuple(jump)})


def start(root: Path, record: Start) -> None:
    _write(root, "starts", _last(root, record), record)


def read_start(root: Path, one: store.Attempt) -> Start:
    """Without it nobody knows how long the checks took: that is not zero seconds."""
    if (found := _read(root, "starts", one, Start)) is None:
        raise store.Broken(f"attempt {one.number} has no record of its start")
    return found


def end(root: Path, record: End) -> None:
    """The last word of the launcher. A second one is refused by the name."""
    _write(root, "ends", _last(root, record), record)


def judge(root: Path, record: Judged) -> None:
    """After `t1c_retry` found the cause. An end in good order needs no judgement."""
    one = _last(root, record)
    read_start(root, one)
    ended = read_end(root, one)
    if ended and record.used_seconds < _took(one, ended):
        raise store.Broken("less time than the launcher itself counted")
    if ended and not ended.reasons:
        raise store.Broken("there was no stop to judge")
    _write(root, "judged", one, record)


def _last(root: Path, record) -> store.Attempt:
    attempts = store.journal(root)
    if not attempts or (attempts[-1].number, attempts[-1].digest) != (
        record.attempt,
        record.attempt_digest,
    ):
        raise store.Broken("not the last attempt")
    return attempts[-1]


def read_end(root: Path, one: store.Attempt) -> End | None:
    return _read(root, "ends", one, End)


def _took(one: store.Attempt, ended: End) -> float:
    """Both clocks were running: the larger one counts."""
    if ended.time < one.started:
        raise store.Broken("the clock went backwards")
    return max(ended.time - one.started, ended.elapsed)


def spent(root: Path, one: store.Attempt) -> float:
    """The seconds of a settled attempt, with the checks that came before it."""
    return read_start(root, one).prepared_seconds + _spent(root, one)


def _spent(root: Path, one: store.Attempt) -> float:
    """Since it was recorded: only this is behind it on the calendar."""
    ended, judged = read_end(root, one), _read(root, "judged", one, Judged)
    ticks = store.ticks(one.folder(root))
    least = max(
        ticks[-1].elapsed if ticks else 0.0, _took(one, ended) if ended else 0.0
    )
    if ended and not ended.reasons:
        if judged:
            raise store.Broken("a judgement without a stop")
        if _confirmed_by(root, one.segment) != one:
            raise store.Broken("an end in good order without a confirmed segment")
        return least
    if judged is None:
        raise NotSettled(f"attempt {one.number} of {one.segment}")
    if judged.used_seconds < least:
        raise store.Broken("less time than was already counted")
    return judged.used_seconds


def _confirmed_by(root: Path, segment: str) -> store.Attempt | None:
    path = root / segment / "confirmed.json"
    if not path.exists():
        return None
    value, _ = store._load(path)
    mine = [a for a in store.journal(root) if a.segment == segment]
    if not mine or (value.get("attempt"), value.get("attempt_digest")) != (
        mine[-1].number,
        mine[-1].digest,
    ):
        raise store.Broken("the confirmation names another attempt")
    return mine[-1]


@dataclass(frozen=True)
class Used:
    seconds: Mapping[str, float]  # of each part
    total: float  # `used_seconds` of the next attempt
    stored_bytes: int
    attempts: tuple[tuple[store.Attempt, float], ...]  # and what each one took


def used(root: Path) -> Used:
    """Every attempt, also the ones that failed. Each record is checked on the way."""
    seconds, total, stored, attempts = {ASKING: 0.0, STABLE: 0.0}, 0.0, 0, []
    for one in store.journal(root):
        if one.used_seconds != total or one.stored_bytes < stored:
            raise store.Broken("an attempt began with other amounts")
        took, ended = spent(root, one), read_end(root, one)
        seconds[part(one.segment)] += took
        total += took
        attempts.append((one, took))
        stored = max(one.stored_bytes, ended.stored_bytes if ended else 0)
    return Used(seconds, total, stored, tuple(attempts))


def _last_day(attempts: Iterable[store.Attempt]) -> float | None:
    """Two weeks from the first attempt of the first round. A retry moves nothing."""
    began = [one.started for one in attempts if one.segment == FIRST_ROUND]
    return began[0] + DAYS if began else None


def within(root: Path) -> Used:
    """What was used, if no limit was ever passed. A known cause does not excuse it.

    A segment can be confirmed and still have taken too long: the power went before the
    last word of the launcher. Also asked after the last segment, before its result.
    """
    found = used(root)
    end = _last_day(one for one, _ in found.attempts)
    for one, took in found.attempts:
        if took > plan.SEGMENT_SECONDS:
            raise LimitStop(f"attempt {one.number} took longer than a segment may")
        if end is not None and one.started + _spent(root, one) > end:
            raise LimitStop(f"attempt {one.number} ended after the last day")
    for name, limit in LIMITS.items():
        if found.seconds[name] > limit:
            raise LimitStop(f"{name} took longer than it may")
    if found.stored_bytes > STORED_BYTES:
        raise LimitStop("too much was stored")
    return found


# -- what is left ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Segment:
    """A confirmed segment: its seconds, and its results by name."""

    root: Path
    one: store.Attempt

    @property
    def elapsed(self) -> float:
        return spent(self.root, self.one)

    def read(self, key: str) -> dict:
        folder = self.one.folder(self.root)
        try:
            data = (folder / "results" / key).read_bytes()
        except OSError:
            raise store.Broken(f"{key} is missing") from None
        receipt, _ = store._load(folder / "receipts" / key)
        if (receipt.get("key"), receipt.get("raw")) != (key, store.digest(data)):
            raise store.Broken("a result differs from its receipt")
        return json.loads(data)

    def rest(self, *booked: str) -> float:
        """What the segment took besides the steps that have an estimate of their own."""
        seconds = self.read("times")["seconds"]
        return self.elapsed - sum(seconds[name] for name in booked)


def _confirmed(root: Path, segment: str) -> _Segment | None:
    one = _confirmed_by(root, segment)
    return None if one is None else _Segment(root, one)


def _needed(root: Path, segment: str) -> _Segment:
    if (found := _confirmed(root, segment)) is None:
        raise LimitStop(f"{segment} was not measured")
    return found


def _by_head(counts: Mapping[str, int]) -> dict[str, int]:
    return {head: counts.get(head, 0) for head in plan.EPOCHS}


def _measured(root: Path) -> plan.Measured:
    """g, a, e, d, u, p and h of section 7."""
    front, back = _needed(root, "measure"), _needed(root, "repeat-m0")
    times, sets, again = front.read("times"), front.read("sets"), back.read("times")
    seconds, seats = times["seconds"], len(sets["seats"])
    if seats != times["counts"]["asked"]:
        raise store.Broken("another number of seats was asked")
    counts = _by_head(sets["counts"])
    unit = {
        head: plan.per(again["seconds"][f"fit_{head}"], plan.BASE[head] * epochs)
        for head, epochs in plan.EPOCHS.items()
    }
    return plan.Measured(
        block=seconds["slowest_block"],
        ask=plan.per(seconds["asking"], seats),
        replay=plan.per(seconds["sets"], seats),
        decisions={head: Fraction(n, seats) for head, n in counts.items()},
        unit=unit,
        compare=plan.per(again["seconds"]["compare"], again["counts"]["compared"]),
        fixed_front=front.rest("games", "asking", "sets"),
        fixed_back=back.rest("compare", "fit_turn", "fit_response"),
    )


def _rounds(root: Path) -> list[plan.Round]:
    found, trained = [], dict(plan.BASE)
    for number in range(1, plan.ROUNDS + 1):
        front = _confirmed(root, f"round-{number}-front")
        if front is None:
            break
        added = _by_head(front.read("sets")["counts"])
        back = _confirmed(root, f"round-{number}-back")
        if back is None:
            found.append(plan.Round(front.elapsed, added))
            break
        times, update = back.read("times"), back.read("verdict")["update"]
        fits = [f"fit_{head}" for head in plan.EPOCHS] if update else []
        compared = times["counts"]["compared"]
        booked = [*fits, *(["compare"] if compared else [])]
        if update:
            trained = {head: trained[head] + added[head] for head in trained}
        found.append(
            plan.Round(
                front.elapsed,
                added,
                plan.Back(
                    compared=compared,
                    compare_seconds=times["seconds"]["compare"] if compared else 0.0,
                    trained=dict(trained) if update else {},
                    fit_seconds={
                        head: times["seconds"][f"fit_{head}"]
                        for head in plan.EPOCHS
                        if update
                    },
                    fixed=back.rest(*booked),
                    updated=update,
                ),
            )
        )
    return found


def _played(found: _Segment) -> plan.Played:
    times = found.read("times")
    blocks, rest = divmod(times["counts"]["hanchans"], 6)
    if rest:
        raise store.Broken("not whole blocks")
    seconds = times["seconds"]
    return plan.Played(
        blocks, seconds["games"], found.rest("games"), seconds["slowest_block"]
    )


def _main(root: Path) -> tuple[list[float], str]:
    """And the name of the segment that is next."""
    judged = _needed(root, "screening-verdict")
    blocks = judged.read("verdict")["judged"]["next_blocks"]
    if blocks is None:
        raise LimitStop("the screening ended the comparison")
    done = []
    while found := _confirmed(root, f"main-{len(done) + 1}"):
        done.append(_played(found))
    screening = _played(_needed(root, "screening"))
    found = plan.main_left(blocks, screening, judged.elapsed, done)
    following = f"main-{len(done) + 1}" if len(found) > 1 else "main-verdict"
    return found, following


def left(root: Path, segment: str, judgement: float) -> list[float] | None:
    """The seconds from `segment` to the end of its part, itself first.

    None for the segments that are measured themselves. `judgement` is the time of a
    judgement of 20 blocks, measured with synthetic games before the stage.
    """
    part(segment)
    if segment in ("measure", "repeat-m0", "measure-stable"):
        return None
    if segment.startswith("round-"):
        rounds = _rounds(root)
        found = plan.relearn_left(_measured(root), rounds)
        after = 2 * len(rounds) - bool(rounds and rounds[-1].back is None)
        names = [f"round-{n}-{half}" for n in (1, 2, 3) for half in ("front", "back")]
        names = names[after:]
    elif segment.startswith("screening"):
        block = _played(_needed(root, "measure-stable"))
        found = plan.screening_left(block.slowest, block.fixed, judgement)
        names = ["screening", "screening-verdict"]
        if _confirmed(root, "screening"):
            found, names = found[1:], names[1:]
    else:
        found, following = _main(root)
        names = [following]
    if not found or names[0] != segment:
        raise LimitStop("another segment is next")
    return found


def may_start(
    root: Path,
    segment: str,
    *,
    judgement: float,
    prepared: float,
    now: float,
    stored: int,
) -> float:
    """The seconds that the segment may take from `now`. `LimitStop` if it may not start.

    `prepared` are the seconds of the checks that led here: used, but not yet recorded.
    Also asked before the seeds of the main comparison are reserved, for `main-1`. The
    whole rest of the part has to fit, into its own time and into the two weeks.
    """
    before, mine = within(root), part(segment)
    if _confirmed(root, segment):
        raise LimitStop("the segment is over")
    if type(stored) is not int or not before.stored_bytes <= stored < STORED_BYTES:
        raise LimitStop("no space is left, or some of it was given back")
    if not store._amount(prepared):
        raise LimitStop("nobody knows how long the checks took")
    seconds, limit = before.seconds[mine] + prepared, LIMITS[mine]
    estimate = left(root, segment, judgement)
    if estimate is not None and not plan.may_start(seconds, estimate, limit):
        raise LimitStop("the rest does not fit into the time")
    whole = plan.SEGMENT_SECONDS - prepared
    if estimate is not None and plan.SPARE * Fraction(estimate[0]) > whole:
        raise LimitStop("the segment does not fit after its checks")
    allowed = [whole, limit - seconds]
    if (end := _last_day(one for one, _ in before.attempts)) is not None:
        if now < end - DAYS:
            raise LimitStop("the clock went backwards")
        if estimate is not None and plan.SPARE * Fraction(sum(estimate)) > end - now:
            raise LimitStop("the rest does not end before the last day")
        allowed.append(end - now)
    if min(allowed) <= 0:
        raise LimitStop("the time is over")
    return min(allowed)
