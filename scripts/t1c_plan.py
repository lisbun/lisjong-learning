"""T1 stage C: the rounds of asking again, and the time that is left.

Ticket v3, sections 3, 4 and 7. The keys of the decisions decide what may be learned
from; the counts and measured seconds decide what may still start. All seconds are of
the clock on the wall with four workers at once: never divide them by four again.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite
from typing import NamedTuple

WORKERS = 4
ROUNDS = 3
SEEDS, SEATS = 34, 34 * 6 * 2  # 408 own seats
ASKED = SEATS + 20  # and the seats asked twice
SEGMENT_BLOCKS = 40
SCREENING_BLOCKS = 20
EPOCHS = {"turn": 6, "response": 18}
BASE = {"turn": 64_766, "response": 17_033}  # decisions of stage B
SPARE = Fraction(6, 5)
SEGMENT_SECONDS = 8 * 3600
RELEARN_SECONDS, STABLE_SECONDS = 20 * 3600, 24 * 3600


class PlanStop(RuntimeError):
    """The counts do not fit together, or nothing can be estimated."""


# -- which decisions -------------------------------------------------------------------


class Key(NamedTuple):
    round: int
    seed: int
    placement: int
    seat: int
    kyoku: int
    line: int
    head: str


def _once(name: str, keys: Iterable[Key], number: int) -> frozenset[Key]:
    keys = list(keys)
    found = frozenset(keys)
    if len(found) != len(keys):
        raise PlanStop(f"{name}: a decision twice")
    if any(key.round != number or key.head not in EPOCHS for key in found):
        raise PlanStop(f"{name}: a decision of another round or kind")
    return found


def _same(one: frozenset, name: str, other: frozenset) -> None:
    if one != other:
        raise PlanStop(f"{name}: {len(one - other)} missing, {len(other - one)} extra")


def front_half(number: int, played, asked, candidates) -> frozenset[Key]:
    """What the network decided, what the teacher answered, what could be learned."""
    if type(number) is not int or not 1 <= number <= ROUNDS:
        raise PlanStop("an unknown round")
    known = _once("played", played, number)
    _same(known, "asked", _once("asked", asked, number))
    _same(known, "candidates", _once("candidates", candidates, number))
    if not known:
        raise PlanStop("nothing to learn from")
    return known


def better(new: int, old: int, count: int) -> bool:
    """The new model agrees at least one point more often. Whole numbers only."""
    if any(type(value) is not int for value in (new, old, count)):
        raise PlanStop("a count is not a whole number")
    if not (0 < count and 0 <= new <= count and 0 <= old <= count):
        raise PlanStop("the counts do not fit together")
    return 100 * (new - old) >= count


def decide(
    number: int,
    candidates: frozenset[Key],
    compared: Sequence[tuple[Key, bool, bool]] | None,
) -> bool:
    """Learn again? `compared` holds (decision, new model agrees, old model agrees)."""
    if (compared is None) != (number == 1):
        raise PlanStop("only the first round has nothing to compare")
    if compared is None:
        return True
    _same(candidates, "compared", _once("compared", (c[0] for c in compared), number))
    if any(type(ok) is not bool for c in compared for ok in c[1:]):
        raise PlanStop("an agreement is not yes or no")
    new, old = (sum(c[place] for c in compared) for place in (1, 2))
    return better(new, old, len(compared))


@dataclass(frozen=True)
class Learned:
    """The state after a round: every added decision, and the digests of the rest."""

    added: frozenset[Key]
    data: str
    model: str


def back_half(
    number: int,
    update: bool,
    candidates: frozenset[Key],
    added: Iterable[Key],
    before: Learned,
    after: Learned,
) -> bool:
    """Check what was really added. True if another round follows."""
    new = _once("added", added, number)
    if number == 1 and not update:
        raise PlanStop("the first round always learns")
    if any(key.round >= number for key in before.added):
        raise PlanStop("a later round is already there")
    if not update:
        if new or after != before:
            raise PlanStop("something changed without an update")
        return False
    _same(candidates, "added", new)
    _same(before.added | new, "all data", after.added)
    if after.data == before.data or after.model == before.model:
        raise PlanStop("an update without new data or a new model")
    return number < ROUNDS


# -- how long --------------------------------------------------------------------------


def _seconds(value: float) -> float:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise PlanStop("a time cannot be used")
    return float(value)


def per(seconds: float, count: int) -> float:
    if type(count) is not int or count <= 0:
        raise PlanStop("nothing was measured")
    return _seconds(seconds) / count


@dataclass(frozen=True)
class Measured:
    """Names as in section 7: g, a, e, d, u, p and h."""

    block: float
    ask: float
    replay: float
    decisions: Mapping[str, Fraction]  # for one seat
    unit: Mapping[str, float]  # one decision, one epoch
    compare: float  # one decision, both models
    fixed_front: float
    fixed_back: float


@dataclass(frozen=True)
class Back:
    """The second half of a confirmed round. Zero counts mean that it did not happen."""

    compared: int
    compare_seconds: float
    trained: Mapping[str, int]
    fit_seconds: Mapping[str, float]
    fixed: float
    updated: bool


@dataclass(frozen=True)
class Round:
    front_seconds: float
    added: Mapping[str, int]  # the decisions that can be learned from
    back: Back | None = None


def segments(blocks: int, size: int = SEGMENT_BLOCKS) -> list[int]:
    full, rest = divmod(blocks, size)
    return [size] * full + [rest] * bool(rest)


def turns(blocks: int) -> int:
    return -(-blocks // WORKERS)


def _most(first: float, others: Iterable[float]) -> float:
    return max(_seconds(first), *map(_seconds, others), 0.0)


def relearn_left(measured: Measured, rounds: Sequence[Round]) -> list[float]:
    """The seconds of every half that is left, in order, if no round is left out."""
    if len(rounds) > ROUNDS or any(r.back is None for r in rounds[:-1]):
        raise PlanStop("the rounds are out of order")
    if any(r.back and not r.back.updated for r in rounds[:-1]):
        raise PlanStop("a round after the last one")
    if rounds and rounds[-1].back and not rounds[-1].back.updated:
        return []
    backs = [r.back for r in rounds if r.back]
    front = (
        turns(SEEDS) * _seconds(measured.block)
        + ASKED * _seconds(measured.ask)
        + SEATS * _seconds(measured.replay)
        + _seconds(measured.fixed_front)
    )
    if rounds:
        front = _most(0.0, (r.front_seconds for r in rounds))
    unit = {
        head: _most(
            measured.unit[head],
            (per(b.fit_seconds[head], b.trained[head] * EPOCHS[head]) for b in backs),
        )
        for head in EPOCHS
    }
    compare = _most(
        measured.compare,
        (per(b.compare_seconds, b.compared) for b in backs if b.compared),
    )
    fixed = _most(measured.fixed_back, (b.fixed for b in backs))
    expected = {
        head: ceil(
            SEATS
            * max(
                Fraction(measured.decisions[head]),
                *(Fraction(r.added[head], SEATS) for r in rounds),
                Fraction(0),
            )
        )
        for head in EPOCHS
    }
    total, left = dict(BASE), []
    for number in range(1, ROUNDS + 1):
        done = rounds[number - 1] if number <= len(rounds) else None
        added = done.added if done else expected
        total = {head: total[head] + added[head] for head in EPOCHS}
        if done is None:
            left.append(front)
        if done is None or done.back is None:
            fit = sum(total[head] * EPOCHS[head] * unit[head] for head in EPOCHS)
            checked = 0.0 if number == 1 else sum(added.values()) * compare
            left.append(checked + fit + fixed)
    return left


@dataclass(frozen=True)
class Played:
    """A confirmed segment of games."""

    blocks: int
    game_seconds: float
    fixed: float
    slowest: float  # its slowest block


def screening_left(block: float, fixed: float, verdict: float) -> list[float]:
    games = turns(SCREENING_BLOCKS) * _seconds(block) + _seconds(fixed)
    return [games, _seconds(verdict)]


def main_left(
    blocks: int, screening: Played, verdict: float, done: Sequence[Played] = ()
) -> list[float]:
    """`verdict` is what the judgement of the screening really took."""
    plan = segments(blocks)
    if [p.blocks for p in done] != plan[: len(done)]:
        raise PlanStop("the segments are out of order")
    if screening.blocks != SCREENING_BLOCKS:
        raise PlanStop("not the screening")
    block = _seconds(screening.slowest)
    if done:
        block = _most(0.0, (per(p.game_seconds, turns(p.blocks)) for p in done))
    fixed = _most(screening.fixed, (p.fixed for p in done))
    left = [turns(b) * block + fixed for b in plan[len(done) :]]
    return [*left, _seconds(verdict) * blocks / SCREENING_BLOCKS]


def blocks_for(variance: Fraction, least: int = 200, most: int = 500) -> int:
    """K of the main comparison: 7.84 SD² / 9, rounded up, within 200 and 500.

    Only an exact SD² is taken: a rounded one can add a block where K is whole.
    """
    if type(variance) is not Fraction or variance < 0:
        raise PlanStop("not an exact variance")
    return min(most, max(least, ceil(Fraction(784, 100) * variance / 9)))


def may_start(used: float, left: Sequence[float], limit: float) -> bool:
    """`left` starts with the segment in question."""
    if not left:
        raise PlanStop("nothing is left")
    exact = [Fraction(_seconds(value)) for value in left]
    return (
        Fraction(_seconds(used)) + SPARE * sum(exact) <= limit
        and SPARE * exact[0] <= SEGMENT_SECONDS
    )
