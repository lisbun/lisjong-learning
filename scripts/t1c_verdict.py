"""T1 stage C: the interval and the two verdicts against Stable (ticket v3, section 4).

A block is one seed with its six placements. Its difference is a whole number, S_A - S_B
in tenths of a point over twelve seats each, so D = difference / 120 in pt for one seat.
Only the standard library: CI runs the tests of this file.
"""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction

from scripts.t1c_plan import blocks_for

PER_SEAT = 120
WORTH_IT = 3  # pt; the smallest effect of interest
CONFIDENCE = 0.95
NO_GO, GO, INCONCLUSIVE = "NO-GO", "GO", "INCONCLUSIVE"
CONTINUE = "CONTINUE"  # the screening never says GO


class VerdictStop(RuntimeError):
    """There is no interval for these numbers."""


def _inside(t: float, freedom: int) -> float:
    """P(|T| < t) for a whole number of degrees of freedom: a finite sum."""
    angle = math.atan(t / math.sqrt(freedom))
    square = math.cos(angle) ** 2
    odd = freedom % 2
    term = total = 1.0 if freedom > 1 else 0.0
    for k in range(2 + odd, freedom, 2):
        term *= (k - 1) / k * square
        total += term
    if odd:
        return 2 / math.pi * (angle + math.sin(angle) * math.cos(angle) * total)
    return math.sin(angle) * total


def t_critical(freedom: int) -> float:
    """The two-sided 95% point of Student's t."""
    if type(freedom) is not int or freedom < 1:
        raise VerdictStop("no degrees of freedom")
    low, high = 1.0, 20.0
    while high - low > 1e-13 * high:
        middle = (low + high) / 2
        if middle in (low, high):
            break
        if _inside(middle, freedom) < CONFIDENCE:
            low = middle
        else:
            high = middle
    return (low + high) / 2


@dataclass(frozen=True)
class Interval:
    blocks: int
    mean: float
    sd: float
    lower: float
    upper: float


def variance(differences: Sequence[int]) -> Fraction:
    """Of D in pt², over the whole blocks of a sample. Nothing is rounded."""
    if any(type(value) is not int for value in differences):
        raise VerdictStop("a difference is not a whole number")
    count = len(differences)
    if count < 2:
        raise VerdictStop("one block has no deviation")
    mean = Fraction(sum(differences), count)
    squares = sum((value - mean) ** 2 for value in differences)
    return Fraction(squares) / (count - 1) / PER_SEAT**2


def interval(differences: Sequence[int]) -> Interval:
    """Over whole blocks, in the order of the plan. Hanchans are no sample."""
    sd = math.sqrt(variance(differences))
    count = len(differences)
    center = float(Fraction(sum(differences), count * PER_SEAT))
    half = t_critical(count - 1) * sd / math.sqrt(count)
    return Interval(count, center, sd, center - half, center + half)


def main(differences: Sequence[int]) -> dict:
    found = interval(differences)
    verdict = INCONCLUSIVE
    if found.upper < WORTH_IT:
        verdict = NO_GO
    elif found.lower > 0:
        verdict = GO
    return {**asdict(found), "next_blocks": None, "verdict": verdict}


def screening(differences: Sequence[int], least: int, most: int) -> dict:
    """NO-GO or on to the main comparison, whose K comes from this variance."""
    found = main(differences)
    if found["verdict"] == NO_GO:
        return found
    blocks = blocks_for(variance(differences), least, most)
    return {**found, "next_blocks": blocks, "verdict": CONTINUE}
