"""T1 stage C: may a stopped segment run again, and how much time did it use?

Ticket v3, section 8. Only facts come in: the launcher's own record of the stop, its
ticks, what the watcher on Windows saw, and events of the Windows log. Times are seconds
since 1970. Whatever is missing, contradictory or merely plausible is `NoRetry`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import isfinite

from scripts.t1c_store import Tick

RETRIES = 2  # in the whole of stage C
TOGETHER = 30.0  # seconds between the last sign of the launcher and of the watcher
NEAR = 60.0  # between an event of the Windows log and what it has to explain
CLOCK_JUMP, NO_MAINS = "clock jump", "not on mains power"

SLEEPS = {506: 507, 42: 107}  # entering -> leaving
ASKED_DOWN = 1074  # somebody or an update asked for it
UNEXPECTED = 6008  # 41 comes along with it, but names no moment
CONTROLLED = 13  # Kernel-General: a shutdown is going on. It does not say who is done
BOOT = 12  # Kernel-General: Windows started
POWER_SOURCE = 105


class NoRetry(RuntimeError):
    """The stage is over."""


class Cause(Enum):
    SLEEP = "sleep"
    UNPLUGGED = "unplugged before a step"
    POWER_OR_RESTART = "power loss or restart"


@dataclass(frozen=True)
class WindowsEvent:
    number: int
    time: float
    """When it was written. For 6008 and 41 this is the start that noticed it."""
    on_mains: bool | None = None  # 105 only
    went_down: float | None = None  # 6008 only: the moment that its text names


@dataclass(frozen=True)
class Seen:
    """One look of the watcher. It writes every ten seconds, news or not."""

    attempt: int
    windows_boot: float
    time: float
    sequence: int  # of the last tick it could read


@dataclass(frozen=True)
class Stop:
    """What the launcher itself wrote last."""

    time: float
    reasons: tuple[str, ...]
    before_a_step: bool
    jump: tuple[float, float] | None = None  # the last look before, the first after


@dataclass(frozen=True)
class Evidence:
    attempt: int
    started: float
    ubuntu_boot: tuple[str, str]  # at the start, and now
    windows_boot: float  # at the start
    stop: Stop | None
    ticks: Sequence[Tick]
    seen: Sequence[Seen]
    events: Sequence[WindowsEvent]
    """Every event of the System log since the start, not only the known numbers."""
    left_running: int | None  # None: it could not be found out


def _ordered(evidence: Evidence) -> None:
    moments = [evidence.started, *(t.time for t in evidence.ticks)]
    if not all(map(isfinite, moments)):
        raise NoRetry("a time is not a number")
    for one, tick in zip(moments, evidence.ticks, strict=False):
        if tick.time < one:
            raise NoRetry("the clock went backwards")
    for tick in evidence.ticks:
        if tick.time - evidence.started < tick.elapsed - 1:
            raise NoRetry("the clock went backwards")
    if evidence.stop and evidence.stop.time < moments[-1]:
        raise NoRetry("the clock went backwards")


def next_boot(evidence: Evidence) -> float | None:
    last = evidence.ticks[-1].time if evidence.ticks else evidence.started
    later = [e.time for e in evidence.events if e.number == BOOT and e.time > last]
    return min(later, default=None)


def used_seconds(evidence: Evidence) -> float:
    """At least what the attempt really took.

    Without a last record nothing but the next start of Windows bounds it. Event 13 does
    not: work under WSL may go on while Windows is shutting down.
    """
    _ordered(evidence)
    end = evidence.stop.time if evidence.stop else next_boot(evidence)
    if end is None:
        raise NoRetry("nothing says when it was over")
    elapsed = evidence.ticks[-1].elapsed if evidence.ticks else 0.0
    return max(end - evidence.started, elapsed)


def _slept(stop: Stop, events: Sequence[WindowsEvent]) -> bool:
    if stop.jump is None:
        return False
    before, after = stop.jump
    for number, leaving in SLEEPS.items():
        for enter in (e.time for e in events if e.number == number):
            ends = [e.time for e in events if e.number == leaving and e.time > enter]
            end = min(ends, default=None)
            if (
                end is not None
                and abs(enter - before) <= NEAR
                and abs(end - after) <= NEAR
            ):
                return True
    return False


def _unplugged(stop: Stop, events: Sequence[WindowsEvent]) -> bool:
    known = [e for e in events if e.number == POWER_SOURCE and e.time <= stop.time]
    latest = max(known, key=lambda e: e.time, default=None)
    return stop.before_a_step and latest is not None and latest.on_mains is False


def _went_down(evidence: Evidence) -> None:
    """The launcher, the watcher and Windows itself stopped as one."""
    if not evidence.ticks or not evidence.seen:
        raise NoRetry("no sign of the last moments")
    if any(
        (s.attempt, s.windows_boot) != (evidence.attempt, evidence.windows_boot)
        for s in evidence.seen
    ):
        raise NoRetry("the watcher saw another attempt or another start")
    if evidence.ubuntu_boot[0] == evidence.ubuntu_boot[1]:
        raise NoRetry("Ubuntu was not started again")
    boot = next_boot(evidence)
    if boot is None:
        raise NoRetry("Windows was not started again")
    tick, seen = evidence.ticks[-1], evidence.seen[-1]
    if not tick.healthy:
        raise NoRetry("something was wrong before")
    if seen.sequence > tick.sequence:
        raise NoRetry("the watcher saw a tick that is gone")
    if abs(seen.time - tick.time) > TOGETHER:
        raise NoRetry("the launcher and the watcher did not stop together")
    last = max(seen.time, tick.time)
    # Windows has to name this very moment. A start that comes later proves nothing.
    asked = [e.time for e in evidence.events if e.number == ASKED_DOWN]
    named = [e.went_down for e in evidence.events if e.number == UNEXPECTED]
    if not any(t is not None and abs(t - last) <= NEAR for t in (*asked, *named)):
        raise NoRetry("Windows does not say that it went down then")
    if any(last + NEAR < e.time < boot - NEAR for e in evidence.events) or any(
        last + NEAR < e.time < boot
        for e in evidence.events
        if e.number in (ASKED_DOWN, CONTROLLED)
    ):
        raise NoRetry("Windows was still running after both had stopped")
    if any(e.number == CONTROLLED and e.time < tick.time for e in evidence.events):
        raise NoRetry("the work went on after the shutdown")


def cause(evidence: Evidence) -> Cause:
    _ordered(evidence)
    if evidence.left_running != 0:
        raise NoRetry("a process may still be running")
    if evidence.stop is None:
        _went_down(evidence)
        return Cause.POWER_OR_RESTART
    if len(evidence.stop.reasons) != 1:
        raise NoRetry("not exactly one reason")
    [reason] = evidence.stop.reasons
    if reason == CLOCK_JUMP and _slept(evidence.stop, evidence.events):
        return Cause.SLEEP
    if reason == NO_MAINS and _unplugged(evidence.stop, evidence.events):
        return Cause.UNPLUGGED
    raise NoRetry(f"not shown to come from outside: {reason}")


@dataclass(frozen=True)
class Budget:
    """The limits that a retry has to keep. None of them grows because of it."""

    total_seconds: float
    segment_seconds: float
    stored_bytes: int
    deadline: float


def may_retry(
    evidence: Evidence,
    budget: Budget,
    *,
    retried: int,
    used_before: float,
    stored: int,
    now: float,
) -> tuple[Cause, float]:
    """The cause, and the seconds used so far with the failed attempt."""
    if not 0 <= retried < RETRIES:
        raise NoRetry("no retry is left")
    found, spent = cause(evidence), used_seconds(evidence)
    used = used_before + spent
    if not (
        spent <= budget.segment_seconds
        and used <= budget.total_seconds
        and stored <= budget.stored_bytes
        and evidence.started <= now <= budget.deadline
    ):
        raise NoRetry("a limit is exceeded")
    return found, used
