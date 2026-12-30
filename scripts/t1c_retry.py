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
TOGETHER = 30.0  # seconds without a sign that are still no stop
LAG = 20.0  # a tick this old has to be known to the watcher: two beats
LOOKS_APART = 15.0  # the launcher looks every ten; a sleep explains all but this
SECOND = 1.0  # what a clock or the text of 6008 may cut off
CLOCKS = 5.0  # Ubuntu's clock ran 1.2 ahead of Windows, and was then set back
NEAR = 60.0  # between an event of the Windows log and what it has to explain
CLOCK_JUMP, NO_MAINS = "clock jump", "not on mains power"

# An event is its provider and its number: the numbers alone are not unique.
_POWER, _GENERAL = "Microsoft-Windows-Kernel-Power", "Microsoft-Windows-Kernel-General"
SLEEPS = {(_POWER, 506): (_POWER, 507), (_POWER, 42): (_POWER, 107)}
ASKED_DOWN = ("User32", 1074)  # the wish of somebody or of an update, not the end
LOG_ENDED = ("EventLog", 6006)  # the log was closed in good order
CONTROLLED = (_GENERAL, 13)  # a shutdown is going on. It does not say who is done
BOOT = (_GENERAL, 12)
UNCLEAN = (_POWER, 41)  # written by the next start, and names no moment
UNEXPECTED = ("EventLog", 6008)  # written by the next start, with the moment
POWER_SOURCE = (_POWER, 105)


class NoRetry(RuntimeError):
    """The stage is over."""


class Cause(Enum):
    SLEEP = "sleep"
    UNPLUGGED = "unplugged before a step"
    POWER_OR_RESTART = "power loss or restart"


@dataclass(frozen=True)
class WindowsEvent:
    kind: tuple[str, int]  # provider and number
    time: float
    """When it was written. For 6008 and 41 this is the start that noticed it."""
    on_mains: bool | None = None  # 105 only
    went_down: float | None = None  # 6008 only: the moment that its text names


@dataclass(frozen=True)
class Seen:
    """One look of the watcher. It writes every ten seconds, news or not.

    It starts before the first process of the attempt, or at most `TOGETHER` later.
    """

    attempt: int
    windows_boot: float
    time: float
    sequence: int  # of the last tick it could read, 0 before the first


@dataclass(frozen=True)
class Stop:
    """What the launcher itself wrote last."""

    time: float
    reasons: tuple[str, ...]
    before_a_step: bool
    jump: tuple[float, float] | None = None  # the last look before, the first after
    elapsed: float = 0.0  # by its other clock, read a moment later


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
    others = [*(e.time for e in evidence.events), *(s.time for s in evidence.seen)]
    if evidence.stop:
        others += [evidence.stop.time, *(evidence.stop.jump or ())]
    if not all(map(isfinite, [*moments, *others])):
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
    later = [e.time for e in evidence.events if e.kind == BOOT and e.time > last]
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
    if evidence.stop:
        elapsed = max(elapsed, evidence.stop.elapsed)
    return max(end - evidence.started, elapsed)


def _sleeps(events: Sequence[WindowsEvent]) -> list[tuple[float, float]]:
    """Every sleep with its own end: no other one of its kind begins in between."""
    found = []
    for entering, leaving in SLEEPS.items():
        begin = None
        for event in sorted(events, key=lambda e: e.time):
            if event.kind == entering:
                begin = event.time
            elif event.kind == leaving and begin is not None:
                found.append((begin, event.time))
                begin = None
    return found


def _slept(stop: Stop, events: Sequence[WindowsEvent]) -> bool:
    """One sleep covers the jump, but for what lies between two looks anyway."""
    if stop.jump is None:
        return False
    before, after = stop.jump
    if after - before <= TOGETHER:
        return False
    return any(
        min(leave, after) - max(enter, before) >= after - before - LOOKS_APART
        and before - enter <= NEAR
        and leave - after <= NEAR
        for enter, leave in _sleeps(events)
    )


def _unplugged(stop: Stop, events: Sequence[WindowsEvent]) -> bool:
    known = [e for e in events if e.kind == POWER_SOURCE and e.time <= stop.time]
    latest = max(known, key=lambda e: e.time, default=None)
    return stop.before_a_step and latest is not None and latest.on_mains is False


def no_look(attempt: int, windows_boot: float, started: float) -> Seen:
    """What comes before the first look of the watcher at this attempt."""
    return Seen(attempt, windows_boot, started - CLOCKS, 0)


def follows(one: Seen, look: Seen, ticks: Sequence[Tick]) -> None:
    """`look` comes after `one` and saw what was there. The launcher asks it, too."""
    if (look.attempt, look.windows_boot) != (one.attempt, one.windows_boot):
        raise NoRetry("the watcher saw another attempt or another start")
    if look.time < one.time or look.sequence < one.sequence:
        raise NoRetry("the watcher went backwards")
    if look.sequence > len(ticks):
        raise NoRetry("the watcher saw a tick that is gone")
    if look.sequence and ticks[look.sequence - 1].time > look.time + CLOCKS:
        raise NoRetry("the watcher saw a tick before it was there")
    if sum(t.time <= look.time - LAG for t in ticks) > look.sequence:
        raise NoRetry("the watcher did not see the ticks")


def _watched(evidence: Evidence) -> None:
    """Both records are whole up to the stop, for whatever cause.

    A watcher that could not write, or that did not get to see the ticks, is a stop of
    its own (section 9) and must not hide behind a sleep or a power cut.
    """
    ticks, seen, stop = evidence.ticks, evidence.seen, evidence.stop
    if not ticks or not seen:
        raise NoRetry("no sign of the last moments")
    if [t.sequence for t in ticks] != list(range(1, len(ticks) + 1)):
        raise NoRetry("a tick is missing")
    if not all(t.healthy is True for t in ticks):
        raise NoRetry("something was wrong before")
    jump = stop.jump if stop and stop.reasons == (CLOCK_JUMP,) else None
    if jump and not (
        ticks[-1].time <= jump[0] + SECOND and jump[0] <= jump[1] <= stop.time
    ):
        raise NoRetry("the jump does not fit the ticks and the stop")
    ended = stop.time if stop else ticks[-1].time

    def gaps(times: Sequence[float]) -> None:
        for one, other in zip(times, times[1:], strict=False):
            asleep = jump and (
                abs(one - jump[0]) <= TOGETHER and abs(other - jump[1]) <= TOGETHER
            )
            if other - one > TOGETHER and not asleep:
                raise NoRetry("a record stopped for a while")

    gaps([evidence.started, *(t.time for t in ticks), ended])
    gaps([evidence.started, *(s.time for s in seen if s.time <= ended), ended])

    before = no_look(evidence.attempt, evidence.windows_boot, evidence.started)
    for one, look in zip((before, *seen), seen, strict=False):
        follows(one, look, ticks)


def _end_of_windows(evidence: Evidence, last: float, boot: float) -> float:
    """When Windows went down, from everything that it wrote about this one start.

    `last` is the last sign of the launcher or the watcher: nothing may be alive after
    the end. The request to go down (1074) alone does not say that it happened.
    """
    boots = [e.time for e in evidence.events if e.kind == BOOT]
    if any(evidence.started < time < boot for time in boots):
        raise NoRetry("Windows was started in between")
    following = min((time for time in boots if time > boot), default=float("inf"))
    mine = [e for e in evidence.events if evidence.started <= e.time < following]

    def times(kind: tuple[str, int]) -> list[float]:
        return [e.time for e in mine if e.kind == kind]

    # What comes after the start belongs to the next end: updates may start it twice.
    asked, closed, down = (
        [time for time in times(kind) if time < boot]
        for kind in (ASKED_DOWN, LOG_ENDED, CONTROLLED)
    )
    if any(time < boot for time in (*times(UNEXPECTED), *times(UNCLEAN))):
        raise NoRetry("Windows noticed an end before it started again")
    named = {e.went_down for e in mine if e.kind == UNEXPECTED}
    if named:
        [end, *more] = named
        if more or end is None or not isfinite(end):
            raise NoRetry("Windows does not name one moment")
        if down or closed:
            raise NoRetry("an orderly end and an unexpected one")
    else:
        if times(UNCLEAN):
            raise NoRetry("an unclean end without its moment")
        if not asked or len(closed) != 1 or len(down) != 1:
            raise NoRetry("no word of an orderly end")
        [end] = down
        if not max(asked) <= closed[0] <= end or abs(max(asked) - last) > NEAR:
            raise NoRetry("the orderly end does not belong together")
    if not last - SECOND <= end <= min(last + NEAR, boot):
        raise NoRetry("Windows went down at another time")
    return end


def _went_down(evidence: Evidence) -> None:
    """The launcher, the watcher and Windows itself stopped as one."""
    if evidence.ubuntu_boot[0] == evidence.ubuntu_boot[1]:
        raise NoRetry("Ubuntu was not started again")
    boot = next_boot(evidence)
    if boot is None:
        raise NoRetry("Windows was not started again")
    tick, seen = evidence.ticks[-1], evidence.seen[-1]
    if abs(seen.time - tick.time) > TOGETHER:
        raise NoRetry("the launcher and the watcher did not stop together")
    # Windows wrote the time of the look and of its own end; the tick has another clock.
    last = max(seen.time, tick.time - CLOCKS + SECOND)
    end = _end_of_windows(evidence, last, boot)
    if any(end + SECOND < e.time < boot for e in evidence.events):
        raise NoRetry("Windows was still running after its end")


def cause(evidence: Evidence) -> Cause:
    _ordered(evidence)
    if evidence.left_running != 0 or evidence.left_running is False:
        raise NoRetry("a process may still be running")
    stop = evidence.stop
    if stop is None:
        _watched(evidence)
        _went_down(evidence)
        return Cause.POWER_OR_RESTART
    if len(stop.reasons) != 1:
        raise NoRetry("not exactly one reason")
    # Only the look at the power before anything started may come before the watcher.
    if not (
        stop.reasons == (NO_MAINS,)
        and stop.before_a_step
        and not evidence.ticks
        and not evidence.seen
        and stop.time - evidence.started <= TOGETHER
    ):
        _watched(evidence)
    [reason] = stop.reasons
    if reason == CLOCK_JUMP and _slept(stop, evidence.events):
        return Cause.SLEEP
    if reason == NO_MAINS and _unplugged(stop, evidence.events):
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
    if type(retried) is not int or not 0 <= retried < RETRIES:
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
