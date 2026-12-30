"""Stage C: which stops may be retried, and the seconds they count. Synthetic only."""

import unittest
from dataclasses import replace

from scripts import t1c_retry as tr
from scripts.t1c_store import Tick

START = 1_000_000.0
BOOT = START - 5_000


def ticks(count: int, start: float = START) -> tuple[Tick, ...]:
    return tuple(
        Tick(n, start + 10 * n, 10.0 * n, 0, None, True) for n in range(1, count + 1)
    )


def seen(count: int, offset: float = 3.0) -> tuple[tr.Seen, ...]:
    return tuple(
        tr.Seen(1, BOOT, START + 10 * n + offset, n) for n in range(1, count + 1)
    )


END = START + 1_000  # the last tick of a hundred
event = tr.WindowsEvent
OTHER = ("Service Control Manager", 7001)
(STANDBY, AWAKE), (ASLEEP, RESUMED) = tr.SLEEPS.items()

POWER = tr.Evidence(
    attempt=1,
    started=START,
    ubuntu_boot=("a", "b"),
    windows_boot=BOOT,
    stop=None,
    ticks=ticks(100),
    seen=seen(100),
    events=(
        event(OTHER, START + 50),
        event(tr.BOOT, END + 900),
        event(tr.UNCLEAN, END + 905),
        event(tr.UNEXPECTED, END + 910, went_down=END + 4),
    ),
    left_running=0,
)
RESTART = replace(
    POWER,
    events=(
        event(tr.ASKED_DOWN, END - 20),
        event(tr.LOG_ENDED, END + 3),
        event(tr.CONTROLLED, END + 5),
        event(tr.BOOT, END + 40),
    ),
)
SLEEP = replace(
    POWER,
    ubuntu_boot=("a", "a"),
    stop=tr.Stop(END + 3_605, (tr.CLOCK_JUMP,), False, (END + 2, END + 3_602)),
    events=(event(STANDBY, END), event(AWAKE, END + 3_600)),
)
UNPLUGGED = replace(
    POWER,
    ubuntu_boot=("a", "a"),
    stop=tr.Stop(END + 5, (tr.NO_MAINS,), True),
    events=(
        event(tr.POWER_SOURCE, START - 90, on_mains=True),
        event(tr.POWER_SOURCE, END - 5, on_mains=False),
    ),
)


def ahead(evidence: tr.Evidence, by: float) -> tr.Evidence:
    """The clock of Ubuntu shows more than that of Windows."""
    stop = evidence.stop
    if stop:
        jump = stop.jump and tuple(time + by for time in stop.jump)
        stop = replace(stop, time=stop.time + by, jump=jump)
    told = tuple(replace(t, time=t.time + by) for t in evidence.ticks)
    return replace(evidence, started=evidence.started + by, ticks=told, stop=stop)


class ClocksTest(unittest.TestCase):
    def test_two_clocks_that_differ_a_little(self):
        """The watcher reads a tick at once, and it is from the future."""
        for name in ("POWER", "RESTART", "SLEEP"):
            evidence = globals()[name]
            for by in (-1.2, 1.2, 2.9):
                close = ahead(replace(evidence, seen=seen(100, 0.1)), by)
                with self.subTest(name=name, by=by):
                    tr.cause(close)

    def test_not_more_than_that(self):
        with self.assertRaisesRegex(tr.NoRetry, "before it was there"):
            tr.cause(ahead(replace(SLEEP, seen=seen(100, 0.1)), 5.2))

    def test_the_first_look_of_a_slower_clock(self):
        first = Tick(1, START + 0.1, 0.1, 0, None, True)
        before = tr.no_look(1, BOOT, START)
        tr.follows(before, tr.Seen(1, BOOT, START - 1.1, 1), [first])
        with self.assertRaisesRegex(tr.NoRetry, "backwards"):
            tr.follows(before, tr.Seen(1, BOOT, START - 5.1, 1), [first])

    def test_an_end_after_the_last_tick(self):
        """The watcher did not see it any more; the tick may be five seconds fast."""
        for went_down, fine in ((END - 4.5, True), (END - 5.5, False)):
            events = (*POWER.events[:3], replace(POWER.events[3], went_down=went_down))
            evidence = replace(POWER, seen=seen(99), events=events)
            with self.subTest(went_down=went_down):
                if fine:
                    tr.cause(evidence)
                else:
                    with self.assertRaisesRegex(tr.NoRetry, "another time"):
                        tr.cause(evidence)

    def test_windows_has_one_clock(self):
        """Its last look and its end are compared to the second, as before."""
        for went_down, fine in ((END + 2.1, True), (END + 1.9, False)):
            events = (*POWER.events[:3], replace(POWER.events[3], went_down=went_down))
            with self.subTest(went_down=went_down):
                if fine:
                    tr.cause(replace(POWER, events=events))
                else:
                    with self.assertRaisesRegex(tr.NoRetry, "another time"):
                        tr.cause(replace(POWER, events=events))


class CauseTest(unittest.TestCase):
    def test_the_four_that_may_run_again(self):
        for evidence, expected in (
            (POWER, tr.Cause.POWER_OR_RESTART),
            (RESTART, tr.Cause.POWER_OR_RESTART),
            (SLEEP, tr.Cause.SLEEP),
            (UNPLUGGED, tr.Cause.UNPLUGGED),
        ):
            with self.subTest(expected=expected):
                self.assertIs(tr.cause(evidence), expected)
        old = replace(SLEEP, events=(event(ASLEEP, END), event(RESUMED, END + 3_600)))
        self.assertIs(tr.cause(old), tr.Cause.SLEEP)

    def _refused(self, base: tr.Evidence, cases: dict) -> None:
        tr.cause(base)
        for name, changes in cases.items():
            with self.subTest(name=name), self.assertRaises(tr.NoRetry):
                tr.cause(replace(base, **changes))

    def test_power(self):
        boot, *noticed = POWER.events[1:]
        late = event(tr.BOOT, END + 90_000)
        self._refused(
            POWER,
            {
                "a process may be left": {"left_running": 1},
                "nobody knows what is left": {"left_running": None},
                "the same Ubuntu": {"ubuntu_boot": ("a", "a")},
                "no new start": {"events": tuple(noticed)},
                "no word of an end": {"events": (boot,)},
                "only 41": {"events": (boot, noticed[0])},
                "6008 without its moment": {
                    "events": (boot, replace(noticed[1], went_down=None))
                },
                # both stopped, Windows went on, and much later it went down
                "an unrelated power cut": {
                    "events": (
                        late,
                        event(tr.UNEXPECTED, END + 90_010, went_down=END + 89_000),
                    )
                },
                "an unrelated restart": {
                    "events": (
                        event(tr.ASKED_DOWN, END + 89_960),
                        event(tr.CONTROLLED, END + 89_980),
                        late,
                    )
                },
                "Windows wrote on": {
                    "events": (*POWER.events, event(OTHER, END + 300))
                },
                # nothing may be alive after the end that Windows names
                "it went down before the last signs": {
                    "events": (boot, replace(noticed[1], went_down=END - 45))
                },
                "it went down between the last two signs": {
                    "events": (boot, replace(noticed[1], went_down=END + 1))
                },
                "a request, but the end was much later": {
                    "events": (
                        event(tr.ASKED_DOWN, END - 20),
                        boot,
                        replace(noticed[1], went_down=END + 800),
                    )
                },
                "two moments": {
                    "events": (
                        *POWER.events,
                        event(tr.UNEXPECTED, END + 911, went_down=END + 5),
                    )
                },
                "an orderly end as well": {
                    "events": (*POWER.events, event(tr.CONTROLLED, END + 4))
                },
                "the log was closed as well": {
                    "events": (*POWER.events, event(tr.LOG_ENDED, END + 4))
                },
                "the report of a later start": {
                    "events": (boot, event(tr.BOOT, END + 905), noticed[1])
                },
                "the report of an earlier start": {
                    "events": (boot, replace(noticed[1], time=END + 899))
                },
                "an unclean end noticed while it worked": {
                    "events": (*POWER.events, event(tr.UNCLEAN, START + 500))
                },
                "an event without a time": {
                    "events": (*POWER.events, event(OTHER, float("nan")))
                },
                "a start while it worked": {
                    "events": (*POWER.events, event(tr.BOOT, START + 500))
                },
                "a moment that is no number": {
                    "events": (boot, replace(noticed[1], went_down=float("nan")))
                },
                "another program with the same number": {
                    "events": (boot, replace(noticed[1], kind=("Other", 6008)))
                },
                "no ticks": {"ticks": ()},
                "no watcher": {"seen": ()},
                "a sick last tick": {
                    "ticks": (*ticks(99), replace(ticks(100)[-1], healthy=False))
                },
                "the watcher lost its tick": {"ticks": ticks(98)},
                # the launcher died first, and the watcher went on without news
                "the launcher stopped first": {
                    "ticks": ticks(90),
                    "seen": tuple(
                        replace(s, sequence=min(s.sequence, 90)) for s in seen(100)
                    ),
                },
                "the watcher stopped first": {"seen": seen(90)},
                "another attempt": {
                    "seen": (*seen(99), replace(seen(100)[-1], attempt=2))
                },
                "another start of Windows": {
                    "seen": tuple(replace(s, windows_boot=1.0) for s in seen(100))
                },
            },
        )

    def test_a_restart(self):
        asked, closed, down, boot = RESTART.events
        self._refused(
            RESTART,
            {
                "asked much earlier": {
                    "events": (event(tr.ASKED_DOWN, END - 600), closed, down, boot)
                },
                "asked again much later": {
                    "events": (
                        asked,
                        event(tr.ASKED_DOWN, END + 9_000),
                        event(tr.LOG_ENDED, END + 9_010),
                        event(tr.CONTROLLED, END + 9_020),
                        event(tr.BOOT, END + 9_040),
                    )
                },
                # the request alone does not say that anything ended
                "only asked": {"events": (asked, boot)},
                "nobody asked": {"events": (closed, down, boot)},
                "the log was not closed": {"events": (asked, down, boot)},
                "no shutdown": {"events": (asked, closed, boot)},
                "two shutdowns": {"events": (*RESTART.events, down)},
                "closed before it was asked": {
                    "events": (asked, replace(closed, time=END - 21), down, boot)
                },
                "closed after the shutdown": {
                    "events": (asked, replace(closed, time=END + 6), down, boot)
                },
                "it did not end in order": {
                    "events": (*RESTART.events, event(tr.UNCLEAN, END + 41))
                },
                # event 13 is no end of the work
                "the work went on after 13": {
                    "events": (
                        asked,
                        replace(closed, time=END - 16),
                        replace(down, time=END - 15),
                        boot,
                    )
                },
                "the shutdown came late": {
                    "events": (
                        asked,
                        closed,
                        replace(down, time=END + 70),
                        replace(boot, time=END + 90),
                    )
                },
                "Windows wrote on": {
                    "events": (*RESTART.events, event(OTHER, END + 20))
                },
            },
        )
        # an update may start Windows twice; the second time is another matter
        again = (
            event(tr.ASKED_DOWN, END + 100),
            event(tr.LOG_ENDED, END + 101),
            event(tr.CONTROLLED, END + 102),
            event(tr.BOOT, END + 120),
        )
        twice = replace(RESTART, events=(*RESTART.events, *again))
        self.assertIs(tr.cause(twice), tr.Cause.POWER_OR_RESTART)

    def test_the_watcher_has_to_work_for_every_cause(self):
        looks = seen(100)

        def blind(first: int, until: int = 100) -> tuple:
            """It writes, but does not get to see the ticks after `first`."""
            return tuple(
                replace(s, sequence=min(s.sequence, first))
                if s.sequence <= until
                else s
                for s in looks
            )

        cases = {
            "nothing": {"seen": ()},
            "always the first tick": {"seen": blind(1)},
            "never a tick": {"seen": blind(0)},
            "blind at the end": {"seen": blind(96)},
            "blind for a while": {"seen": blind(40, until=50)},
            "a long hole": {"seen": (*looks[:40], *looks[44:])},
            "it began late": {"seen": looks[4:]},
            "it stopped early": {"seen": looks[:95]},
            "the wrong order": {"seen": (looks[1], looks[0], *looks[2:])},
            "back to an older tick": {
                "seen": (*looks[:50], replace(looks[50], sequence=49), *looks[51:])
            },
            "a tick from the future": {
                "seen": (*looks[:50], replace(looks[50], sequence=52), *looks[51:])
            },
            "one look at another attempt": {
                "seen": (*looks[:50], replace(looks[50], attempt=2), *looks[51:])
            },
            "a time that is no number": {
                "seen": (*looks[:50], replace(looks[50], time=float("nan")))
            },
            "the launcher was silent": {
                "ticks": tuple(
                    replace(t, sequence=n)
                    for n, t in enumerate((*ticks(40), *ticks(100)[44:]), 1)
                ),
                "seen": tuple(
                    replace(s, sequence=min(s.sequence, max(40, s.sequence - 4)))
                    for s in looks
                ),
            },
            "the clock of the watcher went back": {
                "seen": (
                    *looks[:50],
                    replace(looks[50], sequence=50, time=looks[49].time - 1),
                    *looks[51:],
                )
            },
            "the first tick is gone": {
                "ticks": tuple(replace(t, sequence=t.sequence + 1) for t in ticks(100))
            },
            "a tick is missing": {"ticks": (*ticks(50), *ticks(100)[51:])},
            "a sick tick": {
                "ticks": (
                    *ticks(50),
                    replace(ticks(100)[50], healthy=False),
                    *ticks(100)[51:],
                )
            },
        }
        for base in (POWER, RESTART, SLEEP, UNPLUGGED):
            self._refused(base, cases)

    def test_one_beat_behind_is_no_fault(self):
        late = tuple(replace(s, sequence=max(0, s.sequence - 1)) for s in seen(100))
        early = tuple(replace(s, time=s.time - 3) for s in late)
        for base in (POWER, RESTART, SLEEP, UNPLUGGED):
            for looks in (late, early):
                tr.cause(replace(base, seen=looks))

    def test_before_anything_started(self):
        """The power is looked at before the watcher and the first tick."""
        stop = tr.Stop(START + 2, (tr.NO_MAINS,), True)
        off = (event(tr.POWER_SOURCE, START - 9, on_mains=False),)
        first = replace(UNPLUGGED, stop=stop, ticks=(), seen=(), events=off)
        self.assertIs(tr.cause(first), tr.Cause.UNPLUGGED)
        self._refused(
            first,
            {
                "a watcher without a launcher": {"seen": seen(1)},
                "the ticks are gone": {"stop": replace(stop, time=START + 40)},
                "during a step": {"stop": replace(stop, before_a_step=False)},
                "another reason": {"stop": replace(stop, reasons=(tr.CLOCK_JUMP,))},
                "one more reason": {
                    "stop": replace(stop, reasons=(tr.NO_MAINS, "too much memory"))
                },
                "a launcher without a watcher": {
                    "ticks": ticks(2),
                    "stop": replace(stop, time=START + 22),
                },
            },
        )

    def test_sleep(self):
        stop = SLEEP.stop
        self._refused(
            SLEEP,
            {
                "only the clock jumped": {"events": ()},
                "never woke": {"events": SLEEP.events[:1]},
                "never slept": {"events": SLEEP.events[1:]},
                "another sleep": {
                    "events": (event(STANDBY, END + 200), event(AWAKE, END + 3_600))
                },
                "a shorter sleep": {
                    "events": (event(STANDBY, END), event(AWAKE, END + 900))
                },
                "one more reason": {
                    "stop": replace(stop, reasons=(tr.CLOCK_JUMP, "too much memory"))
                },
                "another reason": {"stop": replace(stop, reasons=("too much memory",))},
                "no reason": {"stop": replace(stop, reasons=())},
                "no jump": {"stop": replace(stop, jump=None)},
                "it worked on after the jump": {
                    "stop": replace(stop, time=END + 3_700)
                },
                "a stop before it woke": {"stop": replace(stop, time=END + 3_590)},
                "a tick from after the jump": {
                    "stop": replace(stop, jump=(END - 10, END + 3_602))
                },
                "the watcher was awake": {
                    "seen": (*seen(100), tr.Seen(1, BOOT, END + 1_800, 100))
                },
                "a process may be left": {"left_running": 2},
                "the clock went back": {"stop": replace(stop, time=END - 1)},
            },
        )

    def test_a_sleep_has_to_explain_the_jump(self):
        """A jump of 40 seconds, and sleeps that are near it but not the reason."""

        def ask(*sleeps, kinds=(STANDBY, AWAKE), jump=(2, 42)) -> tr.Cause:
            events = [
                event(kind, END + time)
                for sleep in sleeps
                for kind, time in zip(kinds, sleep, strict=True)
            ]
            jumped = (END + jump[0], END + jump[1])
            stop = tr.Stop(END + 45, (tr.CLOCK_JUMP,), False, jumped)
            return tr.cause(replace(SLEEP, stop=stop, events=tuple(events)))

        for sleep in (
            (2, 42),
            (0, 40),
            (5, 44),
            (-5, 47),
            (9, 41),  # it fell asleep between two looks
            (2, 27),  # exactly what two looks may leave open
            (-58, 42),
            (2, 102),
        ):
            for kinds in ((STANDBY, AWAKE), (ASLEEP, RESUMED)):
                with self.subTest(sleep=sleep):
                    self.assertIs(ask(sleep, kinds=kinds), tr.Cause.SLEEP)
        self.assertIs(ask((-30, -20), (2, 42), (60, 90)), tr.Cause.SLEEP)

        for name, sleeps in {
            "over before the jump": [(-15, -10)],
            "over when it jumped": [(-15, 2)],
            "after the stop": [(50, 55)],
            "from the end of the jump": [(42, 60)],
            "short, in the middle": [(15, 20)],
            "only the beginning": [(-10, 12)],
            "only the end": [(32, 45)],
            "as long, but before": [(-38, 2)],
            "as long, but after": [(42, 82)],
            "as long, over too early": [(-38, 20)],
            "as long, begun too late": [(30, 82)],
            "just too short": [(2, 26.9)],
            "many short ones": [(2, 14), (15, 28), (29, 42)],
            "it began long before": [(-59, 42)],
            "it ended long after": [(2, 103)],
        }.items():
            with self.subTest(name=name), self.assertRaises(tr.NoRetry):
                ask(*sleeps)
        with self.assertRaises(tr.NoRetry):  # no jump at all
            ask((2, 32), jump=(2, 32))

    def test_a_sleep_ends_with_its_own_end(self):
        """The log may miss an end. The next one does not belong to the first sleep."""
        stop = tr.Stop(END + 45, (tr.CLOCK_JUMP,), False, (END + 2, END + 42))
        for events in (
            (event(STANDBY, END + 2), event(STANDBY, END + 38), event(AWAKE, END + 42)),
            (event(STANDBY, END + 2), event(RESUMED, END + 42)),
            (event(AWAKE, END + 2), event(STANDBY, END + 42)),
            (event(STANDBY, END + 2), event(AWAKE, END + 6), event(AWAKE, END + 42)),
        ):
            for given in (events, events[::-1]):
                with self.subTest(events=given), self.assertRaises(tr.NoRetry):
                    tr.cause(replace(SLEEP, stop=stop, events=given))
        fine = (event(AWAKE, END + 42), event(STANDBY, END + 2))  # in any order
        found = tr.cause(replace(SLEEP, stop=stop, events=fine))
        self.assertIs(found, tr.Cause.SLEEP)

    def test_the_watcher_may_look_again_after_the_sleep(self):
        looks = (*seen(100), tr.Seen(1, BOOT, END + 3_604, 100))
        after = (*looks, tr.Seen(1, BOOT, END + 3_614, 100))
        for found in (looks, after):
            self.assertIs(tr.cause(replace(SLEEP, seen=found)), tr.Cause.SLEEP)

    def test_unplugged(self):
        on, off = UNPLUGGED.events
        self._refused(
            UNPLUGGED,
            {
                "during a step": {"stop": replace(UNPLUGGED.stop, before_a_step=False)},
                "Windows does not know": {"events": ()},
                "one more reason": {
                    "stop": replace(
                        UNPLUGGED.stop, reasons=(tr.NO_MAINS, "too much memory")
                    )
                },
                "it was back": {
                    "events": (on, off, event(tr.POWER_SOURCE, END, on_mains=True))
                },
                "only afterwards": {"events": (on, replace(off, time=END + 60))},
                "without its side": {"events": (on, replace(off, on_mains=None))},
            },
        )


class TimeTest(unittest.TestCase):
    def test_the_seconds_that_count(self):
        self.assertEqual(tr.used_seconds(SLEEP), 4_605)  # with the sleep
        self.assertEqual(tr.used_seconds(UNPLUGGED), 1_005)
        self.assertEqual(tr.used_seconds(POWER), 1_900)  # until Windows is back
        # 13 is there, and the time still goes on to the next start
        self.assertEqual(tr.used_seconds(RESTART), 1_040)
        later = (*RESTART.events[:3], event(tr.BOOT, END + 7_000))
        self.assertEqual(tr.used_seconds(replace(RESTART, events=later)), 8_000)

    def test_never_less_than_the_last_tick(self):
        fast = replace(ticks(100)[-1], elapsed=1_000.9)
        evidence = replace(POWER, ticks=(*ticks(99), fast))
        short = replace(evidence, stop=tr.Stop(END + 0.5, ("x",), False))
        self.assertEqual(tr.used_seconds(short), 1_000.9)

    def test_no_bound(self):
        for changes in (
            {"events": ()},
            {"events": (event(tr.CONTROLLED, END + 5),)},
            {"events": (event(tr.BOOT, END - 5),)},
            {"ticks": (*ticks(99), replace(ticks(100)[-1], time=START))},
            {"ticks": (*ticks(99), replace(ticks(100)[-1], elapsed=2_000.0))},
            {"ticks": (*ticks(99), replace(ticks(100)[-1], time=float("nan")))},
        ):
            with self.subTest(changes=list(changes)), self.assertRaises(tr.NoRetry):
                tr.used_seconds(replace(POWER, **changes))


class BudgetTest(unittest.TestCase):
    BUDGET = tr.Budget(10_000, 3_000, 100, START + 50_000)
    GIVEN = {"retried": 0, "used_before": 8_100, "stored": 100, "now": END + 1_000}

    def _ask(self, evidence=POWER, **changes):
        return tr.may_retry(evidence, self.BUDGET, **{**self.GIVEN, **changes})

    def test_two_retries_within_every_limit(self):
        self.assertEqual(self._ask(), (tr.Cause.POWER_OR_RESTART, 10_000))
        self.assertEqual(self._ask(retried=1)[1], 10_000)
        for changes in (
            {"retried": 2},
            {"retried": -1},
            {"retried": False},
            {"used_before": 8_101},
            {"stored": 101},
            {"now": START + 50_001},
        ):
            with self.subTest(changes=changes), self.assertRaises(tr.NoRetry):
                self._ask(**changes)

    def test_a_long_night_without_power_uses_the_segment_up(self):
        boot, *noticed = POWER.events[1:]
        # Windows notices the unclean end when it starts again
        events = tuple(replace(e, time=START + 3_001) for e in (boot, *noticed))
        with self.assertRaisesRegex(tr.NoRetry, "limit"):
            self._ask(replace(POWER, events=events), used_before=0)


if __name__ == "__main__":
    unittest.main()
