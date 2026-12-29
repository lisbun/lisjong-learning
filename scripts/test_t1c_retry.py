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

POWER = tr.Evidence(
    attempt=1,
    started=START,
    ubuntu_boot=("a", "b"),
    windows_boot=BOOT,
    stop=None,
    ticks=ticks(100),
    seen=seen(100),
    events=(
        event(7001, START + 50),
        event(tr.BOOT, END + 900),
        event(41, END + 905),
        event(6008, END + 910, went_down=END + 4),
    ),
    left_running=0,
)
RESTART = replace(
    POWER,
    events=(event(1074, END - 20), event(13, END + 5), event(tr.BOOT, END + 40)),
)
SLEEP = replace(
    POWER,
    ubuntu_boot=("a", "a"),
    stop=tr.Stop(END + 3_605, (tr.CLOCK_JUMP,), False, (END + 2, END + 3_602)),
    events=(event(506, END), event(507, END + 3_600)),
)
UNPLUGGED = replace(
    POWER,
    ubuntu_boot=("a", "a"),
    stop=tr.Stop(END + 5, (tr.NO_MAINS,), True),
    events=(event(105, START - 90, on_mains=True), event(105, END - 5, on_mains=False)),
)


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
        old = replace(SLEEP, events=(event(42, END), event(107, END + 3_600)))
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
                        event(6008, END + 90_010, went_down=END + 89_000),
                    )
                },
                "an unrelated restart": {
                    "events": (
                        event(1074, END + 89_960),
                        event(13, END + 89_980),
                        late,
                    )
                },
                "Windows wrote on": {"events": (*POWER.events, event(7001, END + 300))},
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
        asked, down, boot = RESTART.events
        self._refused(
            RESTART,
            {
                "asked much earlier": {"events": (event(1074, END - 600), down, boot)},
                "asked twice": {
                    "events": (
                        asked,
                        event(1074, END + 9_000),
                        event(tr.BOOT, END + 9_040),
                    )
                },
                # event 13 is no end of the work
                "the work went on after 13": {
                    "events": (asked, event(13, END - 15), boot)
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
                    "events": (event(506, END + 200), event(507, END + 3_600))
                },
                "a shorter sleep": {"events": (event(506, END), event(507, END + 900))},
                "one more reason": {
                    "stop": replace(stop, reasons=(tr.CLOCK_JUMP, "too much memory"))
                },
                "another reason": {"stop": replace(stop, reasons=("too much memory",))},
                "no reason": {"stop": replace(stop, reasons=())},
                "no jump": {"stop": replace(stop, jump=None)},
                "a process may be left": {"left_running": 2},
                "the clock went back": {"stop": replace(stop, time=END - 1)},
            },
        )

    def test_unplugged(self):
        on, off = UNPLUGGED.events
        self._refused(
            UNPLUGGED,
            {
                "during a step": {"stop": replace(UNPLUGGED.stop, before_a_step=False)},
                "Windows does not know": {"events": ()},
                "it was back": {"events": (on, off, event(105, END, on_mains=True))},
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
        later = (*RESTART.events[:2], event(tr.BOOT, END + 7_000))
        self.assertEqual(tr.used_seconds(replace(RESTART, events=later)), 8_000)

    def test_never_less_than_the_last_tick(self):
        fast = replace(ticks(100)[-1], elapsed=1_000.9)
        evidence = replace(POWER, ticks=(*ticks(99), fast))
        short = replace(evidence, stop=tr.Stop(END + 0.5, ("x",), False))
        self.assertEqual(tr.used_seconds(short), 1_000.9)

    def test_no_bound(self):
        for changes in (
            {"events": ()},
            {"events": (event(13, END + 5),)},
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
