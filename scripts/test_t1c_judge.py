"""Stage C: the watcher and the judgement of a stop, from files. Standard library only."""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

from scripts import t1c_config as tc
from scripts import t1c_judge as tj
from scripts import t1c_limits as limits
from scripts import t1c_retry as retry
from scripts import t1c_store as store
from scripts import t1c_watch as tw
from scripts.test_t1c_config import written

START, BOOT = 1_000_000.0, 995_000.0
END = START + 100  # the last of eleven ticks
(STANDBY, AWAKE), _ = retry.SLEEPS.items()
event = retry.WindowsEvent
SLEPT = (event(STANDBY, END + 1), event(AWAKE, END + 601))
CUT = (
    event(retry.BOOT, END + 900),
    event(retry.UNCLEAN, END + 905),
    event(retry.UNEXPECTED, END + 910, went_down=END + 8),
)


class JudgeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        top = Path(temporary.name).resolve()
        self.config = tc.load(written(top))
        self.root, self.watch = top / "root", top / "watch"
        (self.root / "journal").mkdir(parents=True)
        self.watch.mkdir()
        self.boot = top / "boot"
        self.boot.write_text("ubuntu-1\n")
        for name, value in (
            ("BOOT_ID", self.boot),
            ("left_running", lambda: 0),
            ("time", mock.Mock(time=lambda: END + 2_000)),
        ):
            patcher = mock.patch.object(tj, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def attempt(self, stop=None, events=(), confirmed=False, looks=11):
        used = limits.used(self.root).total if store.journal(self.root) else 0
        one = store.begin(
            self.root,
            "measure",
            inputs="i",
            plan="p",
            used_seconds=used,
            stored_bytes=0,
            started=START,
            boot="ubuntu-1",
        )
        limits.start(
            self.root, limits.Start(one.number, one.digest, 7.0, 9.0, BOOT, "c", {})
        )
        ticks = store.Ticks(one.folder(self.root))
        for n in range(11):
            more = {"counted": 0, "last": None, "healthy": True}
            ticks.add(time=START + 10 * n, elapsed=10.0 * n, **more)
        ticks.close()
        for n in range(looks):
            look = retry.Seen(one.number, BOOT, START + 10 * n + 4, n + 1)
            tc.add_line(tc.seen_path(self.watch, one.number), asdict(look))
        if confirmed:
            store.save(one.folder(self.root), "a", b"1", bytes)
            store.confirm(self.root, one, bytes, ["a"])
        if stop:
            limits.end(self.root, stop(one))
        self.log(events)
        return one

    def log(self, events, since=START - 9, until=END + 2_000):
        value = {"since": since, "until": until, "events": [asdict(e) for e in events]}
        (self.watch / "events.json").write_text(json.dumps(value))

    def slept(self, one):
        jump = (END + 2.0, END + 602.0)
        given = {"reasons": (retry.CLOCK_JUMP,), "jump": jump}
        return limits.End(one.number, one.digest, END + 603, 703.0, 0, **given)

    def test_a_sleep_and_the_next_attempt(self):
        self.attempt(self.slept, SLEPT)
        with self.assertRaises(limits.NotSettled):
            limits.within(self.root)
        self.assertEqual(tj.judge(self.config).cause, "sleep")
        self.assertEqual(limits.within(self.root).total, 703 + 7)

    def test_the_launcher_reads_its_clock_twice(self):
        """`elapsed` comes a moment after `time`: the longer one is what was used."""
        for later in (0.000001, 0.001, 2.0):
            with self.subTest(later=later):
                self.setUp()
                self.attempt(
                    lambda one, later=later: replace(
                        self.slept(one), elapsed=603.0 + 100 + later
                    ),
                    SLEPT,
                )
                self.assertEqual(tj.judge(self.config).used_seconds, 703.0 + later)
                self.assertEqual(limits.within(self.root).total, 703.0 + later + 7)

    def test_the_longer_time_has_to_fit(self):
        for limit, fine in ((710.001, True), (710.0, False)):  # 7 were the checks
            with (
                self.subTest(limit=limit),
                mock.patch.object(tj.plan, "SEGMENT_SECONDS", limit),
            ):
                self.setUp()
                self.attempt(
                    lambda one: replace(self.slept(one), elapsed=703.001), SLEPT
                )
                if fine:
                    tj.judge(self.config)
                else:
                    with self.assertRaisesRegex(retry.NoRetry, "a limit is exceeded"):
                        tj.judge(self.config)

    def test_a_power_cut(self):
        self.attempt(None, CUT)
        self.boot.write_text("ubuntu-2\n")
        record = tj.judge(self.config)
        self.assertEqual(record.cause, "power loss or restart")
        self.assertEqual(record.used_seconds, 1_000)

    def test_what_is_no_reason_to_try_again(self):
        def failed(one):
            return replace(self.slept(one), reasons=("exit code 1",), jump=None)

        for name, stop, events in (
            ("a failure", failed, SLEPT),
            ("only the launcher died", None, ()),
            ("no sleep in the log", self.slept, ()),
        ):
            with self.subTest(name=name):
                self.setUp()
                self.attempt(stop, events)
                with self.assertRaises(retry.NoRetry):
                    tj.judge(self.config)
                self.assertFalse((self.root / "judged").exists())

    def test_something_runs_or_the_log_is_old(self):
        self.attempt(self.slept, SLEPT)
        for left in (1, None):
            with (
                self.subTest(left=left),
                mock.patch.object(tj, "left_running", lambda left=left: left),
                self.assertRaises(retry.NoRetry),
            ):
                tj.judge(self.config)
        for change in ({"since": START + 1}, {"until": END + 600}):
            self.log(SLEPT, **change)
            with self.assertRaisesRegex(retry.NoRetry, "do not cover"):
                tj.judge(self.config)

    def test_two_retries_and_a_confirmed_segment(self):
        for _ in range(2):
            self.attempt(self.slept, SLEPT)
            tj.judge(self.config)
        self.attempt(self.slept, SLEPT)
        with self.assertRaisesRegex(retry.NoRetry, "no retry is left"):
            tj.judge(self.config)
        with mock.patch.object(
            limits, "_confirmed_by", lambda root, _: store.journal(root)[-1]
        ):
            self.assertEqual(tj.judge(self.config).cause, "sleep")


XML = """<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System>
<Provider Name='{0}'/><EventID Qualifiers='1'>{1}</EventID>
<TimeCreated SystemTime='1970-01-12T13:46:40.5000000Z'/></System>
<EventData>{2}</EventData></Event>"""


class WatchTest(unittest.TestCase):
    def test_events_as_windows_writes_them(self):
        def read(kind, data=""):
            return tw.event(ElementTree.fromstring(XML.format(*kind, data)))

        self.assertEqual(read(retry.BOOT), event(retry.BOOT, START + 0.5))
        for text, value in (("true", True), ("false", False)):
            data = f"<Data Name='AcOnline'>{text}</Data><Data Name='Other'>1</Data>"
            self.assertIs(read(retry.POWER_SOURCE, data).on_mains, value)
        # 22:46:41.250 in Japan, and the same moment in UTC
        local, utc = "1600 2E00", "0D00 2E00"
        day = "B207 0100 0100 0C00"
        rest = "2900 FA00"
        binary = f"{day}{local}{rest}{day}{utc}{rest}".replace(" ", "")
        data = f"<Data>22:46:41</Data><Binary>{binary}</Binary>"
        found = read(retry.UNEXPECTED, data)
        self.assertEqual(found.went_down, START + 1.25)

    def test_a_line_for_every_look(self):
        with tempfile.TemporaryDirectory() as folder:
            watch, seen, told = Path(folder), None, []
            for attempt, sequence in ((None, 0), (1, 1), (1, 2), (None, 0), (2, 1)):
                if attempt:
                    tc.add_line(tc.beats(watch, attempt), {"sequence": sequence})
                seen = tw.look(watch, BOOT, seen)
                self.assertEqual(tc.last_seen(watch, seen.attempt), seen)
                told.append((seen.attempt, seen.sequence))
            self.assertEqual(told, [(0, 0), (1, 1), (1, 2), (1, 2), (2, 1)])
            with mock.patch.object(tc, "last_line", side_effect=OSError):
                self.assertEqual(tw.look(watch, BOOT, seen).sequence, 1)


if __name__ == "__main__":
    unittest.main()
