"""The exception for attempt 16, on made-up files. Standard library only."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from unittest import mock

from scripts import t1c_judge as tj
from scripts import t1c_judge_16 as t16
from scripts import t1c_limits as limits
from scripts import t1c_retry as retry
from scripts import test_t1c_judge as base

END, event = base.END, retry.WindowsEvent
ENTER, EARLY, LEAVE = END + 1.5, END + 5.0, END + 602.2  # the jump: +2 to +602
LOG = (event(t16.ASLEEP, ENTER + 0.5), event(t16.AWAKE, EARLY))


def text(moment: float) -> str:
    return datetime.fromtimestamp(moment, UTC).isoformat()


class ExceptionTest(base.JudgeTest):
    def setUp(self):
        super().setUp()
        self.sleeps = [(ENTER, LEAVE)]
        self.clocks = [(EARLY, LEAVE - 0.6, "2")]

    def judge(self, events=LOG, stop=None, record=True, mine=True, looks=11):
        one = self.attempt(stop or self.slept, events, looks=looks)
        value = {
            "sleeps": [
                {"SleepTime": text(a), "WakeTime": text(b)} for a, b in self.sleeps
            ],
            "clocks": [
                {"OldTime": text(a), "NewTime": text(b), "Reason": why}
                for a, b, why in self.clocks
            ],
        }
        (self.watch / t16.FILE).write_text(json.dumps(value))
        with (
            mock.patch.object(t16, "NUMBER", 1),
            mock.patch.object(t16, "DIGEST", one.digest if mine else "0" * 64),
        ):
            return t16.judge(self.config, record=record)

    def refused(self, reason, **more):
        with self.assertRaisesRegex(retry.NoRetry, reason):
            self.judge(**more)
        self.assertFalse((self.root / "judged").exists())

    def test_the_judge_alone_refuses_it(self):
        self.attempt(self.slept, LOG)
        with self.assertRaisesRegex(retry.NoRetry, "clock jump"):
            tj.judge(self.config)

    def test_it_is_a_sleep(self):
        self.assertEqual(self.judge().cause, "sleep")
        self.assertEqual(limits.within(self.root).total, 703 + 7)

    def test_a_check_writes_nothing(self):
        self.assertEqual(self.judge(record=False).cause, "sleep")
        self.assertFalse((self.root / "judged").exists())
        with self.assertRaises(limits.NotSettled):
            limits.within(self.root)

    def test_another_attempt(self):
        self.refused("attempt 16 alone", mine=False)

    def test_what_windows_has_to_name(self):
        for name, sleeps, clocks, events in (
            ("no sleep", [], None, LOG),
            ("two sleeps", [(ENTER, LEAVE)] * 2, None, LOG),
            ("it began at another time", [(ENTER - 9, LEAVE)], None, LOG),
            ("it ended at another time", [(ENTER, LEAVE - 9)], None, LOG),
            ("no clock", None, [], LOG),
            ("the clock was set by a server", None, [(EARLY, LEAVE, "1")], LOG),
            ("from another time", None, [(EARLY + 9, LEAVE, "2")], LOG),
            ("to another time", None, [(EARLY, LEAVE - 9, "2")], LOG),
            ("no 42", None, None, LOG[1:]),
            ("no 107", None, None, LOG[:1]),
            ("two 107", None, None, (*LOG, event(t16.AWAKE, EARLY + 1))),
        ):
            with self.subTest(name=name):
                self.setUp()
                self.sleeps = self.sleeps if sleeps is None else sleeps
                self.clocks = self.clocks if clocks is None else clocks
                self.refused("", events=events)

    def test_every_other_rule_stays(self):
        def with_(**more):
            return lambda one: replace(self.slept(one), **more)

        reasons = (retry.CLOCK_JUMP, "the segment failed with exit code 1")
        self.refused("exactly one reason", stop=with_(reasons=reasons))
        self.setUp()
        self.refused("a record stopped", looks=5)
        self.setUp()
        with mock.patch.object(tj, "left_running", lambda: 1):
            self.refused("still be running")
        self.setUp()
        with mock.patch.object(tj.plan, "SEGMENT_SECONDS", 700.0):
            self.refused("a limit is exceeded")
        self.setUp()
        with mock.patch.object(tj.store, "retries", lambda _attempts: 2):
            self.refused("no retry is left")
