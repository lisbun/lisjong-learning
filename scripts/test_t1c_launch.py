"""Stage C: the launcher with real scopes of systemd, tiny steps and a stand-in watcher.

Needs a systemd user manager and lisjong-arena. No game, model, teacher or ledger. The
clocks of the launcher are shortened; one of them is made to jump.
"""

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from scripts import s2_launch as sl
from scripts import t1b_launch as tb
from scripts import t1c_config as tc
from scripts import t1c_launch as tl
from scripts import t1c_limits as limits
from scripts import t1c_retry as retry
from scripts import t1c_store as store
from scripts.test_t1c_config import written

BOOT = 5.0  # of Windows, says the stand-in watcher
CHAIN = ("measure", "repeat-m0")  # neither needs an estimate
KW = {"used_seconds": 0, "stored_bytes": 0, "started": 0, "boot": "synthetic"}
STEP = """
import json, sys, time
from pathlib import Path
from scripts import t1c_store as store
root, command, chain = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
if command == "next":
    left = [s for s in chain if not (root / s / "confirmed.json").exists()]
    found = {"segment": left[0] if left else None, "seal": None}
    if left:
        found |= {"inputs": "i", "plan": "p", "bindings": {}}
    print(json.dumps(found))
    sys.exit()
one = store.journal(root)[-1]
folder = one.folder(root)
def same(data):
    return data
"""
FINE = """
group = open("/proc/self/cgroup").read().strip().removeprefix("0::")
for name in ("memory.max", "memory.swap.max"):
    print(open(f"/sys/fs/cgroup{group}/{name}").read().strip())
store.save(folder, "a", b"1", same)
time.sleep(1.2)
store.save(folder, "b", b"2", same)
time.sleep(0.6)
store.confirm(root, one, same, ["a", "b"])
"""
FOREVER = """
import subprocess
child = subprocess.Popen(["sleep", "300"], start_new_session=True)
(root / "child").write_text(str(child.pid))
time.sleep(300)
"""


INSIDE = """
import sys
from scripts import s2_launch as sl, t1c_config as tc, t1c_launch as tl
root = str(tc.load(__import__("pathlib").Path(sys.argv[1])).paths["root"])
tl.Step.argv = lambda s: [sys.executable, "-c", {step!r}, root, s.command, {chain!r}]
tl.no_upgrade_soon = sl.on_mains = lambda *_: True
tl.TICK, tl.LOOK = 0.3, 0.05
sys.exit(tl.main(["run", sys.argv[1], "--first"]))
"""
ARGV, tl_tick = tl.Step.argv, tl.TICK


class Watcher(threading.Thread):
    """What the script on Windows will do, faster and in this process."""

    def __init__(self, watch: Path) -> None:
        super().__init__(daemon=True)
        self.watch, self.stop = watch, threading.Event()
        self.blind = False  # it runs, but does not see a new attempt
        self.stuck: int | None = None  # it reads no tick after this one
        self.look()
        self.start()

    def look(self) -> None:
        numbers = [int(p.name[6:12]) for p in self.watch.glob("beats-*")]
        attempt = 0 if self.blind else max(numbers, default=0)
        beat = tc.last_line(tc.beats(self.watch, attempt)) or {"sequence": 0}
        if self.stuck is not None:
            beat["sequence"] = min(beat["sequence"], self.stuck)
        line = {"attempt": attempt, "windows_boot": BOOT, "time": time.time()}
        tc.add_line(
            tc.seen_path(self.watch, attempt), {**line, "sequence": beat["sequence"]}
        )

    def run(self) -> None:
        while not self.stop.wait(0.1):
            self.look()


class LaunchTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        (self.top / "watch").mkdir()
        self.path = written(self.top)
        self.config = tc.load(self.path)
        self.root = self.config.paths["root"]
        self.bodies = {}
        self.mains = [True]  # one answer after the other; the last one stays
        self.jumps = 0.0
        outer = self

        def argv(step):
            code = STEP + outer.bodies.get(step.name.partition("-")[2], FINE)
            chain = json.dumps(CHAIN)
            return [sys.executable, "-c", code, str(outer.root), step.command, chain]

        def on_mains():
            return outer.mains.pop(0) if len(outer.mains) > 1 else outer.mains[0]

        for target, name, value in (
            (tl.Step, "argv", argv),
            (tl, "_wall", lambda: time.time() + outer.jumps),
            (tl, "no_upgrade_soon", lambda _now: True),
            (tl, "TICK", 0.3),
            (tl, "LOOK", 0.05),
            (tl, "SEEN_WITHIN", 2.0),
            (sl, "on_mains", on_mains),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for number in sl.SIGNALS:  # an interrupted attempt ignores them for good
            self.addCleanup(signal.signal, number, signal.getsignal(number))
        self.watcher = Watcher(self.top / "watch")
        self.addCleanup(self.watcher.join)
        self.addCleanup(self.watcher.stop.set)
        tl._folders(self.config, True)

    def launch(self, again=False):
        said = open(os.devnull, "w")
        self.addCleanup(said.close)
        with contextlib.redirect_stdout(said):
            return tl.launch(self.config, self.path, None, again=again)

    def stopped(self, reason: str, segment=0, **more) -> limits.End:
        """The launch ends with a stop whose last word has this one reason."""
        with self.assertRaisesRegex(tl.LaunchStop, reason):
            self.launch(**more)
        one = store.journal(self.root)[-1]
        self.assertEqual(one.segment, CHAIN[segment])
        ended = limits.read_end(self.root, one)
        self.assertEqual(len(ended.reasons), 1, ended.reasons)
        self.assertRegex(ended.reasons[0], reason)
        with self.assertRaises(limits.NotSettled):
            limits.within(self.root)
        return ended

    def judge(self) -> None:
        one = store.journal(self.root)[-1]
        limits.judge(self.root, limits.Judged(one.number, one.digest, "sleep", 60.0))

    def started(self) -> list[str]:
        return sorted(p.name for p in (self.top / "logs").glob("0*.o"))

    # -- the way through ---------------------------------------------------------------

    def test_one_segment_after_the_other(self):
        said = self.launch()
        self.assertEqual((said["status"], said["seal"]), ("the part is over", None))
        attempts = store.journal(self.root)
        self.assertEqual([one.segment for one in attempts], list(CHAIN))
        for one in attempts:
            start = limits.read_start(self.root, one)
            self.assertEqual(
                (start.windows_boot, start.config), (BOOT, self.config.digest)
            )
            self.assertGreater(start.prepared_seconds, 0)
            ended = limits.read_end(self.root, one)
            self.assertEqual((ended.reasons, ended.jump), ((), None))
            ticks = store.ticks(one.folder(self.root))
            self.assertGreaterEqual(len(ticks), 4)
            self.assertEqual(ticks[0].counted, 0)
            self.assertEqual(max(t.counted for t in ticks), 2)
            receipt = one.folder(self.root) / "receipts" / "b"
            own = json.loads(receipt.read_bytes())["canonical"]
            self.assertEqual([t.last for t in ticks if t.counted == 2][0], own)
            lines = tc.beats(self.top / "watch", one.number).read_text().splitlines()
            told = [(b["sequence"], b["time"]) for b in map(json.loads, lines)]
            self.assertEqual(told, [(t.sequence, t.time) for t in ticks])
        used = limits.within(self.root)
        self.assertEqual(attempts[1].used_seconds, limits.spent(self.root, attempts[0]))
        self.assertEqual(said["used_seconds"], dict(used.seconds))
        log = (self.top / "logs/000001-measure.o").read_text().split()
        self.assertEqual(log, [str(tb.SCOPE_BYTES), "0"])

    def test_a_segment_that_fails(self):
        for body, reason in (
            ("sys.exit(3)", "exit code 3"),
            ("import os; os.kill(os.getpid(), 9)", "exit code -9"),
            ('store.save(folder, "a", b"1", same)', "without a confirmation"),
        ):
            with self.subTest(reason=reason):
                self.bodies["measure"] = body
                ended = self.stopped(reason, again=True)
                self.assertFalse(ended.before_a_step)
                self.judge()  # only to start over in this test

    def test_nothing_starts_after_a_stop(self):
        self.bodies["measure"] = "sys.exit(3)"
        self.stopped("exit code")
        asked = len(list((self.top / "logs").glob("next-*")))
        with self.assertRaises(limits.NotSettled):
            self.launch(again=True)
        self.assertEqual(len(list((self.top / "logs").glob("next-*"))), asked)
        self.judge()
        with self.assertRaisesRegex(tl.LaunchStop, "a retry was not asked for"):
            self.launch()
        self.assertEqual(len(store.journal(self.root)), 1)
        self.stopped("exit code", again=True)
        self.judge()
        self.stopped("exit code", again=True)
        self.judge()
        with self.assertRaisesRegex(tl.LaunchStop, "none is left"):
            self.launch(again=True)
        self.assertEqual(len(store.journal(self.root)), 3)

    def test_a_new_segment_is_no_retry(self):
        self.bodies["measure"] = "sys.exit(3)"
        self.stopped("exit code")
        self.judge()
        self.bodies = {"repeat-m0": "sys.exit(3)"}
        self.stopped("exit code", segment=1, again=True)
        self.assertEqual(store.retries(store.journal(self.root)), 1)

    # -- what the watch sees -----------------------------------------------------------

    def test_the_time_ends_every_process(self):
        self.bodies["measure"] = FOREVER
        with mock.patch.object(limits, "may_start", lambda *_, **__: 3.0 + tl.CLOSING):
            self.stopped("time is over")
        child = int((self.root / "child").read_text())
        self.assertFalse(Path(f"/proc/{child}").exists())

    def test_a_sleep_is_found_and_can_be_judged(self):
        """The records of the launcher are those that `t1c_retry` asks for."""
        self.bodies["measure"] = FOREVER

        def sleep():
            while not (self.root / "child").exists():
                time.sleep(0.05)
            time.sleep(0.5)
            self.jumps = 600.0

        thread = threading.Thread(target=sleep)
        thread.start()
        ended = self.stopped(retry.CLOCK_JUMP)
        thread.join()
        before, after = ended.jump
        self.assertAlmostEqual(after - before, 600, delta=5)
        found = self.slept(ended)
        self.assertEqual(retry.cause(found), retry.Cause.SLEEP)
        self.assertGreater(retry.used_seconds(found), 600)

    def slept(self, ended: limits.End) -> retry.Evidence:
        """What Windows would have written about the sleep behind the jump."""
        before, after = ended.jump
        one = store.journal(self.root)[0]
        start = limits.read_start(self.root, one)
        lines = tc.seen_path(self.top / "watch", 1).read_text().splitlines()
        seen = [retry.Seen(**json.loads(line)) for line in lines]
        power = "Microsoft-Windows-Kernel-Power"
        return retry.Evidence(
            attempt=1,
            started=one.started,
            ubuntu_boot=(one.boot, one.boot),
            windows_boot=start.windows_boot,
            stop=retry.Stop(ended.time, ended.reasons, ended.before_a_step, ended.jump),
            ticks=store.ticks(one.folder(self.root)),
            seen=[s for s in seen if s.time <= before]
            + [retry.Seen(1, BOOT, after, seen[-1].sequence)],
            events=[
                retry.WindowsEvent((power, 506), before + 1),
                retry.WindowsEvent((power, 507), after - 1),
            ],
            left_running=0,
        )

    def test_a_failure_does_not_hide_behind_a_sleep(self):
        """The step is over before the launcher finds the jump."""
        real = tl.Watch.look

        def look(watch):
            if (self.root / "over").exists():
                time.sleep(1.0)  # it ends
                self.jumps = 600.0
            real(watch)

        confirmed = 'store.save(folder, "a", b"1", same)\n'
        confirmed += 'store.confirm(root, one, same, ["a"])\n'
        for body, reasons in (
            ("sys.exit(1)", ("the segment failed with exit code 1",)),
            ("", ("the segment ended without a confirmation",)),
            (confirmed, ()),
        ):
            self.bodies["measure"] = body + '\n(root / "over").touch()'
            if body.startswith("sys"):
                self.bodies["measure"] = '(root / "over").touch()\n' + body
            self.jumps = 0.0
            self.fresh()
            with (
                self.subTest(reasons=reasons),
                mock.patch.object(tl.Watch, "look", look),
            ):
                with self.assertRaisesRegex(tl.LaunchStop, retry.CLOCK_JUMP):
                    self.launch()
                ended = limits.read_end(self.root, store.journal(self.root)[0])
                self.assertEqual(ended.reasons, (retry.CLOCK_JUMP, *reasons))
                if reasons:
                    with self.assertRaisesRegex(retry.NoRetry, "exactly one reason"):
                        retry.cause(self.slept(ended))
                else:
                    found = retry.cause(self.slept(ended))
                    self.assertEqual(found, retry.Cause.SLEEP)

    def fresh(self) -> None:
        """The same stage from its first attempt."""
        self.watcher.stop.set()
        self.watcher.join()
        for name in ("root", "watch", "logs"):
            shutil.rmtree(self.top / name)
        (self.top / "watch").mkdir()
        self.watcher = Watcher(self.top / "watch")
        self.addCleanup(self.watcher.join)
        self.addCleanup(self.watcher.stop.set)
        tl._folders(self.config, True)

    def test_which_end_says_something(self):
        [one] = [store.begin(self.root, "measure", inputs="i", plan="p", **KW)]
        for cut, code, says in (
            (True, -signal.SIGTERM, None),
            (True, -signal.SIGKILL, None),
            (True, None, None),
            (True, 1, "exit code 1"),  # it failed before the signal came
            (True, 0, "without a confirmation"),
            (False, -signal.SIGTERM, "exit code -15"),  # not our signal
            (False, -signal.SIGKILL, "exit code -9"),
        ):
            step = mock.Mock(cut=cut)
            step.process.poll.return_value = code
            found = tl._reason_after(self.config, one, step)
            with self.subTest(cut=cut, code=code):
                self.assertRegex(found, says) if says else self.assertIsNone(found)
        self.assertIsNone(tl._reason_after(self.config, one, mock.Mock(process=None)))
        step.process.poll.return_value = 0
        broken = mock.Mock(side_effect=store.Broken)
        with mock.patch.object(limits, "_confirmed_by", broken):
            found = tl._reason_after(self.config, one, step)
        self.assertRegex(found, "without a confirmation")

    def test_the_checks_are_counted_once(self):
        """What was asked is what is recorded, and the attempt begins where it ends."""
        asked = []
        real = limits.may_start

        def may_start(*args, **given):
            asked.append(given)
            time.sleep(0.3)  # belongs to the attempt
            return real(*args, **given)

        with mock.patch.object(limits, "may_start", may_start):
            self.launch()
        for one, given in zip(store.journal(self.root), asked, strict=True):
            start = limits.read_start(self.root, one)
            self.assertEqual(start.prepared_seconds, given["prepared"])
            self.assertEqual(one.started, given["now"])
            self.assertGreater(given["prepared"], 0)

    def test_the_slower_clock_does_not_hide_time(self):
        for now, expected in (((130.0, 57.0), 30.0), ((99.0, 57.0), 7.0)):
            with (
                self.subTest(now=now),
                mock.patch.object(tl, "_wall_and_boot", lambda now=now: now),
            ):
                self.assertEqual(tl._since(100.0, 50.0), expected)

    def test_an_answer_to_this_attempt(self):
        """Not an old line, not another start of Windows, no tick that was not told."""
        (self.top / "watch").rename(self.top / "elsewhere")  # of the other watcher
        (self.top / "watch").mkdir()
        now = time.time()
        given = {**KW, "started": now - 30}
        one = store.begin(self.root, "measure", inputs="i", plan="p", **given)
        watch = tl.Watch(self.config, one, 1_000.0, BOOT)
        self.addCleanup(watch.ticks.close)
        for age in (29, 19, 9):
            more = {"elapsed": 30.0 - age, "counted": 0, "last": None}
            watch.told.append(watch.ticks.add(time=now - age, healthy=True, **more))
        good = {"attempt": 1, "windows_boot": BOOT, "time": now, "sequence": 2}
        path = tc.seen_path(self.top / "watch", 1)
        for change, fine in (
            ({}, True),
            ({"sequence": 3}, True),
            ({"sequence": 1, "time": now - 12}, True),  # one tick late
            ({"sequence": 1}, True),
            ({"sequence": 0}, False),
            ({"sequence": 0, "time": now - 8}, False),
            ({"sequence": 4}, False),
            ({"sequence": 999, "windows_boot": 77.0, "time": now - 31}, False),
            ({"windows_boot": 77.0}, False),
            ({"time": now - 29.9}, False),  # before the second tick was told
            ({"attempt": 2}, False),
        ):
            path.unlink(missing_ok=True)
            tc.add_line(path, {**good, **change})
            watch.seen = retry.no_look(1, BOOT, one.started)
            with self.subTest(change=change):
                self.assertIs(watch.answered(now), fine)
        path.unlink()  # one look after the other
        watch.seen = retry.no_look(1, BOOT, one.started)
        for line, fine in (({}, True), ({"time": now - 5}, False), ({}, True)):
            tc.add_line(path, {**good, **line})
            with self.subTest(line=line):
                self.assertIs(watch.answered(now), fine)
        for line in ({"time": now - 5}, {"time": now + 1, "sequence": 1}):
            watch.seen = retry.Seen(**good)
            path.unlink()
            tc.add_line(path, {**good, **line})
            with self.subTest(backwards=line):
                self.assertFalse(watch.answered(now))

    def test_the_first_moments(self):
        """Nothing is known before a tick was read, even if none is missing yet."""
        given = {**KW, "started": time.time() + 1.0}  # and then the clock was set back
        one = store.begin(self.root, "measure", inputs="i", plan="p", **given)
        watch = tl.Watch(self.config, one, 1_000.0, BOOT)
        self.addCleanup(watch.ticks.close)
        self.watcher.stop.set()
        self.watcher.join()
        watch.tick()
        self.assertEqual([tick.elapsed for tick in watch.told], [0.0])
        now = time.time()
        line = {"attempt": 1, "windows_boot": BOOT, "time": now, "sequence": 0}
        path = tc.seen_path(self.top / "watch", 1)
        path.unlink(missing_ok=True)
        for sequence in (0, 1):
            tc.add_line(path, {**line, "sequence": sequence})
            self.assertIs(watch.answered(now), sequence == 1)

    def test_a_watcher_that_reads_nothing_new(self):
        self.bodies["measure"] = FOREVER
        self.watcher.stuck = 2
        with mock.patch.object(retry, "LAG", 1.5):
            self.stopped("silent")
        self.assertTrue((self.root / "child").exists())

    def test_a_clock_that_is_set_right(self):
        """Seen on the real computer, without any sleep: 1.2 seconds back.

        A little more here, for the time between two looks.
        """
        real = tl.Watch.look

        def look(watch):
            if store.ticks(watch.folder):
                self.jumps = -1.8
            real(watch)

        with (  # it is less than from one tick to the next, as in the real stage
            mock.patch.object(tl, "TICK", 2.0),
            mock.patch.object(tl.Watch, "look", look),
        ):
            self.assertEqual(self.launch()["status"], "the part is over")
        self.assertGreater(tl_tick, retry.CLOCKS)
        for one in store.journal(self.root):
            self.assertEqual(limits.read_end(self.root, one).reasons, ())

    def test_a_clock_that_goes_back(self):
        self.bodies["measure"] = FOREVER
        real = tl.Watch.look

        def look(watch):
            if (self.root / "child").exists():
                self.jumps = -20.0
            real(watch)

        with (
            mock.patch.object(tl.Watch, "look", look),
            self.assertRaisesRegex(tl.LaunchStop, "the clock went backwards"),
        ):
            self.launch()

    def test_the_watcher_has_to_go_on(self):
        self.bodies["measure"] = FOREVER
        real = tl.Watch.tick

        def tick(watch):
            if (self.root / "child").exists():
                self.watcher.stop.set()
            real(watch)

        with (
            mock.patch.object(tl.Watch, "tick", tick),
            mock.patch.object(retry, "TOGETHER", 1.0),
        ):
            self.stopped("silent")

    def test_no_process_before_the_watcher_sees_the_attempt(self):
        self.watcher.blind = True
        ended = self.stopped("does not see the attempt")
        self.assertTrue(ended.before_a_step)
        self.assertEqual(self.started(), [])

    def test_a_watcher_that_needs_two_ticks_to_see_it(self):
        self.watcher.blind = True
        real = tl.Watch.tick

        def tick(watch):
            real(watch)
            lines = tc.beats(self.top / "watch", watch.one.number).read_text()
            self.watcher.blind = lines.count("\n") < 3

        with mock.patch.object(tl.Watch, "tick", tick):
            self.assertEqual(self.launch()["status"], "the part is over")

    def test_no_attempt_without_a_watcher(self):
        self.watcher.stop.set()
        self.watcher.join()
        time.sleep(0.1)
        with (
            mock.patch.object(retry, "TOGETHER", 0.05),
            self.assertRaisesRegex(tl.LaunchStop, "watcher on Windows is awake"),
        ):
            self.launch()
        self.assertEqual(store.journal(self.root), ())

    def test_the_mains(self):
        self.mains = [False]
        with self.assertRaisesRegex(tl.LaunchStop, "mains power"):
            self.launch()
        self.assertEqual(store.journal(self.root), ())
        self.mains = [True, False]  # pulled out between the check and the step
        ended = self.stopped(retry.NO_MAINS)
        self.assertGreater(ended.elapsed, 0)
        self.assertTrue(ended.before_a_step)
        self.assertEqual(self.started(), [])
        one = store.journal(self.root)[0]
        found = retry.Evidence(
            attempt=1,
            started=one.started,
            ubuntu_boot=(one.boot, one.boot),
            windows_boot=BOOT,
            stop=retry.Stop(ended.time, ended.reasons, True),
            ticks=store.ticks(one.folder(self.root)),
            seen=[],
            events=[retry.WindowsEvent(retry.POWER_SOURCE, one.started - 1, False)],
            left_running=0,
        )
        self.assertEqual(retry.cause(found), retry.Cause.UNPLUGGED)

    def test_the_space_during_a_segment(self):
        self.bodies["measure"] = FOREVER.replace(
            "time.sleep(300)",
            '(root / "big").write_bytes(b"x" * 9000)\ntime.sleep(300)',
        )
        with mock.patch.object(limits, "STORED_BYTES", tl.SPARE_BYTES + 9000):
            self.stopped("no space is left")

    def test_the_space_after_the_last_write(self):
        self.bodies["measure"] = FINE + '(root / "big").write_bytes(b"x" * 9000)'
        with (
            mock.patch.object(limits, "STORED_BYTES", tl.SPARE_BYTES + 9000),
            mock.patch.object(tl, "TICK", 60.0),
        ):
            ended = self.stopped("no space is left")
        self.assertTrue((self.root / "measure/confirmed.json").exists())
        self.assertGreater(ended.stored_bytes, 9000)

    def test_an_interrupt_leaves_a_last_word_and_no_process(self):
        self.bodies["measure"] = FOREVER
        real = tl.Watch.check

        def check(watch):
            if (self.root / "child").exists():
                raise SystemExit("launcher received signal 15")
            return real(watch)

        with (
            mock.patch.object(tl.Watch, "check", check),
            self.assertRaises(SystemExit),
        ):
            self.launch()
        [one] = store.journal(self.root)
        ended = limits.read_end(self.root, one)
        self.assertEqual(ended.reasons, ("the launcher failed: SystemExit",))
        for number in sl.SIGNALS:  # nothing cut the recovery short
            self.assertIs(signal.getsignal(number), signal.SIG_IGN)
        child = int((self.root / "child").read_text())
        self.assertFalse(Path(f"/proc/{child}").exists())

    def test_a_process_that_cannot_be_proven_gone(self):
        with (
            mock.patch.object(tb, "left_behind", lambda _seconds: ["x.service"]),
            self.assertRaisesRegex(tl.LaunchStop, "may still be running"),
        ):
            self.launch()
        with self.assertRaises(limits.NotSettled):
            limits.within(self.root)

    def test_a_sleep_while_it_closes_counts(self):
        """The segment is confirmed, but its time is over."""

        def slept(_seconds):
            self.jumps = limits.plan.SEGMENT_SECONDS
            return []

        with mock.patch.object(tb, "left_behind", slept):
            ended = self.stopped("time is over")
        self.assertGreater(ended.elapsed, limits.plan.SEGMENT_SECONDS)

    # -- before and after --------------------------------------------------------------

    def test_every_check_before_a_segment(self):
        for name, value, reason in (
            ("no_upgrade_soon", lambda _now: False, "no automatic upgrade soon"),
            ("teacher_units", lambda: ["x.service"], "no teacher is running"),
        ):
            with (
                self.subTest(reason=reason),
                mock.patch.object(tl, name, value),
                self.assertRaisesRegex(tl.LaunchStop, f"^{reason}$"),
            ):
                self.launch()
        little = mock.Mock(memory_bytes=1 << 60)
        with (
            mock.patch.object(tb, "LIMITS", little),
            self.assertRaisesRegex(tl.LaunchStop, "^enough memory$"),
        ):
            self.launch()
        self.assertEqual(store.journal(self.root), ())

    def test_nothing_comes_next(self):
        with (
            mock.patch.object(
                tl.Step, "argv", lambda _s: [sys.executable, "-c", "1/0"]
            ),
            self.assertRaisesRegex(tl.LaunchStop, "nothing comes next"),
        ):
            self.launch()
        self.assertEqual(store.journal(self.root), ())

    def test_a_limit_is_asked_before_the_attempt_is_recorded(self):
        def refuse(*_, **__):
            raise limits.LimitStop("no")

        with (
            mock.patch.object(limits, "may_start", refuse),
            self.assertRaises(limits.LimitStop),
        ):
            self.launch()
        with (
            mock.patch.object(limits, "may_start", lambda *_, **__: tl.CLOSING),
            self.assertRaisesRegex(tl.LaunchStop, "time is over"),
        ):
            self.launch()
        self.assertEqual(store.journal(self.root), ())

    def test_k_is_told_with_the_answer_whether_it_fits(self):
        def refuse(_root, segment, **given):
            self.assertEqual((segment, given["prepared"]), ("main-1", 7.0))
            raise limits.LimitStop("no")

        with mock.patch.object(limits, "may_start", refuse):
            said = tl.outcome(self.config, 252, 7.0)
        self.assertEqual((said["seal"], said["fits"]), (252, False))
        with mock.patch.object(limits, "may_start", lambda *_, **__: 1.0):
            self.assertTrue(tl.outcome(self.config, 252, 7.0)["fits"])

    def test_the_end_of_a_part_asks_the_whole_history(self):
        def refuse(_root):
            raise limits.LimitStop("over")

        with (
            mock.patch.object(limits, "within", refuse),
            self.assertRaises(limits.LimitStop),
        ):
            tl.outcome(self.config, None, 7.0)

    def test_the_root_is_made_once(self):
        with self.assertRaisesRegex(tl.LaunchStop, "--first"):
            tl._folders(self.config, True)
        tl._folders(self.config, False)
        self.root.rename(self.top / "lost")
        with self.assertRaisesRegex(tl.LaunchStop, "--first"):
            tl._folders(self.config, False)
        self.root.mkdir()
        for first in (True, False):
            with self.assertRaisesRegex(tl.LaunchStop, "--first"):
                tl._folders(self.config, first)

    def test_the_step_belongs_to_the_launcher(self):
        step = tl.Step(self.path, "perform", "x", self.top, 5.0, "launcher.scope")
        with mock.patch.object(subprocess, "Popen") as popen:
            step.start()
        for handle in step._files:
            handle.close()
        argv = popen.call_args[0][0]
        for wanted in (
            "BindsTo=launcher.scope",
            "After=launcher.scope",
            f"MemoryMax={tb.SCOPE_BYTES}",
            "MemorySwapMax=0",
        ):
            self.assertIn(wanted, argv)

    # -- with nothing between the parts replaced ----------------------------------------

    def test_the_real_step_says_no(self):
        """The config names other pins: the process starts, refuses, and is read."""
        with (
            mock.patch.object(tl.Step, "argv", ARGV),
            self.assertRaisesRegex(tl.LaunchStop, "nothing comes next"),
        ):
            self.launch()
        [said] = (self.top / "logs").glob("next-*.e")
        self.assertIn("StepStop", said.read_text())

    def test_the_command_moves_inside_its_limits(self):
        """All of it, up to the checks: this folder has no watcher."""
        self.watcher.stop.set()
        self.watcher.join()
        for line in (self.top / "watch").iterdir():
            line.unlink()
        self.root.joinpath("journal").rmdir()
        self.root.rmdir()
        command = [sys.executable, "-m", "scripts.t1c_launch", "run", str(self.path)]
        for more, reason in ((["--first"], "the watcher on Windows"), ([], "awake")):
            done = subprocess.run([*command, *more], capture_output=True, text=True)
            with self.subTest(more=more):
                self.assertEqual(done.returncode, 1, done.stderr)
                self.assertIn("STOP: LaunchStop", done.stderr)
                self.assertIn(reason, done.stderr)
        self.assertEqual(store.journal(self.root), ())

    def test_a_whole_run_inside_its_limits(self):
        """The steps are bound to the scope of the launcher, which is not left behind."""
        code = INSIDE.format(step=STEP + FINE, chain=json.dumps(CHAIN))
        self.root.joinpath("journal").rmdir()
        self.root.rmdir()
        unit = f"lisjong-t1c-{os.getpid()}-launcher"
        command = ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
        command += [f"--unit={unit}", "-p", "MemorySwapMax=0"]
        command += ["-p", f"MemoryMax={tb.LIMITS.launcher_bytes}", "--"]
        command += [sys.executable, "-c", code, str(self.path)]
        done = subprocess.run(command, capture_output=True, text=True, timeout=100)
        self.assertEqual(done.returncode, 0, done.stderr)
        *_, last = done.stdout.splitlines()
        self.assertEqual(json.loads(last)["status"], "the part is over")
        attempts = store.journal(self.root)
        self.assertEqual([one.segment for one in attempts], list(CHAIN))
        limits.within(self.root)


class UpgradeTest(unittest.TestCase):
    def test_the_daily_upgrade(self):
        def answers(state, timer):
            def run(argv, **_):
                text = state if "show" in argv else timer
                return subprocess.CompletedProcess(argv, 0 if text else 1, text, "")

            return mock.patch.object(subprocess, "run", run)

        def at(hours):
            return json.dumps([{"next": (1_000_000 + hours * 3600) * 1e6}])

        for state, timer, expected in (
            ("inactive\n", at(9), True),
            ("inactive\n", at(8.99), False),
            ("active\n", at(20), False),
            ("", at(20), False),
            ("inactive\n", "", False),
            ("inactive\n", "[]", False),
            ("inactive\n", '[{"next": null}]', False),
        ):
            with self.subTest(state=state, timer=timer), answers(state, timer):
                self.assertIs(tl.no_upgrade_soon(1_000_000), expected)


if __name__ == "__main__":
    unittest.main()
