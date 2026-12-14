"""Issue #25 S2 launcher: the real-time watch and whole launches of small stand-ins.

No game, model or real input is touched. The unit tests need a systemd user manager (the
real run needs it too) and are skipped without one. Linux only.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from scripts import s2_launch as sl


def fake(after=0.3, **skew):
    """Real clocks plus a jump that starts a moment later."""
    begin = time.monotonic()

    def now():
        sample = sl.clocks()
        if time.monotonic() - begin > after:
            for name, value in skew.items():
                sample[name] += value
        return sample

    return now


def fake_steps(*steps):
    """Real clocks whose UTC jumps by each (second, size) step."""
    begin = time.monotonic()

    def now():
        sample = sl.clocks()
        sample["epoch"] += sum(s for at, s in steps if time.monotonic() - begin > at)
        return sample

    return now


def broken_clock(after=0.3):
    begin = time.monotonic()

    def now():
        if time.monotonic() - begin > after:
            raise OSError("clock unavailable")
        return sl.clocks()

    return now


class WatchTests(unittest.TestCase):
    """The watch over a plain process: every doubt stops it and is never taken back."""

    def stops(
        self, reason, deadline=30.0, now=sl.clocks, stop="ok", sabotage=None, gone=None
    ):
        child = subprocess.Popen(["sleep", "60"], start_new_session=True)

        def end():
            child.kill()
            child.wait()
            return 0

        self.addCleanup(end)

        def broken():
            if stop == "stall":
                raise subprocess.TimeoutExpired("stop", sl.STOP_TIMEOUT)
            return 1

        watch = sl.RawWatch(
            deadline,
            end if stop == "ok" else broken,
            end,
            lambda: child.poll() is not None and (gone is None or gone()),
            origin=sl.clocks(),
            now=now,
            tick=0.1,
            settle=0.3,
        )
        if sabotage:
            sabotage(watch)
        limit = time.monotonic() + 12
        while child.poll() is None and time.monotonic() < limit:
            watch.check()
            time.sleep(0.05)
        self.assertIsNotNone(child.poll(), "the process was not reclaimed")
        record = watch.finish()
        self.assertRegex(record["stop_reason"], reason)
        self.assertTrue(record["gone"])
        self.assertFalse(sl.in_time(record, deadline))
        return [a["action"] for a in record["actions"]]

    def test_the_deadline_stops_and_a_failed_stop_becomes_a_kill(self):
        self.assertEqual(self.stops("raw deadline", 1.0), ["stop"])
        for stop in ("fail", "stall"):
            self.assertEqual(
                self.stops("raw deadline", 1.0, stop=stop), ["stop", "kill"]
            )

    def test_a_broken_watch_is_taken_over(self):
        def crash(watch):
            watch._tick = lambda: 1 / 0

        def die(watch):
            watch.done.set()

        def die_latched(watch):
            def tick():
                watch.latch("raw deadline")
                raise SystemExit  # ends only the thread, before any recovery

            watch._tick = tick

        def hang(watch):
            watch._tick = lambda: time.sleep(8)

        self.stops("watch error", sabotage=crash)
        self.stops("watch not running", sabotage=die)
        self.stops("raw deadline", sabotage=die_latched)
        self.stops("watch not running", sabotage=hang)

    def test_clock_doubts_stop(self):
        for reason, now, *values in (
            ("watch (error|not running)", broken_clock),
            # A pause of the VM.
            ("watch gap|watch not running", fake, {"raw": 20.0, "epoch": 20.0}),
            ("clock discontinuity", fake, {"epoch": 31.0}),
            ("clock discontinuity", fake, {"epoch": -31.0}),
            ("host or VM suspend", fake, {"boottime": 5.0}),
        ):
            with self.subTest(reason, values=values):
                self.stops(reason, now=now(**dict(*values)))
        # Each step is allowed, together they exceed 30 s + 5%.
        self.stops("clock discontinuity", now=fake_steps((0.3, 20.0), (0.8, 20.0)))

    def test_an_unreadable_unit_state_is_not_an_end(self):
        left = [3]

        def gone():
            if left[0] > 0:
                left[0] -= 1
                raise OSError("state unavailable")
            return True

        self.stops("raw deadline", 1.0, gone=gone)

    def quiet(self, deadline=30.0, *, origin=None, tick=0.1, wait=0.5, now=sl.clocks):
        watch = sl.RawWatch(
            deadline,
            lambda: 0,
            lambda: 0,
            lambda: True,
            origin=origin or sl.clocks(),
            now=now,
            tick=tick,
        )
        time.sleep(wait)
        return watch.finish()

    def test_only_a_complete_record_in_time_is_accepted(self):
        good = self.quiet()
        self.assertTrue(sl.in_time(good, 30.0))
        self.assertTrue(sl.in_time(self.quiet(now=fake(epoch=7.0), wait=1), 30.0))
        for change in (
            {"deadline": 31.0},
            {"stop_reason": "x"},
            {"error": "x"},
            {"gone": False},
            {"actions": [{"action": "stop"}]},
            {"ticks": 0},
            {"elapsed": None},
            {"elapsed": {**good["elapsed"], "raw": 30.0}, "ticks": 99},
            {"elapsed": {**good["elapsed"], "raw": 29.0}},  # too few ticks
            {"max_gap": 5.1},
        ):
            with self.subTest(change):
                self.assertFalse(sl.in_time({**good, **change}, 30.0))
        self.assertFalse(sl.in_time(None, 30.0))
        self.assertFalse(sl.in_time({}, 30.0))
        # An end after the deadline that no tick saw.
        late = self.quiet(0.2, tick=60)
        self.assertEqual(late["stop_reason"], "raw deadline (ended late)")

    def test_the_second_unit_inherits_the_time_already_spent(self):
        spent = {k: v - 29.8 for k, v in sl.clocks().items()}
        record = self.quiet(30.0, origin=spent)
        self.assertIn("raw deadline", record["stop_reason"])
        self.assertGreater(record["began"], 29)


def user_manager() -> bool:
    try:
        return sl.ctl("show", "-p", "Version").returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


TREE = """
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.makedirs(sys.argv[1], exist_ok=True)
open(sys.argv[1] + "/result.json", "w").write('{"status": "completed"}')
for _ in range(2):
    if os.fork() == 0:
        break
time.sleep(300)
"""
RUN = """
import json, pathlib, sys, time
out = pathlib.Path(sys.argv[1]); out.mkdir()
line = open("/proc/self/cgroup").read().strip().removeprefix("0::/")
peak = int(open(f"/sys/fs/cgroup/{line}/memory.peak").read())
time.sleep(1)
(out / "rows").write_bytes(b"x" * int(sys.argv[3]))
(out / "result.json").write_text(
    json.dumps({"status": sys.argv[2], "resources": {"cgroup_peak": peak}}))
"""
VERIFY = """
import hashlib, json, pathlib, sys, time
out = pathlib.Path(sys.argv[1])
digest = hashlib.sha256((out / "result.json").read_bytes()).hexdigest()
time.sleep(1)
print(json.dumps({"verified": sys.argv[2] == "yes", "result_sha256": digest}))
"""


@unittest.skipUnless(user_manager(), "no systemd user manager")
class UnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.logs = self.tmp / "o/out", self.tmp / "logs"
        self.name = f"s2test{uuid.uuid4().hex[:10]}"

    def unit(self, name, code, *argv, deadline=60.0, memory=sl.MEMORY, **kw):
        return sl.Unit(
            f"{self.name}-{name}",
            ["/usr/bin/python3", "-c", code, *argv],
            deadline,
            120,
            memory=memory,
            **kw,
        )

    def nothing_left(self, name):
        shown = sl.properties(f"{self.name}-{name}.service", "ActiveState,MainPID")
        self.assertEqual(shown["ActiveState"], "inactive")
        self.assertEqual(
            subprocess.run(["pgrep", "-f", str(self.tmp)], capture_output=True).stdout,
            b"",
        )

    def launch(self, run=None, verify=None, preflight=None, after=None):
        run = run or self.unit("run", RUN, self.out, "completed", "10")
        verify = verify or self.unit("verify", VERIFY, self.out, "yes")
        ok = {"ok": True}
        return sl.launch(
            run,
            verify,
            self.out,
            self.logs,
            lambda: preflight or ok,
            lambda: after or ok,
        )

    def stopped(self, stage, **kw) -> dict:
        with self.assertRaises(sl.LaunchStop):
            self.launch(**kw)
        saved = json.loads((self.logs / "launch.json").read_text())
        self.assertEqual(saved["status"], "STOP")
        self.assertTrue(saved["stage"].endswith(stage), saved["stage"])
        started = {k.removeprefix(f"{self.name}-") for k in saved["stages"]}
        if stage in ("run", "run result"):
            self.assertNotIn("verify", started)
        if stage == "preflight":
            self.assertEqual(started, {"preflight"})
        return saved

    def failed(self, saved, stage) -> set:
        checks = saved["stages"][f"{self.name}-{stage}"]["checks"]
        return {name for name, ok in checks.items() if ok is not True}

    def test_a_complete_launch_passes_once(self):
        done = self.launch()
        self.assertEqual(done["status"], "PASS")
        for name in ("run", "verify"):
            stage = done["stages"][f"{self.name}-{name}"]
            self.assertGreater(sl.peak(stage["evidence"]["slice"]["after"]), 0)
            self.nothing_left(name)
        spent = done["stages"][f"{self.name}-verify"]["evidence"]["watch"]["began"]
        self.assertGreater(spent, 1)  # the verification inherits the run's time
        self.assertEqual(
            set(done["stages"]["after"]["evidence"]["files"]), {"rows", "result.json"}
        )
        with self.assertRaises(FileExistsError):  # the same launch never starts again
            self.launch()

    def test_nothing_starts_after_a_failed_preflight(self):
        self.stopped("preflight", preflight={"worker": False})
        self.assertFalse(self.out.exists())
        self.logs = self.tmp / "logs2"
        self.out.mkdir(parents=True)
        self.stopped("preflight")  # an output that already exists

    def test_verification_needs_an_accepted_run(self):
        for n, (run, stage) in enumerate(
            (
                (self.unit("run", "import sys; sys.exit(3)"), "run"),
                (self.unit("run", "import time; time.sleep(1)"), "run result"),
                (self.unit("run", RUN, self.out, "stopped", "10"), "run result"),
            )
        ):
            with self.subTest(stage=stage, n=n):
                self.logs = self.tmp / f"logs-{n}"
                self.stopped(stage, run=run)
                self.nothing_left("run")

    def test_output_size_counts_the_whole_directory(self):
        with patch.object(sl, "MAX_OUTPUT_BYTES", 100):
            saved = self.stopped(
                "run result", run=self.unit("run", RUN, self.out, "completed", "60")
            )
        self.assertEqual(self.failed(saved, "run result"), {"output within the limit"})

    def test_a_failed_verification_or_a_late_change_stops(self):
        for n, (kw, stage) in enumerate(
            (
                (
                    {"verify": self.unit("verify", VERIFY, self.out, "no")},
                    "verify result",
                ),
                ({"verify": self.unit("verify", "raise SystemExit(1)")}, "verify"),
                ({"after": {"worker": False}}, "after"),
            )
        ):
            with self.subTest(stage):
                self.logs, self.out = self.tmp / f"logs{n}", self.tmp / f"o/out{n}"
                verify = kw.pop("verify", None)
                if verify is not None and len(verify.command) > 3:
                    command = [*verify.command[:3], self.out, *verify.command[4:]]
                    verify = replace(verify, command=command)
                self.stopped(stage, verify=verify, **kw)

    def test_the_real_time_deadline_reclaims_a_stubborn_tree(self):
        run = self.unit("run", TREE, self.out, deadline=4.0)
        saved = self.stopped("run", run=run)
        watch = saved["stages"][run.name]["evidence"]["watch"]
        self.assertEqual(watch["stop_reason"], "raw deadline")
        self.assertLess(watch["latched_raw"], 5)
        self.assertLess(watch["elapsed"]["raw"], 4 + 13)  # ten seconds of grace
        # A result that exists anyway is not accepted.
        self.assertTrue((self.out / "result.json").is_file())
        self.nothing_left("run")

    def test_a_stage_without_time_left_is_never_started(self):
        late = self.unit("run", RUN, self.out, "completed", "10", deadline=0.0)
        saved = self.stopped("run", run=late)
        evidence = saved["stages"][late.name]["evidence"]
        self.assertEqual(
            evidence["watch"]["stop_reason"], "no time left before the start"
        )
        self.assertNotIn("systemd_run", evidence)
        self.assertFalse(self.out.exists())
        self.nothing_left("run")
        # The verification shares the origin: here the run has used its time up.
        self.logs = self.tmp / "logs2"
        late = self.unit("verify", VERIFY, self.out, "yes", deadline=1.0)
        saved = self.stopped("verify", verify=late)
        evidence = saved["stages"][late.name]["evidence"]
        self.assertGreater(evidence["raw_before_start"], 1)
        self.assertNotIn("systemd_run", evidence)
        self.assertFalse((self.logs / f"{late.name}.out").exists())
        self.nothing_left("verify")

    def test_one_budget_covers_both_stages(self):
        verify = self.unit("verify", "import time; time.sleep(60)", deadline=6.0)
        saved = self.stopped("verify", verify=verify)
        watch = saved["stages"][verify.name]["evidence"]["watch"]
        self.assertEqual(watch["stop_reason"], "raw deadline")
        self.assertLess(watch["elapsed"]["raw"] - watch["began"], 6)
        self.nothing_left("verify")

    def test_a_stop_that_fails_becomes_a_kill(self):
        self.logs.mkdir()
        unit = self.unit("run", TREE, self.out, deadline=2.0)
        checks, e, _ = sl.run_unit(unit, self.logs, sl.clocks(), fault="stop")
        actions = e["watch"]["actions"]
        self.assertEqual([a["action"] for a in actions], ["stop", "kill"])
        self.assertTrue(actions[1]["gone"])
        self.assertFalse(checks["watch healthy and in time"])
        self.assertTrue(checks["every process is gone"])
        self.nothing_left("run")

    def test_memory_limits_are_those_of_the_whole_unit(self):
        code = "import time; time.sleep(.5); b = bytearray(96 << 20); time.sleep(60)"
        saved = self.stopped("run", run=self.unit("run", code, memory=48 << 20))
        failed = self.failed(saved, "run")
        self.assertIn("memory.events max/oom/oom_kill are 0", failed)
        self.assertIn("service exited 0", failed)
        self.assertNotIn("service limits were live", failed)
        self.nothing_left("run")

    def test_a_signal_to_the_launcher_reclaims_the_unit(self):
        self.logs.mkdir()
        old = {n: signal.getsignal(n) for n in sl.SIGNALS}
        self.addCleanup(lambda: [signal.signal(n, h) for n, h in old.items()])

        def interrupted(number, _frame):
            raise SystemExit(f"signal {number}")

        signal.signal(signal.SIGHUP, interrupted)

        def send(cgroup):
            if cgroup.exists() and (self.out / "result.json").exists():
                os.kill(os.getpid(), signal.SIGHUP)

        unit = self.unit("run", TREE, self.out)
        checks, e, caught = sl.run_unit(unit, self.logs, sl.clocks(), sampled=send)
        self.assertIsInstance(caught, SystemExit)
        self.assertEqual(e["watch"]["stop_reason"], "launcher error")
        self.assertFalse(checks["launcher undisturbed"])
        self.assertTrue(checks["every process is gone"])
        self.nothing_left("run")

    def test_inputs_are_read_only_and_there_is_no_network(self):
        (self.tmp / "in").mkdir()
        code = """
import socket, sys
try:
    open(sys.argv[1] + "/x", "w")
except OSError:
    assert [n for _, n in socket.if_nameindex()] == ["lo"]
    sys.exit(0)
sys.exit(4)
"""
        self.logs.mkdir()
        unit = self.unit("run", code, self.tmp / "in", read_only=[self.tmp / "in"])
        _, e, _ = sl.run_unit(unit, self.logs, sl.clocks())
        self.assertEqual(e["systemd_run"]["exit"], 0)


class BudgetTests(unittest.TestCase):
    """The end of a launch, with stand-ins for both units and a clock that can jump."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.logs = self.tmp / "o/out", self.tmp / "evidence/rehearse"
        self.jump = 0.0
        real = sl.clocks

        def clocks():
            if self.jump is None:
                raise OSError("clock unavailable")
            sample = real()
            return {**sample, "raw": sample["raw"] + self.jump}

        def run_unit(unit, logs, origin):
            self.out.mkdir(parents=True, exist_ok=True)
            return {"ok": True}, {"slice": {"after": {"memory.peak": "1"}}}, None

        for name, stand_in in (
            ("clocks", clocks),
            ("run_unit", run_unit),
            ("run_accepted", lambda out: {"ok": True}),
            ("verify_accepted", lambda out, log: {"ok": True}),
        ):
            self.enterContext(patch.object(sl, name, stand_in))

    def unit(self, name):
        return sl.Unit(name, [], 60.0, 60)

    def launch(self, during_after=0.0):
        def after():
            self.jump = during_after
            return {"ok": True}

        first = lambda: {"ok": True}  # noqa: E731
        units = self.unit("run"), self.unit("verify")
        return sl.launch(*units, self.out, self.logs, first, after)

    def again(self):
        """Forget the last launch, for the next subtest."""
        self.jump = 0.0
        shutil.rmtree(self.logs)
        shutil.rmtree(self.out)

    def saved(self):
        return json.loads((self.logs / "launch.json").read_text())

    def test_time_spent_by_the_last_checks_counts(self):
        for jump in (1800.0, 1801.0, None, -5.0):  # None: the clock cannot be read
            with self.subTest(jump):
                with self.assertRaisesRegex(sl.LaunchStop, "budget"):
                    self.launch(jump)
                saved = self.saved()
                self.assertEqual((saved["status"], saved["stage"]), ("STOP", "budget"))
                self.assertTrue(saved["stages"]["after"]["checks"]["ok"])
                if jump and jump > 0:
                    self.assertGreaterEqual(saved["raw_seconds"], jump)
                self.again()

    def test_an_end_just_inside_the_budget_passes(self):
        done = self.launch(1795.0)
        self.assertEqual(done["status"], "PASS")
        self.assertEqual(self.saved(), done)
        self.assertTrue(1795 <= done["raw_seconds"] < 1800)

    def test_time_spent_by_writing_the_record_counts(self):
        real = sl.save
        for jump in (1800.0, None):
            with self.subTest(jump):

                def slow(*args, jump=jump):
                    real(*args)
                    self.jump = jump

                with (
                    patch.object(sl, "save", slow),
                    self.assertRaisesRegex(sl.LaunchStop, "record"),
                ):
                    self.launch()
                saved = self.saved()
                self.assertEqual((saved["status"], saved["stage"]), ("STOP", "record"))
                self.again()

    def test_the_exit_code_follows_the_final_time(self):
        words = ["rehearse", str(self.tmp), "--learning-revision", "L"]
        words += ["--worker-sha256", "W", "--launcher-sha256", "X"]

        for jump, code in ((1801.0, 1), (0.0, 0)):
            calls = []

            def identities(*args, jump=jump, calls=calls):
                calls.append(1)
                self.jump = jump if len(calls) == 2 else 0.0  # 2: after the units
                return {"ok": True}

            with (
                self.subTest(jump),
                patch.object(sl, "identities", identities),
                patch.object(sl, "on_mains", lambda: True),
                patch.object(
                    sl,
                    "units",
                    lambda args: (self.unit("run"), self.unit("verify"), self.out),
                ),
                patch.object(sl.signal, "signal"),
                patch("builtins.print") as said,
            ):
                self.assertEqual(sl.main(words), code)
                self.assertEqual(len(calls), 2)
                text = "".join(map(str, said.call_args_list))
                self.assertEqual("PASS" in text, code == 0)
            self.again()


class CommandTests(unittest.TestCase):
    def test_the_fixed_budget(self):
        self.assertEqual(
            (sl.RUN_DEADLINE, sl.VERIFY_DEADLINE, sl.TOTAL), (1500, 1770, 1800)
        )
        self.assertEqual((sl.MEMORY, sl.MAX_OUTPUT_BYTES), (2 << 30, 128 << 20))
        # The stop itself may take the grace and a kill, still inside the total.
        self.assertGreaterEqual(sl.TOTAL - sl.VERIFY_DEADLINE, sl.STOP_TIMEOUT + 10)

    def test_the_two_commands_carry_every_identity(self):
        args = NS(
            command="run",
            home=Path("/h"),
            source=Path("/s"),
            old=Path("/o"),
            worker_sha256="W",
            learning_revision="L",
            config_sha256="C",
        )
        run, verify, out = sl.units(args)
        first, second = ([*map(str, u.command)] for u in (run, verify))
        self.assertEqual(out, Path("/h/out/s2"))
        self.assertEqual(
            first[4:9], ["run", "/s", "/o", "/o/semantic-bc-19/model.c2.txt", str(out)]
        )
        self.assertEqual(second[4:6], ["verify", str(out)])
        for words, names in (
            (
                first,
                {
                    "--worker-sha256": "W",
                    "--old-worker": "/h/old-worker/lisjong-learning",
                },
            ),
            (second, {}),
        ):
            names = {**names, "--learning-revision": "L", "--config-sha256": "C"}
            for name, value in names.items():
                self.assertEqual(words[words.index(name) + 1], value)
        for path in ("/s", "/o", "/h/learning", "/h/arena", "/h/lisjong", "/h/venv"):
            self.assertIn(Path(path), run.read_only)
        self.assertIn(out, verify.read_only)
        self.assertNotIn(out, run.read_only)
        self.assertEqual((run.deadline, verify.deadline), (1500, 1770))

    def test_mains_power_must_be_reported(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sl, "POWER", Path(tmp)):
            self.assertFalse(sl.on_mains())
            for name, kind, online in (("B", "Battery", "1"), ("A", "Mains", "0")):
                (Path(tmp) / name).mkdir()
                (Path(tmp) / name / "type").write_text(kind)
                (Path(tmp) / name / "online").write_text(online)
                self.assertFalse(sl.on_mains())
            (Path(tmp) / "A/online").write_text("1\n")
            self.assertTrue(sl.on_mains())

    def home(self, tmp) -> Path:
        home = Path(tmp)
        for name in ("learning/target/release", "arena", "lisjong", "venv/bin"):
            (home / name).mkdir(parents=True)
        (home / "learning/target/release/lisjong-learning").write_bytes(b"w")
        (home / "venv/bin/python").symlink_to(sys.executable)
        return home

    def test_a_check_uses_the_arguments_of_the_run_and_creates_nothing(self):
        words = ["/h", "--source", "/s", "--old", "/o", "--config-sha256", "C"]
        words += ["--learning-revision", "L", "--worker-sha256", "W"]
        words += ["--launcher-sha256", "X"]
        for code, others, started, expected in (
            (0, True, False, 0),
            (1, True, False, 1),
            (0, False, False, 1),
            (0, True, True, 1),
        ):
            seen = []

            def fake_run(command, **kw):
                seen.append(command)
                return NS(returncode=code, stderr="")

            with (
                self.subTest(code=code, others=others, started=started),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(sl, "identities", lambda *a: {"x": others}),
                patch.object(sl, "on_mains", lambda: True),
                patch.object(sl.subprocess, "run", fake_run),
                patch.object(sl.signal, "signal"),
                patch.object(sl, "launch") as launch,
                patch("builtins.print"),
            ):
                if started:
                    (Path(tmp) / "evidence/run").mkdir(parents=True)
                before = list(Path(tmp).rglob("*"))
                self.assertEqual(sl.main(["check", tmp, *words[1:]]), expected)
                self.assertEqual(list(Path(tmp).rglob("*")), before)
                launch.assert_not_called()
                (command,) = seen
                at = command.index("check")
                self.assertEqual(
                    command[at : at + 5],
                    ["check", "/s", "/o", "/o/semantic-bc-19/model.c2.txt", "--worker"],
                )
                self.assertNotIn(str(Path(tmp).resolve() / "out/s2"), command)
                self.assertEqual(command[command.index("--config-sha256") + 1], "C")

    def test_another_identity_stops_before_any_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = self.home(tmp)
            done = subprocess.run(
                [sys.executable, "-B", "-m", "scripts.s2_launch", "rehearse", tmp]
                + ["--learning-revision", "x", "--worker-sha256", "x"]
                + ["--launcher-sha256", "x"],
                capture_output=True,
                text=True,
                cwd=Path(sl.__file__).parents[1],
            )
            self.assertEqual(done.returncode, 1, done.stderr)
            saved = json.loads((home / "evidence/rehearse/launch.json").read_text())
            self.assertEqual(list(saved["stages"]), ["preflight"])
            checks = saved["stages"]["preflight"]["checks"]
            for name in ("this launcher", "worker", "Learning revision"):
                self.assertFalse(checks[name])


if __name__ == "__main__":
    unittest.main()
