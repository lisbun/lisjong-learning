"""T0 launcher: its two commands, its checks, and real units of small stand-ins.

The watch, the kill and the memory limit are tested in `scripts.test_s2_launch`. The unit
tests here need a systemd user manager and are skipped without one. Linux only.
"""

import json
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from scripts import s2_launch as sl
from scripts import t0_launch as tl
from scripts.test_s2_launch import RUN, TREE, VERIFY, user_manager

PINS = ["--learning-revision", "L", "--arena-revision", "A", "--lisjong-revision", "J"]


def parsed(command, home, *extra):
    if command != "rehearse":
        extra = ("--source", "/s", "--s2-result", "/r/result.json", *extra)
    return tl.parse([command, str(home), *PINS, *extra])


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_the_fixed_budget(self):
        self.assertEqual(sl.TOTAL, 1800)
        self.assertLess(tl.RUN_DEADLINE, tl.VERIFY_DEADLINE)
        self.assertLessEqual(tl.VERIFY_DEADLINE, sl.TOTAL - 100)
        self.assertEqual((sl.MEMORY, tl.MAX_BYTES), (2 << 30, 16 << 20))

    def test_the_commands_of_a_run(self):
        run, verify, out = tl.units(parsed("run", self.home))
        words = [str(w) for w in run.command]
        self.assertEqual(words[1:5], ["-B", "-m", "scripts.t0_restore", "run"])
        self.assertEqual(words[5:], ["/s", "/r/result.json", str(out), PINS[0], "L"])
        self.assertEqual(
            [str(w) for w in verify.command][4:],
            ["verify", "/s", "/r/result.json", str(out)],
        )
        self.assertEqual((run.memory, verify.memory), (sl.MEMORY, sl.MEMORY))
        for unit in (run, verify):
            fixed = {str(p) for p in unit.read_only}
            self.assertLessEqual(
                {
                    "/s",
                    "/r/result.json",
                    *(f"{self.home}/{n}" for n in ("arena", "venv")),
                },
                fixed,
            )
        self.assertIn(out, verify.read_only)
        self.assertNotIn(out, run.read_only)

    def test_a_rehearsal_never_names_a_real_input(self):
        run, verify, out = tl.units(parsed("rehearse", self.home))
        for unit in (run, verify):
            self.assertIn("scripts.t0_fixture", unit.command)
        self.assertEqual(out, self.home / "rehearsal/out")

    def test_the_measurement_needs_the_pinned_python(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            parsed("run", self.home, "--python", "3.14.6")
        self.assertEqual(parsed("rehearse", self.home, "--python", "3").python, "3")

    def test_the_check_has_the_inputs_of_the_run_and_no_output(self):
        args = parsed("run", self.home)
        run, _, out = tl.units(args)
        seen = []

        def called(command, **kw):
            seen.append([str(w) for w in command])
            return NS(returncode=0, stdout="", stderr="")

        with (
            patch.object(tl, "identities", return_value={}),
            patch.object(tl.subprocess, "run", called),
        ):
            checks = tl.preflight(args, run)
        self.assertIs(checks["inputs, config and environment"], True)
        self.assertEqual(
            seen[0][4:], ["check", "/s", "/r/result.json", "--learning-revision", "L"]
        )
        self.assertNotIn(str(out), seen[0])

    def test_output_and_logs_share_one_limit(self):
        out, logs = self.home / "o", self.home / "l"
        out.mkdir()
        logs.mkdir()
        (out / "x").write_bytes(b"x" * 60)
        (logs / "y").write_bytes(b"y" * 60)
        name = "output and logs within the limit"
        with patch.object(tl, "identities", return_value={}):
            for limit, good in ((120, True), (119, False)):
                with patch.object(tl, "MAX_BYTES", limit):
                    self.assertIs(tl.after(None, out, logs)[name], good)
            (out / "stopped.json").write_text("{}")
            self.assertIs(tl.after(None, out, logs)["nothing stopped"], False)


@unittest.skipUnless(user_manager(), "no systemd user manager")
class UnitTests(unittest.TestCase):
    """The whole `launch` as `main` calls it, around stand-ins for the two commands."""

    def go(self, code=RUN, argv=("completed", "10"), deadline=60.0, memory=sl.MEMORY):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out, logs, name = tmp / "o/out", tmp / "logs", f"t0test{uuid.uuid4().hex[:8]}"
        python = ["/usr/bin/python3", "-c"]
        run = sl.Unit(
            f"{name}-run", [*python, code, out, *argv], deadline, 120, memory=memory
        )
        verify = sl.Unit(f"{name}-verify", [*python, VERIFY, out, "yes"], 90.0, 120)
        with patch.object(tl, "identities", return_value={"ok": True}):
            try:
                sl.launch(
                    run,
                    verify,
                    out,
                    logs,
                    lambda: {"ok": True},
                    lambda: tl.after(None, out, logs),
                )
            except sl.LaunchStop:
                pass
        for unit in (run, verify):
            state = sl.properties(f"{unit.name}.service", "ActiveState")
            self.assertEqual(state["ActiveState"], "inactive")
        done = json.loads((logs / "launch.json").read_text())
        return done["status"], done["stage"].removeprefix(f"{name}-")

    def test_a_good_launch(self):
        self.assertEqual(self.go()[0], "PASS")

    def test_too_much_output_stops_at_the_end(self):
        size = str(tl.MAX_BYTES)
        self.assertEqual(self.go(argv=("completed", size)), ("STOP", "after"))

    def test_time_memory_and_left_processes_stop(self):
        hog = "b = bytearray(96 << 20)"
        self.assertEqual(self.go(TREE, (), deadline=4.0), ("STOP", "run"))
        self.assertEqual(self.go(hog, (), memory=48 << 20), ("STOP", "run"))


if __name__ == "__main__":
    unittest.main()
