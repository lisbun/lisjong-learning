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

    def test_a_linked_source_reaches_the_run_as_a_link(self):
        """The reader of the raw logs refuses links, so nobody may resolve them first."""
        link = self.home / "link"
        link.symlink_to(self.home)
        args = tl.parse(
            ["run", str(self.home), *PINS, "--source", str(link), "--s2-result", "/r"]
        )
        self.assertEqual(args.source, link)
        self.assertIn(link, tl.units(args)[0].command)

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


class SizeTests(unittest.TestCase):
    """16 MiB for everything on the disk at the end, through the whole launch path."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.logs = self.tmp / "o/out", self.tmp / "evidence/t0-run"

    def go(self, size: int, evidence: str = "", **limits):
        """Units that leave `size` bytes in the output and `evidence` in the record."""

        def run_unit(unit, logs, origin):
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "x").write_bytes(b"x" * (size - 10))
            (logs / "y").write_bytes(b"y" * 10)
            return {"ok": True}, {"said": evidence}, None

        with (
            patch.object(sl, "run_unit", run_unit),
            patch.object(sl, "run_accepted", lambda out: {"ok": True}),
            patch.object(sl, "verify_accepted", lambda out, log: {"ok": True}),
            patch.object(tl, "preflight", return_value={"ok": True}),
            patch.object(tl, "identities", return_value={"ok": True}),
            patch.multiple(tl, **{"RECORD_BYTES": tl.RECORD_BYTES, **limits}),
        ):
            units = [sl.Unit(name, [], 60.0, 60) for name in ("run", "verify")]
            try:
                done = tl.launch(None, *units, self.out, self.logs)
            except sl.LaunchStop as error:
                done = str(error)
        saved = json.loads((self.logs / "launch.json").read_text())
        return done, saved, tl.used(self.out, self.logs)

    def test_the_room_for_the_record_is_kept(self):
        done, saved, size = self.go(tl.MAX_BYTES - tl.RECORD_BYTES)
        self.assertEqual(done, saved)
        self.assertEqual(saved["status"], "PASS")
        self.assertLessEqual(size, tl.MAX_BYTES)

    def test_one_byte_less_room_is_a_stop(self):
        done, saved, _ = self.go(tl.MAX_BYTES - tl.RECORD_BYTES + 1)
        self.assertEqual((done, saved["status"]), ("after", "STOP"))
        checks = saved["stages"]["after"]["checks"]
        self.assertIs(checks["output, logs and the last record fit"], False)

    def test_a_record_that_alone_exceeds_the_limit_is_no_pass(self):
        """The case of the review: everything fits until `launch.json` is written."""
        done, saved, size = self.go(tl.MAX_BYTES - 1, RECORD_BYTES=0)
        self.assertIs(saved["stages"]["after"]["checks"]["nothing stopped"], True)
        self.assertGreater(size, tl.MAX_BYTES)
        self.assertEqual((done, saved["status"]), ("final size", "STOP"))

    def test_a_record_beyond_its_room_is_no_pass(self):
        full = tl.MAX_BYTES - tl.RECORD_BYTES
        done, saved, _ = self.go(full, evidence="e" * tl.RECORD_BYTES)
        self.assertEqual((done, saved["status"]), ("final size", "STOP"))

    def test_a_stopped_arm_and_an_empty_output_are_no_pass(self):
        self.out.mkdir(parents=True)
        self.logs.mkdir(parents=True)
        with patch.object(tl, "identities", return_value={}):
            self.assertIn(False, tl.after(None, self.out, self.logs).values())
            (self.out / "x").write_text("x")
            self.assertNotIn(False, tl.after(None, self.out, self.logs).values())
            (self.out / "stopped.json").write_text("{}")
            self.assertIn(False, tl.after(None, self.out, self.logs).values())


@unittest.skipUnless(user_manager(), "no systemd user manager")
class UnitTests(unittest.TestCase):
    """The `launch` that `main` calls, with real units of stand-ins for both commands."""

    def go(self, code=RUN, argv=("completed", "10"), deadline=60.0, memory=sl.MEMORY):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out, logs, name = tmp / "o/out", tmp / "logs", f"t0test{uuid.uuid4().hex[:8]}"
        python = ["/usr/bin/python3", "-c"]
        run = sl.Unit(
            f"{name}-run", [*python, code, out, *argv], deadline, 120, memory=memory
        )
        verify = sl.Unit(f"{name}-verify", [*python, VERIFY, out, "yes"], 90.0, 120)
        with (
            patch.object(tl, "identities", return_value={"ok": True}),
            patch.object(tl, "preflight", return_value={"ok": True}),
        ):
            try:
                tl.launch(None, run, verify, out, logs)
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
        size = str(tl.MAX_BYTES - tl.RECORD_BYTES)
        self.assertEqual(self.go(argv=("completed", size)), ("STOP", "after"))

    def test_time_memory_and_left_processes_stop(self):
        hog = "b = bytearray(96 << 20)"
        self.assertEqual(self.go(TREE, (), deadline=4.0), ("STOP", "run"))
        self.assertEqual(self.go(hog, (), memory=48 << 20), ("STOP", "run"))


if __name__ == "__main__":
    unittest.main()
