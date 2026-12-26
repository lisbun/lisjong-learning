"""T1 stage B: the launcher with real scopes of systemd and tiny commands.

Needs a systemd user manager. python -m unittest scripts.test_t1b_launch
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import s2_launch as sl
from scripts import t1b_launch as tl
from scripts import t1b_plan as tp

RECORDS = {
    "restore": {"turns": 7, "choices": 9},
    "ask-first": {"seconds": 10.0, "asked": 5},
    "ask-rest": {"seconds": 10.0, "asked": 5},
    "learn": {"decisions": {"turn": 5, "response": 1}},
}


class LaunchTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.logs = self.home / "evidence/x"
        self.out = self.home / "out"
        self.args = SimpleNamespace(command="run", home=self.home, out=self.out)
        (self.home / "learning").mkdir()

    def commands(self, broken=None, body="pass"):
        """Every step leaves its record; `broken` runs `body` first."""
        found = {}
        for step in tl.STEPS:
            record = json.dumps(RECORDS.get(step, {}))
            code = (
                f"import os, sys, time\nos.makedirs({str(self.out)!r}, exist_ok=True)\n"
            )
            code += body + "\n" if step == broken else ""
            code += (
                f"open({str(self.out / f'step-{step}.json')!r}, 'x').write({record!r})"
            )
            found[step] = [sys.executable, "-c", code]
        return found

    def launch(self, commands, **patches):
        with (
            patch.object(tl, "commands", lambda _: commands),
            patch.object(tl, "preflight", lambda _: {"fine": True}),
            patch.object(sl, "on_mains", lambda: True),
        ):
            for name, value in patches.items():
                patcher = patch.object(tl, name, value)
                patcher.start()
                self.addCleanup(patcher.stop)
            return tl.launch(self.args, self.logs)

    def saved(self):
        return json.loads((self.logs / "launch.json").read_bytes())

    def test_the_steps_run_in_order_inside_the_limits(self):
        body = (
            "group = open('/proc/self/cgroup').read().strip().removeprefix('0::')\n"
            "for name in ('memory.max', 'memory.swap.max'):\n"
            "    print(open(f'/sys/fs/cgroup{group}/{name}').read().strip())"
        )
        done = self.launch(self.commands("learn", body))
        self.assertEqual(done["status"], "PASS")
        self.assertEqual(list(self.saved()["steps"]), sorted(tl.STEPS))
        self.assertEqual(
            (self.logs / "learn.out").read_text().split(), [str(8 << 30), "0"]
        )
        with self.assertRaises(FileExistsError):  # a launch happens once
            self.launch(self.commands())

    def test_the_first_failure_ends_it(self):
        with self.assertRaisesRegex(tl.LaunchStop, "restore"):
            self.launch(self.commands("restore", "sys.exit(3)"))
        saved = self.saved()
        self.assertEqual((saved["status"], saved["stage"]), ("STOP", "restore"))
        self.assertEqual(saved["steps"]["restore"]["exit"], 3)
        self.assertFalse((self.out / "step-ask-first.json").exists())

    def test_the_deadline_kills_every_process_of_the_step(self):
        mark = f"t1b-launch-test-{os.getpid()}"
        body = (
            "import signal, subprocess\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)', {mark!r}])\n"
            "time.sleep(300)"
        )
        with self.assertRaisesRegex(tl.LaunchStop, "check"):
            self.launch(self.commands("check", body), DEADLINE=3.0)
        watch = self.saved()["steps"]["check"]["watch"]
        self.assertEqual(watch["stop_reason"], "raw deadline")
        self.assertTrue(watch["gone"])
        left = subprocess.run(
            ["pgrep", "-f", mark], capture_output=True, text=True, check=False
        )
        self.assertEqual(left.stdout, "")

    def test_too_much_memory_ends_the_step(self):
        body = "x = bytearray(200 << 20)\nx[::4096] = b'1' * len(x[::4096])"
        with self.assertRaisesRegex(tl.LaunchStop, "check"):
            self.launch(self.commands("check", body), SCOPE_BYTES=100 << 20)

    def test_a_step_without_time_does_not_start(self):
        slow = tp.Limits(seconds=1.0)
        with self.assertRaisesRegex(tl.LaunchStop, "no time for ask-rest"):
            self.launch(self.commands(), LIMITS=slow)
        self.assertFalse((self.out / "step-ask-rest.json").exists())

    def test_the_commands_of_the_run(self):
        words = "run H --source S --s2-result R --t0-records T --bot B".split()
        for pin in tl.PINS:
            words += [f"--{pin}-pin", f"p-{pin}"]
        args = tl.parse(words)
        found = tl.commands(args)
        self.assertEqual(tuple(found), tl.STEPS)
        from scripts import t1b_run as tr

        self.assertEqual(tl.STEPS, tr.STEPS)
        parsed = tr.parser().parse_args([str(x) for x in found["select"][4:]])
        self.assertEqual((parsed.step, parsed.worker_pin), ("select", "p-worker"))
        self.assertEqual(parsed.bot, args.bot)
        self.assertEqual(tl.SCOPE_BYTES + 4 * tl.TEACHER_BYTES, 12 << 30)


if __name__ == "__main__":
    unittest.main()
