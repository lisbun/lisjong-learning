"""T1 stage B: the launcher with real scopes of systemd and tiny commands.

Needs a systemd user manager, and the tests of the Arena checkout on PYTHONPATH.
PYTHONPATH=<arena>/tests python -m unittest scripts.test_t1b_launch
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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
    "learn": {"decisions": {"turn": 5, "response": 1}, "frozen": "f" * 64},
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
            (self.logs / "learn.out").read_text().split(), [str(7936 << 20), "0"]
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

    def test_only_the_later_steps_get_what_learn_froze(self):
        found = self.commands()
        for command in found.values():
            command[-1] += "\nprint(sys.argv[1:])"
        self.launch(found)
        for step in tl.STEPS:
            words = ["--frozen-pin", "f" * 64] if step in ("select", "verify") else []
            text = (self.logs / f"{step}.out").read_text().strip()
            self.assertEqual(text, str(words), step)

    def test_too_much_output_ends_a_running_step(self):
        body = f"open({str(self.out / 'big')!r}, 'wb').write(bytes(3 << 20))\n"
        body += "time.sleep(300)"
        small = tp.Limits(output_bytes=(3 << 20) + 1000)
        with self.assertRaisesRegex(tl.LaunchStop, "check"):
            self.launch(self.commands("check", body), LIMITS=small)
        watch = self.saved()["steps"]["check"]["watch"]
        self.assertEqual(watch["stop_reason"], "too much output")

    def test_the_last_byte_counts(self):
        """One byte is left before the last record: the record itself is too much."""
        sizes = iter(range(100))

        def stored(out, logs):
            next(sizes)
            whole = (logs / "launch.json").exists()
            return tl.LIMITS.output_bytes + (1 if whole else -tl.LIMITS.record_bytes)

        with self.assertRaisesRegex(tl.LaunchStop, "record"):
            self.launch(self.commands(), stored=stored)
        self.assertEqual(self.saved()["status"], "STOP")

    def test_one_byte_too_much_after_a_step_stops(self):
        room = tl.LIMITS.output_bytes - tl.LIMITS.record_bytes
        with self.assertRaisesRegex(tl.LaunchStop, "too much output after check"):
            self.launch(self.commands(), stored=lambda *_: room + 1)

    def test_a_size_that_cannot_be_read_stops(self):
        with self.assertRaisesRegex(tl.LaunchStop, "too much output"):
            self.launch(self.commands(), stored=lambda *_: None)

    def test_the_time_of_the_last_collection_counts(self):
        real = sl.spent
        late = []

        def collected():
            late.append(1)
            return []

        def spent(origin):
            return tl.DEADLINE if len(late) == len(tl.STEPS) else real(origin)

        with patch.object(sl, "spent", spent):
            with self.assertRaisesRegex(tl.LaunchStop, "over after verify"):
                self.launch(self.commands(), left_behind=collected)
        self.assertEqual(self.saved()["status"], "STOP")

    def test_the_time_of_the_last_record_counts(self):
        real = sl.spent

        def spent(origin):
            if (self.logs / "launch.json").exists():
                return tl.LIMITS.seconds
            return real(origin)

        with patch.object(sl, "spent", spent):
            with self.assertRaisesRegex(tl.LaunchStop, "record"):
                self.launch(self.commands())
        self.assertEqual(self.saved()["status"], "STOP")

    def _during(self, act, call: int):
        """`stored` that does `act` in its n-th look after the last step."""
        looks = []

        def stored(out, logs):
            if (logs / "launch.json").exists():
                looks.append(self.saved()["status"])
                if len(looks) == call:
                    act()
            return 1000

        return stored, looks

    def test_time_that_passes_during_the_last_looks_counts(self):
        real, late = sl.spent, []

        def spent(origin):
            return tl.LIMITS.seconds + 1 if late else real(origin)

        for call in (1, 2, 3):
            late.clear()
            self.logs = self.home / f"evidence/time-{call}"
            shutil.rmtree(self.out, ignore_errors=True)
            stored, looks = self._during(lambda: late.append(1), call)
            with self.subTest(call=call), patch.object(sl, "spent", spent):
                with self.assertRaisesRegex(tl.LaunchStop, "time is over"):
                    self.launch(self.commands(), stored=stored)
                self.assertEqual(self.saved()["status"], "STOP")
                # Until its end nothing on the disk called it a success.
                self.assertEqual(looks, ["UNCONFIRMED"] * call)

    def test_an_interrupt_during_the_last_looks_leaves_no_success(self):
        def interrupt():
            raise KeyboardInterrupt

        for call in (1, 2, 3):
            self.logs = self.home / f"evidence/interrupt-{call}"
            shutil.rmtree(self.out, ignore_errors=True)
            stored, _ = self._during(interrupt, call)
            with self.subTest(call=call), self.assertRaises(KeyboardInterrupt):
                self.launch(self.commands(), stored=stored)
            self.assertEqual(self.saved()["status"], "STOP")
            self.assertEqual([p.name for p in self.logs.glob("*.unconfirmed")], [])

    def test_a_record_that_cannot_be_published_is_no_success(self):
        real = os.replace

        def only_the_first(source, target):
            if Path(target).exists():
                raise OSError("no")
            real(source, target)

        with patch.object(os, "replace", only_the_first), self.assertRaises(OSError):
            self.launch(self.commands())
        self.assertEqual(self.saved()["status"], "UNCONFIRMED")

    def test_a_look_at_the_size_can_use_up_the_time_of_the_last_step(self):
        real, late = sl.spent, []

        def stored(out, _logs):
            if (out / "step-verify.json").exists():
                late.append(1)
            return 1000

        def spent(origin):
            return tl.DEADLINE if late else real(origin)

        with patch.object(sl, "spent", spent):
            with self.assertRaisesRegex(tl.LaunchStop, "over after verify"):
                self.launch(self.commands(), stored=stored)
        self.assertEqual(self.saved()["status"], "STOP")

    def test_the_final_record_itself_has_to_fit(self):
        """Room for the first record but not for the bytes of the one that says PASS."""

        def stored(_out, logs):
            whole = (logs / "launch.json").exists()
            return tl.LIMITS.output_bytes - (100 if whole else tl.LIMITS.record_bytes)

        with self.assertRaisesRegex(tl.LaunchStop, "record: too much output"):
            self.launch(self.commands(), stored=stored)
        self.assertEqual(self.saved()["status"], "STOP")

    def test_a_step_ends_with_its_launcher(self):
        owner = f"t1b-test-owner-{os.getpid()}"
        limits = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={owner}"]
        first = subprocess.Popen([*limits, "sleep", "60"])
        self.addCleanup(first.wait)
        self.addCleanup(first.kill)
        self._until(lambda: self._active(f"{owner}.scope"))
        step = f"t1b-test-step-{os.getpid()}"
        command = tl.scope_command(step, 60, ["sleep", "60"], f"{owner}.scope")
        second = subprocess.Popen(command)
        self.addCleanup(second.wait)
        self.addCleanup(second.kill)
        self._until(lambda: self._active(f"{step}.scope"))
        first.kill()
        self._until(lambda: second.poll() is not None)

    @staticmethod
    def _active(unit) -> bool:
        return sl.ctl("is-active", unit).stdout.strip() == "active"

    def _until(self, done, seconds=15.0):
        limit = time.monotonic() + seconds
        while not done():
            self.assertLess(time.monotonic(), limit)
            time.sleep(0.1)

    def test_launcher_step_and_four_teachers_fit_together(self):
        """All real groups at the same time, with Arena's fake bot in its real sandbox."""
        text = subprocess.run(
            [sys.executable, "-B", "-m", "scripts.test_t1b_launch", "launcher"],
            capture_output=True,
            text=True,
            check=True,
            timeout=90,
        ).stdout
        found = json.loads(text)
        self.assertEqual(len({g for g, _, _ in found}), 6)
        self.assertEqual([swap for _, _, swap in found], ["0"] * 6)
        sizes = [int(size) for _, size, _ in found]
        self.assertEqual(sizes, [256 << 20, 7936 << 20, *[1 << 30] * 4])
        self.assertEqual(sum(sizes), 12 << 30)

    def test_the_run_wants_the_seat_that_passed_with_the_same_pins(self):
        pins = {f"{n}_pin": f"p-{n}" for n in tl.PINS}
        args = SimpleNamespace(home=self.home, **pins)
        self.assertFalse(tl.seat_passed(args))
        record = {
            "identities": {n: f"p-{n}" for n in tl.PINS},
            "target": tp.SEAT_TARGET,
            "left_out": 1,
        }
        path = self.home / "evidence/t1b-seat/launch.json"
        path.parent.mkdir(parents=True)

        def saved(status="PASS", stage="done", **changes):
            steps = {tl.SEAT: {"record": record | changes}}
            path.write_text(
                json.dumps({"status": status, "stage": stage, "steps": steps})
            )
            return tl.seat_passed(args)

        self.assertTrue(saved())
        self.assertFalse(saved(status="STOP"))
        self.assertFalse(saved(status="UNCONFIRMED"))
        self.assertFalse(saved(target="0" * 64))
        self.assertFalse(saved(left_out=0))
        for name in tl.PINS:
            changed = record["identities"] | {name: "other"}
            with self.subTest(name):
                self.assertFalse(saved(identities=changed))
        path.write_text("{}")
        self.assertFalse(tl.seat_passed(args))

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
        self.assertIsNone(parsed.frozen_pin)
        self.assertIsNone(parsed.target)
        seat = tl.parse([tl.SEAT, *words[1:], "--target", "F"])
        self.assertEqual(seat.out, seat.home / "out/t1b-seat")
        [(name, command)] = tl.commands(seat).items()
        parsed = tr.parser().parse_args([str(x) for x in command[4:]])
        self.assertEqual((name, parsed.step), (tl.SEAT, tr.SEAT))
        self.assertEqual((parsed.target, parsed.out), (seat.target, seat.out))
        whole = tl.LIMITS.launcher_bytes + tl.SCOPE_BYTES + 4 * tl.TEACHER_BYTES
        self.assertEqual(whole, 12 << 30)


def _limits(process="self") -> list:
    group = Path(f"/proc/{process}/cgroup").read_text().strip().removeprefix("0::")
    names = ("memory.max", "memory.swap.max")
    return [group, *(sl.read(f"/sys/fs/cgroup{group}/{n}") for n in names)]


def _as_launcher() -> None:
    """Move into the real scope of a launcher, then start one real step."""
    if tl.INSIDE not in os.environ:
        module = ["-m", "scripts.t1b_launch"]
        with patch.object(os, "execvpe") as call:
            tl.move_inside([])
        name, command, environment = call.call_args.args
        at = command.index("-m")
        assert command[at : at + 2] == module
        command[at:] = ["-m", "scripts.test_t1b_launch", "launcher"]
        os.execvpe(name, command, environment)
    assert tl.confined()
    step = [sys.executable, "-B", "-m", "scripts.test_t1b_launch", "step"]
    unit = f"t1b-test-{os.getpid()}"
    command = tl.scope_command(unit, 60, step, tl.own_scope())
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
    print(json.dumps([_limits(), *json.loads(done.stdout)]))


def _as_step() -> None:
    from dataclasses import replace

    from lisjong_arena.miai_teacher.sandbox import SandboxedBot, own_scope
    from test_miai_teacher_sandbox import fake_bot

    with tempfile.TemporaryDirectory() as folder:
        bot = fake_bot(os.path.realpath(folder), "normal")
        limits = replace(bot.limits, memory_bytes=tl.TEACHER_BYTES)
        bots = [
            SandboxedBot(replace(bot, limits=limits), n, own_scope()) for n in range(4)
        ]
        with bots[0], bots[1], bots[2], bots[3]:
            found = [_limits()]
            for running in bots:
                shown = sl.properties(running._unit, "ControlGroup")["ControlGroup"]
                names = ("memory.max", "memory.swap.max")
                found.append(
                    [shown, *(sl.read(f"/sys/fs/cgroup{shown}/{n}") for n in names)]
                )
        print(json.dumps(found))


if __name__ == "__main__":
    if sys.argv[1:] == ["launcher"]:
        _as_launcher()
    elif sys.argv[1:] == ["step"]:
        _as_step()
    else:
        unittest.main()
