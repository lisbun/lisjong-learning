"""Issue #29 S3 launcher: whole launches of a small stand-in for the Arena module.

The stand-in is found through the working directory, so the real command lines are used.
No game, model, seed or ledger is touched. The watch itself is tested in `test_s2_launch`.
The launches need a systemd user manager and are skipped without one. Linux only.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts import s2_launch
from scripts import s3_launch as sl

STAND_IN = """
import hashlib, json, os, sys, time
from pathlib import Path

words = sys.argv[1:]
option = lambda name: words[words.index(name) + 1]
command, act = words[0], Path("act").read_text()
judgement = {"selection": "synthetic"}
time.sleep(0.7)  # long enough for the launcher to read the live limits
if command == "plan":
    print(json.dumps({"plan_digest": "D"}))
elif command == "verify":
    files = {
        p.name: {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in Path(option("--output")).iterdir()
    }
    if act == "swap":  # another output with the same judgement
        files["starts.jsonl"]["sha256"] = "0" * 64
    said = {"files": files, "judgement": judgement}
    if act == "verify":
        said["judgement"] = {"selection": "other"}
    said |= {"plan_digest": "D", "result_digest": "E" if act == "digest" else "R"}
    print(json.dumps(said))
else:
    out = Path(option("--output"))
    if act == "hang":
        child = os.fork()
        (out.parent / ("child" if child == 0 else "parent")).write_text("started")
        time.sleep(60)
    if act == "memory":
        held = b"x" * (3 << 30)
    out.mkdir()
    result = {
        "metrics": {"judgement": judgement},
        "mode": "production" if command == "run" else "rehearsal",
        "plan_digest": "other" if act == "plan" else "D",
        "result_digest": "R",
    }
    if act == "stop":
        (out / "stopped.json").write_text("{}")
        sys.exit(2)
    (out / "result.json").write_text(json.dumps(result))
    (out / "starts.jsonl").write_text("synthetic")
    if act == "large":
        with open(out / "starts.jsonl", "wb") as handle:
            handle.truncate((256 << 20) + 1)
    if act == "dirty":
        (out.parent / "moved").write_text("x")
"""


def systemd() -> bool:
    try:
        done = subprocess.run(
            ["systemd-run", "--user", "--wait", "-q", "true"],
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


class LaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not systemd():
            raise unittest.SkipTest("no systemd user manager")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve() / "home"
        package = self.home / "src/lisjong-arena/lisjong_arena"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "learning_one_player_v2.py").write_text(STAND_IN)
        (self.home / "src/lisjong-learning").mkdir()
        (self.home / "venv/bin").mkdir(parents=True)
        (self.home / "venv/bin/python").symlink_to(os.path.realpath(sys.executable))
        for name in ("worker", "wheel", "m2", "r2", "m0", "r0", "ledger"):
            (self.home / name).write_text(name)
        (self.home / "models").mkdir()
        self.copy = Path(tmp.name).resolve() / "copy"
        self.label = f"t{uuid.uuid4().hex[:8]}"
        for target, value in (
            ("identities", lambda args: {"ok": not (self.home / "out/moved").exists()}),
            ("on_mains", lambda: True),
        ):
            patcher = patch.object(sl, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def words(self, command, act="pass", **more):
        (self.home / "src/lisjong-arena/act").write_text(act)
        flags = {"worker": self.home / "worker", "wheel": self.home / "wheel"}
        flags |= {"collect": self.copy, "arena-revision": "A", "learning-revision": "L"}
        flags |= {"launcher-sha256": "X", "worker-sha256": "W", "wheel-sha256": "H"}
        if command == "rehearse":
            flags |= {"models": self.home / "models", "label": self.label, "starts": 2}
        else:
            for flag, name in (
                ("m2-model", "m2"),
                ("m2-result", "r2"),
                ("m0-model", "m0"),
                ("m0-result", "r0"),
                ("ledger", "ledger"),
            ):
                flags[flag] = self.home / name
            flags["allocation-identity"] = "I"
        flags |= {k.replace("_", "-"): v for k, v in more.items()}
        pairs = [x for k, v in flags.items() for x in (f"--{k}", str(v))]
        return [command, str(self.home), *pairs]

    def launch(self, command, act="pass", **more):
        with patch.object(sl.signal, "signal"), patch("builtins.print"):
            return sl.main(self.words(command, act, **more))

    def saved(self, name=None):
        path = self.home / "evidence" / (name or f"rehearse-{self.label}")
        return json.loads((path / "launch.json").read_text())

    def failed(self, saved):
        checks = saved["stages"][saved["stage"]]["checks"]
        return {name for name, good in checks.items() if good is not True}

    def test_a_rehearsal_runs_verifies_and_copies_once(self):
        self.assertEqual(self.launch("rehearse"), 0)
        saved = self.saved()
        self.assertEqual((saved["status"], saved["stage"]), ("PASS", "budget"))
        original = self.home / "out" / f"rehearse-{self.label}/result.json"
        self.assertEqual(sl.files(self.copy / "output"), sl.files(original.parent))
        done = subprocess.run(
            ["sha256sum", "-c", "--strict", "SHA256SUMS"],
            cwd=self.copy,
            capture_output=True,
            text=True,
        )
        self.assertEqual((done.returncode, done.stdout.count("OK")), (0, 2))
        self.assertEqual(self.places(), {"copy"})
        limits = saved["stages"][f"ll29-rehearse-{self.label}"]["evidence"]["live"]
        self.assertEqual(limits["memory.max"], str(2 << 30))
        self.assertEqual(limits["memory.swap.max"], "0")
        with self.assertRaises(FileExistsError):  # the evidence directory is the latch
            self.launch("rehearse")

    def test_the_deadline_kills_every_process_and_publishes_nothing(self):
        began = time.monotonic()
        self.assertEqual(self.launch("rehearse", "hang", run_deadline=4), 1)
        self.assertLess(time.monotonic() - began, 30)
        saved = self.saved()
        unit = saved["stages"][f"ll29-rehearse-{self.label}"]
        self.assertEqual(unit["evidence"]["watch"]["stop_reason"], "raw deadline")
        self.assertTrue(unit["checks"]["every process is gone"])
        self.assertTrue((self.home / "out/child").exists())
        self.assertFalse(self.copy.exists())
        self.assertNotIn("collect", saved["stages"])

    def places(self):
        """What lies at the collection: the copy, a partial one or a withdrawn one."""
        return {p.name for p in self.copy.parent.glob("copy*")}

    def stopped(self, stage, reason, **more):
        self.assertEqual(self.launch("rehearse", **more), 1)
        saved = self.saved()
        self.assertEqual((saved["status"], saved["stage"]), ("STOP", stage))
        self.assertIn(reason, self.failed(saved))
        return saved

    def unharmed(self):
        """The original output and the evidence stay after any STOP."""
        out = self.home / "out" / f"rehearse-{self.label}"
        self.assertEqual(
            {p.name for p in out.iterdir()}, {"result.json", "starts.jsonl"}
        )

    def test_a_stalled_copy_is_killed_at_the_deadline(self):
        def stall(*_):
            subprocess.run(["sleep", "77"])

        budget = replace(sl.REHEARSAL, collect=12.0)
        began = time.monotonic()
        with (
            patch.object(sl, "REHEARSAL", budget),
            patch.object(sl.shutil, "copytree", stall),
        ):
            saved = self.stopped("collect", "stage healthy and in time")
        self.assertLess(time.monotonic() - began, 30)
        watch = saved["stages"]["collect"]["evidence"]["watch"]
        self.assertEqual(watch["stop_reason"], "raw deadline")
        self.assertTrue(watch["gone"])  # with the process that it had started
        self.assertEqual(self.places(), {"copy.partial"})
        self.unharmed()

    def test_a_stalled_preflight_starts_nothing(self):
        budget = replace(sl.REHEARSAL, preflight=2.0)
        with (
            patch.object(sl, "REHEARSAL", budget),
            patch.object(sl, "identities", lambda args: time.sleep(60)),
        ):
            saved = self.stopped("preflight", "stage healthy and in time")
        self.assertEqual(list(saved["stages"]), ["preflight"])
        self.assertFalse((self.home / "out").exists())

    def test_a_failed_or_wrong_copy_is_not_published(self):
        real = sl.shutil.copytree

        def fails(source, target):
            real(source, target)
            raise OSError("disk full")

        def wrong(source, target):
            real(source, target)
            (target / "starts.jsonl").write_text("synthetiC")

        for copytree, reason in (
            (fails, "finished"),
            (wrong, "the copy is what was verified"),
        ):
            self.label = f"t{uuid.uuid4().hex[:8]}"
            self.copy = self.copy.parent / self.label / "copy"
            self.copy.parent.mkdir()
            with self.subTest(reason), patch.object(sl.shutil, "copytree", copytree):
                self.stopped("collect", reason)
                self.assertEqual(self.places(), {"copy.partial"})
                self.unharmed()

    def test_an_output_changed_after_its_verification_is_not_published(self):
        def changes(args):
            output = self.home / "out" / f"rehearse-{self.label}/result.json"
            if output.exists():  # the second call; the judgement stays the same
                output.write_text(output.read_text() + " ")
            return {"ok": True}

        with patch.object(sl, "identities", changes):
            self.stopped("collect", "the original is what was verified")
        self.assertEqual(self.places(), {"copy.partial"})

    def test_a_late_end_withdraws_the_published_copy(self):
        real = sl.spent
        evidence = self.home / "evidence"
        for stage, late in (
            ("budget", self.copy.exists),
            ("record", lambda: any(evidence.glob(f"*{self.label}/launch.json"))),
        ):
            self.label = f"t{uuid.uuid4().hex[:8]}"

            def spent(origin, late=late):
                return 3_600.0 if late() else real(origin)

            with self.subTest(stage), patch.object(sl, "spent", spent):
                self.assertEqual(self.launch("rehearse"), 1)
                saved = self.saved()
                self.assertEqual((saved["status"], saved["stage"]), ("STOP", stage))
                self.assertEqual(saved["copy"], "withdrawn")
                self.assertEqual(self.places(), {"copy.STOP"})
                self.unharmed()
            (self.copy.parent / "copy.STOP").rename(self.home / self.label)

    def test_an_earlier_partial_or_withdrawn_copy_blocks_the_start(self):
        for name in ("copy", "copy.partial", "copy.STOP"):
            self.label = f"t{uuid.uuid4().hex[:8]}"
            (self.copy.parent / name).mkdir()
            with self.subTest(name):
                self.stopped("preflight", "collection is new")
            (self.copy.parent / name).rmdir()

    def test_memory_over_the_limit_stops(self):
        self.assertEqual(self.launch("rehearse", "memory"), 1)
        self.assertIn("memory.events max/oom/oom_kill are 0", self.failed(self.saved()))
        self.assertFalse(self.copy.exists())

    def test_a_refused_unaccepted_or_unverified_output_is_not_copied(self):
        for act, reason in (
            ("stop", "service exited 0"),
            ("large", "output within the limit"),
            ("verify", "verified this result"),
            ("digest", "verified this result"),
            ("swap", "verified these files"),
            ("dirty", "ok"),
        ):
            with self.subTest(act):
                self.label = f"t{uuid.uuid4().hex[:8]}"
                self.assertEqual(self.launch("rehearse", act), 1)
                self.assertIn(reason, self.failed(self.saved()))
                self.assertEqual(self.places(), set())

    def test_a_run_needs_the_approved_plan_before_and_after(self):
        for number, (act, plan, reason) in enumerate(
            (
                ("pass", "other", "the approved plan"),
                ("plan", "D", "result of the approved plan"),
            )
        ):
            with self.subTest(reason), self.renamed(number):
                self.assertEqual(self.launch("run", act, plan_digest=plan), 1)
                saved = self.saved(f"run-{number}")
                self.assertEqual(self.failed(saved), {reason})
        with self.renamed(2):
            self.assertEqual(self.launch("run", plan_digest="D"), 0)

    def renamed(self, number):
        """Unique unit names: a user manager may be shared with a real run."""
        units = sl.units

        def made(args, budget):
            run, verify, _, _ = units(args, budget)
            out = self.home / f"out/run-{number}"
            run, verify = (
                replace(
                    unit,
                    name=f"{self.label}-{number}{tail}",
                    command=[*unit.command[:-1], out],
                    read_only=[],
                )
                for unit, tail in ((run, ""), (verify, "-verify"))
            )
            return run, verify, out, self.home / f"evidence/run-{number}"

        return patch.object(sl, "units", made)


class CommandTests(unittest.TestCase):
    def args(self, command="run"):
        words = [command, "/h", "--worker", "/w", "--wheel", "/x", "--collect", "/c"]
        for name in ("arena-revision", "learning-revision", "launcher-sha256"):
            words += [f"--{name}", name]
        words += ["--worker-sha256", "W", "--wheel-sha256", "H"]
        if command == "rehearse":
            words += ["--models", "/m", "--label", "r1", "--starts", "8"]
            return words
        for name in ("m2-model", "m2-result", "m0-model", "m0-result", "ledger"):
            words += [f"--{name}", f"/{name}"]
        words += ["--allocation-identity", "I"]
        return [*words, "--plan-digest", "D"] if command == "run" else words

    def test_the_fixed_budgets(self):
        self.assertEqual(sl.PRODUCTION, sl.Budget(300, 12_600, 14_100, 14_340, 14_400))
        self.assertEqual(sl.REHEARSAL, sl.Budget(300, 3_000, 3_300, 3_540, 3_600))
        self.assertEqual((sl.MEMORY, sl.MAX_OUTPUT_BYTES), (2 << 30, 256 << 20))
        for budget in (sl.PRODUCTION, sl.REHEARSAL):
            # The stop itself may take the grace and a kill, still inside the total.
            ends = (budget.run, budget.verify, budget.collect, budget.total)
            spare = min(b - a for a, b in zip(ends, ends[1:], strict=False))
            self.assertGreaterEqual(spare, s2_launch.STOP_TIMEOUT + 10)

    def test_the_run_and_its_plan_take_the_same_inputs(self):
        args = sl.parse(self.args())
        run, verify, out, logs = sl.units(args, sl.PRODUCTION)
        first = [*map(str, run.command)]
        self.assertEqual(first[1:5], ["-B", "-m", sl.MODULE, "run"])
        self.assertEqual(first[-2:], ["--output", str(out)])
        plan = [*map(str, sl.arena(args, "plan"))]
        approved = ["--plan-digest", "D"]  # Arena checks it before it plays
        self.assertEqual([*plan[:4], "run", *plan[5:], *approved], first[:-2])
        for name, value in (
            ("--learning-root", "/h/src/lisjong-learning"),
            ("--workers", "4"),
            ("--m2-model", "/m2-model"),
            ("--m0-model", "/m0-model"),
            ("--ledger", "/ledger"),
            ("--allocation-identity", "I"),
        ):
            self.assertEqual(first[first.index(name) + 1], value)
        self.assertEqual(
            [*map(str, verify.command)][4:], ["verify", "--output", str(out)]
        )
        for path in ("/h/src", "/h/venv", "/w", "/x", "/m2-model", "/ledger"):
            self.assertIn(Path(path), run.read_only)
        self.assertNotIn(out, run.read_only)
        self.assertIn(out, verify.read_only)
        self.assertEqual((run.deadline, verify.deadline), (12_600, 14_100))
        self.assertEqual(logs, Path("/h/evidence/run"))

    def test_a_rehearsal_cannot_extend_its_deadline_or_take_production_inputs(self):
        words = self.args("rehearse")
        self.assertEqual(sl.parse(words).run_deadline, 3_000)
        for more in (
            ["--run-deadline", "3001"],
            ["--run-deadline", "0"],
            ["--ledger", "/l"],
            ["--label", "a/b"],
        ):
            with self.subTest(more), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    sl.parse([*words, *more])

    def test_a_check_plays_and_creates_nothing(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sl, "identities", lambda args: {"ok": True}),
            patch.object(sl, "on_mains", lambda: True),
            patch.object(sl, "planned_digest", lambda args: "D"),
            patch.object(sl, "launch") as launch,
            patch("builtins.print"),
        ):
            words = self.args("check")
            words[1] = tmp
            words[words.index("--collect") + 1] = f"{tmp}/copy"
            self.assertEqual(sl.main(words), 0)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            (Path(tmp) / "evidence/run").mkdir(parents=True)
            self.assertEqual(sl.main(words), 1)  # the one start was used
            launch.assert_not_called()

    def test_every_identity_is_compared(self):
        args = sl.parse(self.args())
        with (
            patch.object(sl, "digest", lambda path: f"sha of {Path(path).name}"),
            patch.object(sl, "git", lambda root, *argv: root.name),
            patch.object(sl.subprocess, "run") as run,
        ):
            run.return_value.stdout = "Python 3.13.0\n"
            checks = sl.identities(args)
        self.assertEqual(len(checks), 9)
        self.assertFalse(any(checks.values()))


if __name__ == "__main__":
    unittest.main()
