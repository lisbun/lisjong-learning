"""Python host with the real Rust worker process. Synthetic games only; no matches or seeds.

Build first: `cargo build --locked` (or set LISJONG_LEARNING_WORKER to a built binary).
Fault cases use small real Python processes that break the protocol on purpose.
"""

import os
import re
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from lisjong.policy_contract import (
    DecisionTraceRecorder,
    RiichiState,
    Seat,
    execute_policy,
    execute_policy_with_trace,
)

from adapters import host, synthetic
from adapters.discard_policy import C0, C2, V1, V2, Route, _route
from adapters.games import prepare_games
from adapters.test_discard import MODEL, context
from adapters.worker import (
    MAX_POLISH,
    MAX_RISE,
    MIN_CREEP,
    POLISH,
    RESOLUTION,
    TOLERANCE,
    ScoreProcess,
    WorkerError,
    WorkerPolicy,
    fit_model,
    parse_fit_record,
    parse_polish_record,
)

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(
    os.environ.get("LISJONG_LEARNING_WORKER")
    or ROOT / "target" / "debug" / f"lisjong-learning{'.exe' * (os.name == 'nt')}"
)
WORKER = (str(BINARY),)
REQUEST = re.compile(rb"D1 \d+ \d+(,\d+)* \d+(,\d+)+\n")
FAKE = r"""
import sys, time
mode, out, inp = sys.argv[1], sys.stdout.buffer, sys.stdin.buffer
def say(b):
    out.write(b); out.flush()
if sys.argv[2] == "fit":
    time.sleep(30) if mode == "hang" else inp.read()
    while mode == "spin":
        pass
    if mode == "alloc":
        b = bytearray(1 << 29)
    # Reached only if no limit stopped the child: a valid model, so fit would succeed.
    open(sys.argv[3], "w").write("discard-linear-v1 0 0 0 0 0 0 0 0\n")
    sys.exit(0)
inp.readline()
if mode == "no_ready":
    say(b"READY2\n"); time.sleep(30)
say(b"READY1\n")
while line := inp.readline():
    if mode == "hang":
        time.sleep(30)
    if mode == "exit":
        sys.exit(0)
    if mode == "oversize":
        say(b"S1 9 " + b"9" * 9000 + b"\n")
    reply = {
        "garbage": b"S1 9 8:2\n",
        "wrong_choice": b"S1 8 8:2 9:22 16:0 54:0 68:12\n",
        "nan": b"S1 9 8:2 9:nan 16:0 54:0 68:12\n",
    }.get(mode, b"S1 9 8:2 9:22 16:0 54:0 68:12\n")
    say(reply * (2 if mode == "extra" else 1))
if mode == "ignore_eof":
    time.sleep(30)
sys.exit(3 if mode == "nonzero" else 0)
"""


def fake(mode: str) -> tuple[str, ...]:
    return (sys.executable, "-I", "-c", FAKE, mode)


def setUpModule():
    if not BINARY.is_file():
        raise RuntimeError("build the worker first: cargo build --locked")


class Parent:
    """Host-supplied parent. Records calls; never consulted on model routes."""

    def __init__(self, error: Exception | None = None):
        self.calls, self.error = 0, error

    def choose_action(self, decision):
        self.calls += 1
        if self.error:
            raise self.error
        return decision.legal_actions[0]


def assert_no_children(test: unittest.TestCase) -> None:
    """POSIX: nothing running or left unreaped by the host."""
    if os.name != "nt":
        with test.assertRaises(ChildProcessError):
            os.waitpid(-1, os.WNOHANG)


def partition():
    return prepare_games(synthetic.games(10), 2, synthetic.replay)


def validation_decisions(part):
    for summary in part.summaries:
        if summary.split == "validation":
            for seat in Seat:
                for d, *_ in synthetic.decisions(summary.game.game_id, seat):
                    yield d


class RealWorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fit(self, rows, name="model"):
        return fit_model(WORKER, rows, self.dir / name, timeout=30)

    def test_train_save_reload_score_explain_and_delegate(self):
        part = partition()
        rows = [e.row for e in part.train]
        model = self.fit(rows)
        self.assertEqual((self.dir / "model").read_bytes(), model)
        self.assertEqual(self.fit(rows, "again"), model)  # same bytes, same binary
        self.assertNotEqual(model, MODEL)
        with self.assertRaises(FileExistsError):
            self.fit(rows[:1])
        self.assertEqual((self.dir / "model").read_bytes(), model)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["again", "model"])

        digest = sha256(model).hexdigest()
        decisions = list(validation_decisions(part))
        results = []
        for _ in range(2):  # two independent loads of the saved artifact
            parent = Parent()
            policy = WorkerPolicy(parent, model, digest, WORKER, timeout=5, record=True)
            with policy:
                sink = DecisionTraceRecorder()
                chosen = [execute_policy_with_trace(policy, d, sink) for d in decisions]
            self.assertEqual(policy.process.returncode, 0)
            traces = sink.snapshot()
            routes = [t.analysis.route for t in traces]
            self.assertEqual(parent.calls, sum(r is not Route.MODEL for r in routes))
            self.assertEqual(set(routes), set(Route) - {Route.MIXED})
            for d, action, trace in zip(decisions, chosen, traces, strict=True):
                logits = dict(trace.analysis.logits)
                if trace.analysis.route is Route.MODEL:
                    self.assertEqual(set(logits), set(d.legal_actions))
                    self.assertEqual(max(logits.values()), logits[action])
                else:
                    self.assertEqual((logits, action), ({}, d.legal_actions[0]))
            sent = policy.process.sent
            self.assertEqual(sent[0], model)
            self.assertEqual(len(sent) - 1, routes.count(Route.MODEL))
            self.assertTrue(all(REQUEST.fullmatch(s) for s in sent[1:]))
            results.append((chosen, [t.analysis for t in traces]))
        self.assertEqual(results[0], results[1])

    def test_known_weights_give_the_same_logits_as_the_rust_fixture(self):
        d = context()
        red, nine, east, plain, drawn = d.legal_actions
        with WorkerPolicy(
            Parent(), MODEL, sha256(MODEL).hexdigest(), WORKER, timeout=5
        ) as policy:
            choice = policy.choose_action_with_analysis(d)
        self.assertIs(choice.action, drawn)
        self.assertEqual(
            choice.analysis.logits,
            ((plain, 2), (drawn, 22), (nine, 0), (east, 0), (red, 12)),
        )

    def test_host_interface_compares_with_the_parent_and_reports_usage(self):
        self.assertEqual(host.INTERFACE_VERSION, "lisjong-learning-host-v1")
        d = context()
        red, nine, east, plain, drawn = d.legal_actions
        parent, summary = Parent(), host.DecisionSummary()
        with host.WorkerPolicy(
            parent,
            MODEL,
            sha256(MODEL).hexdigest(),
            WORKER,
            timeout=5,
            compare_parent=True,
        ) as policy:
            self.assertIs(execute_policy_with_trace(policy, d, summary), drawn)
            forced = replace(d, legal_actions=(red,))
            self.assertIs(execute_policy_with_trace(policy, forced, summary), red)
            self.assertIsNone(policy.usage)
        self.assertEqual(policy.process.returncode, 0)
        self.assertEqual(parent.calls, 2)
        document = summary.document()
        self.assertEqual(document["schema"], host.SUMMARY_SCHEMA)
        self.assertEqual(
            [document[k] for k in ("decisions", "model_decisions", "parent_compared")],
            [2, 1, 1],
        )
        self.assertEqual(document["parent_disagreements"], 1)  # parent took red
        self.assertEqual(set(policy.usage), {"cpu_seconds", "peak_rss_bytes"})
        assert_no_children(self)

    def test_request_depends_only_on_own_hand_draw_and_legal_actions(self):
        hand = [
            synthetic.tile(k)
            for k in (0, 0, 4, 5, 6, 9, 10, 18, 19, 20, 27, 31, 31, 33)
        ]
        actions = synthetic.discards(Seat(2), hand, hand[-1])
        a = synthetic.context(Seat(2), hand, hand[-1], actions)
        b = synthetic.context(Seat(2), hand, hand[-1], actions, opponent_score=1000)
        b = replace(
            b,
            input=replace(
                b.input,
                round=replace(b.input.round, honba=3, dora_indicators=()),
            ),
        )
        self.assertNotEqual(a, b)
        with WorkerPolicy(
            Parent(), MODEL, sha256(MODEL).hexdigest(), WORKER, timeout=5, record=True
        ) as policy:
            first = policy.choose_action_with_analysis(a)
            second = policy.choose_action_with_analysis(b)
        self.assertEqual(first, second)
        _, req_a, req_b = policy.process.sent
        self.assertEqual(req_a, req_b)
        self.assertTrue(REQUEST.fullmatch(req_a))

    def test_bad_digest_or_framing_is_rejected_before_spawning(self):
        missing = (str(ROOT / "no-such-worker"),)  # spawning it would raise OSError
        for model, digest in (
            (MODEL, "0" * 64),
            (MODEL.strip(), sha256(MODEL.strip()).hexdigest()),
            (MODEL * 2, sha256(MODEL * 2).hexdigest()),
        ):
            with self.assertRaises(ValueError):
                WorkerPolicy(Parent(), model, digest, missing, timeout=5)

    def test_label_or_malformed_request_stops_the_real_worker(self):
        for bad in (
            b"T1 9 D1 4 4,27 9,54\n",
            b"D1 4 4,27 9\n",
            b"D1 " + b"9" * 1100 + b"\n",
        ):
            proc = ScoreProcess(WORKER, timeout=5)
            proc.write(MODEL)
            proc.flush()
            self.assertEqual(proc.readline(16), b"READY1\n")
            proc.write(bad)
            proc.flush()
            with self.assertRaises(WorkerError):
                proc.readline(8192)
            self.assertIsNotNone(proc.returncode)
            with self.assertRaises(WorkerError):
                proc.write(b"D1 4 4,27 9,54\n")

    def test_crash_between_decisions_aborts_without_fallback(self):
        parent = Parent()
        d = context()
        policy = WorkerPolicy(
            parent, MODEL, sha256(MODEL).hexdigest(), WORKER, timeout=5
        )
        policy.choose_action(d)
        policy.process._proc.kill()
        policy.process._proc.wait()
        with self.assertRaises(WorkerError):
            policy.choose_action(d)
        with self.assertRaises(WorkerError):  # never reused
            policy.choose_action(d)
        self.assertEqual(parent.calls, 0)
        self.assertIsNotNone(policy.process.returncode)
        assert_no_children(self)

    def test_exceptions_kill_and_reap(self):
        with self.assertRaises(KeyError):
            with WorkerPolicy(
                Parent(), MODEL, sha256(MODEL).hexdigest(), WORKER, timeout=5
            ) as policy:
                raise KeyError("host failure")
        self.assertIsNotNone(policy.process.returncode)
        parent = Parent(error=LookupError("parent failure"))
        policy = WorkerPolicy(
            parent, MODEL, sha256(MODEL).hexdigest(), WORKER, timeout=5
        )
        riichi = context(riichi=RiichiState.DECLARED)
        self.assertEqual(_route(riichi), Route.RIICHI)
        with self.assertRaises(LookupError):
            execute_policy(policy, riichi)
        self.assertIsNotNone(policy.process.returncode)
        with self.assertRaises(WorkerError):
            policy.choose_action(context())
        assert_no_children(self)

    def test_fit_rejects_invalid_rows_without_output(self):
        for rows in (
            [b"T1 9 D1 4 4,27 8,54\n"],
            [b"T1 54 D1 4 4,27 9,54\n"] * 2 + [b"T1 8 D1 4 4\n"],
        ):
            with self.assertRaises(WorkerError):
                self.fit(rows)
            self.assertEqual(list(self.dir.iterdir()), [])
        with self.assertRaises(ValueError):
            self.fit([b"D1 4 4,27 9,54\n"])

    def test_batch_fits_report_and_nest_with_zero_semantic_columns(self):
        # Issue #19: C0 reads v1 rows; C2 with all-zero columns must reproduce C0.
        v1_rows = [e.row for e in partition().train]

        def zero(row):
            label, request = row[3:-1].split(b" ", 1)
            fields = request.split(b" ")
            ids = sorted(int(v) for v in fields[3].split(b","))
            legal = b",".join(b"%d" % i for i in ids)
            columns = b" ".join(b"%d:" % i + b",".join([b"0"] * 11) for i in ids)
            body = b" ".join([b"D3", fields[1], fields[2], legal, columns])
            return b"T3 " + label + b" " + body + b"\n"

        c2_rows = [zero(r) for r in v1_rows]
        stats0, stats2 = {}, {}
        c0 = fit_model(
            WORKER, v1_rows, self.dir / "c0", timeout=30, version=C0, stats=stats0
        )
        c2 = fit_model(
            WORKER, c2_rows, self.dir / "c2", timeout=30, version=C2, stats=stats2
        )
        self.assertTrue(c0.startswith(b"discard-batch-local-v1 "))
        self.assertTrue(c2.endswith(b" 0" * 11 + b"\n"))
        for stats in (stats0, stats2):
            self.assertEqual(
                set(stats), {"iterations", "backtracks", "objective", "max_gradient"}
            )
            self.assertLessEqual(stats["max_gradient"], 1e-9)
            self.assertGreater(stats["iterations"], 0)
        self.assertAlmostEqual(stats0["objective"], stats2["objective"], delta=1e-12)
        for rows, version in ((c2_rows, C0), (v1_rows, C2)):
            with self.assertRaises(ValueError):
                fit_model(WORKER, rows, self.dir / "x", timeout=30, version=version)
        self.assertFalse((self.dir / "x").exists())
        with self.assertRaises(FileExistsError):
            fit_model(WORKER, v1_rows, self.dir / "c0", timeout=30, version=C0)
        # Each model scores only its own request version, with the same choices.
        choices = []
        for model, rows in ((c0, v1_rows), (c2, c2_rows)):
            with ScoreProcess(WORKER, timeout=5) as proc:
                proc.write(model)
                proc.flush()
                self.assertEqual(proc.readline(16), b"READY1\n")
                for row in rows[:5]:
                    proc.write(row.split(b" ", 2)[2])
                    proc.flush()
                    choices.append(proc.readline(8192).split(b" ")[1])
        self.assertEqual(choices[:5], choices[5:])
        with ScoreProcess(WORKER, timeout=5) as proc:
            proc.write(c2)
            proc.flush()
            self.assertEqual(proc.readline(16), b"READY1\n")
            proc.write(v1_rows[0].split(b" ", 2)[2])
            proc.flush()
            with self.assertRaises(WorkerError):
                proc.readline(8192)
        assert_no_children(self)

    def test_fit_record_is_exact(self):
        good = b"FIT1 iterations=4 backtracks=0 objective=0.5 max_gradient=1e-12\n"
        self.assertEqual(
            parse_fit_record(good),
            {"iterations": 4, "backtracks": 0, "objective": 0.5, "max_gradient": 1e-12},
        )
        for bad in (
            b"",
            good[:-1],
            good + good,
            good.replace(b"FIT1", b"FIT2"),
            good.replace(b"iterations=4", b"iterations=04"),
            good.replace(b"iterations=4", b"iterations=-4"),
            good.replace(b"objective=0.5", b"objective=nan"),
            good.replace(b"max_gradient=1e-12", b"max_gradient=inf"),
            good.replace(b"backtracks", b"halvings"),
            good.replace(b" max", b" extra=1 max"),
            good.replace(b"objective=", b"objective"),
        ):
            with self.assertRaises(WorkerError, msg=bad):
                parse_fit_record(bad)

    def test_polish_record_is_exact_and_its_conditions_are_recomputed(self):
        plain = (
            b"FIT2 solver=newton-polish-v1 stalled=none iterations=4 backtracks=0 "
            b"updates=0 predicted=- gradients=- objectives=- "
            b"objective=0.5 max_gradient=1e-12\n"
        )
        record = parse_polish_record(plain)
        self.assertEqual((record["stalled"], record["updates"]), ("none", 0))
        self.assertEqual((record["iterations"], record["gradients"]), (4, []))
        good = (
            b"FIT2 solver=newton-polish-v1 stalled=line-search iterations=9 backtracks=3 "
            b"updates=2 predicted=3e-15,1e-17 gradients=4e-9,2e-9,1e-12 "
            b"objectives=0.5,0.5,0.5 objective=0.5 max_gradient=1e-12\n"
        )
        self.assertEqual(parse_polish_record(good)["gradients"], [4e-9, 2e-9, 1e-12])
        for old, new in (
            (b"FIT2", b"FIT1"),
            (b"polish-v1", b"polish-v2"),
            (b"stalled=line-search", b"stalled=none"),
            (b"stalled=line-search", b"stalled=other"),
            (b"iterations=9", b"iterations=09"),
            (b"iterations=9", b"iterations=-9"),
            (b"updates=2", b"updates=1"),
            (b"updates=2", b"updates=6"),
            (b"predicted=3e-15", b"predicted=2e-14"),  # visible in the objective
            (b"predicted=3e-15", b"predicted=0"),
            (b"predicted=3e-15", b"predicted=-3e-15"),
            (b"predicted=3e-15", b"predicted=nan"),
            (b"gradients=4e-9", b"gradients=2e-9"),  # did not shrink
            (b"gradients=4e-9", b"gradients=inf"),
            (b"2e-9,1e-12", b"1e-10,1e-12"),  # converged one update earlier
            (b"objectives=0.5,0.5", b"objectives=0.5,0.6"),
            (b"objectives=0.5,0.5,0.5", b"objectives=0.5,0.5"),
            (b"max_gradient=1e-12", b"max_gradient=2e-12"),
            (b" objective=0.5", b" objective=0.25"),
            (b"backtracks=3 ", b""),
            (b"\n", b""),
            (b"\n", b"\n\n"),
        ):
            with self.subTest(new), self.assertRaises(WorkerError):
                self.assertIn(old, good)
                parse_polish_record(good.replace(old, new, 1))
        with self.assertRaises(WorkerError):  # converged means within the tolerance
            parse_polish_record(plain.replace(b"1e-12", b"2e-9"))

    def test_host_and_worker_share_the_constants_of_the_mode(self):
        source = (ROOT / "src/batch.rs").read_text(encoding="utf-8")
        for name, value in (
            ("RESOLUTION: f64", RESOLUTION),
            ("MAX_RISE: f64", MAX_RISE),
            ("TOLERANCE: f64", TOLERANCE),
            ("MAX_POLISH: usize", MAX_POLISH),
            ("MIN_CREEP: usize", MIN_CREEP),
        ):
            found = re.search(rf"const {name} = ([^;]+);", source)[1]
            self.assertEqual(float(found), value, name)
        self.assertIn(f'const POLISH: &str = "{POLISH}";', source)

    def test_the_polish_mode_is_for_batch_fits_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            for version, solver in ((V1, POLISH), (V2, POLISH), (C2, "other")):
                rows = [version.label + b"x\n"]
                with self.assertRaises(ValueError):
                    fit_model(
                        WORKER,
                        rows,
                        Path(tmp, "m"),
                        timeout=5,
                        version=version,
                        solver=solver,
                    )
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_v2_fit_is_separate_and_v1_rows_reproduce_v1_weights(self):
        part = partition()
        v1_rows = [e.row for e in part.train]
        # No riichi in the synthetic games: every v2 row carries `-`.
        v2_rows = [
            b"T2" + r[2:].replace(b" D1 ", b" D2 ", 1)[:-1] + b" -\n" for r in v1_rows
        ]
        v1 = self.fit(v1_rows, "v1")
        v2 = fit_model(WORKER, v2_rows, self.dir / "v2", timeout=30, version=V2)
        self.assertEqual(
            v2, b"discard-linear-v2" + v1[len(b"discard-linear-v1") : -1] + b" 0\n"
        )
        for rows, version in ((v1_rows, V2), (v2_rows, V1)):
            with self.assertRaises(ValueError):
                fit_model(WORKER, rows, self.dir / "x", timeout=30, version=version)
        self.assertFalse((self.dir / "x").exists())
        # The v1 scoring stream refuses a v2 model's requests and vice versa.
        request = v2_rows[0].split(b" ", 2)[2]
        for model, line in ((v1, request), (v2, v1_rows[0].split(b" ", 2)[2])):
            with ScoreProcess(WORKER, timeout=5) as proc:
                proc.write(model)
                proc.flush()
                self.assertEqual(proc.readline(16), b"READY1\n")
                proc.write(line)
                proc.flush()
                with self.assertRaises(WorkerError):
                    proc.readline(8192)
        assert_no_children(self)


class FaultTests(unittest.TestCase):
    """Real processes that misbehave on purpose. Every case stops and reaps; no fallback."""

    def open(self, mode, timeout=5.0):
        parent = Parent()
        policy = WorkerPolicy(
            parent, MODEL, sha256(MODEL).hexdigest(), fake(mode), timeout=timeout
        )
        return parent, policy

    def test_invalid_responses_disconnect_and_timeout(self):
        for mode in (
            "garbage",
            "wrong_choice",
            "nan",
            "exit",
            "hang",
            "oversize",
            "extra",
        ):
            with self.subTest(mode=mode):
                parent, policy = self.open(mode, timeout=0.5)
                started = time.monotonic()
                with self.assertRaises((WorkerError, ValueError)):
                    for _ in range(2):
                        policy.choose_action(context())
                self.assertLess(time.monotonic() - started, 5)
                self.assertIsNotNone(policy.process.returncode)
                self.assertEqual(parent.calls, 0)
                with self.assertRaises(WorkerError):
                    policy.choose_action(context())
                assert_no_children(self)

    def test_handshake_failure_reaps(self):
        with self.assertRaises(ValueError):
            WorkerPolicy(
                Parent(), MODEL, sha256(MODEL).hexdigest(), fake("no_ready"), timeout=5
            )
        assert_no_children(self)

    def test_close_requires_clean_exit(self):
        for mode, timeout in (("nonzero", 5.0), ("ignore_eof", 0.5)):
            with self.subTest(mode=mode):
                _, policy = self.open(mode, timeout)
                policy.choose_action(context())
                with self.assertRaises(WorkerError):
                    policy.close()
                self.assertIsNotNone(policy.process.returncode)
                assert_no_children(self)

    @unittest.skipUnless(sys.platform == "linux", "Linux process limits")
    def test_fit_deadline_and_limits_kill_and_leave_nothing(self):
        row = [b"T1 9 D1 4 4,27 9,54\n"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "model")
            cases = (
                ("hang", {"timeout": 0.5}, "deadline"),
                ("spin", {"timeout": 20, "cpu_seconds": 1}, "status -9"),
                ("alloc", {"timeout": 20, "memory_bytes": 256 << 20}, "MemoryError"),
            )
            for mode, limits, cause in cases:
                with self.subTest(mode=mode):
                    started, usage = time.monotonic(), {}
                    with self.assertRaisesRegex(WorkerError, cause):
                        fit_model(fake(mode), row, path, usage=usage, **limits)
                    self.assertLess(time.monotonic() - started, 10)
                    self.assertEqual(set(usage), {"cpu_seconds", "peak_rss_bytes"})
                    self.assertEqual(list(Path(tmp).iterdir()), [])
                    assert_no_children(self)
            usage = {}  # without limits the same child succeeds; its own usage is kept
            self.assertTrue(
                fit_model(fake("alloc"), row, path, timeout=20, usage=usage)
            )
            self.assertGreater(usage["peak_rss_bytes"], 1 << 29)
            self.assertGreater(usage["cpu_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
