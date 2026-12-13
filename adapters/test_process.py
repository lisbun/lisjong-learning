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
from adapters.discard_policy import V1, V2, Route, _route
from adapters.games import prepare_games
from adapters.test_discard import MODEL, context
from adapters.worker import ScoreProcess, WorkerError, WorkerPolicy, fit_model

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
