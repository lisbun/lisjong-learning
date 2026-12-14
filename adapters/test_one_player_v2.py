"""Issue #29 one-player arms v2 on hand-made decisions. No real data, models or seeds.

Run as `adapters.test_one_player`. M2 and M0 here are two throwaway models fitted on
synthetic rows; the #19 and S2 models are never read. Set LISJONG_LEARNING_OLD_WORKER to
the #19 worker binary to also compare the answers of both workers.
"""

import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from lisjong.policies import PlacementAwareSpeedCallPolicy
from lisjong.policy_contract import (
    DiscardAction,
    RiichiAction,
    TsumoAction,
    execute_policy,
    execute_policy_with_trace,
)

from adapters import host_one_player, host_one_player_v2
from adapters import one_player_arms_v2 as v2
from adapters import one_player_policies as v1
from adapters.discard_policy import C2
from adapters.monzen_gate import Reason, evaluate
from adapters.semantic_features import request_v3
from adapters.test_monzen_gate import FAR, ONE_AWAY, PRE_TENPAI, turn
from adapters.test_one_player import (
    DECLARED,
    S0,
    TENPAI_MANY,
    accepted,
    brute_reference,
    declaration,
    g_rows,
    only,
    river,
    with_own,
)
from adapters.test_process import WORKER, assert_no_children, fake
from adapters.worker import WorkerError, fit_model

OLD_WORKER = os.environ.get("LISJONG_LEARNING_OLD_WORKER")


def outside_g():
    """One decision per reason the one-player game can leave G for."""
    tsumo = turn(PRE_TENPAI, 13)
    riichi = turn(PRE_TENPAI, 33)
    late = river(27, 28, 29, 30, 32, 33, 27, 28, 29)
    return [
        only(
            tsumo,
            tsumo.legal_actions
            + (RiichiAction(S0), TsumoAction(S0, tsumo.input.own_hand.drawn_tile)),
        ),
        only(riichi, riichi.legal_actions + (RiichiAction(S0),)),
        declaration(TENPAI_MANY, 13, [(0, False), (8, False)]),
        accepted(FAR, 31),
        turn(ONE_AWAY, 11),  # a tenpai discard without a legal riichi
        with_own(turn(FAR, 31), discards=late),  # own discard ordinal 10
    ]


class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rows = g_rows()
        cls.g = [d for d, _, _ in rows if evaluate(d).in_g]
        v3 = [row for _, _, row in rows]
        cls.models = {
            "M2": fit_model(WORKER, v3, root / "m2", timeout=30, version=C2),
            "M0": fit_model(
                WORKER, v3[: len(v3) // 2], root / "m0", timeout=30, version=C2
            ),
        }
        assert cls.models["M2"] != cls.models["M0"]
        assert len(cls.g) >= 20

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def arm(self, name, module=v2, model=None, worker=WORKER, **kwargs):
        model = self.models[name] if model is None else model
        return module.create_arm(
            name,
            worker=worker,
            model=model,
            expected_sha256=sha256(model).hexdigest(),
            timeout=5,
            **kwargs,
        )

    def new(self, name):
        return self.arm(name) if name in self.models else v2.create_arm(name)

    def test_model_arms_equal_the_v1_c2_arm_for_the_same_model(self):
        # Same requests (bytes, after the model line), answers, choices and logits.
        for name in ("M2", "M0"):
            with self.arm(name, record=True) as new:
                got = [new.choose_action_with_analysis(d) for d in self.g]
                sent = list(new.process.sent)
            with self.arm("C2", v1, self.models[name], record=True) as old:
                want = [old.choose_action_with_analysis(d) for d in self.g]
                self.assertEqual(sent, list(old.process.sent))
            self.assertEqual(sent[1:], [request_v3(d)[0] for d in self.g])
            self.assertEqual([a.action for a in got], [a.action for a in want])
            self.assertEqual(
                [a.analysis.gate for a in got], [a.analysis.gate for a in want]
            )
            self.assertEqual({a.analysis.arm for a in got}, {name})
        assert_no_children(self)

    def test_the_requests_of_both_model_arms_differ_only_by_the_model(self):
        sent = {}
        for name in ("M2", "M0"):
            with self.arm(name, record=True) as arm:
                for d in self.g:
                    arm.choose_action(d)
                sent[name] = list(arm.process.sent)
        self.assertNotEqual(sent["M2"][0], sent["M0"][0])
        self.assertEqual(sent["M2"][1:], sent["M0"][1:])

    @unittest.skipUnless(OLD_WORKER, "LISJONG_LEARNING_OLD_WORKER is not set")
    def test_the_19_worker_gives_the_same_answers(self):
        for name in ("M2", "M0"):
            runs = []
            for worker in (WORKER, (OLD_WORKER,)):
                with self.arm(name, worker=worker) as arm:
                    runs.append([arm.choose_action_with_analysis(d) for d in self.g])
            self.assertEqual(*runs)

    def test_hs_is_the_fixed_parent_on_the_same_decision_inside_g(self):
        arm = v2.create_arm("HS")
        differs = 0
        for d in self.g:
            got = arm.choose_action_with_analysis(d)
            # A fresh parent per decision: HS carries nothing between decisions.
            self.assertEqual(
                got.action, execute_policy(PlacementAwareSpeedCallPolicy(), d)
            )
            self.assertIs(got.analysis.gate.reason, Reason.IN_G)
            self.assertIsNone(got.analysis.gate.inner)
            differs += got.action != brute_reference(d)
        self.assertGreater(differs, 0)  # HS is not E under another name
        self.assertIsNone(arm.usage)

    def test_hs_must_answer_with_a_discard(self):
        policy = v2.ParentDiscardPolicy()
        d = turn(PRE_TENPAI, 33)
        with self.assertRaisesRegex(ValueError, "discard"):
            policy.choose_action(only(d, d.legal_actions + (RiichiAction(S0),)))

    def test_outside_g_every_arm_is_x(self):
        x = v1.ExitPolicy()
        for d in outside_g():
            want = execute_policy(x, d)
            for name in v2.ARMS:
                with self.new(name) as arm:
                    got = arm.choose_action_with_analysis(d)
                self.assertEqual(got.action, want)
                self.assertIsNot(got.analysis.gate.reason, Reason.IN_G)
        assert_no_children(self)

    def test_every_arm_is_deterministic_and_counts_under_the_v2_schema(self):
        decisions = self.g[:10] + outside_g()
        for name in v2.ARMS:
            runs = []
            for _ in range(2):
                summary = v2.GateSummaryV2(name)
                with self.new(name) as arm:
                    chosen = [
                        execute_policy_with_trace(arm, d, summary) for d in decisions
                    ]
                runs.append((chosen, summary.document()))
            self.assertEqual(*runs)
            doc = runs[0][1]
            self.assertEqual((doc["schema"], doc["arm"]), (v2.SUMMARY_SCHEMA, name))
            self.assertEqual(doc["decisions"], len(decisions))
            self.assertEqual(sum(doc["stages"].values()), len(decisions))
            self.assertEqual(sum(doc["reasons"].values()), len(decisions))
            self.assertEqual(doc["g_decisions"], 10)

    def test_arms_and_summaries_fail_closed(self):
        for name in ("C2", "C0", "H", "hs"):
            with self.assertRaises(ValueError):
                v2.create_arm(name)
            with self.assertRaises(ValueError):
                v2.GateSummaryV2(name)
        for name in ("M2", "HS"):
            with self.assertRaises(ValueError):
                v1.create_arm(name)
            with self.assertRaises(ValueError):
                v1.GateSummary(name)
        for name in ("E", "HS"):
            with self.assertRaisesRegex(ValueError, f"arm {name} takes no worker"):
                v2.create_arm(name, worker=WORKER)
        with self.assertRaises(ValueError):  # one arm's analysis in another's summary
            execute_policy_with_trace(
                v2.create_arm("HS"), turn(FAR, 31), v2.GateSummaryV2("E")
            )
        model = self.models["M2"]
        with self.assertRaises(ValueError):  # the other model under this digest
            v2.create_arm(
                "M2",
                worker=("/nonexistent",),
                model=self.models["M0"],
                expected_sha256=sha256(model).hexdigest(),
                timeout=5,
            )
        local = model.replace(b"semantic-v1", b"semantic-v2")
        with self.assertRaises(ValueError):  # the C3 format
            self.arm("M2", model=local, worker=("/nonexistent",))
        with self.assertRaises(ValueError):  # X refuses a tenpai-less declaration
            v2.create_arm("HS").choose_action(with_own(turn(FAR, 31), riichi=DECLARED))
        assert_no_children(self)

    def test_worker_faults_abort_the_model_arms(self):
        for name in ("M2", "M0"):
            for mode in ("garbage", "nan", "exit"):
                arm = self.arm(name, worker=fake(mode))
                with self.assertRaises((ValueError, WorkerError)):
                    arm.choose_action(self.g[0])
                self.assertIsNotNone(arm.process.returncode)
        assert_no_children(self)


class InterfaceV2Tests(unittest.TestCase):
    def test_public_names_and_versions(self):
        h = host_one_player_v2
        self.assertEqual(h.INTERFACE_VERSION, "lisjong-learning-one-player-host-v2")
        self.assertEqual(
            h.SUMMARY_SCHEMA, "lisjong-learning-one-player-gate-summary-v2"
        )
        self.assertEqual(h.ARMS, ("M2", "M0", "E", "HS"))
        self.assertEqual(
            h.MODEL_HEADERS, dict.fromkeys(("M2", "M0"), b"discard-batch-semantic-v1 ")
        )
        for name in h.__all__:
            self.assertTrue(hasattr(h, name))
        self.assertIsInstance(h.create_arm("HS"), h.ArmPolicy)
        self.assertEqual(h.GateSummary("HS").document()["schema"], h.SUMMARY_SCHEMA)
        # v1 is untouched.
        self.assertEqual(host_one_player.ARMS, ("C2", "C0", "E"))
        self.assertEqual(host_one_player.GateSummary("E").document()["arm"], "E")
        self.assertNotEqual(host_one_player.SUMMARY_SCHEMA, h.SUMMARY_SCHEMA)

    def test_a_g_choice_is_a_legal_discard(self):
        d = turn(FAR, 31)
        self.assertIsInstance(v2.create_arm("HS").choose_action(d), DiscardAction)


if __name__ == "__main__":
    unittest.main()
