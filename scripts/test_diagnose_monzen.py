"""Issue #17 TRAIN diagnosis on hand-made decisions and Arena fixture logs. No real data.

Run from the Learning root after `cargo build --locked`, with the pinned Arena checkout's
tests directory on PYTHONPATH (as for `scripts.test_compare_genbutsu`). Linux only.
"""

import json
import math
import shutil
import unittest
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

import lisjong
from lisjong.policy_contract import Seat
from lisjong_arena.riichilab_source_pilot import materialization

from adapters.discard_policy import _request
from adapters.run import Stop, _file_digest, _tree_digest
from adapters.synthetic import context, discards, tile
from adapters.test_process import WORKER, assert_no_children
from adapters.worker import WorkerError
from scripts import compare_genbutsu as cg
from scripts import diagnose_monzen as dm
from scripts.diagnose_monzen import Collision, Config, Expected, Rule, Tally, judge
from scripts.test_compare_genbutsu import FixtureCompareTests


def setUpModule():
    from adapters import test_process

    test_process.setUpModule()


def request_of(kinds, drawn):
    tiles = [tile(k) for k in kinds] + [tile(drawn)]
    d = context(Seat(0), tiles, tile(drawn), discards(Seat(0), tiles, tile(drawn)))
    return _request(d)[0]


class FeatureTests(unittest.TestCase):
    def test_vectors_cover_the_legal_set_and_collide_by_shape(self):
        # Isolated 1m, 4m, 7m, 1p, ...: same local shape for several kinds.
        req = request_of((0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30), 31)
        (vec,) = dm.feature_vectors(WORKER, [req], dm.Limits())
        legal = sorted(vec)
        self.assertEqual(len(legal), 14)
        # 4m (id 6) and 4p (id 24) are both isolated middle tiles: one vector.
        self.assertEqual(vec[6], vec[24])
        c = dm.collision(vec, 24, {a: 0.0 for a in legal})
        self.assertGreater(c.k, 1)
        self.assertTrue(c.unreachable and c.v1_tie)
        lowest = min(a for a in legal if vec[a] == vec[6])
        self.assertFalse(
            dm.collision(vec, lowest, {a: float(a) for a in legal}).unreachable
        )
        self.assertFalse(dm.collision(vec, lowest, {a: float(a) for a in legal}).v1_tie)

    def test_labels_and_bad_answers_fail_closed(self):
        req = request_of((0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30), 31)
        for bad in (b"T1 0 " + req, req.replace(b"D1", b"D2"), req[:-1]):
            with self.subTest(bad), self.assertRaises(ValueError):
                dm.feature_vectors(WORKER, [bad], dm.Limits())
        with self.assertRaises(WorkerError):  # the worker rejects a malformed request
            dm.feature_vectors(WORKER, [b"D1 0 0 0\n"], dm.Limits())
        for fake in ("score", "missing"):
            with self.subTest(fake), self.assertRaises((WorkerError, OSError)):
                dm.feature_vectors(("/bin/false", fake), [req], dm.Limits())
        assert_no_children(self)


def g_row(teacher, parent, v1, v2, *, k=1, unreachable=False, shanten=0, u=0):
    return {
        "game": 0,
        "bot": 900,
        "haipai": "2",
        "ordinal": 3,
        "legal": 4,
        "kinds": 3,
        "choices": {"teacher": teacher, "parent": parent, "v1": v1, "v2": v2},
        "loss": {"v1": 1.0, "v2": 0.5},
        "collision": Collision(k, unreachable, False),
        "shanten": {p: shanten for p in dm.POLICIES},
        "distinguishable": True,
        "ukeire": {p: u for p in dm.POLICIES},
    }


class TallyAndRuleTests(unittest.TestCase):
    def test_tally_counts_pairs_kinds_and_bounds(self):
        t = Tally()
        t.add(g_row(8, 9, 8, 10, k=2, unreachable=True))  # 8/9: 5m hand / tsumogiri
        t.add(g_row(8, 8, 16, 16, shanten=1, u=None))
        doc = t.document()
        self.assertEqual(doc["rows"], 2)
        self.assertEqual(doc["exact_agreement"]["teacher_parent"], 1)
        self.assertEqual(doc["kind_agreement"]["teacher_parent"], 2)
        self.assertEqual(doc["kind_agreement"]["teacher_v2"], 0)
        self.assertEqual(doc["exact_agreement"]["v1_v2"], 1)
        self.assertAlmostEqual(doc["collision_lower_bound_mean_ln_k"], math.log(2) / 2)
        self.assertEqual(doc["collision"]["teacher_unreachable"], 1)
        self.assertEqual(doc["uniform_cross_entropy"], math.log(4))
        self.assertEqual(doc["min_shanten_choices"]["teacher"], 1)
        self.assertEqual(doc["ukeire"]["teacher_rows"], 1)
        self.assertEqual(Tally().document()["cross_entropy"], {"v1": None, "v2": None})

    def coverage(self, with_g, all_):
        return {"seat_hands": {"with_g": with_g, "with_own_turn": all_}}

    def test_rule_boundaries(self):
        rule = Rule()
        games = {str(i): {"rows": 20 if i < 6 else 0} for i in range(8)}
        g = {
            "rows": 300,
            "kind_agreement": {"teacher_parent": 269},
            "collision": {"teacher_unreachable": 29},
        }
        met = judge(self.coverage(30, 100), g, games, rule)
        self.assertTrue(met["support"]["met"])
        self.assertEqual(met["flags"], [])
        self.assertEqual(met["recommendation"], "design_same_g_bc_comparison_on_train")
        flagged = judge(
            self.coverage(29, 100),
            {
                **g,
                "kind_agreement": {"teacher_parent": 270},
                "collision": {"teacher_unreachable": 30},
            },
            games,
            rule,
        )
        self.assertEqual(
            flagged["flags"],
            [
                "low_teacher_parent_divergence",
                "local_features_cannot_express_teacher",
                "low_g_coverage_review_boundary",
            ],
        )
        for change in ({"rows": 299}, None):
            with self.subTest(change):
                short_games = (
                    dict(games, **{"5": {"rows": 19}}) if change is None else games
                )
                doc = judge(
                    self.coverage(30, 100), {**g, **(change or {})}, short_games, rule
                )
                self.assertFalse(doc["support"]["met"])
                self.assertEqual(doc["recommendation"], "propose_data_plan_before_fit")
        empty = judge(self.coverage(0, 0), {**g, "rows": 0}, {}, rule)
        self.assertFalse(empty["support"]["met"])
        self.assertIn("low_g_coverage_review_boundary", empty["flags"])


class FixtureDiagnosisTests(unittest.TestCase):
    """Fixture logs -> initial run -> stage A -> stage C -> #15 -> this diagnosis."""

    @classmethod
    def setUpClass(cls):
        base = FixtureCompareTests
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)
        cls.enterClassContext(patch.object(dm, "_provenance", base.provenance))
        cls.root, cls.base = base.root, base
        cls.compare_dir = cls.root / "compare-15"
        with patch.object(cg, "CONFIG", base.config):
            cg.compare(
                base.run_train,
                base.a_result,
                base.c_result,
                base.raw_train,
                cls.compare_dir,
                WORKER,
                WORKER,
                worker_sha256=base.sha,
                config=base.config,
            )
        cls.config = Config(
            compare=base.config,
            expected=replace(
                Expected(),
                compare_result=_file_digest(cls.compare_dir / "result.json"),
                model_v2=_file_digest(cls.compare_dir / "model.v2.txt"),
                lisjong_tree=_tree_digest(lisjong),
            ),
        )
        cls.enterClassContext(patch.object(dm, "CONFIG", cls.config))

    def setUp(self):
        self.out = self.root / f"monzen-{self._testMethodName}"
        self.opened = []
        real = materialization.materialize_game

        def spy(events, **kw):
            self.opened.append(kw["game_id"])
            return real(events, **kw)

        self.spy = spy

    def diagnose(self, config=None, *, compare_dir=None, sha=None, **kw):
        return dm.diagnose(
            self.base.run_train,
            compare_dir or self.compare_dir,
            self.base.raw_train,
            self.out,
            WORKER,
            kw.pop("old", WORKER),
            worker_sha256=sha or self.base.sha,
            config=config or self.config,
            materialize_game=kw.pop("materialize_game", self.spy),
            **kw,
        )

    def saved(self):
        return json.loads((self.out / "result.json").read_bytes())

    def test_completes_on_train_only(self):
        result = self.diagnose()
        assert_no_children(self)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.saved(), json.loads(json.dumps(result)))
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["result.json"])
        self.assertEqual(self.opened, self.base.train_ids)
        self.assertEqual(result["validation"], {"opened": False})
        self.assertTrue(result["reproduction"]["v2_in_sample_strata_reproduced"])
        cov = result["coverage"]
        self.assertEqual(sum(cov["turn_reasons"].values()), cov["decisions"]["turn"])
        g = result["g"]["overall"]
        self.assertEqual(g["rows"], cov["turn_reasons"]["in_g"])
        self.assertEqual(
            sum(d["rows"] for d in result["g"]["by_game"].values()), g["rows"]
        )
        self.assertEqual(len(result["g"]["by_game"]), len(self.base.train_ids))
        self.assertEqual(sum(result["g"]["rows_by_teacher"].values()), g["rows"])
        hands = cov["seat_hands"]
        self.assertEqual(hands["denominator"], "with_own_turn")
        self.assertLessEqual(hands["with_g"], hands["with_own_turn"])
        self.assertEqual(
            hands["with_own_turn"] + hands["without_own_turn"], hands["observed"]
        )
        self.assertEqual(sum(hands["haipai_shanten"].values()), hands["with_own_turn"])
        self.assertEqual(
            result["judgment"]["coverage_share_denominator"],
            "seat_hands.with_own_turn",
        )
        self.assertEqual(sum(hands["exit_reasons"].values()), hands["with_g"])
        # The fixtures reach G (otherwise this run would test nothing on G rows).
        self.assertGreater(g["rows"], 0)
        for pair in ("teacher_parent", "teacher_v1", "v1_v2"):
            self.assertLessEqual(g["exact_agreement"][pair], g["kind_agreement"][pair])
        self.assertGreaterEqual(
            g["cross_entropy"]["v1"], g["collision_lower_bound_mean_ln_k"]
        )
        judgment = result["judgment"]
        self.assertFalse(judgment["support"]["met"])  # a few fixture rows only
        self.assertEqual(judgment["recommendation"], "propose_data_plan_before_fit")
        self.assertIn("new_worker", result["inputs_unchanged"])

    def assert_stops_before_output(self, **kw):
        with self.assertRaises(Stop):
            self.diagnose(**kw)
        self.assertFalse(self.out.exists())

    def test_identity_mismatches_stop_before_output(self):
        self.assert_stops_before_output(sha="0" * 64)
        self.assert_stops_before_output(sha="not-a-digest")
        for field, value in (
            ("compare_result", "0" * 64),
            ("model_v2", "0" * 64),
            ("lisjong_tree", "0" * 64),
            ("gate_version", "monzen-g-v0"),
        ):
            with self.subTest(field):
                config = replace(
                    self.config,
                    expected=replace(self.config.expected, **{field: value}),
                )
                with patch.object(dm, "CONFIG", config):
                    self.assert_stops_before_output(config=config)

    def test_swapped_v2_model_stops(self):
        swapped = self.root / "compare-swapped"
        shutil.copytree(self.compare_dir, swapped)
        model = (swapped / "model.v2.txt").read_bytes()
        (swapped / "model.v2.txt").write_bytes(model.replace(b" ", b"  ", 1))
        self.assert_stops_before_output(compare_dir=swapped)

    def test_failures_after_start_are_recorded(self):
        real = dm.evaluate

        def broken(d, turn=None):
            raise RuntimeError("gate failure")

        with patch.object(dm, "evaluate", broken), self.assertRaises(RuntimeError):
            self.diagnose()
        saved = self.saved()
        self.assertEqual(saved["status"], "stopped")
        self.assertIn("gate failure", saved["stop_reason"])
        self.assertEqual(saved["validation"], {"opened": False})
        self.assertIs(dm.evaluate, real)

    def test_parent_failure_stops_without_fallback(self):
        class Broken:
            def choose_action(self, decision):
                raise RuntimeError("parent failure")

        from lisjong_arena.policy_catalog import POLICY_CATALOG

        spec = POLICY_CATALOG[self.config.expected.parent_policy]
        fake = dict(POLICY_CATALOG)
        fake[self.config.expected.parent_policy] = replace(spec, factory=Broken)
        with (
            patch("lisjong_arena.policy_catalog.POLICY_CATALOG", fake),
            self.assertRaises(RuntimeError),
        ):
            self.diagnose()
        self.assertEqual(self.saved()["status"], "stopped")
        assert_no_children(self)

    def test_g_counts_follow_the_gate_on_each_decision(self):
        seen = Counter()
        real = dm.evaluate

        def counting(d, turn=None):
            gate = real(d, turn)
            seen[gate.reason.value] += 1
            return gate

        with patch.object(dm, "evaluate", counting):
            result = self.diagnose()
        self.assertEqual(
            dict(seen),
            {k: v for k, v in result["coverage"]["turn_reasons"].items() if v},
        )


if __name__ == "__main__":
    unittest.main()
