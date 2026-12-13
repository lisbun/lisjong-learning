"""Issue #19 C0/C2 comparison on hand-made rows and Arena fixture logs. No real data.

Run from the Learning root after `cargo build --locked`, with the pinned Arena checkout's
tests directory on PYTHONPATH (as for `scripts.test_diagnose_monzen`). Linux only.
"""

import json
import math
import shutil
import unittest
from dataclasses import replace
from unittest.mock import patch

from lisjong_arena.riichilab_source_pilot import materialization

from adapters.run import Stop, _file_digest
from adapters.semantic_features import COLUMNS
from adapters.test_process import WORKER, assert_no_children
from adapters.worker import WorkerError
from scripts import compare_semantic as cs
from scripts import diagnose_monzen as dm
from scripts.test_diagnose_monzen import FixtureDiagnosisTests


def setUpModule():
    from adapters import test_process

    test_process.setUpModule()


def fold(c0, c2, *, rows=10, margin=1e-12):
    return {
        "heldout_rows": rows,
        "c0": {"loss": c0},
        "c2": {"loss": c2},
        "improved": bool(rows) and c2 < c0 - margin,
    }


class JudgeTests(unittest.TestCase):
    def pooled(self, c0=1.0, c2=0.9, k0=5, k2=5, rows=80):
        return {
            "rows": rows,
            "c0": {"loss": c0, "kind_agreement": k0},
            "c2": {"loss": c2, "kind_agreement": k2},
        }

    def test_all_gates_pass_only_together(self):
        rule = cs.Rule()
        folds = [fold(1.0, 0.9)] * 6 + [fold(1.0, 1.1)] * 2
        doc = cs.judge(folds, self.pooled(), rule)
        self.assertTrue(doc["met"])
        self.assertEqual(doc["recommendation"], cs.PASS)
        self.assertEqual(doc["B3_improved_folds"]["improved"], 6)
        self.assertAlmostEqual(
            doc["B2_game_mean_loss_difference"]["c2_minus_c0"], -0.05
        )
        cases = {
            "B1_pooled_loss": (folds, self.pooled(c2=1.0 - 1e-13)),
            "B3_improved_folds": (
                [fold(1.0, 0.9)] * 5 + [fold(1.0, 1.0)] * 3,
                self.pooled(),
            ),
            "B4_kind_agreement": (folds, self.pooled(k2=4)),
        }
        for gate, (f, p) in cases.items():
            with self.subTest(gate):
                doc = cs.judge(f, p, rule)
                self.assertFalse(doc[gate]["met"])
                self.assertEqual(doc["recommendation"], cs.HOLD)
        # B2: game-equal mean, independent of the pooled row weighting.
        worse = [fold(1.0, 0.99)] * 6 + [fold(1.0, 1.2)] * 2
        doc = cs.judge(worse, self.pooled(), rule)
        self.assertFalse(doc["B2_game_mean_loss_difference"]["met"])
        self.assertTrue(doc["B3_improved_folds"]["met"])

    def test_margin_and_empty_folds_never_pass(self):
        rule = cs.Rule()
        tiny = [fold(1.0, 1.0 - 5e-13)] * 8
        self.assertFalse(any(f["improved"] for f in tiny))
        doc = cs.judge(tiny, self.pooled(c2=1.0 - 5e-13), rule)
        self.assertFalse(doc["B1_pooled_loss"]["met"])
        self.assertFalse(doc["B2_game_mean_loss_difference"]["met"])
        empty = [fold(None, None, rows=0)] + [fold(1.0, 0.5)] * 7
        doc = cs.judge(empty, self.pooled(), rule)
        self.assertEqual(doc["B2_game_mean_loss_difference"]["folds"], 7)
        self.assertFalse(doc["B2_game_mean_loss_difference"]["met"])
        doc = cs.judge([fold(1.0, 0.5)] * 7, self.pooled(), rule)
        self.assertFalse(doc["B3_improved_folds"]["met"])
        doc = cs.judge([], self.pooled(rows=0, c0=None, c2=None), rule)
        self.assertFalse(doc["met"])


class MetricTests(unittest.TestCase):
    def test_kind_loss_merges_red_and_tsumogiri_and_is_stable(self):
        # 8, 9: 5m hand / tsumogiri; 10: 5m red (tile 5 of kind 4); 54: east.
        scores = {8: 1.0, 9: 0.5, 54: 2.0}
        p = {a: math.exp(v) for a, v in scores.items()}
        expected = -math.log((p[8] + p[9]) / sum(p.values()))
        self.assertAlmostEqual(cs.kind_loss(scores, 9), expected, places=12)
        self.assertLess(cs.kind_loss(scores, 9), -math.log(p[9] / sum(p.values())))
        far = {8: -2000.0, 54: 0.0}
        self.assertAlmostEqual(cs.kind_loss(far, 8), 2000.0)
        self.assertTrue(math.isfinite(cs.kind_loss(far, 8)))

    def test_ordinal_bins(self):
        self.assertEqual(
            [cs.ordinal_bin(o) for o in range(1, 10)],
            ["1-3"] * 3 + ["4-6"] * 3 + ["7-9"] * 3,
        )

    def row(self, columns, label):
        legal = tuple(sorted(columns))
        full = {a: tuple(columns[a].get(c, 0.0) for c in COLUMNS) for a in legal}
        return cs.GRow(0, 1, "2", 1, label, legal, b"", b"", full)

    def pred(self, choice, scores=None):
        return cs.Prediction(choice, 0.0, 0.0, scores or {})

    def test_tradeoff_counts_speed_and_value_on_the_same_rows(self):
        # 8: max ukeire but breaks a yakuhai pair; 16: slower, keeps it; 24: shanten up.
        r = self.row(
            {
                8: {"yakuhai_pair_break": 1.0},
                16: {"ukeire_gap": 0.5},
                24: {"shanten_gap": 0.5},
            },
            16,
        )
        doc = cs.tradeoff([r], {"c0": [self.pred(8)], "c2": [self.pred(24)]})
        self.assertEqual(doc["distinguishable_rows"], 1)
        self.assertEqual(doc["value_at_stake_rows"], 1)
        self.assertEqual(doc["min_shanten"], {"teacher": 1, "c0": 1, "c2": 0})
        self.assertEqual(doc["max_ukeire_on_distinguishable"]["c0"], 1)
        self.assertEqual(doc["min_shanten_on_distinguishable"]["c2"], 0)
        self.assertEqual(
            doc["keeps_value_on_value_at_stake"], {"teacher": 1, "c0": 0, "c2": 1}
        )
        self.assertEqual(doc["ukeire_gap_sum_on_distinguishable"]["teacher"], 0.5)
        flat = self.row({8: {}, 16: {}}, 8)
        doc = cs.tradeoff([flat], {"c0": [self.pred(8)], "c2": [self.pred(16)]})
        self.assertEqual(
            (doc["distinguishable_rows"], doc["value_at_stake_rows"]), (0, 0)
        )

    def test_common_rows_share_one_denominator(self):
        # Same shape twice: 8 max ukeire, 16 slower, 24 raises shanten.
        shape = {8: {}, 16: {"ukeire_gap": 0.5}, 24: {"shanten_gap": 0.5}}
        only_c2_worse = self.row(shape, 16)  # C2 picks 24: not a common row
        all_min = self.row(shape, 16)  # all three at minimum shanten
        preds = {
            "c0": [self.pred(8), self.pred(8)],
            "c2": [self.pred(24), self.pred(8)],
        }
        doc = cs.tradeoff([only_c2_worse, all_min], preds)
        # Per-policy denominators differ (teacher 2, C0 2, C2 1)...
        self.assertEqual(
            doc["min_shanten_on_distinguishable"], {"teacher": 2, "c0": 2, "c2": 1}
        )
        # ...the paired view uses the one row where all three are at minimum.
        self.assertEqual(doc["common_rows"], 1)
        self.assertEqual(doc["max_ukeire_on_common"], {"teacher": 0, "c0": 1, "c2": 1})
        self.assertEqual(
            doc["max_ukeire_rate_on_common"], {"teacher": 0.0, "c0": 1.0, "c2": 1.0}
        )
        self.assertEqual(
            doc["ukeire_gap_sum_on_common"], {"teacher": 0.5, "c0": 0.0, "c2": 0.0}
        )
        none = cs.tradeoff([only_c2_worse], {m: preds[m][:1] for m in cs.MODELS})
        self.assertEqual(none["common_rows"], 0)
        self.assertEqual(
            none["max_ukeire_rate_on_common"], dict.fromkeys(cs.POLICIES, None)
        )

    def test_semantic_columns_can_split_a_local_collision(self):
        r = self.row({8: {"discard_dora": 0.5}, 16: {}}, 16)
        vectors = [{8: (0.0,) * 8, 16: (0.0,) * 8}]
        preds = {m: [self.pred(8, {8: 0.0, 16: 0.0})] for m in cs.MODELS}
        doc = cs.collisions([r], vectors, preds)
        self.assertEqual(doc["c0"]["teacher_unreachable"], 1)
        self.assertEqual(doc["c0"]["argmax_tie"], 1)
        self.assertEqual(doc["c2"]["teacher_unreachable"], 0)
        self.assertEqual(doc["c2"]["k_above_1"], 0)

    def test_fixed_config_names_the_completed_17_diagnosis(self):
        self.assertEqual(cs.CONFIG.monzen.digest(), cs.Expected().monzen_config)
        self.assertEqual(sum(cs.Expected().g_rows_by_game), cs.Expected().g_rows)
        self.assertEqual(len(cs.Expected().g_rows_by_game), cs.Rule().folds)


class FixtureSemanticTests(unittest.TestCase):
    """Fixture logs -> ... -> #15 -> #17 diagnosis -> this comparison."""

    @classmethod
    def setUpClass(cls):
        base = FixtureDiagnosisTests
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)
        cls.enterClassContext(patch.object(dm, "_provenance", base.base.provenance))
        cls.enterClassContext(patch.object(cs, "_provenance", base.base.provenance))
        cls.base, cls.root, cls.compare_dir = base.base, base.root, base.compare_dir
        cls.monzen_dir = cls.root / "monzen-19"
        saved = dm.diagnose(
            cls.base.run_train,
            cls.compare_dir,
            cls.base.raw_train,
            cls.monzen_dir,
            WORKER,
            WORKER,
            worker_sha256=cls.base.sha,
            config=base.config,
        )
        by_game = saved["g"]["by_game"]
        cls.config = cs.Config(
            monzen=base.config,
            expected=replace(
                cs.Expected(),
                monzen_result=_file_digest(cls.monzen_dir / "result.json"),
                monzen_config=base.config.digest(),
                monzen_recommendation=saved["judgment"]["recommendation"],
                g_rows=saved["g"]["overall"]["rows"],
                g_rows_by_game=tuple(
                    by_game[k]["rows"] for k in sorted(by_game, key=int)
                ),
            ),
        )
        cls.enterClassContext(patch.object(cs, "CONFIG", cls.config))

    def setUp(self):
        self.out = self.root / f"semantic-{self._testMethodName}"
        self.opened = []
        real = materialization.materialize_game

        def spy(events, **kw):
            self.opened.append(kw["game_id"])
            return real(events, **kw)

        self.spy = spy

    def compare(self, config=None, *, monzen_dir=None, sha=None, **kw):
        return cs.compare(
            self.base.run_train,
            self.compare_dir,
            monzen_dir or self.monzen_dir,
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

    def test_completes_with_exactly_the_planned_fits(self):
        result = self.compare()
        assert_no_children(self)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.saved(), json.loads(json.dumps(result)))
        self.assertEqual(
            sorted(p.name for p in self.out.iterdir()),
            ["model.c0.txt", "model.c2.txt", "result.json"],
        )
        self.assertEqual(self.opened, self.base.train_ids)
        self.assertEqual(result["validation"], {"opened": False})
        self.assertEqual(result["fits"]["count"], 18)
        self.assertLessEqual(result["fits"]["max_gradient"], 1e-9)
        exp = self.config.expected
        folds = result["logo"]["folds"]
        self.assertEqual(len(folds), 8)
        self.assertEqual([f["heldout_rows"] for f in folds], list(exp.g_rows_by_game))
        for f in folds:
            for m in cs.MODELS:
                self.assertEqual(
                    f[f"{m}_fit"]["fit_rows"], exp.g_rows - f["heldout_rows"]
                )
            # Same rows for both models; C2 rows extend C0 rows.
            self.assertNotEqual(
                f["c0_fit"]["fit_rows_sha256"], f["c2_fit"]["fit_rows_sha256"]
            )
        pooled = result["logo"]["pooled"]
        self.assertEqual(pooled["rows"], exp.g_rows)
        for m in cs.MODELS:
            self.assertGreaterEqual(pooled[m]["kind_agreement"], pooled[m]["agreement"])
            self.assertLessEqual(pooled[m]["kind_loss"], pooled[m]["loss"] + 1e-12)
            art = result["full_train"][m]["artifact"]
            self.assertEqual(art["sha256"], _file_digest(self.out / f"model.{m}.txt"))
            self.assertEqual(art["sha256"], result["full_train"][m]["model_sha256"])
        self.assertEqual(len(result["full_train"]["c0"]["weights"]), 8)
        self.assertEqual(
            list(result["full_train"]["c2"]["semantic_weights"]), list(COLUMNS)
        )
        # Two fixture folds hold out no G row: B2 cannot pass, so the run holds.
        judgment = result["judgment"]
        self.assertFalse(judgment["B2_game_mean_loss_difference"]["met"])
        self.assertEqual(judgment["recommendation"], cs.HOLD)
        diag = result["diagnostics"]
        for key in ("by_own_discard_ordinal", "by_haipai_shanten", "by_teacher"):
            self.assertEqual(sum(g["rows"] for g in diag[key].values()), exp.g_rows)
        self.assertEqual(diag["tradeoff"]["rows"], exp.g_rows)
        t = diag["tradeoff"]
        for p in cs.POLICIES:
            self.assertLessEqual(
                t["common_rows"], t["min_shanten_on_distinguishable"][p]
            )
            self.assertLessEqual(t["max_ukeire_on_common"][p], t["common_rows"])
        self.assertIn("monzen_result", result["inputs_unchanged"])

    def assert_stops_before_output(self, **kw):
        with self.assertRaises(Stop):
            self.compare(**kw)
        self.assertFalse(self.out.exists())

    def test_identity_mismatches_stop_before_output(self):
        self.assert_stops_before_output(sha="0" * 64)
        for name, value in (
            ("monzen_result", "0" * 64),
            ("monzen_config", "0" * 64),
            ("monzen_recommendation", "propose_data_plan_before_fit-x"),
            ("g_rows", self.config.expected.g_rows + 1),
            ("g_rows_by_game", (6, 0, 0, 0, 0, 0, 0, 0)),
            ("semantic_version", "monzen-semantic-v0"),
        ):
            with self.subTest(name):
                config = replace(
                    self.config,
                    expected=replace(self.config.expected, **{name: value}),
                )
                with patch.object(cs, "CONFIG", config):
                    self.assert_stops_before_output(config=config)

    def test_tampered_17_result_stops(self):
        tampered = self.root / "monzen-tampered"
        shutil.copytree(self.monzen_dir, tampered)
        data = (tampered / "result.json").read_bytes()
        (tampered / "result.json").write_bytes(data.replace(b"  ", b"   ", 1))
        self.assert_stops_before_output(monzen_dir=tampered)

    def test_fit_failure_stops_without_rescue(self):
        calls = []

        def failing(*args, **kw):
            calls.append(kw["version"])
            raise WorkerError("fit did not converge")

        with patch.object(cs, "fit_model", failing), self.assertRaises(WorkerError):
            self.compare()
        self.assertEqual(len(calls), 1)  # no retry, no other fit
        saved = self.saved()
        self.assertEqual(saved["status"], "stopped")
        self.assertIn("did not converge", saved["stop_reason"])
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["result.json"])
        assert_no_children(self)

    def test_rows_out_of_saved_order_stop(self):
        real = dm.scan_gate

        def reversed_scan(*args):
            scan = real(*args)
            scan.items.reverse()
            return scan

        with patch.object(dm, "scan_gate", reversed_scan), self.assertRaises(Stop):
            self.compare()
        self.assertIn("saved row order", self.saved()["stop_reason"])
        self.assertFalse((self.out / "model.c0.txt").exists())

    def test_a_c2_row_that_is_not_its_saved_row_stops(self):
        real = cs.training_row_v3

        def shifted(d, teacher):
            row = real(d, teacher)
            return row.replace(b" D3 ", b" D3 1", 1)

        with patch.object(cs, "training_row_v3", shifted), self.assertRaises(Stop):
            self.compare()
        self.assertEqual(self.saved()["status"], "stopped")
        self.assertFalse((self.out / "model.c0.txt").exists())


if __name__ == "__main__":
    unittest.main()
