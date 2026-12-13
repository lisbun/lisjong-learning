"""Issue #15 comparison on hand-made decisions and Arena fixture logs. No real data.

Run from the Learning root after `cargo build --locked`, with the pinned Arena checkout's
tests directory on PYTHONPATH (as for `scripts.test_diagnose_ukeire`). Linux only.
"""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import _lisjong_native
from lisjong.policy_contract import MeldKind, PublicMeld, RiichiState
from lisjong_arena.riichilab_source_pilot import materialization

from adapters import run as learning
from adapters.discard_policy import (
    V1,
    genbutsu_kinds,
    request_v2,
    training_row,
    training_row_v2,
)
from adapters.games import split_order
from adapters.run import PLAN, RIICHILAB_SOURCE, Stop, _file_digest
from adapters.test_process import WORKER, assert_no_children
from scripts import compare_genbutsu as cg
from scripts import diagnose_shanten as stage_a
from scripts import diagnose_ukeire as uk
from scripts.compare_genbutsu import (
    Config,
    Expected,
    Limits,
    Rule,
    judge_train,
    judge_validation,
    project_v1,
    split_row_v2,
    stratum,
)
from scripts.test_diagnose_ukeire import (
    FIVE_P,
    FIXTURES,
    HAND,
    NINE_S,
    ONE_M,
    S1,
    S2,
    decision,
    discard,
    facts,
    raw_log,
    t,
)

_PROVENANCE = learning._provenance
ACCEPTED, DECLARED, NONE = RiichiState.ACCEPTED, RiichiState.DECLARED, RiichiState.NONE


def setUpModule():
    from adapters import test_process

    test_process.setUpModule()


def v2_of(d):
    row = training_row_v2(d, d.legal_actions[0])
    return row, split_row_v2(row)


class GenbutsuFeatureTests(unittest.TestCase):
    """The flag's meaning: stage C's genbutsu, carried in the v2 request."""

    def assert_matches_stage_c(self, d):
        row, (_, _, legal, safe) = v2_of(d)
        self.assertEqual(project_v1(row), training_row(d, d.legal_actions[0]))
        for chosen in legal:
            f = facts(d, legal[0], chosen)
            self.assertEqual(f.v1_genbutsu, stage_a._base(chosen // 2) in safe)
            self.assertEqual(
                f.genbutsu_legal, any(stage_a._base(a // 2) in safe for a in legal)
            )
            self.assertEqual(f.riichi, stratum(d, legal, safe) != "Z0")
        return safe, stratum(d, legal, safe)

    def test_no_riichi_player(self):
        d = decision(s1=([discard(t(0), 0)], [], NONE, None))
        self.assertEqual(self.assert_matches_stage_c(d), (frozenset(), "Z0"))
        self.assertTrue(request_v2(d)[0].endswith(b" -\n"))

    def test_single_and_multiple_riichi_players(self):
        one = decision(s1=([discard(t(0), 0), discard(t(26), 1)], [], ACCEPTED, 0))
        self.assertEqual(self.assert_matches_stage_c(one), (frozenset({0, 26}), "G"))
        two = decision(
            s1=([discard(t(0), 0), discard(t(26), 1)], [], ACCEPTED, 0),
            s2=([discard(t(26), 2)], [], DECLARED, 2),  # declared counts
        )
        self.assertEqual(self.assert_matches_stage_c(two), (frozenset({26}), "G"))

    def test_riichi_without_common_genbutsu_and_all_genbutsu(self):
        none = decision(
            s1=([discard(t(0), 0)], [], ACCEPTED, 0),
            s2=([discard(t(1), 1)], [], ACCEPTED, 1),
        )
        self.assertEqual(self.assert_matches_stage_c(none), (frozenset(), "Z1"))
        self.assertTrue(request_v2(none)[0].endswith(b" -\n"))
        kinds = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 26)
        river = [discard(t(k), i) for i, k in enumerate(kinds)]
        all_safe = decision(s1=(river, [], ACCEPTED, 0))
        self.assertEqual(self.assert_matches_stage_c(all_safe)[1], "Z2")

    def test_called_red_and_passed_tiles(self):
        pon = PublicMeld(MeldKind.PON, (t(13), t(13), t(13, True)), S1, t(13, True))
        d = decision(
            # 5p red was called from the riichi river: still genbutsu (kind 13).
            s1=([discard(t(13, True), 0, called_by=S2)], [], ACCEPTED, 0),
            s2=([discard(t(0), 1)], [pon], NONE, None),  # 1m passed after: not genbutsu
        )
        safe, kind = self.assert_matches_stage_c(d)
        self.assertEqual((safe, kind), (frozenset({13}), "G"))
        self.assertEqual(genbutsu_kinds(d), frozenset({13}))

    def test_projection_and_row_format_fail_closed(self):
        d = decision(s1=([discard(t(0), 0)], [], ACCEPTED, 0))
        row, (label, request, legal, safe) = v2_of(d)
        self.assertEqual(row, b"T2 0 " + request)
        self.assertEqual(safe, frozenset({0}))
        self.assertIn(ONE_M, legal)
        for bad in (
            training_row(d, d.legal_actions[0]),
            row.replace(b"T2", b"T1", 1),
            row.replace(b" D2 ", b" D1 ", 1),
        ):
            with self.assertRaises(ValueError):
                split_row_v2(bad)
            with self.assertRaises(ValueError):
                project_v1(bad)
        self.assertEqual(NINE_S, 53)
        self.assertEqual(FIVE_P, 26)
        self.assertEqual(len(HAND), 14)


def make_row(d, label):
    row, (lab, _, legal, safe) = v2_of_label(d, label)
    return cg.Row(
        0, lab, project_v1(row), row, tuple(legal), safe, stratum(d, legal, safe), d
    )


def v2_of_label(d, label):
    teacher = next(a for a in d.legal_actions if cg._action(a) == label)
    row = training_row_v2(d, teacher)
    return row, split_row_v2(row)


class AggregationTests(unittest.TestCase):
    """Strata, genbutsu tables and efficiency counts on hand-made contexts."""

    def test_strata_tables_and_stage_c_consistency(self):
        riichi = ([discard(t(0), 0)], [], ACCEPTED, 0)
        rows = [
            make_row(decision(), NINE_S),  # Z0
            make_row(decision(s1=([discard(t(30), 0)], [], ACCEPTED, 0)), NINE_S),  # Z1
            make_row(decision(s1=riichi), ONE_M),  # G, teacher takes genbutsu
            make_row(decision(s1=riichi), FIVE_P),  # G, teacher pushes
        ]
        self.assertEqual([r.stratum for r in rows], ["Z0", "Z1", "G", "G"])
        v1 = cg.Scored((NINE_S, NINE_S, NINE_S, FIVE_P), (1.0, 2.0, 3.0, 0.5))
        v2 = cg.Scored((NINE_S, FIVE_P, ONE_M, ONE_M), (1.5, 2.0, 1.0, 1.5))
        models = {"v1": v1, "v2": v2}
        strata = cg.by_stratum(rows, models)
        self.assertEqual(strata["G"]["v1"], {"rows": 2, "loss": 1.75, "agreement": 1})
        self.assertEqual(
            strata["G"]["v2"],
            {"rows": 2, "loss": 1.25, "agreement": 1, "changed_vs_v1": 2},
        )
        self.assertEqual(strata["Z1"]["v2"]["changed_vs_v1"], 1)
        self.assertEqual(strata["Z2"]["rows"], 0)
        self.assertIsNone(strata["Z2"]["v1"]["loss"])
        self.assertEqual(strata["all"]["rows"], 4)
        g = cg.genbutsu_choices(rows, models)
        self.assertEqual((g["r_rows"], g["r_genbutsu_legal"], g["g_rows"]), (3, 2, 2))
        self.assertEqual(g["teacher"], {"r_genbutsu": 1, "g_genbutsu": 1})
        self.assertEqual((g["v1"]["g_genbutsu"], g["v2"]["g_genbutsu"]), (0, 2))
        self.assertEqual(
            g["v2"]["g_teacher_x_model"],
            {"tg_mg": 1, "tg_mn": 0, "tn_mg": 1, "tn_mn": 0},
        )
        e = cg.efficiency(rows, models, lambda: None)
        # Both G rows conflict: 1m is genbutsu but not maximum ukeire.
        self.assertEqual(e["conflict_rows"], 2)
        self.assertEqual(e["conflict_choices"]["teacher"]["genbutsu"], 1)
        self.assertEqual(e["conflict_choices"]["v2"]["genbutsu"], 2)
        self.assertEqual(e["conflict_choices"]["v1"]["max_ukeire"], 2)
        self.assertEqual(e["min_shanten"], {"teacher": 3, "v1": 4, "v2": 2})

    def test_flag_disagreeing_with_stage_c_stops(self):
        d = decision(s1=([discard(t(0), 0)], [], ACCEPTED, 0))
        row = make_row(d, ONE_M)
        wrong = replace(row, safe=frozenset({1}))
        with self.assertRaises(Stop):
            cg.efficiency([wrong], {"v1": cg.Scored((ONE_M,), (0.0,))}, lambda: None)

    def test_logo_fold_uses_g_rows_only(self):
        riichi = ([discard(t(0), 0)], [], ACCEPTED, 0)
        held = [
            make_row(decision(), NINE_S),
            make_row(decision(s1=riichi), ONE_M),
            make_row(decision(s1=riichi), FIVE_P),
        ]
        v1 = cg.Scored((NINE_S, NINE_S, FIVE_P), (0.1, 2.0, 1.0))
        v2 = cg.Scored((FIVE_P, ONE_M, ONE_M), (9.0, 1.0, 1.5))
        doc, losses = cg.fold_metrics(held, v1, v2)
        self.assertEqual(losses, {"v1": [2.0, 1.0], "v2": [1.0, 1.5]})
        self.assertEqual(
            (doc["g_rows"], doc["v1_g_loss"], doc["v2_g_loss"], doc["improved"]),
            (2, 1.5, 1.25, True),
        )
        self.assertEqual((doc["v1_g_agreement"], doc["v2_g_agreement"]), (1, 1))
        self.assertGreater(doc["v2_loss"], doc["v1_loss"])  # Z0 row is not in the gate
        doc, _ = cg.fold_metrics(held[:1], v1, v2)
        self.assertEqual((doc["g_rows"], doc["improved"]), (0, False))
        self.assertIsNone(doc["v1_g_loss"])

    def test_hybrid_takes_v1_shape_weights_and_v2_flag_weight(self):
        v1 = b"discard-linear-v1 1 2 3 4 5 6 7 8\n"
        v2 = b"discard-linear-v2 9 9 9 9 9 9 9 9 0.5\n"
        self.assertEqual(cg.hybrid(v1, v2), b"discard-linear-v2 1 2 3 4 5 6 7 8 0.5\n")
        with self.assertRaises(ValueError):
            cg.hybrid(v2, v1)


def folds(improved, g=5, v1=1.0, v2=0.9):
    return [
        {"improved": i < improved, "g_rows": g, "v1_g_loss": v1, "v2_g_loss": v2}
        for i in range(8)
    ]


def stratum_doc(rows, v1_loss, v2_loss, v1_agree, v2_agree):
    return {
        "rows": rows,
        "v1": {"rows": rows, "loss": v1_loss, "agreement": v1_agree},
        "v2": {"rows": rows, "loss": v2_loss, "agreement": v2_agree},
    }


def strata(g=None, z0=None, everything=None):
    return {
        "G": g or stratum_doc(30, 1.0, 0.9, 10, 10),
        "Z0": z0 or stratum_doc(100, 1.0, 1.0195, 50, 48),
        "all": everything or stratum_doc(150, 1.0, 0.99, 70, 70),
    }


class RuleTests(unittest.TestCase):
    def test_train_gate_boundaries(self):
        rule = Rule()
        pooled = {"g_rows": 40, "v1_g_loss": 1.0, "v2_g_loss": 0.99}
        self.assertTrue(judge_train(0.1, folds(6), pooled, rule)["met"])
        cases = {
            "w9 zero": (0.0, folds(6), pooled),
            "w9 negative": (-0.1, folds(8), pooled),
            "pooled equal": (0.1, folds(6), {**pooled, "v2_g_loss": 1.0}),
            "pooled worse": (0.1, folds(6), {**pooled, "v2_g_loss": 1.01}),
            "no G rows": (0.1, folds(6), {"g_rows": 0, "v1_g_loss": None}),
            "five folds": (0.1, folds(5), pooled),
        }
        for name, args in cases.items():
            with self.subTest(name):
                self.assertFalse(judge_train(*args, rule)["met"])

    def test_validation_rule_boundaries(self):
        rule = Rule()

        def rec(**kw):
            return judge_validation(strata(**kw), rule)["recommendation"]

        self.assertEqual(rec(), "propose_play_comparison_plan")
        self.assertEqual(
            rec(g=stratum_doc(29, 1.0, 0.5, 10, 20)), "inconclusive_validation_support"
        )
        for g in (
            stratum_doc(30, 1.0, 1.0, 10, 10),  # equal loss
            stratum_doc(30, 1.0, 0.9, 10, 9),  # fewer agreements
        ):
            self.assertEqual(rec(g=g), "hold_no_validation_effect")
        side = "hold_local_gain_with_side_effect"
        self.assertEqual(rec(everything=stratum_doc(150, 1.0, 1.0, 70, 70)), side)
        # Z0: up to +0.02 nats (compared in floating point) and a 2-point drop pass.
        self.assertEqual(
            rec(z0=stratum_doc(100, 1.0, 1.0195, 50, 48)),
            "propose_play_comparison_plan",
        )
        self.assertEqual(rec(z0=stratum_doc(100, 1.0, 1.0201, 50, 50)), side)
        self.assertEqual(rec(z0=stratum_doc(100, 1.0, 1.0, 50, 47)), side)
        self.assertEqual(rec(z0=stratum_doc(0, None, None, 0, 0)), side)


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


class FixtureCompareTests(unittest.TestCase):
    """Fixture logs -> initial run -> stage A -> stage C -> comparison."""

    @classmethod
    def setUpClass(cls):
        for module in (learning, stage_a, uk, cg):
            cls.enterClassContext(patch.object(module, "_provenance", cls.provenance))
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        raw = cls.root / "raw-full"
        raw.mkdir()
        ids = [f"fixture-{i}" for i in range(10)]
        order = [g.game_id for g in split_order([NS(game_id=i) for i in ids])]
        names = dict(zip(order, ("normal_discard_log",) * 2 + FIXTURES, strict=True))
        cls.validation_ids, cls.train_ids = order[:2], order[2:]
        data = {i: raw_log(i, names[i]) for i in ids}
        for i in ids:
            (raw / f"{i}.jsonl.gz").write_bytes(data[i])
        manifest = json.dumps(
            {
                "schema": learning.MANIFEST_SCHEMA,
                "data_kind": "riichilab",
                "source": {**RIICHILAB_SOURCE, "attribution": "x", "changes": "x"},
                "replay": {
                    "riichienv": "0.4.12",
                    "arena_revision": "a" * 40,
                    "lisjong_revision": "b" * 40,
                },
                "games": [
                    {
                        "game_id": i,
                        "content_sha256": sha256(data[i]).hexdigest(),
                        "ended_at": learning.NEW_LICENSE_CUTOFF,
                        "acquired_at": learning.NEW_LICENSE_CUTOFF,
                        "source_ref": "fixture",
                        "game_mode": PLAN.game_mode,
                        "teachers": [[s, 900 + s] for s in range(4)],
                    }
                    for i in ids
                ],
            }
        ).encode()
        run_full = cls.root / "run-full"
        learning.run(manifest, cls.replay(raw), run_full, WORKER)
        a_config = stage_a.Config(
            expected=replace(
                stage_a.Expected(),
                run_json=_file_digest(run_full / "run.json"),
                manifest=_file_digest(run_full / "manifest.json"),
                train_rows=_file_digest(run_full / "train.rows"),
                model=_file_digest(run_full / "model.txt"),
                worker=_file_digest(WORKER[0]),
                train_rows_count=len(
                    (run_full / "train.rows").read_bytes().splitlines()
                ),
            )
        )
        cls.enterClassContext(patch.object(stage_a, "CONFIG", a_config))
        cls.a_result = cls.root / "diag-a/result.json"
        stage_a.diagnose(run_full, cls.a_result.parent, WORKER, a_config)
        arena = Path(materialization.__file__).resolve().parents[3]
        extension = import_module("_lisjong_native._lisjong_native").__file__
        c_config = uk.Config(
            stage_a=a_config,
            expected=replace(
                uk.Expected(),
                stage_a_result=_file_digest(cls.a_result),
                arena_revision=uk._git(arena, "rev-parse", "HEAD"),
                native_source_revision=_lisjong_native.SOURCE_REVISION,
                native_extension=_file_digest(extension),
            ),
        )
        cls.enterClassContext(patch.object(uk, "CONFIG", c_config))
        cls.c_result = cls.root / "diag-c/result.json"
        uk.diagnose(
            run_full, cls.a_result, raw, cls.c_result.parent, WORKER, config=c_config
        )
        valid_rows = run_full / "validation.rows"
        cls.config = Config(
            stage_c=c_config,
            expected=replace(
                Expected(),
                stage_c_result=_file_digest(cls.c_result),
                validation_rows=_file_digest(valid_rows),
                validation_rows_count=len(valid_rows.read_bytes().splitlines()),
            ),
        )
        cls.enterClassContext(patch.object(cg, "CONFIG", cls.config))
        cls.run_full, cls.raw_full = run_full, raw
        # The TRAIN-only copy: VALIDATION rows and raw logs do not exist at all.
        cls.run_train = _copy(run_full, cls.root / "run-train")
        cls.raw_train = _copy(raw, cls.root / "raw-train")
        (cls.run_train / "validation.rows").unlink()
        for i in cls.validation_ids:
            (cls.raw_train / f"{i}.jsonl.gz").unlink()
        cls.sha = _file_digest(WORKER[0])

    @staticmethod
    def provenance(worker, require_clean):
        # Tests run in an uncommitted tree; the real records still come from git.
        return _PROVENANCE(worker, False)

    @staticmethod
    def replay(raw):
        def replay(game, observe):
            data = (raw / f"{game.game_id}.jsonl.gz").read_bytes()
            events = uk.events_for(game.game_id, learning.require_content(game, data))
            return materialization.materialize_game(
                events,
                game_id=game.game_id,
                target_seats=dict(game.teachers),
                game_mode=PLAN.game_mode,
                decision_observer=observe,
            )

        return replay

    def setUp(self):
        self.out = self.root / f"out-{self._testMethodName}"
        self.opened = []
        real = materialization.materialize_game

        def spy(events, **kw):
            self.opened.append(kw["game_id"])
            return real(events, **kw)

        self.spy = spy

    def compare(self, config=None, *, full=False, sha=None, old=WORKER, **kw):
        config = config or self.config
        with patch.object(cg, "CONFIG", config):
            return cg.compare(
                self.run_full if full else self.run_train,
                self.a_result,
                self.c_result,
                self.raw_full if full else self.raw_train,
                self.out,
                WORKER,
                old,
                worker_sha256=sha or self.sha,
                config=config,
                materialize_game=kw.pop("materialize_game", self.spy),
                **kw,
            )

    def saved(self):
        return json.loads((self.out / "result.json").read_bytes())

    def test_failed_gate_keeps_validation_closed(self):
        # L3 cannot hold: VALIDATION rows and raw logs are absent and never needed.
        config = replace(self.config, rule=replace(Rule(), logo_min_folds=9))
        result = self.compare(config)
        assert_no_children(self)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.saved(), json.loads(json.dumps(result)))
        self.assertEqual(
            result["judgment"]["recommendation"], "hold_not_learned_on_train"
        )
        self.assertFalse(result["judgment"]["train_gate"]["l3_folds"]["met"])
        self.assertEqual(result["validation"], {"opened": False})
        self.assertEqual(self.opened, self.train_ids)
        self.assertNotIn("validation.rows", result["inputs_unchanged"])
        self.assertIn("new_worker", result["inputs_unchanged"])
        rep = result["reproduction"]
        self.assertTrue(rep["stage_c_reproduced"] and rep["v2_projects_onto_v1"])
        self.assertEqual(
            rep["v1_refit_model_sha256"], _file_digest(self.run_train / "model.txt")
        )
        names = sorted(p.name for p in self.out.iterdir())
        self.assertEqual(
            names,
            ["model.v1.refit.txt", "model.v2.txt", "result.json", "train.v2.rows"],
        )
        projected = [
            project_v1(r)
            for r in (self.out / "train.v2.rows").read_bytes().splitlines(keepends=True)
        ]
        self.assertEqual(
            b"".join(projected), (self.run_train / "train.rows").read_bytes()
        )
        fits = [k for k in result["resources"]["worker"] if k.startswith("fit_")]
        self.assertEqual(len(fits), 18)
        logo = result["logo"]["folds"]
        self.assertEqual([f["game_id"] for f in logo], self.train_ids)
        self.assertEqual(
            sum(f["heldout_rows"] for f in logo),
            self.config.stage_c.stage_a.expected.train_rows_count,
        )
        for f in logo:
            self.assertEqual(
                f["improved"], f["g_rows"] > 0 and f["v2_g_loss"] < f["v1_g_loss"]
            )
        g = result["train"]["genbutsu"]
        saved_c = json.loads(self.c_result.read_bytes())["overall"]["counts"]
        self.assertEqual(
            (g["r_rows"], g["r_genbutsu_legal"], g["teacher"]["r_genbutsu"]),
            (
                saved_c["r_rows"],
                saved_c["r_genbutsu_legal"],
                saved_c["r_teacher_genbutsu"],
            ),
        )
        self.assertEqual(g["v1"]["r_genbutsu"], saved_c["r_v1_genbutsu"])
        self.assertGreater(g["r_rows"], 0)  # riichi fixtures are in TRAIN
        cost = result["train"]["inference_cost"]
        self.assertEqual(cost["rows"], len(projected))
        self.assertGreater(
            cost["v2"]["max_request_bytes"], cost["v1"]["max_request_bytes"]
        )
        self.assertLessEqual(cost["v2"]["max_request_bytes"], 1024)

    def test_passed_gate_opens_validation_once(self):
        real = cg.judge_train
        with patch.object(cg, "judge_train", lambda *a: {**real(*a), "met": True}):
            result = self.compare(full=True)
        assert_no_children(self)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.opened, self.train_ids + self.validation_ids)
        v = result["validation"]
        self.assertTrue(v["opened"])
        self.assertEqual(
            v["metrics_v1_reproduced"],
            json.loads((self.run_full / "run.json").read_bytes())["metrics"][
                "validation"
            ],
        )
        self.assertIn("validation.rows", result["inputs_unchanged"])
        self.assertEqual(
            result["judgment"]["recommendation"],
            result["judgment"]["validation"]["recommendation"],
        )
        self.assertEqual(
            v["by_stratum"]["all"]["rows"], self.config.expected.validation_rows_count
        )
        for name in ("validation.v2.rows", "model.hybrid.txt"):
            self.assertIn(name, result["artifacts"])
        hybrid = (self.out / "model.hybrid.txt").read_bytes().split()
        v1 = (self.run_full / "model.txt").read_bytes().split()
        v2 = (self.out / "model.v2.txt").read_bytes().split()
        self.assertEqual(hybrid, [v2[0], *v1[1:], v2[9]])

    def test_tampered_validation_rows_stop_after_the_gate(self):
        run = _copy(self.run_full, self.root / "run-tampered")
        rows = run / "validation.rows"
        rows.write_bytes(rows.read_bytes() + b"T1 0 D1 0 0,0 0,1\n")
        real = cg.judge_train
        with (
            patch.object(cg, "judge_train", lambda *a: {**real(*a), "met": True}),
            patch.object(self, "run_full", run),
            self.assertRaisesRegex(Stop, "validation.rows differs"),
        ):
            self.compare(full=True)
        saved = self.saved()
        self.assertEqual(saved["status"], "stopped")
        self.assertTrue(saved["validation"]["opened"])  # it was read to be hashed
        self.assertNotIn("reconstruction", saved["validation"])
        self.assertEqual(self.opened, self.train_ids)

    def test_identity_mismatches_stop_before_output(self):
        other = self.root / "other-worker"
        shutil.copy(WORKER[0], other)
        other.write_bytes(other.read_bytes() + b"\0")
        for name, kw in {
            "new worker digest": {"sha": "0" * 64},
            "unfixed digest": {"sha": "x"},
            "old worker": {"old": (str(other),)},
            "stage C": {
                "config": replace(
                    self.config,
                    expected=replace(self.config.expected, stage_c_result="0" * 64),
                )
            },
            "run.json validation": {
                "config": replace(
                    self.config,
                    expected=replace(self.config.expected, validation_rows="0" * 64),
                )
            },
        }.items():
            with self.subTest(name), self.assertRaises(Stop):
                self.compare(**kw)
            self.assertFalse(self.out.exists())
        self.assertEqual(self.opened, [])

    def test_fixed_config_refuses_other_inputs(self):
        with self.assertRaises(Stop):
            self.compare(Config())
        self.assertFalse(self.out.exists())

    def test_v1_refit_mismatch_stops(self):
        real = cg.fit_model

        def changed(worker, rows, path, **kw):
            model = real(worker, rows, path, **kw)
            return model + b" " if kw.get("version", V1) is V1 else model

        with (
            patch.object(cg, "fit_model", changed),
            self.assertRaisesRegex(Stop, "refit"),
        ):
            self.compare()
        saved = self.saved()
        self.assertEqual(saved["status"], "stopped")
        self.assertNotIn("judgment", saved)

    def test_limits_stop(self):
        for name, limits in {
            "disk": replace(Limits(), max_run_bytes=1),
            "output": replace(Limits(), max_output_bytes=10),
            "rss": replace(Limits(), max_host_rss_bytes=1),
        }.items():
            with self.subTest(name):
                self.out = self.root / f"out-limit-{name}"
                with self.assertRaises(Stop):
                    self.compare(replace(self.config, limits=limits))
                if name == "rss":  # already over at the end of the preflight
                    self.assertFalse(self.out.exists())
                else:
                    self.assertEqual(self.saved()["status"], "stopped")
                if name == "output":  # the access record survives truncation
                    self.assertEqual(self.saved()["validation"], {"opened": False})
                    self.assertEqual(
                        self.saved()["stop_reason"], "Stop: output too large"
                    )
                assert_no_children(self)

    def test_swapped_notifications_stop(self):
        real = materialization.materialize_game

        def swapping(events, *, decision_observer, **kw):
            held = []
            result = real(events, decision_observer=held.append, **kw)
            if len(held) > 1:
                held[0], held[1] = held[1], held[0]
            for obs in held:
                decision_observer(obs)
            return result

        with self.assertRaises(Exception):
            self.compare(materialize_game=swapping)
        self.assertEqual(self.saved()["status"], "stopped")
        self.assertNotIn("train", self.saved())


if __name__ == "__main__":
    unittest.main()
