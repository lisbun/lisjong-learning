"""Issue #25 S2 comparison on synthetic games. No real data.

Run from the Learning root after `cargo build --locked`, with the Arena checkout on
PYTHONPATH and a lisjong that has the public restricted distance. Linux only.
"""

import copy
import gzip
import json
import math
import random
import shutil
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from lisjong_arena.riichilab_source_pilot import materialization

from adapters.discard_policy import C2, C3
from adapters.run import Stop, _file_digest
from adapters.semantic_features import split_row_v3
from adapters.tanyao_features import COLUMNS_C3, project_c2
from adapters.test_process import WORKER, assert_no_children
from adapters.worker import POLISH, WorkerError, fit_model
from scripts import compare_s2 as s2
from scripts import s2_data as data
from scripts import s2_fixture as fx
from scripts import s2_stats as stats


def setUpModule():
    from adapters import test_process

    test_process.setUpModule()


def nothing():
    pass


# -- statistics on hand-made rows ----------------------------------------------------


def grow(game, columns, label, *, bot=245, ordinal=1):
    """A row stub: `columns` maps an action ID to its non-zero named columns."""
    legal = tuple(sorted(columns))
    full = {a: tuple(columns[a].get(c, 0.0) for c in COLUMNS_C3) for a in legal}
    return NS(
        game_id=game, bot=bot, ordinal=ordinal, label=label, legal=legal, columns=full
    )


def pred(choice, loss=1.0):
    return {"choice": choice, "loss": loss, "kind_loss": loss, "tie": False}


class SceneTests(unittest.TestCase):
    def test_dora_and_red_fives(self):
        # 8: 5m; 70: red 5p (tile 35); 54: east.
        self.assertEqual(stats.dora_value(8, (0.0,) * 12), 0)
        self.assertEqual(stats.dora_value(70, (0.0,) * 12), 1)
        dora = tuple(0.5 * (c == "discard_dora") for c in COLUMNS_C3)
        self.assertEqual(
            (stats.dora_value(8, dora), stats.dora_value(71, dora)), (1, 2)
        )

    def test_opportunities_of_one_decision(self):
        r = grow(
            "g",
            {
                8: {"discard_dora": 0.5},  # fastest, gives a dora up
                10: {"tanyao_gap": 0.5},  # fastest, keeps it
                12: {"ukeire_gap": 0.5},  # slower
                54: {"shanten_gap": 0.5},  # loses shanten
            },
            8,
        )
        s = stats.Scene.of(r)
        self.assertEqual((s.minimum, s.fastest), ({8, 10, 12}, {8, 10}))
        self.assertEqual(s.takes, {"dora_tie": {10}})
        # Choices outside S never count as kept, whatever their dora value.
        doc = stats.behaviour([s] * 4, [8, 10, 12, 54])
        self.assertEqual((doc["not_minimum_shanten"], doc["gave_up_ukeire"]), (1, 1))
        self.assertEqual(doc["opportunities"]["dora_tie"], {"rows": 4, "taken": 1})
        self.assertEqual(doc["opportunities"]["dora"], {"rows": 0, "taken": 0})

    def test_giving_up_ukeire_for_dora_tanyao_or_a_yakuhai_pair(self):
        r = grow(
            "g",
            {
                54: {
                    "discard_dora": 0.5,
                    "tanyao_gap": 0.5,
                    "yakuhai_pair_break": 1.0,
                },
                8: {"ukeire_gap": 0.25},
            },
            8,
        )
        s = stats.Scene.of(r)
        for name in ("dora", "tanyao", "yakuhai"):
            self.assertEqual(s.takes[name], {8})
        self.assertEqual(s.takes["yakuhai_break"], {54})
        self.assertNotIn("dora_tie", s.takes)


class DependenceTests(unittest.TestCase):
    def decisions(self, last):
        rng = random.Random(1)
        out = []
        for _ in range(60):
            decision = []
            for _ in range(8):
                x = [rng.random() for _ in range(19)]
                x[5] = x[3] - x[4]  # the other columns may depend on each other
                decision.append((*x, last(x, rng)))
            out.append(decision)
        return out

    def test_a_new_column_is_independent_and_a_combination_is_not(self):
        rule = stats.Rule()
        new = stats.dependence(self.decisions(lambda x, r: r.random()), rule)
        self.assertTrue(new["independent"])
        self.assertEqual((new["rank_without_tanyao"], new["rank"]), (18, 19))
        same = stats.dependence(self.decisions(lambda x, r: 0.5 * x[1] - x[2]), rule)
        self.assertFalse(same["independent"])
        self.assertEqual(same["rank"], 18)
        near = stats.dependence(
            self.decisions(lambda x, r: x[1] + 1e-5 * r.random()), rule
        )
        self.assertFalse(near["independent"])

    def test_only_differences_inside_a_decision_count(self):
        rng = random.Random(2)
        rows = []
        for _ in range(40):
            constant = rng.random()  # varies between decisions only
            rows.append(
                [(*(rng.random() for _ in range(19)), constant) for _ in range(6)]
            )
        doc = stats.dependence(rows, stats.Rule())
        self.assertFalse(doc["independent"])
        self.assertEqual(doc["constant_columns"], [19])


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        shape = {8: {"discard_dora": 0.5}, 10: {}, 54: {"shanten_gap": 0.5}}
        self.games = ["a", "b", "c", "empty"]
        self.rows = [grow(g, shape, 10) for g in "aaaaabbc"]
        self.scenes = [stats.Scene.of(r) for r in self.rows]
        self.rule = replace(stats.Rule(), bootstrap_reps=200)

    def preds(self, **losses):
        """Constant loss per model, 1.0 unless named; every choice is 10."""
        default = losses.pop("other", 1.0)
        return {
            m: [pred(10, losses.get(m.split(".")[0], default)) for _ in self.rows]
            for m in stats.MODELS
        }

    def compare(self, preds, rule=None):
        return stats.compare(
            self.rows, self.games, preds, self.scenes, rule or self.rule
        )

    def test_row_weights_and_whole_game_resampling(self):
        preds = self.preds()
        # M1 is worse only in game "a" (5 of 8 rows), by 0.8 a row.
        for m in stats.M1:
            for i in range(5):
                preds[m][i]["loss"] = 1.8
        doc = self.compare(preds)
        d = doc["differences"]["volume_m1_minus_m2"]
        self.assertAlmostEqual(d["estimate"], 0.5)
        # The same computation written out directly.
        rng = random.Random(self.rule.bootstrap_seed)
        got, n = [], {0: 5, 1: 2, 2: 1, 3: 0}
        for _ in range(200):
            draw = rng.choices(range(4), k=4)
            rows = sum(n[g] for g in draw)
            if rows:
                got.append(0.8 * 5 * draw.count(0) / rows)
        got.sort()
        self.assertEqual(d["undefined_replicates"], 200 - len(got))
        low, high = d["interval95"]
        self.assertAlmostEqual(low, got[math.ceil(0.025 * len(got)) - 1])
        self.assertAlmostEqual(high, got[math.ceil(0.975 * len(got)) - 1])
        self.assertEqual(doc, self.compare(preds))  # fixed random numbers

    def test_interval_ends_are_the_250th_and_9750th_of_10000(self):
        values = list(range(1, 10_001))
        random.Random(0).shuffle(values)
        self.assertEqual(stats._interval(values), [250, 9750])
        self.assertIsNone(stats._interval([]))

    def test_the_five_orders_are_averaged_as_losses(self):
        preds = self.preds()
        for k, m in enumerate(stats.M1):
            for p in preds[m]:
                p["loss"] = 1.0 + 0.1 * k
        d = self.compare(preds)["differences"]
        self.assertAlmostEqual(d["volume_m1_minus_m2"]["estimate"], 0.2)
        self.assertAlmostEqual(d["volume_m1.k5_minus_m2"]["estimate"], 0.4)
        self.assertAlmostEqual(d["teacher_set_m0_minus_m1"]["estimate"], -0.2)

    def test_volume_verdicts(self):
        for m1, expected in ((1.03, "practical"), (1.01, "low_priority")):
            doc = self.compare(self.preds(m1=m1))
            self.assertEqual(stats.judge(doc, self.rule)["volume"], expected)
        doc = self.compare(self.preds())
        doc["differences"]["volume_m1_minus_m2"]["interval95"] = [0.01, 0.03]
        self.assertEqual(stats.judge(doc, self.rule)["volume"], "unclear")
        doc["differences"]["volume_m1_minus_m2"]["interval95"] = [0.02, 0.03]
        self.assertEqual(stats.judge(doc, self.rule)["volume"], "practical")
        doc["differences"]["volume_m1_minus_m2"]["interval95"] = [0.0, 0.02]
        self.assertEqual(stats.judge(doc, self.rule)["volume"], "unclear")

    def test_feature_needs_the_interval_and_both_guards(self):
        good = self.compare(self.preds(m3=0.9))
        doc = stats.judge(good, self.rule)
        self.assertTrue(doc["feature"]["m3_is_a_candidate"])
        self.assertEqual(doc["s3_candidates"], ["m2", "m3"])
        same = stats.judge(self.compare(self.preds()), self.rule)
        self.assertFalse(same["feature"]["cross_entropy_improved"])
        self.assertEqual(same["s3_candidates"], ["m2"])

        def guarded(rows, ties, outside, kept):
            c = copy.deepcopy(good)
            c["rows"], c["dora_tie_rows"] = rows, ties
            c["guards"]["not_minimum_shanten"] = dict(zip(("m2", "m3"), outside))
            c["guards"]["dora_kept"] = dict(zip(("m2", "m3"), kept))
            f = stats.judge(c, self.rule)["feature"]
            return f["shanten_guard"], f["dora_guard"], f["m3_is_a_candidate"]

        self.assertEqual(guarded(1000, 100, (5, 15), (50, 48)), (True, True, True))
        self.assertEqual(guarded(1000, 100, (5, 16), (50, 48)), (False, True, False))
        self.assertEqual(guarded(1000, 100, (5, 15), (50, 47)), (True, False, False))
        # No opportunity never counts as a passed guard.
        self.assertEqual(guarded(1000, 0, (5, 5), (0, 0)), (True, False, False))

    def test_more_games_need_both_numbers_and_a_person(self):
        doc = stats.judge(self.compare(self.preds(m1=1.05, m1h=1.005)), self.rule)
        self.assertTrue(doc["more_training_games"]["volume_practical"])
        self.assertFalse(doc["more_training_games"]["last_growth_at_least_margin"])
        doc = stats.judge(self.compare(self.preds(m1=1.05, m1h=1.02)), self.rule)
        self.assertTrue(doc["more_training_games"]["last_growth_at_least_margin"])
        self.assertIn("person", doc["more_training_games"]["intended_use"])


# -- plan and subsets without logs -----------------------------------------------------


def records(rows_per_game, split="train"):
    return [
        {
            "game_id": f"{split}-{i}",
            "split": split,
            "supported": n is not None,
            "g_rows": n or 0,
        }
        for i, n in enumerate(rows_per_game)
    ]


class PlanTests(unittest.TestCase):
    def test_the_fixed_plan(self):
        plan = data.DataPlan()
        self.assertEqual(
            (plan.games, plan.train_games, plan.half_games, plan.m1_rows, plan.orders),
            (176, 140, 70, 1325, 5),
        )
        self.assertEqual(plan.train_seats + plan.select_seats, 4 * 50)
        self.assertEqual(sum(s2.Expected().old_g_rows_by_game), plan.m1_rows)
        self.assertEqual(stats.Rule().bootstrap_reps, 10_000)
        self.assertEqual(data.salted("salt", "id"), sha256(b"salt\0id").digest())

    def test_subsets_are_nested_prefixes_of_the_valid_games(self):
        plan = replace(data.DataPlan(), m1_rows=100, half_games=20)
        recs = records([10] * 39 + [None]) + records([10] * 5, "select")
        got = data.subsets(recs, plan)
        self.assertEqual(list(got), ["1", "2", "3", "4", "5"])
        for k, s in got.items():
            order = sorted(
                (f"train-{i}" for i in range(39)),  # the excluded game never appears
                key=lambda g: data.salted(f"lisjong-learning-24-s2-order-{k}", g),
            )
            self.assertEqual(s["m1"], {"games": order[:10], "rows": 100})
            self.assertEqual(s["m1h"], {"games": order[:20], "rows": 200})

    def test_subsets_that_cannot_be_compared_stop(self):
        plan = replace(data.DataPlan(), m1_rows=100, half_games=20)
        for name, rows in (
            ("M1 needs all of M1h", [5] * 40),
            ("never reached", [1] * 40),
            ("no more games than the half", [10] * 20),
        ):
            with self.subTest(name), self.assertRaises(Stop):
                data.subsets(records(rows), plan)
        one = replace(plan, m1_rows=1, half_games=2)
        with self.assertRaises(Stop):  # three games cannot give five different M1
            data.subsets(records([10] * 3), one)

    def test_support_floors(self):
        plan = replace(
            data.DataPlan(),
            min_train_rows=8,
            min_select_rows=4,
            min_train_teacher_rows=2,
            min_select_teacher_rows=0,
        )
        bots = [b for b, _ in plan.teachers]

        def rows(per_bot):
            return [NS(bot=b) for b, n in zip(bots, per_bot) for _ in range(n)]

        ok = {"train": rows([2, 2, 2, 2]), "select": rows([1, 1, 1, 1])}
        self.assertEqual(data.support(ok, plan)["train"]["rows"], 8)
        for bad in (
            {**ok, "train": rows([1, 3, 2, 2])},
            {**ok, "train": rows([2, 2, 2, 1])},
            {**ok, "select": rows([0, 2, 1, 1])},  # zero always stops
            {**ok, "select": rows([1, 1, 1, 0])},
        ):
            with self.assertRaises(Stop):
                data.support(bad, plan)

    def test_unsupported_reasons_are_split_into_excluded_and_fatal(self):
        def result(reason=None, unresolved=()):
            return NS(
                supported=reason is None,
                unsupported_reason=reason,
                unresolved_reasons=unresolved,
            )

        fatal = {
            "unrecognized_event_type",
            "replay_engine_rejected_event",
            "malformed_event",
            "game_uuid_mismatch",
            "observed_action_not_in_exact_legal_set",
            "observed_action_without_decision_opportunity",
            "impossible_tile_multiplicity",
            "seat_visible_event_leaks_hidden_truth",
        }
        game = {r.value for r in materialization.GameUnsupportedReason}
        self.assertEqual(game - data.EXCLUDABLE_GAME, fatal)
        for reason in materialization.GameUnsupportedReason:
            kind = Stop if reason.value in fatal else data.Unsupported
            with self.subTest(reason), self.assertRaises(kind):
                data._support(result(reason))
        fatal_row = {
            "teacher_action_not_in_exact_legal_set",
            "teacher_action_unmappable",
            "legal_mask_materialization_failed",
            "action_vocabulary_round_trip_failed",
            "non_target_seat",
        }
        row = {r.value for r in materialization.RowUnresolvedReason}
        self.assertEqual(row - data.EXCLUDABLE_ROW - data.TOLERATED_ROW, fatal_row)
        data._support(result(unresolved=(("ambiguous_pass_after_competing_claim", 3),)))
        for reason in sorted(row - data.TOLERATED_ROW):
            kind = Stop if reason in fatal_row else data.Unsupported
            with self.subTest(reason), self.assertRaises(kind):
                data._support(result(unresolved=((reason, 1),)))

    def test_eight_unsupported_games_pass_and_the_ninth_stops(self):
        plan = data.DataPlan()
        bots = [b for b, _ in plan.teachers]

        def collect(lost, bot_of):
            games = [
                {
                    "game_id": f"g{i}",
                    "split": "train",
                    "content_sha256": "0" * 64,
                    "ended_at": "2026-12-13T01:00:00Z",
                    "teachers": [[0, bot_of(i)]],
                }
                for i in range(12)
            ]

            def replay(game, *args):
                if int(game.game_id[1:]) < lost:
                    raise data.Unsupported("x")
                return [], [], {"g_rows": 0}

            with patch.object(data, "reconstruct", replay):
                return data.collect(
                    {"games": games}, Path("."), None, plan, lambda: None
                )[1]

        def spread(i):
            return bots[i % 4]

        got = collect(8, spread)
        self.assertEqual(sum(not r["supported"] for r in got), 8)
        with self.assertRaisesRegex(Stop, "too many"):
            collect(9, spread)
        collect(5, lambda i: bots[0])
        with self.assertRaisesRegex(Stop, "one teacher"):
            collect(6, lambda i: bots[0])

    def test_cgroup_limits_are_read_from_inside(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path("/proc/self/cgroup").read_text().strip().removeprefix("0::/")
            group = Path(tmp, path)
            with self.assertRaises(Stop):  # cannot be read
                s2.own_cgroup(s2.Limits(), Path(tmp))
            group.mkdir(parents=True, exist_ok=True)
            for memory, swap, ok in (
                (str(2 << 30), "0", True),
                ("max", "0", False),
                (str(2 << 30), "max", False),
                (str(3 << 30), "0", False),
            ):
                (group / "memory.max").write_text(memory + "\n")
                (group / "memory.swap.max").write_text(swap + "\n")
                if ok:
                    s2.own_cgroup(s2.Limits(), Path(tmp))
                else:
                    with self.assertRaises(Stop):
                        s2.own_cgroup(s2.Limits(), Path(tmp))


def d1(request: bytes) -> bytes:
    """The local-shape request of a C2 request."""
    return b"D1 " + b" ".join(request.split()[1:4]) + b"\n"


# -- the whole run on synthetic games ---------------------------------------------------


class FixtureRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.root = cls.tmp / "fx"
        cls.config = fx.build(cls.root, WORKER)
        cls.manifest = json.loads((cls.root / "source/manifest.json").read_bytes())
        cls.done = cls.tmp / "done"
        cls.opened = []

        def spy(events, **kw):
            cls.opened.append((kw["game_id"], tuple(map(int, kw["target_seats"]))))
            return materialization.materialize_game(events, **kw)

        cls.fits, cls.solvers = [], []
        real = s2.fit_model

        def fit(worker, rows, path, **kw):
            cls.fits.append((path.name, kw["version"], list(rows)))
            cls.solvers.append(kw["solver"])
            return real(worker, rows, path, **kw)

        with patch.object(s2, "fit_model", fit):
            cls.result = fx.rehearse(
                cls.root, cls.done, WORKER, cls.config, materialize_game=spy
            )

    def setUp(self):
        self.out = self.tmp / self._testMethodName

    def saved(self):
        return json.loads((self.out / "result.json").read_bytes())

    def stopped(self, kind=Stop, config=None, root=None, **kw):
        """The run stops, records why and fits nothing."""
        with patch.object(s2, "fit_model") as fit, self.assertRaises(kind):
            fx.rehearse(
                root or self.root, self.out, WORKER, config or self.config, **kw
            )
        fit.assert_not_called()
        assert_no_children(self)
        saved = self.saved()
        self.assertEqual(saved["status"], "stopped")
        self.assertFalse(list(self.out.glob("model.*")))
        return saved["stop_reason"]

    def refused(self, config=None, root=None, **kw):
        """Identity problems stop before the output directory exists."""
        with self.assertRaises(Stop):
            fx.rehearse(
                root or self.root, self.out, WORKER, config or self.config, **kw
            )
        self.assertFalse(self.out.exists())

    def copy(self, change) -> tuple[Path, s2.Config]:
        """Another source whose manifest and logs `change(manifest, games_dir)` edited."""
        root = self.tmp / f"{self._testMethodName}-root"
        shutil.copytree(self.root, root)
        manifest = copy.deepcopy(self.manifest)
        change(manifest, root / "source/raw/games")
        plan = fx.pin(root / "source", manifest, self.config.data)
        return root, replace(self.config, data=plan)

    def replace_log(self, gid, edit):
        """Change one game's events, keeping its manifest digest consistent."""

        def change(manifest, games):
            path = games / f"{gid}.jsonl.gz"
            events = [
                json.loads(line)
                for line in gzip.decompress(path.read_bytes()).splitlines()
            ]
            edit(events)
            path.write_bytes(fx.encode(events))
            entry = next(g for g in manifest["games"] if g["game_id"] == gid)
            entry["log"]["sha256"] = _file_digest(path)

        return change

    def test_completes_with_exactly_the_planned_fits(self):
        r = self.result
        self.assertEqual(r["status"], "completed")
        self.assertEqual(
            json.loads((self.done / "result.json").read_bytes()),
            json.loads(json.dumps(r)),
        )
        names = [f"model.{m}.txt" for m in stats.MODELS[1:]]
        self.assertEqual([f[0] for f in self.fits], names)
        self.assertEqual(
            Counter(f[1].fit_command for f in self.fits),
            {C2.fit_command: 11, C3.fit_command: 2},
        )
        self.assertEqual(
            {p.name for p in self.done.iterdir()},
            {
                *names,
                "model.m0.txt",
                "result.json",
                "source-manifest.json",
                "train.rows",
                "select.rows",
                "old.rows",
                "index.jsonl",
                "predictions.jsonl",
            },
        )
        for f in r["fits"].values():
            self.assertLessEqual(f["max_gradient"], 1e-9)
        # One solver mode for all of them, named in the config and in every record.
        self.assertEqual(self.solvers, [POLISH] * 13)
        self.assertEqual({f["solver"] for f in r["fits"].values()}, {POLISH})
        self.assertEqual(r["config"]["fields"]["solver"]["mode"], POLISH)
        self.assertEqual(r["polished_fits"], [])
        self.assertNotIn("fit_in_progress", r)
        self.assertEqual(r["old_validation"], {"opened": False})
        self.assertTrue(r["m0_reproduction"]["identical"])

    def test_only_selected_seats_and_planned_games_are_replayed(self):
        wanted = {
            g["game_id"]: {s["seat"] for s in g["selected_for"]}
            for g in self.manifest["games"]
        }
        old = [o for o in self.opened if o[0] not in wanted]
        self.assertEqual(len(old), 8)  # the TRAIN games of #1, all seats
        self.assertTrue(all(seats == (0, 1, 2, 3) for _, seats in old))
        new = dict(o for o in self.opened if o[0] in wanted)
        self.assertEqual({g: set(s) for g, s in new.items()}, wanted)
        self.assertEqual(len(self.opened), 8 + len(wanted))  # each game once

    def test_select_never_enters_a_fit_and_subsets_are_nested(self):
        r = self.result
        split = {g["game_id"]: g["split"] for g in r["games"]}
        rows = {
            n: (self.done / f"{n}.rows").read_bytes().splitlines(keepends=True)
            for n in ("train", "select", "old")
        }
        select_c2 = {project_c2(x) for x in rows["select"]}
        used = {name: set(data_) for name, _, data_ in self.fits}
        for name, version, encoded in self.fits:
            self.assertFalse(
                set(encoded) & (set(rows["select"]) if version is C3 else select_c2),
                name,
            )
        self.assertEqual(self.fits[-2][2], rows["train"])  # M3
        self.assertEqual(self.fits[-1][2], rows["old"])  # M4
        self.assertEqual(self.fits[-3][2], [project_c2(x) for x in rows["train"]])
        for k in range(1, 6):
            s = r["subsets"][str(k)]
            small, half = set(s["m1"]["games"]), set(s["m1h"]["games"])
            self.assertLess(small, half)
            self.assertEqual({split[g] for g in half}, {"train"})
            self.assertLess(used[f"model.m1.k{k}.txt"], used[f"model.m1h.k{k}.txt"])
            self.assertLess(used[f"model.m1h.k{k}.txt"], used["model.m2.txt"])
            # Canonical row order, whatever the subset order.
            order = [project_c2(x) for x in rows["train"]]
            fit = next(f[2] for f in self.fits if f[0] == f"model.m1.k{k}.txt")
            at = [order.index(x) for x in dict.fromkeys(fit)]
            self.assertEqual(at, sorted(at))

    def test_unstalled_fits_are_those_of_the_old_mode_byte_for_byte(self):
        for name, version, encoded in self.fits:
            record = {}
            path = self.tmp / f"old-mode-{name}"
            model = fit_model(
                WORKER, encoded, path, timeout=60, version=version, stats=record
            )
            self.assertEqual(model, (self.done / name).read_bytes())
            new = self.result["fits"][name[6:-4]]
            self.assertEqual(record, {k: new[k] for k in record})

    def test_a_stalled_fit_is_finished_recorded_and_verified(self):
        # This M1 size stalls on rounding in one of the five orders.
        config = replace(self.config, data=replace(self.config.data, m1_rows=124))
        fits = {}
        real = s2.fit_model

        def keep(worker, rows, path, **kw):
            fits[path.name[6:-4]] = list(rows), kw["version"]
            return real(worker, rows, path, **kw)

        with patch.object(s2, "fit_model", keep):
            r = fx.rehearse(self.root, self.out, WORKER, config)
        self.assertEqual(r["polished_fits"], ["m1.k3"])
        fit = r["fits"]["m1.k3"]
        self.assertEqual((fit["stalled"], fit["updates"]), ("line-search", 1))
        rows, version = fits["m1.k3"]
        with self.assertRaisesRegex(WorkerError, "line search failed"):
            fit_model(WORKER, rows, self.tmp / "x", timeout=60, version=version)
        self.assertFalse((self.tmp / "x").exists())
        self.assertLessEqual(self.gradient(rows, fit["weights"]), 1.001e-9)
        self.assertEqual(s2.verify(self.out, WORKER, config)["verified"], True)

        # Other weights with every digest and record kept consistent: only evaluating
        # them again shows that they are not stationary.
        path = self.out / "model.m1.k3.txt"
        header, first, rest = path.read_bytes().split(b" ", 2)
        moved = repr(float(first) + 1e-6).encode()
        path.write_bytes(b" ".join((header, moved, rest)))
        result = self.saved()
        result["files"][path.name] = s2.cg._artifact(self.out, path.name)
        result["fits"]["m1.k3"]["model_sha256"] = _file_digest(path)
        result["fits"]["m1.k3"]["weights"][0] = float(moved)
        (self.out / "result.json").write_bytes(s2._json(result))
        with self.assertRaisesRegex(ValueError, "fit stationarity"):
            s2.verify(self.out, WORKER, config)

    def gradient(self, rows, w):
        """The largest |gradient| of C2 weights, computed here and not by the worker."""
        parsed = [split_row_v3(r) for r in rows]
        local = s2.dm.feature_vectors(
            WORKER, [d1(request) for _, request, _, _ in parsed], self.config.limits
        )
        terms = [[] for _ in w]
        for (label, _, legal, columns), shape in zip(parsed, local, strict=True):
            x = {a: [*shape[a], *c] for a, c in zip(legal, columns, strict=True)}
            score = {a: math.fsum(map(float.__mul__, w, v)) for a, v in x.items()}
            top = max(score.values())
            p = {a: math.exp(s - top) for a, s in score.items()}
            z = math.fsum(p.values())
            for i, t in enumerate(terms):
                t.append(math.fsum(p[a] / z * x[a][i] for a in x) - x[label][i])
        return max(
            abs(math.fsum(t) / len(rows) + 0.01 * v)
            for t, v in zip(terms, w, strict=True)
        )

    def test_old_rows_are_those_of_the_c2_path(self):
        # The fixture built them with `training_row_v3`; here they come from `T4` rows.
        old = (self.done / "old.rows").read_bytes().splitlines(keepends=True)
        self.assertEqual(
            sha256(b"".join(map(project_c2, old))).hexdigest(),
            self.config.expected.old_g_rows_sha256,
        )

    def test_verify_recomputes_and_notices_changes(self):
        self.assertEqual(s2.verify(self.done, WORKER, self.config)["verified"], True)
        assert_no_children(self)
        with self.assertRaises(ValueError):
            s2.verify(self.done, WORKER, replace(self.config, rule=stats.Rule()))

        def edited(name, edit):
            shutil.rmtree(self.out, ignore_errors=True)
            shutil.copytree(self.done, self.out)
            path = self.out / name
            path.write_bytes(edit(path.read_bytes()))
            if name != "result.json":  # a consistent forgery of the file digests
                result = self.saved()
                result["files"][name] = s2.cg._artifact(self.out, name)
                (self.out / "result.json").write_bytes(s2._json(result))
            with self.assertRaises(ValueError, msg=name):
                s2.verify(self.out, WORKER, self.config)

        edited(
            "predictions.jsonl", lambda b: b.replace(b'"tie": false', b'"tie": true', 1)
        )
        edited("model.m2.txt", lambda b: b.replace(b" ", b" 0.5 ", 1))
        edited("train.rows", lambda b: b.split(b"\n", 1)[1])

        def ordinal(b):  # of a SELECT row: it moves to another reported group
            lines = b.splitlines(keepends=True)
            at = next(
                i
                for i, line in enumerate(lines)
                if b'"set": "select"' in line and b'"ordinal": 1,' in line
            )
            lines[at] = lines[at].replace(b'"ordinal": 1,', b'"ordinal": 9,')
            return b"".join(lines)

        edited("index.jsonl", ordinal)

        def result_with(change):
            def edit(b):
                doc = json.loads(b)
                change(doc)
                return s2._json(doc)

            return edit

        for change in (
            lambda d: d["select"]["judgment"].update(volume="other"),
            lambda d: d["config"]["fields"]["rule"].update(volume_margin=0.5),
            lambda d: d["identity"].update(lisjong_revision="0" * 40),
            lambda d: d["identity"].update(parent_manifest="0" * 64),
            lambda d: d["fits"]["m2"].update(rows=1),
            lambda d: d["fits"]["m2"].update(max_gradient=1e-3),
            lambda d: d["fits"]["m2"]["weights"].reverse(),
            lambda d: d["fits"]["m2"].update(max_gradient=0.0),
            lambda d: d["fits"]["m2"].update(objective=0.5),
            lambda d: d["fits"]["m2"].update(stalled="line-search"),
            lambda d: d["fits"]["m2"].update(solver="newton-v1"),
            lambda d: d.update(polished_fits=["m2"]),
            lambda d: d["config"]["fields"]["solver"].update(tolerance=1e-6),
            lambda d: d["missingness"]["excluded"].update(games=1),
            lambda d: d["games"][0].update(teachers=[[0, 1]]),
        ):
            edited("result.json", result_with(change))
        edited(
            "source-manifest.json",
            lambda b: b.replace(b'"sha256": "', b'"sha256": "0', 1),
        )
        edited("index.jsonl", lambda b: b.replace(b'"bot": 245', b'"bot": 552', 1))
        with self.assertRaises(ValueError):
            s2.verify(self.done, WORKER, self.config, learning_revision="0" * 40)

        # An old row with another teacher label, with every recorded digest updated.
        shutil.rmtree(self.out, ignore_errors=True)
        shutil.copytree(self.done, self.out)
        path = self.out / "old.rows"
        first, rest = path.read_bytes().split(b"\n", 1)
        fields = first.split(b" ")
        fields[1] = next(a for a in fields[5].split(b",") if a != fields[1])
        path.write_bytes(b" ".join(fields) + b"\n" + rest)
        result = self.saved()
        result["files"]["old.rows"] = s2.cg._artifact(self.out, "old.rows")
        result["fits"]["m4"]["rows_sha256"] = _file_digest(path)
        (self.out / "result.json").write_bytes(s2._json(result))
        with self.assertRaisesRegex(ValueError, "old G rows"):
            s2.verify(self.out, WORKER, self.config)

    def test_a_second_run_reproduces_everything_but_the_clock(self):
        again = fx.rehearse(self.root, self.out, WORKER, self.config)
        for key in ("games", "subsets", "dependence", "select", "support"):
            self.assertEqual(
                json.loads(json.dumps(again[key])),
                json.loads(json.dumps(self.result[key])),
            )
        self.assertEqual(
            {k: v for k, v in again["files"].items()}, self.result["files"]
        )
        with self.assertRaises(ValueError):  # an output directory is used once
            fx.rehearse(self.root, self.out, WORKER, self.config)

    def test_identities_are_checked_before_any_output(self):
        exp = self.config.expected
        for name in (
            "arena_revision",
            "python",
            "riichienv",
            "lisjong_revision",
            "native_extension",
            "lisjong_tree",
            "old_worker",
            "m0_model",
            "old_manifest",
            "old_train_rows",
            "gate_version",
            "feature_version",
        ):
            with self.subTest(name):
                self.refused(
                    replace(self.config, expected=replace(exp, **{name: "0" * 64}))
                )
        self.refused(worker_sha256="0" * 64)
        self.refused(s2.CONFIG)  # synthetic games never run under the real config
        plan = self.config.data
        for change in (
            {"parent_manifest": "0" * 64},
            {"train_digest": "0" * 64},
            {"select_digest": "0" * 64},
            {"train_seats": plan.train_seats + 1},
            {"seats_per_teacher": plan.seats_per_teacher + 1},
            {"games": plan.games + 1},
        ):
            with self.subTest(change):
                self.refused(replace(self.config, data=replace(plan, **change)))

    def test_manifest_entries_that_are_not_the_fixed_teachers_stop(self):
        def seat(g):
            return next(
                s for s in g["seats"] if s["seat"] == g["selected_for"][0]["seat"]
            )

        edits = {
            "ended before the license": lambda g: g.update(
                played_at_utc_end="2026-12-12 23:59:59"
            ),
            "acquired before the end": lambda g: g["log"].update(
                retrieved_at="2026-12-13T00:00:01+00:00"
            ),
            "other bot": lambda g: seat(g).update(bot_id=7),
            "other operator": lambda g: seat(g).update(owner_name="x"),
            "disconnected": lambda g: seat(g).update(is_disconnected=True),
            "penalized": lambda g: seat(g).update(is_penalized=True),
            "unknown problem": lambda g: g.update(problems=["lifecycle"]),
            "broken lifecycle": lambda g: g["validation"].update(lifecycle_valid=False),
            "other url": lambda g: g["log"].update(url="https://example.com/x"),
            "other path": lambda g: g["log"].update(path="../x"),
            "bad digest": lambda g: g["log"].update(sha256="xyz"),
        }
        for name, edit in edits.items():
            with self.subTest(name):
                root = self.tmp / "manifest-edit"
                shutil.rmtree(root, ignore_errors=True)
                (root / "source").mkdir(parents=True)
                manifest = copy.deepcopy(self.manifest)
                edit(manifest["games"][0])
                plan = fx.pin(root / "source", manifest, self.config.data)
                with self.assertRaises(Stop):
                    data.convert_manifest(
                        (root / "source/manifest.json").read_bytes(), plan
                    )

    def test_converted_manifest_keeps_provenance_and_only_selected_seats(self):
        m = json.loads((self.done / "source-manifest.json").read_bytes())
        self.assertEqual(m["parent"]["sha256"], self.config.data.parent_manifest)
        self.assertEqual(m["source"]["license"], "CC-BY-4.0")
        self.assertTrue(m["source"]["attribution"] and m["source"]["changes"])
        self.assertEqual({t["bot_version"] for t in m["teachers"]}, {"unknown"})
        self.assertEqual(
            sum(len(g["teachers"]) for g in m["games"]),
            4 * self.config.data.seats_per_teacher,
        )

    def without_one_game(self, split):
        gid = next(
            g["game_id"]
            for g in self.result["games"]
            if g["split"] == split and len(g["teachers"]) == 1
        )

        def triple_ron(events):
            events[-3]["reason"] = "sanchaho"

        return gid, *self.copy(self.replace_log(gid, triple_ron))

    def test_an_excluded_train_game_leaves_every_subset(self):
        gid, root, config = self.without_one_game("train")
        # Stopped at the first fit: what precedes it is the point here.
        with (
            patch.object(s2, "fit_model", side_effect=WorkerError("stop here")),
            self.assertRaises(WorkerError),
        ):
            fx.rehearse(root, self.out, WORKER, config)
        r = self.saved()
        self.assert_excluded(r, gid)
        for s in r["subsets"].values():
            self.assertNotIn(gid, s["m1h"]["games"])
            self.assertEqual(len(s["m1h"]["games"]), config.data.half_games)
        # One more than allowed stops, and so does a loss on one teacher.
        shutil.rmtree(self.out)
        none = replace(config, data=replace(config.data, max_unsupported=0))
        self.assertIn("too many unsupported", self.stopped(config=none, root=root))
        shutil.rmtree(self.out)
        none = replace(config, data=replace(config.data, max_lost_seats_per_teacher=0))
        self.assertIn("one teacher", self.stopped(config=none, root=root))

    def test_an_excluded_select_game_changes_no_fit(self):
        gid, root, config = self.without_one_game("select")
        r = fx.rehearse(root, self.out, WORKER, config)
        self.assert_excluded(r, gid)
        for name, fit in r["fits"].items():
            self.assertEqual(
                fit["model_sha256"], self.result["fits"][name]["model_sha256"]
            )
        self.assertEqual(
            r["select"]["comparison"]["games"],
            self.result["select"]["comparison"]["games"] - 1,
        )
        self.assertEqual(s2.verify(self.out, WORKER, config)["verified"], True)

    def assert_excluded(self, r, gid):
        record = next(g for g in r["games"] if g["game_id"] == gid)
        self.assertEqual(
            (record["supported"], record["reason"], record["g_rows"]),
            (False, "triple_ron_draw_without_individual_hora", 0),
        )
        self.assertEqual(r["missingness"]["excluded"]["games"], 1)
        # The split stays: no other game moves and none is added.
        self.assertEqual(
            [(g["game_id"], g["split"]) for g in r["games"]],
            [(g["game_id"], g["split"]) for g in self.result["games"]],
        )

    def test_records_that_contradict_the_game_stop(self):
        gid = self.result["games"][0]["game_id"]

        def wrong_uuid(events):
            events[0]["game_uuid"] = "another"

        root, config = self.copy(self.replace_log(gid, wrong_uuid))
        self.assertIn("UUID", self.stopped(config=config, root=root))

    def test_a_discard_outside_the_legal_set_stops(self):
        gid = self.result["games"][0]["game_id"]

        def not_held(events):
            at = next(i for i, e in enumerate(events) if e["type"] == "dahai")
            hand = events[1]["tehais"][events[at]["actor"]]
            absent = next(t for t in ("1m", "9p", "E", "9s") if t not in hand)
            events[at].update(pai=absent, tsumogiri=False)

        root, config = self.copy(self.replace_log(gid, not_held))
        reason = self.stopped(config=config, root=root)
        self.assertIn("the record contradicts the replay", reason)

    def test_a_log_that_is_not_the_manifest_digest_stops(self):
        def change(manifest, games):
            path = games / f"{self.result['games'][0]['game_id']}.jsonl.gz"
            path.write_bytes(path.read_bytes() + b"\0")

        root, config = self.copy(change)
        self.assertIn("digest", self.stopped(ValueError, config=config, root=root))

    def test_other_old_rows_stop(self):
        exp = self.config.expected
        for change in (
            {"old_g_rows_sha256": "0" * 64},
            {"old_g_rows_by_game": (1,) * 8},
        ):
            shutil.rmtree(self.out, ignore_errors=True)
            config = replace(self.config, expected=replace(exp, **change))
            self.assertIn("not those of #19", self.stopped(config=config))

    def test_a_worker_that_answers_m0_differently_stops(self):
        real = s2.cg.responses
        calls = []

        def other(*args):
            lines, usage = real(*args)
            calls.append(1)
            return (lines[::-1] if len(calls) == 2 else lines), usage

        with patch.object(s2.cg, "responses", other):
            self.assertIn("answers M0 differently", self.stopped())

    def test_floors_and_dependence_stop_before_a_fit(self):
        plan = replace(self.config.data, min_select_rows=10_000)
        self.assertIn("select", self.stopped(config=replace(self.config, data=plan)))
        shutil.rmtree(self.out)
        rule = replace(self.config.rule, min_tanyao_residual=2.0)
        reason = self.stopped(config=replace(self.config, rule=rule))
        self.assertIn("linear function", reason)

    def test_limits_stop(self):
        limits = replace(self.config.limits, max_run_seconds=0.5)
        config = replace(self.config, limits=limits)
        with self.assertRaises(Stop):
            fx.rehearse(self.root, self.out, WORKER, config)
        if self.out.exists():
            self.assertIn("wall-time", self.saved()["stop_reason"])
        assert_no_children(self)

    def test_the_output_limit_leaves_room_for_the_result(self):
        size = sum(f["bytes"] for f in self.result["files"].values())
        limits = replace(
            self.config.limits,
            max_run_bytes=size + self.config.limits.max_output_bytes - 1,
        )
        with self.assertRaisesRegex(Stop, "disk limit"):
            fx.rehearse(
                self.root, self.out, WORKER, replace(self.config, limits=limits)
            )

    def test_the_command_line_names_the_config(self):
        for command in (
            ["run", "s", "i", "m", "o", "--worker-sha256", "0", "--old-worker", "w"],
            ["check", "s", "i", "m", "--worker-sha256", "0", "--old-worker", "w"],
            ["verify", "o"],
        ):
            words = ["--worker", "w", "--learning-revision", "0"]
            with self.assertRaisesRegex(Stop, "not the one fixed"):
                s2.main([*command, *words, "--config-sha256", "0" * 64])

    def test_the_check_command_passes_and_writes_nothing(self):
        initial, source = self.root / "initial", self.root / "source"
        revision = self.result["code"]["commit"]

        def check(worker_sha256):
            words = [source, initial, self.root / "m0.txt", "--worker", *WORKER]
            words += ["--worker-sha256", worker_sha256, "--old-worker", *WORKER]
            words += ["--learning-revision", revision]
            words += ["--config-sha256", self.config.digest()]
            return s2.main(["check", *map(str, words)])

        before = sorted(self.root.rglob("*"))
        # The fixture's parent manifest is not the real one, so neither may it be "fixed".
        with (
            patch.object(s2, "CONFIG", self.config),
            patch.object(data, "DataPlan", lambda: self.config.data),
            patch.object(s2, "_provenance", lambda *a, **k: {"commit": revision}),
            patch("builtins.print"),
        ):
            self.assertEqual(check(_file_digest(WORKER[0])), 0)
            with self.assertRaisesRegex(Stop, "worker differs"):
                check("0" * 64)
        self.assertEqual(sorted(self.root.rglob("*")), before)

    def test_a_stop_keeps_the_fits_before_it(self):
        real, calls = s2.fit_model, []

        def third_fails(*args, **kw):
            calls.append(1)
            if len(calls) == 3:
                raise WorkerError("line search failed; newton-polish-v1 refused: x")
            return real(*args, **kw)

        with (
            patch.object(s2, "fit_model", third_fails),
            self.assertRaises(WorkerError),
        ):
            fx.rehearse(self.root, self.out, WORKER, self.config)
        saved = self.saved()
        self.assertEqual(list(saved["fits"]), ["m1.k1", "m1.k2"])
        self.assertEqual(saved["fit_in_progress"], "m1.k3")
        self.assertIn("newton-polish-v1 refused", saved["stop_reason"])

    def test_a_failed_fit_is_final(self):
        calls = []

        def failing(*args, **kw):
            calls.append(args[2].name)
            raise WorkerError("fit did not converge")

        with patch.object(s2, "fit_model", failing), self.assertRaises(WorkerError):
            fx.rehearse(self.root, self.out, WORKER, self.config)
        self.assertEqual(calls, ["model.m1.k1.txt"])  # no retry, no other fit
        saved = self.saved()
        self.assertEqual(saved["status"], "stopped")
        self.assertNotIn("select", saved)
        self.assertFalse((self.out / "predictions.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
