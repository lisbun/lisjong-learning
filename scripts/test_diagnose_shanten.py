"""Issue #12 stage A diagnosis on synthetic rows and the real Rust worker. No real data.

Build first: `cargo build --locked`. Needs Python 3.14 with the pinned lisjong
(`policy_contract`, `structural_efficiency` and the native extension).
"""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from lisjong.hand_evaluation import calculate_shanten
from lisjong.policy_contract import Seat
from lisjong.structural_efficiency import (
    StructuralShantenEvaluator,
    evaluate_post_discard_hands,
)

from adapters import synthetic
from adapters.discard_policy import Route, _action, _route, training_row
from adapters.run import PLAN, Stop, _file_digest, run, split_row, synthetic_manifest
from adapters.test_process import WORKER, assert_no_children
from adapters.worker import ScoreProcess
from scripts import diagnose_shanten as diag
from scripts.diagnose_shanten import (
    CONFIG,
    TILES,
    Config,
    Expected,
    Limits,
    RowFacts,
    Rule,
    Tally,
    diagnose,
    diagnose_row,
    judge,
    parse_request,
    post_discard_shanten,
)

SEAT = Seat(0)
t = synthetic.tile


def setUpModule():
    from adapters import test_process

    test_process.setUpModule()


def row_for(hand, drawn):
    """A real training row through the existing v1 projection (teacher = first legal)."""
    d = synthetic.context(SEAT, hand, drawn, synthetic.discards(SEAT, hand, drawn))
    return d, split_row(training_row(d, d.legal_actions[0]))


# 123m 456m 789m 123p 5p + drawn 9s: discarding 5p or 9s is tenpai (tanki).
TENPAI = [t(k) for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13)] + [t(26)]


class ParseTests(unittest.TestCase):
    def test_tile_ids_are_the_worker_encoding(self):
        self.assertEqual(sorted(TILES), list(range(37)))
        self.assertTrue(all(TILES[i].is_red for i in (34, 35, 36)))
        self.assertEqual(
            [diag._base(i) for i in (34, 35, 36, 4, 33)], [4, 13, 22, 4, 33]
        )

    def test_valid_request(self):
        _, (_, request, legal) = row_for(TENPAI, t(26))
        drawn, hand, parsed = parse_request(request)
        self.assertEqual((drawn, len(hand), list(parsed)), (26, 14, legal))

    def test_malformed_requests_fail_closed(self):
        hand = "0,1,2,3,4,5,6,7,8,9,10,11,13,26"
        cases = [
            b"T1 52 D1 26 " + hand.encode() + b" 26,52\n",
            b"D1 26 " + hand.encode() + b" 3,52\n",  # tsumogiri of a tile not drawn
            b"D1 26 " + hand.encode() + b" 30,52\n",  # 7p not in hand
            b"D1 26 " + hand.encode() + b" 52,26\n",  # not ascending
            b"D1 26 " + hand.encode() + b" 52\n",  # one legal action
            b"D1 26 " + hand.encode() + b" 26,26\n",  # duplicate
            b"D1 26 0,1,2,3,4,5,6,7,8,9,10,11,26 0,52\n",  # 13 tiles with a draw
            b"D1 27 " + hand.encode() + b" 0,54\n",  # drawn tile not in hand
            b"D1 26 0,4,4,4,4,34,6,7,8,9,10,11,26,27 0,52\n",  # five copies of 5m
            b"D1 26 " + hand.encode() + b" 0,52",  # no newline
            b"D1 26 " + hand.encode() + b" 0,x\n",
            b"D1 37 " + hand.encode() + b" 0,52\n",  # unknown tile ID
        ]
        for request in cases:
            with self.subTest(request=request), self.assertRaises(ValueError):
                parse_request(request)


class ShantenTests(unittest.TestCase):
    def test_delta_and_minimum_types(self):
        _, (teacher, request, legal) = row_for(TENPAI, t(26))
        s = post_discard_shanten(parse_request(request)[1], tuple(legal))
        self.assertEqual(s[2 * 26 + 1], 0)  # tsumogiri 9s
        self.assertEqual(s[2 * 13], 0)  # 5p from hand
        self.assertEqual(s[0], 1)  # 1m
        f = diagnose_row(2 * 13, request, 0)
        self.assertEqual((f.min_shanten, f.teacher_delta, f.v1_delta), (0, 0, 1))
        self.assertEqual((f.min_actions, f.min_types), (2, 2))
        self.assertEqual(f.relation, "different_type")

    def test_red_and_ordinary_five_and_both_flags_count_one_type(self):
        # 123m 456m 789m 11p + 5p, red 5p, drawn 5p: every discard keeps tenpai, and
        # the three 5p actions leave the same structure (13 actions, 11 base types).
        hand = [t(k) for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 13)]
        hand += [t(13, red=True), t(13)]
        _, (_, request, legal) = row_for(hand, hand[-1])
        self.assertEqual(legal, sorted({0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 26, 27, 70}))
        f = diagnose_row(26, request, 27)
        self.assertTrue(f.same_tile_both_flags and f.red_and_ordinary)
        self.assertEqual((f.min_actions, f.min_types), (13, 11))
        self.assertEqual(f.relation, "tsumogiri_only")
        self.assertEqual(diagnose_row(26, request, 70).relation, "red_only")
        self.assertEqual(diagnose_row(26, request, 26).relation, "same_action")

    def test_hand_after_calls_uses_standard_shanten(self):
        # 11 concealed tiles (one call): the shanten of the remaining 10 tiles.
        hand = [t(k) for k in (0, 0, 9, 9, 18, 18, 27, 27, 28, 28, 31)]
        _, (_, request, legal) = row_for(hand, hand[-1])
        s = post_discard_shanten(parse_request(request)[1], tuple(legal))
        self.assertEqual(s[2 * 31 + 1], calculate_shanten(hand[:-1]))
        self.assertEqual(set(s.values()), {2})

    def test_matches_lisjong_evaluate_post_discard_hands(self):
        # The rows carry the same facts as the PolicyInput the live policy sees.
        checked = 0
        for game in synthetic.games(10):
            for seat in Seat:
                for d, teacher, _, _ in synthetic.decisions(game.game_id, seat):
                    if _route(d) is not Route.MODEL:
                        continue
                    _, request, legal = split_row(training_row(d, teacher))
                    got = post_discard_shanten(parse_request(request)[1], tuple(legal))
                    want = {
                        _action(e.action): e.post_discard_shanten
                        for e in evaluate_post_discard_hands(
                            d.input, d.legal_actions, StructuralShantenEvaluator()
                        )
                    }
                    self.assertEqual(got, want)
                    checked += 1
        self.assertEqual(checked, 10 * 4 * synthetic.TURNS)

    def test_choice_outside_legal_set_fails(self):
        _, (_, request, _) = row_for(TENPAI, t(26))
        with self.assertRaises(ValueError):
            diagnose_row(1, request, 0)


def facts(t_delta, v_delta, relation="different_type", min_types=2):
    return RowFacts(1, t_delta, v_delta, 2, min_types, relation, False, False)


class TallyAndRuleTests(unittest.TestCase):
    def test_tally_counts_and_denominators(self):
        tally = Tally()
        for f in (
            facts(0, 0),
            facts(0, 0, "same_action", 1),
            facts(0, 1),
            facts(2, 0),
            facts(1, 1, "tsumogiri_only"),
        ):
            tally.add(f)
        doc = tally.document()
        c = doc["counts"]
        self.assertEqual(doc["rows"], 5)
        self.assertEqual((c["teacher_min"], c["v1_min"]), (3, 3))
        self.assertEqual(
            [
                c[k]
                for k in ("both_min", "teacher_only_min", "v1_only_min", "neither_min")
            ],
            [2, 1, 1, 1],
        )
        self.assertEqual(c["both_min_different_type"], 1)
        self.assertEqual(c["multiple_min_types"], 4)
        self.assertEqual(doc["histograms"]["teacher_delta"], {"0": 3, "1": 1, "2": 1})
        self.assertEqual(doc["rates"]["teacher_mean_delta"], 3 / 5)
        self.assertEqual(doc["rates"]["imitation_agreement"], 1 / 5)
        self.assertEqual(
            doc["by_min_shanten"], {"1": {"rows": 5, "teacher_min": 3, "v1_min": 3}}
        )

    def overall(self, teacher_only, v1_only, both_diff, n=100):
        tally = Tally()
        for _ in range(teacher_only):
            tally.add(facts(0, 1))
        for _ in range(v1_only):
            tally.add(facts(1, 0))
        for _ in range(both_diff):
            tally.add(facts(0, 0))
        for _ in range(n - teacher_only - v1_only - both_diff):
            tally.add(facts(0, 0, "same_action", 1))
        return tally.document()

    def games(self, higher, total=8):
        return [
            {"counts": {"teacher_min": 5 if i < higher else 4, "v1_min": 4}}
            for i in range(total)
        ]

    def test_rule_boundaries(self):
        rule = Rule()
        met = judge(self.overall(5, 2, 0), self.games(6), rule)
        self.assertEqual(met["recommendation"], "propose_stage_b")
        self.assertEqual(
            (met["teacher_only_min_share"], met["net_min_rate_gap"]), (0.05, 0.03)
        )
        for overall, games in (
            (self.overall(4, 1, 0), self.games(6)),  # teacher-only share below 5%
            (self.overall(5, 3, 0), self.games(6)),  # net gap below 3 points
            (self.overall(5, 2, 0), self.games(5)),  # direction in 5 of 8 games
        ):
            self.assertEqual(
                judge(overall, games, rule)["recommendation"],
                "hold_stage_b_defense_or_other_candidate",
            )
        room = judge(self.overall(0, 0, 10), self.games(0), rule)
        self.assertTrue(room["same_shanten_room_met"])
        self.assertEqual(room["recommendation"], "hold_stage_b_same_shanten_candidate")
        self.assertFalse(
            judge(self.overall(0, 0, 9), self.games(0), rule)["same_shanten_room_met"]
        )

    def test_equal_rates_do_not_count_as_direction(self):
        games = [{"counts": {"teacher_min": 4, "v1_min": 4}}] * 8
        self.assertEqual(
            judge(self.overall(5, 2, 0), games, Rule())[
                "games_teacher_min_rate_higher"
            ],
            0,
        )


class DiagnoseTests(unittest.TestCase):
    """The real worker on a synthetic rehearsal run. Validation rows are removed first."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.source = base / "run"
        run(
            synthetic_manifest(),
            synthetic.replay,
            cls.source,
            WORKER,
            require_clean=False,
        )
        (cls.source / "validation.rows").unlink()  # proves it is never opened
        rows = (cls.source / "train.rows").read_bytes().splitlines()
        cls.config = Config(
            expected=replace(
                Expected(),
                run_json=_file_digest(cls.source / "run.json"),
                manifest=_file_digest(cls.source / "manifest.json"),
                train_rows=_file_digest(cls.source / "train.rows"),
                model=_file_digest(cls.source / "model.txt"),
                worker=_file_digest(WORKER[0]),
                plan=PLAN.digest(),
                train_rows_count=len(rows),
            ),
            limits=Limits(),
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.out = Path(self.tmp.name) / f"out-{self._testMethodName}"

    def copy_run(self):
        copy = Path(self.tmp.name) / f"run-{self._testMethodName}"
        copy.mkdir()
        for p in self.source.iterdir():
            (copy / p.name).write_bytes(p.read_bytes())
        return copy

    def test_completes_and_records_counts(self):
        sent = []

        class Recording(ScoreProcess):
            def write(self, data):
                sent.append(data)
                return super().write(data)

        with patch.object(diag, "ScoreProcess", Recording):
            result = diagnose(self.source, self.out, WORKER, self.config)
        assert_no_children(self)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(json.loads((self.out / "result.json").read_bytes()), result)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["result.json"])
        record = json.loads((self.source / "run.json").read_bytes())
        train = [g for g in record["games"] if g["split"] == "train"]
        self.assertEqual(
            [(g["game_id"], g["rows"]) for g in result["games"]],
            [(g["game_id"], g["model_rows"]) for g in train],
        )
        n = self.config.expected.train_rows_count
        self.assertEqual(result["overall"]["rows"], n)
        self.assertEqual(result["train_metrics"], record["metrics"]["train"])
        self.assertEqual(
            result["overall"]["counts"]["same_action"],
            round(record["metrics"]["train"]["accuracy"] * n),
        )
        c = result["overall"]["counts"]
        self.assertEqual(
            sum(
                c[k]
                for k in ("both_min", "teacher_only_min", "v1_only_min", "neither_min")
            ),
            n,
        )
        self.assertEqual(
            sum(
                c[k]
                for k in ("same_action", "tsumogiri_only", "red_only", "different_type")
            ),
            n,
        )
        # Model line, then exactly one label-free request per row.
        self.assertTrue(sent[0].startswith(b"discard-linear-v1 "))
        self.assertEqual(len(sent), 1 + n)
        self.assertTrue(all(s.startswith(b"D1 ") and b"T1" not in s for s in sent[1:]))
        self.assertIn(
            result["judgment"]["recommendation"],
            {
                "propose_stage_b",
                "hold_stage_b_same_shanten_candidate",
                "hold_stage_b_defense_or_other_candidate",
            },
        )

    def test_identity_mismatches_stop_before_output(self):
        changes = {
            "run_json": {"run_json": "0" * 64},
            "worker": {"worker": "0" * 64},
            "model": {"model": "0" * 64},
            "rows": {"train_rows_count": self.config.expected.train_rows_count + 1},
            "games": {"train_games": 7},
            "shanten": {"structural_efficiency": "0" * 64},
        }
        for name, change in changes.items():
            config = replace(
                self.config, expected=replace(self.config.expected, **change)
            )
            with self.subTest(name), self.assertRaises(Stop):
                diagnose(self.source, self.out, WORKER, config)
            self.assertFalse(self.out.exists())

    def test_changed_rows_stop(self):
        copy = self.copy_run()
        data = bytearray((copy / "train.rows").read_bytes())
        data[3] ^= 1
        (copy / "train.rows").write_bytes(bytes(data))
        with self.assertRaises(Stop):
            diagnose(copy, self.out, WORKER, self.config)
        self.assertFalse(self.out.exists())

    def test_fixed_config_refuses_synthetic_and_existing_output(self):
        with self.assertRaises(Stop):
            diagnose(self.source, self.out, WORKER, CONFIG)
        self.out.mkdir()
        with self.assertRaises(ValueError):
            diagnose(self.source, self.out, WORKER, self.config)

    def test_output_limit_is_a_stop(self):
        config = replace(self.config, limits=Limits(max_output_bytes=100))
        with self.assertRaises(Stop):
            diagnose(self.source, self.out, WORKER, config)
        result = json.loads((self.out / "result.json").read_bytes())
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["stop_reason"], "Stop: output too large")

    def test_failure_after_start_is_recorded_as_stopped(self):
        calls = []

        def broken(*args):
            calls.append(args)
            if len(calls) == 5:
                raise ValueError("synthetic failure")
            return diagnose_row(*args)

        with patch.object(diag, "diagnose_row", broken), self.assertRaises(ValueError):
            diagnose(self.source, self.out, WORKER, self.config)
        assert_no_children(self)
        result = json.loads((self.out / "result.json").read_bytes())
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["stop_reason"], "ValueError: synthetic failure")
        self.assertNotIn("overall", result)


if __name__ == "__main__":
    unittest.main()
