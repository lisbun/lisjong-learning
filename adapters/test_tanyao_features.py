"""Issue #25 C3 column, rows and worker path on hand-made decisions. No real data.

Run from the Learning root after `cargo build --locked`, with a lisjong that exports
`calculate_restricted_standard_shanten` (lisjong #400).
"""

import random
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from lisjong.hand_evaluation import calculate_restricted_standard_shanten
from lisjong.policy_contract import RiichiAction, Seat

from adapters import semantic_features as sf
from adapters import tanyao_features as tf
from adapters.discard_policy import C0, C2, C3, _action, _kind
from adapters.one_player_policies import check_batch_model
from adapters.synthetic import context, discards, tile
from adapters.test_monzen_gate import CHIITOI, FAR, KOKUSHI, ONE_AWAY, turn
from adapters.test_process import WORKER, assert_no_children
from adapters.worker import ScoreProcess, fit_model
from scripts import compare_genbutsu as cg


def setUpModule():
    from adapters import test_process

    test_process.setUpModule()


def decision(kinds, reds=()):
    """Seat 0 with 14 kinds (last drawn); `reds` are positions of red fives."""
    tiles = [tile(k, n in reds) for n, k in enumerate(kinds)]
    return context(Seat(0), tiles, tiles[-1], discards(Seat(0), tiles, tiles[-1]))


def by_kind(d, values):
    out = {}
    for a in d.legal_actions:
        out.setdefault(_kind(a.tile.tile_type), set()).add(values[_action(a)])
    return out


class ColumnTests(unittest.TestCase):
    def test_hand_worked_distances_and_gaps(self):
        # 234567m 234p 67s + 1z 1z + 9p. Simples held: 3 sets and 67s.
        # Discarding an honor or 9p leaves 11 simples: one tile for 67s, two for a pair.
        d = decision((1, 2, 3, 4, 5, 6, 10, 11, 12, 23, 24, 27, 27, 17))
        t = by_kind(d, tf.tanyao_distances(d))
        self.assertEqual((t[27], t[17]), ({2}, {2}))
        self.assertEqual(t[23], {3})  # 6s: the lone 7s needs two more tiles
        gaps = by_kind(d, tf.tanyao_gaps(tf.tanyao_distances(d)))
        self.assertEqual((gaps[27], gaps[17], gaps[23]), ({0.0}, {0.0}, {0.5}))

    def test_minimum_runs_over_every_legal_discard(self):
        # 123m 789m 123p 11z 5s + 8s 9s: the fastest hand is not the tanyao hand.
        d = decision((0, 1, 2, 6, 7, 8, 9, 10, 11, 27, 27, 22, 25, 26))
        t = tf.tanyao_distances(d)
        low = min(t.values())
        for a, gap in tf.tanyao_gaps(t).items():
            self.assertEqual(gap, min(t[a] - low, 2) / 2)
        shanten = {
            a: v[sf.COLUMNS.index("shanten_gap")]
            for a, v in sf.semantic_columns(d).items()
        }
        # The tanyao minimum is also reached outside the minimum-shanten discards.
        self.assertTrue(any(t[a] == low and shanten[a] > 0 for a in t))

    def test_red_and_ordinary_fives_share_the_column(self):
        kinds = (1, 2, 3, 4, 13, 13, 10, 11, 12, 22, 23, 24, 27, 30)
        plain = tf.tanyao_distances(decision(kinds))
        red = decision(kinds, reds=(4,))
        got = tf.tanyao_distances(red)
        self.assertEqual(by_kind(red, got)[13], {plain[26]})
        self.assertIn(2 * 35, got)  # the red 5p is its own action

    def test_gap_is_zero_or_half_and_matches_the_public_calculation(self):
        rng = random.Random(25)
        deck = [k for k in range(34) for _ in range(4)]
        for _ in range(300):
            kinds = rng.sample(deck, 14)
            d = decision(kinds)
            t = tf.tanyao_distances(d)
            for a in d.legal_actions:
                rest = list(d.input.own_hand.concealed_tiles)
                rest.remove(a.tile)
                self.assertEqual(
                    t[_action(a)],
                    calculate_restricted_standard_shanten(rest, tf.SIMPLES),
                )
            self.assertLessEqual(set(tf.tanyao_gaps(t).values()), {0.0, 0.5})

    def test_simples_are_the_twenty_one_middle_kinds(self):
        self.assertEqual(
            {_kind(t) for t in tf.SIMPLES},
            {k for k in range(27) if 1 <= k % 9 <= 7},
        )

    def test_other_decisions_fail_closed(self):
        riichi = turn(FAR, 31, legal_extra=(RiichiAction(Seat(0)),))
        own = riichi.input.own_hand
        no_draw = replace(
            turn(FAR, 31),
            input=replace(riichi.input, own_hand=replace(own, drawn_tile=None)),
            legal_actions=riichi.legal_actions[:-2],
        )
        for d in (riichi, no_draw):
            with self.assertRaises(ValueError):
                tf.tanyao_distances(d)


class RowTests(unittest.TestCase):
    def test_c3_row_is_the_c2_row_plus_one_value(self):
        for hand_, drawn in ((FAR, 31), (CHIITOI, 30), (KOKUSHI, 31), (ONE_AWAY, 20)):
            d = turn(hand_, drawn)
            gaps = tf.tanyao_gaps(tf.tanyao_distances(d))
            requests = set()
            for teacher in d.legal_actions:
                row = tf.training_row_v4(d, teacher)
                self.assertEqual(tf.project_c2(row), sf.training_row_v3(d, teacher))
                label, request, legal, columns = tf.split_row_v4(row)
                self.assertEqual(label, _action(teacher))
                requests.add(request)
            # The teacher never changes the request: training equals inference.
            self.assertEqual(requests, {tf.request_v4(d)[0]})
            c2 = sf.semantic_columns(d)
            self.assertEqual(columns, [(*c2[a], gaps[a]) for a in legal])

    def test_rows_of_other_versions_are_refused(self):
        d = turn(FAR, 31)
        c2 = sf.training_row_v3(d, d.legal_actions[0])
        c3 = tf.training_row_v4(d, d.legal_actions[0])
        for bad in (
            c2,
            c2.replace(b"T3", b"T4", 1),
            c2.replace(b"T3", b"T4", 1).replace(b"D3", b"D4", 1),  # eleven columns
            c3[:-1],
        ):
            with self.subTest(bad[:8]), self.assertRaises(ValueError):
                tf.split_row_v4(bad)
            with self.assertRaises(ValueError):
                tf.project_c2(bad)
        for reader in (sf.split_row_v3, sf.project_v1):
            with self.assertRaises(ValueError):
                reader(c3)
        with self.assertRaises(ValueError):
            tf.training_row_v4(d, RiichiAction(Seat(0)))


class WorkerTests(unittest.TestCase):
    def test_worker_keeps_versions_apart(self):
        decisions = [turn(*x) for x in ((FAR, 31), (CHIITOI, 30), (ONE_AWAY, 20))]
        rows = {
            C2: [sf.training_row_v3(d, a) for d in decisions for a in d.legal_actions],
            C3: [tf.training_row_v4(d, a) for d in decisions for a in d.legal_actions],
        }
        with tempfile.TemporaryDirectory() as tmp:
            models = {}
            for v, name in ((C2, "c2"), (C3, "c3")):
                stats = {}
                models[v] = fit_model(
                    WORKER, rows[v], Path(tmp, name), timeout=30, version=v, stats=stats
                )
                self.assertTrue(models[v].startswith(v.model))
                self.assertLessEqual(stats["max_gradient"], 1e-9)
                other = C3 if v is C2 else C2
                with self.assertRaises(ValueError):
                    fit_model(
                        WORKER, rows[v], Path(tmp, "x"), timeout=30, version=other
                    )
        self.assertEqual(len(models[C3].split()), 21)
        self.assertLessEqual(len(models[C3]), 1024)
        request = tf.request_v4(decisions[0])[0]
        limits = cg.Limits()
        lines, _ = cg.responses(WORKER, models[C3], [request], limits, lambda: None)
        self.assertTrue(lines[0].startswith(b"S1 "))
        with self.assertRaises(ValueError):  # another version never reaches it
            cg.responses(WORKER, models[C2], [request], limits, lambda: None)
        with ScoreProcess(WORKER, timeout=5) as p:
            p.write(models[C3])
            p.flush()
            self.assertEqual(p.readline(16), b"READY1\n")
        # The one-player host (Arena #637) keeps refusing the new model.
        for version in (C0, C2, C3):
            with self.assertRaises(ValueError):
                check_batch_model(models[C3], sha256(models[C3]).hexdigest(), version)
        assert_no_children(self)


if __name__ == "__main__":
    unittest.main()
