"""Issue #19 C2 columns on hand-made decisions. No real data, no worker.

Run from the Learning root with the pinned lisjong (as for `adapters.test_monzen_gate`).
The lisjong L2a helpers are imported here only, to check the small rules this module
re-implements; the runtime never depends on private lisjong functions.
"""

import math
import unittest
from dataclasses import replace
from itertools import product

from lisjong.hand_evaluation import calculate_shanten
from lisjong.learning.l2a_encoding import _dora_multiplicity, _yakuhai_value
from lisjong.policy_contract import (
    Discard,
    PlayerPublicState,
    RiichiAction,
    RiichiState,
    Seat,
    TileCategory,
    TileType,
    Wind,
)
from lisjong.structural_efficiency import (
    StructuralShantenEvaluator,
    effective_tile_types,
    known_tile_counts,
    post_discard_concealed_hand,
    ukeire_count,
)

from adapters import semantic_features as sf
from adapters.discard_policy import C2, _action, _kind, training_row
from adapters.synthetic import tile
from adapters.test_monzen_gate import CHIITOI, FAR, KOKUSHI, ONE_AWAY, turn

NONE = RiichiState.NONE
COL = {name: i for i, name in enumerate(sf.COLUMNS)}


def col(columns, action_id, name):
    return columns[action_id][COL[name]]


def ids_of(d, kind, *, tsumogiri=None, red=None):
    return [
        _action(a)
        for a in d.legal_actions
        if _kind(a.tile.tile_type) == kind
        and (tsumogiri is None or a.tsumogiri == tsumogiri)
        and (red is None or a.tile.is_red == red)
    ]


def with_indicators(d, *kinds):
    rnd = replace(d.input.round, dora_indicators=tuple(tile(k) for k in kinds))
    return replace(d, input=replace(d.input, round=rnd))


def with_river(d, seat, kinds):
    players = list(d.input.players)
    river = tuple(Discard(tile(k), False, n, None) for n, k in enumerate(kinds))
    players[seat] = PlayerPublicState(25000, river, (), NONE, None)
    return replace(d, input=replace(d.input, players=tuple(players)))


class ColumnTests(unittest.TestCase):
    def test_columns_cover_every_legal_discard_in_range(self):
        for hand_, drawn in ((FAR, 31), (CHIITOI, 30), (KOKUSHI, 31), (ONE_AWAY, 20)):
            d = turn(hand_, drawn)
            columns = sf.semantic_columns(d)
            self.assertEqual(set(columns), {_action(a) for a in d.legal_actions})
            for values in columns.values():
                self.assertEqual(len(values), len(sf.COLUMNS))
                self.assertTrue(all(0 <= v <= 1 and math.isfinite(v) for v in values))
            # Some candidate keeps the minimum shanten and the group maximum.
            self.assertIn(0.0, {v[COL["shanten_gap"]] for v in columns.values()})

    def test_shanten_gap_uses_every_form_and_caps_at_two(self):
        for hand_, drawn in ((CHIITOI, 30), (KOKUSHI, 31), (FAR, 31)):
            d = turn(hand_, drawn)
            columns = sf.semantic_columns(d)
            shanten = {
                _action(a): calculate_shanten(
                    post_discard_concealed_hand(
                        d.input.own_hand.concealed_tiles, a.tile
                    )
                )
                for a in d.legal_actions
            }
            low = min(shanten.values())
            for a, s in shanten.items():
                self.assertEqual(col(columns, a, "shanten_gap"), min(s - low, 2) / 2)

    def test_ukeire_and_kinds_gaps_are_within_the_same_shanten_group(self):
        d = turn(ONE_AWAY, 20)
        columns = sf.semantic_columns(d)
        ev = StructuralShantenEvaluator()
        known = known_tile_counts(d.input)
        facts = {}
        for a in d.legal_actions:
            hand_ = post_discard_concealed_hand(
                d.input.own_hand.concealed_tiles, a.tile
            )
            s = calculate_shanten(hand_)
            facts[_action(a)] = (s, ukeire_count(hand_, known, s, ev))
        for a, (s, u) in facts.items():
            top = max(v for t, v in facts.values() if t == s)
            want = (top - u) / top if top else 0.0
            self.assertAlmostEqual(col(columns, a, "ukeire_gap"), want, places=15)

    def test_kinds_count_only_effective_kinds_with_unseen_copies(self):
        # ONE_AWAY holds 1p2p: 3p is effective. Show all four 3p in rivers.
        seen = with_river(with_river(turn(ONE_AWAY, 20), 1, (11, 11)), 2, (11, 11))
        known = known_tile_counts(seen.input)
        self.assertEqual(known[tile(11).tile_type], 4)
        ev = StructuralShantenEvaluator()
        facts, structural = {}, {}
        for a in seen.legal_actions:
            hand_ = post_discard_concealed_hand(
                seen.input.own_hand.concealed_tiles, a.tile
            )
            s = calculate_shanten(hand_)
            kinds = effective_tile_types(hand_, s, ev)
            facts[_action(a)] = (s, sum(1 for t in kinds if 4 - known.get(t, 0) > 0))
            structural[_action(a)] = (s, len(kinds))

        def gaps(table):
            out = {}
            for a, (s, k) in table.items():
                top = max(v for t, v in table.values() if t == s)
                out[a] = (top - k) / top if top else 0.0
            return out

        columns = sf.semantic_columns(seen)
        want = gaps(facts)
        for a in facts:
            self.assertAlmostEqual(col(columns, a, "kinds_gap"), want[a], places=15)
        self.assertNotEqual(want, gaps(structural))  # the filter matters here

    def test_yakuhai_value_and_pair_break_count_exact_copies(self):
        # Seat 0 is the East dealer in an East round: East is a double wind.
        far = turn(FAR, 31)
        columns = sf.semantic_columns(far)
        self.assertEqual(col(columns, ids_of(far, 27)[0], "yakuhai_value"), 1.0)
        self.assertEqual(col(columns, ids_of(far, 28)[0], "yakuhai_value"), 0.0)
        self.assertEqual(col(columns, ids_of(far, 31)[0], "yakuhai_value"), 0.5)
        self.assertEqual(col(columns, ids_of(far, 0)[0], "yakuhai_value"), 0.0)
        for copies, want in ((1, 0.0), (2, 1.0), (3, 0.0), (4, 0.0)):
            with self.subTest(copies=copies):
                kinds = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30)
                kinds = kinds[: 14 - copies] + (32,) * (copies - 1)
                d = turn(kinds, 32)  # Green dragon, `copies` held with the draw
                columns = sf.semantic_columns(d)
                for a in ids_of(d, 32):
                    self.assertEqual(col(columns, a, "yakuhai_pair_break"), want)
                    self.assertEqual(col(columns, a, "yakuhai_value"), 0.5)
        # A guest-wind pair is not a yakuhai pair.
        d = turn((0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31, 29), 29)
        for a in ids_of(d, 29):
            self.assertEqual(col(sf.semantic_columns(d), a, "yakuhai_pair_break"), 0.0)

    def test_seat_and_round_winds_match_the_l2a_rule(self):
        d = turn(FAR, 31)
        for dealer, wind in product(range(4), Wind):
            rnd = replace(d.input.round, dealer_seat=Seat(dealer), round_wind=wind)
            x = replace(d, input=replace(d.input, round=rnd))
            for rank in range(1, 8):
                t = TileType(TileCategory.HONOR, rank)
                self.assertEqual(
                    sf.yakuhai_han(x, t), _yakuhai_value(x.input, t), (dealer, wind)
                )
            for category, rank in product(
                (TileCategory.MANZU, TileCategory.PINZU, TileCategory.SOUZU), (1, 5)
            ):
                t = TileType(category, rank)
                self.assertEqual(sf.yakuhai_han(x, t), 0)

    def test_dora_cycles_match_the_l2a_rule(self):
        base = turn(FAR, 31)
        for k in range(34):
            d = with_indicators(base, k)
            want = _dora_multiplicity(d.input)
            got = sf.dora_kind(tile(k).tile_type)
            self.assertEqual(want, {got: 1})
        # Wraps: 9m -> 1m, North -> East, Red -> White.
        self.assertEqual(_kind(sf.dora_kind(tile(8).tile_type)), 0)
        self.assertEqual(_kind(sf.dora_kind(tile(30).tile_type)), 27)
        self.assertEqual(_kind(sf.dora_kind(tile(33).tile_type)), 31)

    def test_discard_dora_counts_indicators_up_to_two(self):
        base = turn(FAR, 31)
        east = ids_of(base, 27)[0]
        for indicators, want in (((31,), 0.0), ((30,), 0.5), ((30, 30), 1.0)):
            with self.subTest(indicators=indicators):
                d = with_indicators(base, *indicators)
                self.assertEqual(
                    col(sf.semantic_columns(d), east, "discard_dora"), want
                )
        d = with_indicators(base, 30, 30, 30)  # capped at two
        self.assertEqual(col(sf.semantic_columns(d), east, "discard_dora"), 1.0)

    def test_remaining_counts_rivers_and_indicators_not_the_wall(self):
        base = turn(FAR, 31)  # indicator White, White drawn
        white = ids_of(base, 31)[0]
        south = ids_of(base, 28)[0]
        columns = sf.semantic_columns(base)
        self.assertEqual(col(columns, white, "remaining_same"), 0.5)
        self.assertEqual(col(columns, south, "remaining_same"), 0.75)
        seen = sf.semantic_columns(with_river(base, 2, (28, 28, 28)))
        self.assertEqual(col(seen, south, "remaining_same"), 0.0)

    def test_shape_class_middle_and_isolated(self):
        d = turn((0, 1, 4, 9, 12, 13, 18, 22, 27, 27, 28, 29, 31), 33)
        columns = sf.semantic_columns(d)
        expect = {  # kind: (middle_rank, isolated)
            0: (0.0, 0.0),  # 1m next to 2m
            4: (1.0, 1.0),  # 5m: 2m is three away
            9: (0.0, 1.0),  # 1p: 4p is three away
            12: (1.0, 0.0),  # 4p next to 5p
            18: (0.0, 1.0),
            22: (1.0, 1.0),
            27: (0.0, 0.0),  # an honor pair is not isolated
            28: (0.0, 1.0),
        }
        for kind, (middle, isolated) in expect.items():
            for a in ids_of(d, kind):
                with self.subTest(kind=kind):
                    self.assertEqual(col(columns, a, "middle_rank"), middle)
                    self.assertEqual(col(columns, a, "isolated"), isolated)

    def test_interactions_use_the_minimum_shanten_and_the_ordinal(self):
        one = turn(ONE_AWAY, 20)  # minimum post-discard shanten 1
        columns = sf.semantic_columns(one)
        for v in columns.values():
            self.assertEqual(v[COL["ukeire_gap_x_one_shanten"]], v[COL["ukeire_gap"]])
        far = turn(FAR, 31)
        for v in sf.semantic_columns(far).values():
            self.assertEqual(v[COL["ukeire_gap_x_one_shanten"]], 0.0)
        own = [Discard(tile(33), False, k, None) for k in range(4)]
        later = turn(FAR, 31, own=own)  # ordinal 5
        for v in sf.semantic_columns(later).values():
            want = v[COL["shanten_gap"]] * 5 / 9
            self.assertAlmostEqual(v[COL["shanten_gap_x_ordinal"]], want, places=15)

    def test_red_and_tsumogiri_copies_share_their_kind_columns(self):
        d = turn(FAR[:-1] + (13,), 13, red=True)  # red 5p held, plain 5p drawn
        fives = ids_of(d, 13)
        self.assertEqual(len(fives), 2)
        columns = sf.semantic_columns(d)
        self.assertEqual(columns[fives[0]], columns[fives[1]])

    def test_only_closed_discard_turns_fail_closed(self):
        d = turn(FAR, 31, legal_extra=(RiichiAction(Seat(0)),))
        with self.assertRaises(ValueError):
            sf.semantic_columns(d)
        no_draw = replace(
            d,
            input=replace(d.input, own_hand=replace(d.input.own_hand, drawn_tile=None)),
            legal_actions=d.legal_actions[:-1],
        )
        with self.assertRaises(ValueError):
            sf.semantic_columns(no_draw)


class RequestTests(unittest.TestCase):
    def test_request_extends_d1_and_takes_no_label(self):
        d = turn(FAR, 31)
        rows = {training_row_v3_of(d, a) for a in d.legal_actions}
        requests = {sf.split_row_v3(r)[1] for r in rows}
        self.assertEqual(len(requests), 1)  # the teacher never changes the request
        request, actions = sf.request_v3(d)
        self.assertEqual(requests, {request})
        self.assertTrue(request.startswith(C2.request) and request.endswith(b"\n"))
        for a in d.legal_actions:
            row = training_row_v3_of(d, a)
            self.assertEqual(sf.project_v1(row), training_row(d, a))
        _, _, legal, columns = sf.split_row_v3(row)
        self.assertEqual(legal, sorted(actions))
        exact = sf.semantic_columns(d)
        self.assertEqual(columns, [exact[a] for a in legal])  # repr round-trips

    def test_teacher_must_be_legal_and_rows_must_be_c2(self):
        d = turn(FAR, 31)
        with self.assertRaises(ValueError):
            sf.training_row_v3(d, RiichiAction(Seat(0)))
        v1 = training_row(d, d.legal_actions[0])
        for bad in (v1, v1.replace(b"T1", b"T3")):
            with self.assertRaises(ValueError):
                sf.split_row_v3(bad)
        with self.assertRaises(ValueError):
            sf.project_v1(v1)


def training_row_v3_of(d, action):
    return sf.training_row_v3(d, action)


if __name__ == "__main__":
    unittest.main()
