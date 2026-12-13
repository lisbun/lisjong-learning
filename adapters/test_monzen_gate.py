"""Issue #17 G-v1 on hand-made decisions. No real data, no worker.

Run from the Learning root with the pinned lisjong (as for `adapters.test_discard`).
"""

import unittest
from dataclasses import replace

from lisjong.policy_contract import (
    AnkanAction,
    Discard,
    DiscardAction,
    KyuushuKyuuhaiAction,
    MeldKind,
    PlayerPublicState,
    PolicyDecision,
    PolicyInput,
    PublicMeld,
    RiichiAction,
    RiichiState,
    Seat,
    TsumoAction,
    Wind,
    execute_policy,
)
from lisjong.policy_contract.policy_execution import PolicyActionValidationError

from adapters import monzen_gate as mg
from adapters.monzen_gate import GatedPolicy, Reason, closed_turn, evaluate
from adapters.synthetic import context, discards, tile

S0, S1, S2 = Seat(0), Seat(1), Seat(2)
NONE, DECLARED, ACCEPTED = RiichiState.NONE, RiichiState.DECLARED, RiichiState.ACCEPTED

# Kinds: 0..8 man, 9..17 pin, 18..26 sou, 27..33 E S W N Wh Gr Rd.
FAR = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30)  # far from tenpai
PRE_TENPAI = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13)  # 5p single wait
ONE_AWAY = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 26)  # a 3p draw makes tenpai
CHIITOI = (0, 0, 1, 1, 11, 11, 12, 12, 22, 22, 27, 28, 29)  # five pairs
KOKUSHI = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 4)  # twelve kinds


def hand(kinds, drawn, *, red=False):
    tiles = [tile(k, red=red and k in (4, 13, 22)) for k in kinds]
    d = tile(drawn)
    return tiles + [d], d


def turn(kinds, drawn, *, own=(), others=None, legal_extra=(), red=False, **round_):
    """Seat 0 on a drawn-tile turn. `own` = own discards so far; others[seat] =
    (riichi, melds, discards)."""
    tiles, d = hand(kinds, drawn, red=red)
    legal = discards(S0, tiles, d) + tuple(legal_extra)
    base = context(S0, tiles, d, legal)
    players = list(base.input.players)
    players[0] = replace(players[0], discards=tuple(own))
    for seat, (riichi, melds, river) in (others or {}).items():
        order = None
        if riichi is not NONE:
            river = list(river) or [Discard(tile(32), False, 0, None)]
            order = river[0].order
        players[int(seat)] = PlayerPublicState(
            25000, tuple(river), tuple(melds), riichi, order
        )
    i = base.input
    rnd = replace(i.round, **round_) if round_ else i.round
    return replace(
        base, input=PolicyInput(i.self_seat, rnd, tuple(players), i.own_hand)
    )


def own_discards(n):
    return [Discard(tile(33), False, k, None) for k in range(n)]


class First:
    """Parent stand-in: the first legal action. Stateless."""

    def __init__(self):
        self.calls = 0

    def choose_action(self, decision):
        self.calls += 1
        return decision.legal_actions[0]


class Last(First):
    def choose_action(self, decision):
        self.calls += 1
        return decision.legal_actions[-1]


class GateTests(unittest.TestCase):
    def reason(self, d):
        return evaluate(d).reason

    def test_far_hand_is_in_g_and_keeps_every_candidate(self):
        d = turn(FAR, 31)
        g = evaluate(d)
        self.assertTrue(g.in_g)
        self.assertEqual(g.turn.own_discard_ordinal, 1)
        self.assertGreaterEqual(g.turn.min_post_discard_shanten, 1)
        self.assertFalse(g.turn.riichi_legal)
        # No shanten filter: a discard that worsens the hand is still a candidate.
        self.assertEqual(len(d.legal_actions), 14)

    def test_red_five_and_tsumogiri_stay_distinct_candidates(self):
        d = turn(FAR[:-1] + (13,), 13, red=True)  # red 5p in hand, plain 5p drawn
        self.assertTrue(evaluate(d).in_g)
        fives = [a for a in d.legal_actions if a.tile.tile_type == tile(13).tile_type]
        self.assertEqual(
            {(a.tile.is_red, a.tsumogiri) for a in fives},
            {(True, False), (False, True)},
        )

    def test_turn_boundary_counts_own_discards(self):
        self.assertTrue(evaluate(turn(FAR, 31, own=own_discards(8))).in_g)
        late = evaluate(turn(FAR, 31, own=own_discards(9)))
        self.assertEqual(
            (late.reason, late.turn.own_discard_ordinal), (Reason.LATE_TURN, 10)
        )

    def test_tenpai_before_the_draw_and_tenpai_by_discard(self):
        pre = evaluate(turn(PRE_TENPAI, 26))
        self.assertEqual(pre.reason, Reason.PRE_DRAW_TENPAI)
        self.assertEqual(pre.turn.pre_draw_shanten, 0)
        by_draw = evaluate(turn(ONE_AWAY, 11))
        self.assertEqual(
            (by_draw.reason, by_draw.turn.pre_draw_shanten), (Reason.TENPAI_DISCARD, 1)
        )
        self.assertTrue(by_draw.turn.tenpai_discard)
        # The same one-away hand with a useless draw stays in G.
        self.assertTrue(evaluate(turn(ONE_AWAY, 33)).in_g)

    def test_special_hands_count_as_tenpai(self):
        self.assertEqual(self.reason(turn(CHIITOI, 27)), Reason.TENPAI_DISCARD)
        self.assertEqual(self.reason(turn(KOKUSHI, 33)), Reason.TENPAI_DISCARD)
        self.assertTrue(evaluate(turn(CHIITOI, 33)).in_g)  # no sixth pair yet

    def test_any_riichi_or_meld_hands_over(self):
        for state in (DECLARED, ACCEPTED):
            with self.subTest(state):
                d = turn(FAR, 31, others={S1: (state, (), [])})
                self.assertEqual(self.reason(d), Reason.RIICHI_DECLARED)
        pon = PublicMeld(MeldKind.PON, (tile(33),) * 3, S1, tile(33))
        self.assertEqual(
            self.reason(turn(FAR, 31, others={S2: (NONE, (pon,), [])})),
            Reason.MELD_OR_KAN,
        )
        ankan = PublicMeld(MeldKind.ANKAN, (tile(32),) * 4, None, None)
        self.assertEqual(
            self.reason(turn(FAR, 31, others={S1: (NONE, (ankan,), [])})),
            Reason.MELD_OR_KAN,
        )

    def test_own_closed_kan_hands_over(self):
        tiles = [tile(k) for k in FAR[:10]] + [tile(31)]
        d = context(S0, tiles, tile(31), discards(S0, tiles, tile(31)))
        ankan = PublicMeld(MeldKind.ANKAN, (tile(32),) * 4, None, None)
        players = list(d.input.players)
        players[0] = replace(players[0], melds=(ankan,))
        i = d.input
        d = replace(
            d, input=PolicyInput(i.self_seat, i.round, tuple(players), i.own_hand)
        )
        self.assertEqual(self.reason(d), Reason.MELD_OR_KAN)
        self.assertIsNone(closed_turn(d))

    def test_route_reasons_come_first(self):
        tiles, d = hand(FAR, 31)
        forced = context(S0, tiles, d, (DiscardAction(S0, d, True),))
        self.assertEqual(self.reason(forced), Reason.FORCED)
        own_riichi = context(S0, tiles, d, discards(S0, tiles, d), riichi=DECLARED)
        self.assertEqual(self.reason(own_riichi), Reason.SELF_RIICHI)
        no_draw = context(S0, tiles[:-1], None, discards(S0, tiles[:-1], None))
        self.assertEqual(self.reason(no_draw), Reason.NO_DRAW)
        for extra in (
            RiichiAction(S0),
            TsumoAction(S0, d),
            KyuushuKyuuhaiAction(S0),
            AnkanAction(S0, (tile(0),) * 4),
        ):
            with self.subTest(type(extra).__name__):
                mixed = turn(FAR, 31, legal_extra=(extra,))
                # Ahead of another player's riichi and of the turn limit.
                mixed_late = turn(
                    FAR,
                    31,
                    own=own_discards(12),
                    others={S1: (ACCEPTED, (), [])},
                    legal_extra=(extra,),
                )
                self.assertEqual(self.reason(mixed), Reason.NON_DISCARD)
                self.assertEqual(self.reason(mixed_late), Reason.NON_DISCARD)
        riichi_late = turn(
            FAR, 31, own=own_discards(12), others={S1: (ACCEPTED, (), [])}
        )
        self.assertEqual(self.reason(riichi_late), Reason.RIICHI_DECLARED)

    def test_riichi_legal_turn_records_its_opportunity(self):
        d = turn(ONE_AWAY, 11, legal_extra=(RiichiAction(S0),))
        g = evaluate(d)
        self.assertEqual(g.reason, Reason.NON_DISCARD)
        facts = closed_turn(d)
        self.assertTrue(facts.riichi_legal and facts.tenpai_discard)

    def test_no_dependence_on_scores_dora_or_round(self):
        base = evaluate(turn(FAR, 31))
        other = turn(
            FAR,
            31,
            round_wind=Wind.SOUTH,
            dealer_seat=S2,
            honba=3,
            riichi_sticks=2,
            dora_indicators=(tile(30), tile(4)),
            live_wall_tiles_remaining=5,
        )
        self.assertEqual(evaluate(other), base)

    def test_reason_order_is_fixed(self):
        self.assertEqual(mg.REASONS[-1], Reason.IN_G)
        self.assertEqual(
            [r.value for r in mg.REASONS[:4]],
            [
                "parent_forced",
                "parent_riichi",
                "parent_no_draw",
                "parent_non_discard_available",
            ],
        )


class GatedPolicyTests(unittest.TestCase):
    def decisions(self):
        tiles, d = hand(FAR, 31)
        return [
            turn(FAR, 31),
            turn(FAR, 31, own=own_discards(9)),
            turn(ONE_AWAY, 11, legal_extra=(RiichiAction(S0),)),
            context(S0, tiles, d, discards(S0, tiles, d), riichi=DECLARED),
            turn(FAR, 31, others={S1: (ACCEPTED, (), [])}),
        ]

    def test_inner_inside_g_parent_outside(self):
        parent, inner = First(), Last()
        policy = GatedPolicy(parent, inner)
        chosen = [policy.choose_action_with_analysis(d) for d in self.decisions()]
        self.assertEqual(chosen[0].action, self.decisions()[0].legal_actions[-1])
        self.assertEqual(chosen[0].analysis.reason, Reason.IN_G)
        for d, c in zip(self.decisions()[1:], chosen[1:]):
            self.assertEqual(c.action, d.legal_actions[0])
            self.assertIsNot(c.analysis.reason, Reason.IN_G)
        self.assertEqual((inner.calls, parent.calls), (1, 4))

    def test_parent_as_inner_is_the_parent(self):
        parent = First()
        control = GatedPolicy(parent, parent)
        for d in self.decisions():
            self.assertEqual(control.choose_action(d), execute_policy(First(), d))

    def test_riichi_two_stages_both_go_to_the_parent(self):
        parent, inner = First(), Last()
        policy = GatedPolicy(parent, inner)
        declare = turn(ONE_AWAY, 11, legal_extra=(RiichiAction(S0),))
        declare = replace(
            declare, legal_actions=(RiichiAction(S0),) + declare.legal_actions[:-1]
        )
        self.assertEqual(policy.choose_action(declare), RiichiAction(S0))
        tiles, d = hand(ONE_AWAY, 11)
        fresh = context(S0, tiles, d, discards(S0, tiles, d), riichi=DECLARED)
        self.assertEqual(policy.choose_action(fresh), fresh.legal_actions[0])
        self.assertEqual(inner.calls, 0)

    def test_inner_failures_propagate_without_fallback(self):
        d = turn(FAR, 31)

        class Illegal:
            def choose_action_with_analysis(self, decision):
                return PolicyDecision(DiscardAction(S0, tile(25), False))

        class Broken:
            def choose_action(self, decision):
                raise RuntimeError("boom")

        parent = First()
        with self.assertRaises(PolicyActionValidationError):
            GatedPolicy(parent, Illegal()).choose_action(d)
        with self.assertRaises(RuntimeError):
            GatedPolicy(parent, Broken()).choose_action(d)
        self.assertEqual(parent.calls, 0)


if __name__ == "__main__":
    unittest.main()
