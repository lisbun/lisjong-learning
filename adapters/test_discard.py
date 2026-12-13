"""Synthetic host-contract tests. No Arena replay, data files or actual matches."""

import unittest
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace as NS

from lisjong.action_vocabulary import encode_action
from lisjong.policy_contract import (
    DecisionContext,
    DecisionTraceRecorder,
    DiscardAction,
    OwnHandState,
    PlayerPublicState,
    PolicyInput,
    RiichiAction,
    RiichiState,
    RoundState,
    Seat,
    Tile,
    TileCategory,
    TileType,
    Wind,
    execute_policy,
    execute_policy_with_trace,
)

from adapters.discard_policy import (
    SUMMARY_SCHEMA,
    V2,
    DecisionSummary,
    DiscardAnalysis,
    DiscardPolicy,
    Route,
    check_model,
    request_v2,
    training_row,
    training_row_v2,
)
from adapters.games import Game, prepare_games

FIVE = Tile(TileType(TileCategory.MANZU, 5))
RED = replace(FIVE, is_red=True)
NINE = Tile(TileType(TileCategory.MANZU, 9))
EAST = Tile(TileType(TileCategory.HONOR, 1))
MODEL = b"discard-linear-v1 0 0 10 20 1 0 0 0\n"
DIGEST = sha256(MODEL).hexdigest()
RESPONSE = b"S1 9 8:2 9:22 16:0 54:0 68:12\n"
REQUEST = b"D1 4 4,4,8,27,34 8,9,16,54,68\n"


def context(seat=Seat(1), *, riichi=RiichiState.NONE, draw=FIVE):
    player = PlayerPublicState(25000, (), (), RiichiState.NONE)
    players = tuple(
        replace(player, riichi=riichi) if s == seat else player for s in Seat
    )
    own = OwnHandState((FIVE, RED, NINE, EAST, FIVE), draw)
    state = RoundState(Wind.EAST, 1, Seat(0), 0, 0, (RED,), 60)
    actions = tuple(
        DiscardAction(seat, tile, False) for tile in (RED, NINE, EAST, FIVE)
    )
    if draw is not None:
        actions += (DiscardAction(seat, draw, True),)
    return DecisionContext(PolicyInput(seat, state, players, own), actions)


class Parent:
    def __init__(self):
        self.calls = 0

    def choose_action(self, decision):
        self.calls += 1
        return decision.legal_actions[0]


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.parent = Parent()
        self.writer = BytesIO()

    def policy(self, data=RESPONSE):
        return DiscardPolicy(
            self.parent, MODEL, DIGEST, self.writer, BytesIO(b"READY1\n" + data)
        )

    def test_trace_and_teacher_agree_on_exact_actions_without_label_leakage(self):
        d = context()
        red, nine, east, plain, drawn = d.legal_actions
        self.assertEqual(training_row(d, red), b"T1 68 " + REQUEST)
        self.assertEqual(training_row(d, drawn), b"T1 9 " + REQUEST)
        self.assertEqual(training_row(d, plain), b"T1 8 " + REQUEST)
        with self.assertRaises(ValueError):
            training_row(d, replace(red, tsumogiri=True))
        policy = self.policy(RESPONSE * 2)
        sink = DecisionTraceRecorder()
        self.assertIs(execute_policy_with_trace(policy, d, sink), drawn)
        (trace,) = sink.snapshot()
        self.assertEqual(trace.analysis.route, Route.MODEL)
        self.assertEqual(
            trace.analysis.logits,
            ((plain, 2), (drawn, 22), (nine, 0), (east, 0), (red, 12)),
        )
        other = context(Seat(3))
        reordered = replace(other, legal_actions=other.legal_actions[::-1])
        self.assertEqual(
            execute_policy(policy, reordered), replace(drawn, actor=Seat(3))
        )
        self.assertEqual(self.writer.getvalue(), MODEL + REQUEST * 2)
        self.assertEqual(self.parent.calls, 0)

    def test_parent_routes_do_not_score_or_generate_labels(self):
        d = context()
        policy = self.policy(b"")
        cases = [
            (replace(d, legal_actions=d.legal_actions[:1]), Route.FORCED),
            (context(draw=None), Route.NO_DRAW),
            (context(riichi=RiichiState.DECLARED), Route.RIICHI),
            (context(riichi=RiichiState.ACCEPTED), Route.RIICHI),
            (
                replace(
                    d,
                    legal_actions=(RiichiAction(d.input.self_seat),) + d.legal_actions,
                ),
                Route.MIXED,
            ),
        ]
        for decision, route in cases:
            choice = policy.choose_action_with_analysis(decision)
            self.assertIs(choice.action, decision.legal_actions[0])
            self.assertEqual(
                (choice.analysis.route, choice.analysis.logits), (route, ())
            )
            self.assertIsNone(training_row(decision, choice.action))
        self.assertEqual(self.parent.calls, len(cases))
        self.assertEqual(self.writer.getvalue(), MODEL)

    def test_parent_comparison_is_recorded_without_changing_the_action(self):
        d = context()
        red, nine, east, plain, drawn = d.legal_actions
        policy = DiscardPolicy(
            self.parent,
            MODEL,
            DIGEST,
            self.writer,
            BytesIO(b"READY1\n" + RESPONSE * 2),
            compare_parent=True,
        )
        summary = DecisionSummary()
        self.assertIs(execute_policy_with_trace(policy, d, summary), drawn)
        agree = replace(d, legal_actions=(drawn, red, nine, east, plain))
        self.assertIs(execute_policy_with_trace(policy, agree, summary), drawn)
        forced = replace(d, legal_actions=(red,))
        self.assertIs(execute_policy_with_trace(policy, forced, summary), red)
        self.assertEqual(self.parent.calls, 3)  # once per decision, never to act
        routes = dict.fromkeys((r.value for r in Route), 0)
        self.assertEqual(
            summary.document(),
            {
                "schema": SUMMARY_SCHEMA,
                "decisions": 3,
                "model_decisions": 2,
                "parent_compared": 2,
                "parent_disagreements": 1,
                "routes": {**routes, "model": 2, "parent_forced": 1},
            },
        )
        plain_policy = self.policy()
        choice = plain_policy.choose_action_with_analysis(d)
        self.assertIsNone(choice.analysis.parent_action)
        self.assertEqual(self.parent.calls, 3)
        before = summary.document()
        for bad in (
            NS(analysis=None, selected_action=red),
            NS(
                analysis=DiscardAnalysis(Route.FORCED, parent_action=red),
                selected_action=red,
            ),
        ):
            with self.assertRaises(ValueError):
                summary.on_decision(bad)
        self.assertEqual(summary.document(), before)

    def test_bad_artifact_or_response_never_falls_back(self):
        for model, digest in [
            (MODEL, "0" * 64),
            (MODEL * 2, sha256(MODEL * 2).hexdigest()),
        ]:
            with self.assertRaises(ValueError):
                DiscardPolicy(self.parent, model, digest, self.writer, BytesIO())
        self.assertEqual(self.writer.getvalue(), b"")
        with self.assertRaises(ValueError):
            DiscardPolicy(self.parent, MODEL, DIGEST, self.writer, BytesIO())
        for bad in (
            b"",
            RESPONSE[:-1],
            RESPONSE.replace(b"S1", b"S2"),
            RESPONSE.replace(b"9:22", b"8:22"),
            RESPONSE.replace(b"9:22", b"9:nan"),
            RESPONSE.replace(b"9:22", b"9:2"),
            RESPONSE.replace(b"68:12", b"70:12"),
            RESPONSE.replace(b" 68:12", b""),
        ):
            with self.assertRaises(ValueError):
                execute_policy(self.policy(bad), context())
        self.assertEqual(self.parent.calls, 0)


def replay(game, observe):
    rows = []
    for seat, bot in game.teachers:
        d = context(seat)
        obs = NS(
            game_id=game.game_id,
            actor_seat=seat,
            bot_id=bot,
            decision=d,
            teacher_action=d.legal_actions[0],
            legal_action_count=len(d.legal_actions),
            decision_kind=NS(value="turn"),
            is_riichi_declared=False,
        )
        observe(obs)
        rows.append(
            NS(
                game_id=game.game_id,
                decision_ordinal=len(rows),
                actor_seat=int(seat),
                bot_id=bot,
                decision_kind=obs.decision_kind,
                legal_action_count=len(d.legal_actions),
                teacher_action_index=encode_action(obs.teacher_action),
            )
        )
    return NS(
        game_id=game.game_id,
        supported=True,
        unsupported_reason=None,
        forced_rows=0,
        rows=tuple(rows),
        unresolved_reasons=(("teacher_action_unmappable", 1),),
    )


def with_riichi_river(d, seat, tiles, riichi=RiichiState.ACCEPTED):
    """Another seat with a river of `tiles` (in order) and the given riichi state."""
    from lisjong.policy_contract import Discard

    players = list(d.input.players)
    river = tuple(Discard(t, False, i, None) for i, t in enumerate(tiles))
    order = None if riichi is RiichiState.NONE else 0
    players[int(seat)] = PlayerPublicState(25000, river, (), riichi, order)
    i = d.input
    return replace(
        d, input=PolicyInput(i.self_seat, i.round, tuple(players), i.own_hand)
    )


class V2RequestTests(unittest.TestCase):
    """Issue #15: the v2 request is the v1 request plus public genbutsu kinds."""

    def test_v2_extends_the_unchanged_v1_request(self):
        d = context()
        self.assertEqual(training_row(d, d.legal_actions[1]), b"T1 16 " + REQUEST)
        self.assertEqual(request_v2(d)[0], b"D2 4 4,4,8,27,34 8,9,16,54,68 -\n")
        self.assertEqual(
            training_row_v2(d, d.legal_actions[1]), b"T2 16 " + request_v2(d)[0]
        )
        # 5m from the riichi river covers red, ordinary and drawn fives (one kind).
        d = with_riichi_river(context(), Seat(2), (RED, EAST))
        self.assertEqual(request_v2(d)[0], b"D2 4 4,4,8,27,34 8,9,16,54,68 4,27\n")
        self.assertEqual(
            request_v2(d)[1],
            dict(
                zip(
                    (8, 9, 16, 54, 68),
                    [
                        d.legal_actions[3],
                        d.legal_actions[4],
                        d.legal_actions[1],
                        d.legal_actions[2],
                        d.legal_actions[0],
                    ],
                )
            ),
        )

    def test_common_river_of_every_riichi_player_only(self):
        d = with_riichi_river(context(), Seat(2), (NINE, EAST))
        d = with_riichi_river(d, Seat(3), (EAST, FIVE), RiichiState.DECLARED)
        self.assertTrue(request_v2(d)[0].endswith(b" 27\n"))
        # A non-riichi river never counts.
        d = with_riichi_river(context(), Seat(2), (NINE,), RiichiState.NONE)
        self.assertTrue(request_v2(d)[0].endswith(b" -\n"))

    def test_v2_only_on_the_model_route_and_v1_policy_refuses_v2_models(self):
        for d in (context(riichi=RiichiState.ACCEPTED), context(draw=None)):
            self.assertIsNone(training_row_v2(d, d.legal_actions[0]))
            with self.assertRaises(ValueError):
                request_v2(d)
        d = context()
        with self.assertRaises(ValueError):
            training_row_v2(d, DiscardAction(Seat(1), EAST, True))
        model = V2.model + b"0 0 0 0 0 0 0 0 1\n"
        with self.assertRaises(ValueError):
            check_model(model, sha256(model).hexdigest())


class GameTests(unittest.TestCase):
    games = tuple(
        Game(name, sha256(name.encode()).hexdigest(), ((Seat(0), 5), (Seat(1), 7)))
        for name in ("synthetic-A", "synthetic-B", "synthetic-C")
    )

    def test_all_seats_stay_in_one_split(self):
        part = prepare_games(self.games, 1, replay)
        self.assertEqual(part, prepare_games(self.games[::-1], 1, replay))
        self.assertEqual((len(part.train), len(part.validation)), (4, 2))
        self.assertTrue(
            {r.game for r in part.train}.isdisjoint(r.game for r in part.validation)
        )
        self.assertEqual({r.row for r in part.train}, {b"T1 68 " + REQUEST})
        self.assertEqual(
            [(s.split, s.decisions, s.forced, s.model_rows) for s in part.summaries],
            [("validation", 2, 0, 2), ("train", 2, 0, 2), ("train", 2, 0, 2)],
        )
        self.assertEqual(
            {s.unresolved for s in part.summaries},
            {(("teacher_action_unmappable", 1),)},
        )

    def test_duplicate_identity_fails_before_replay(self):
        a, b, _ = self.games
        for other in (
            replace(b, game_id=a.game_id),
            replace(b, content_sha256=a.content_sha256),
        ):
            with self.assertRaises(ValueError):
                prepare_games((a, other), 1, lambda *_: self.fail("unexpected replay"))

    def test_observed_rows_are_not_released_on_late_failure(self):
        for name, value in (
            ("game_id", "wrong"),
            ("supported", False),
            ("rows", ()),
            ("forced_rows", 1),
            ("unresolved_reasons", (("teacher_action_unmappable", -1),)),
        ):

            def broken(game, observe):
                result = replay(game, observe)
                setattr(result, name, value)
                return result

            with self.assertRaises(ValueError):
                prepare_games(self.games, 1, broken)

    def test_wrong_teacher_fails(self):
        def wrong(game, observe):
            return replay(replace(game, teachers=((Seat(0), 99),)), observe)

        with self.assertRaises(ValueError):
            prepare_games(self.games, 1, wrong)

    def test_same_count_wrong_order_or_action_fails(self):
        for change in ("order", "action"):

            def broken(game, observe):
                result = replay(game, observe)
                if change == "order":
                    result.rows = result.rows[::-1]
                else:
                    result.rows[0].teacher_action_index += 1
                return result

            with self.assertRaises(ValueError):
                prepare_games(self.games, 1, broken)

    def test_forced_notifications_are_not_materialized_rows(self):
        def with_forced(game, observe):
            def notify(obs):
                d = replace(obs.decision, legal_actions=(obs.teacher_action,))
                forced = NS(**vars(obs))
                forced.decision, forced.legal_action_count = d, 1
                observe(forced)
                observe(obs)

            result = replay(game, notify)
            result.forced_rows = len(result.rows)
            return result

        data = prepare_games(self.games, 1, with_forced)
        self.assertEqual([e.ordinal for e in data.validation], [1, 3])
