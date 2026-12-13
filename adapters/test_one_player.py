"""Issue #22 one-player arms on hand-made decisions. No real data, models or seeds.

Build first: `cargo build --locked` (or set LISJONG_LEARNING_WORKER). Run from the
Learning root with the pinned lisjong, as for `adapters.test_process`. The C0/C2 models
here are fitted on synthetic rows only; the #19 models are never read.
"""

import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from lisjong.policy_contract import (
    AnkanAction,
    Discard,
    DiscardAction,
    KyuushuKyuuhaiAction,
    MeldKind,
    PassAction,
    PolicyInput,
    PublicMeld,
    RiichiAction,
    RiichiState,
    Seat,
    TsumoAction,
    execute_policy,
    execute_policy_with_trace,
)
from lisjong.structural_efficiency import (
    StructuralShantenEvaluator,
    evaluate_post_discard_hands,
    known_tile_counts,
    ukeire_count,
)

from adapters import host, host_one_player, synthetic
from adapters import one_player_policies as op
from adapters.discard_policy import (
    C0,
    C2,
    V1,
    Route,
    _action,
    _kind,
    _request,
    _route,
    parse_scores,
    training_row,
)
from adapters.monzen_gate import GATE_VERSION, GateAnalysis, Reason, evaluate
from adapters.semantic_features import request_v3, training_row_v3
from adapters.synthetic import tile
from adapters.test_monzen_gate import FAR, ONE_AWAY, PRE_TENPAI, turn
from adapters.test_process import WORKER, assert_no_children, fake
from adapters.worker import ScoreProcess, WorkerError, fit_model

S0 = Seat(0)
NONE, DECLARED, ACCEPTED = RiichiState.NONE, RiichiState.DECLARED, RiichiState.ACCEPTED
# Kinds: 0..8 man, 9..17 pin, 18..26 sou, 27..33 E S W N Wh Gr Rd.
TENPAI_MANY = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 11, 12)  # with 5p drawn: many waits
SHANPON_OR_KANCHAN = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 11, 11)  # with 5p drawn
FOUR_HELD = (0, 0, 0, 0, 10, 11, 12, 13, 14, 15, 24, 25, 26)  # 1m single wait, 4 held


def river(*kinds, tsumogiri=False):
    return tuple(Discard(tile(k), tsumogiri, n, None) for n, k in enumerate(kinds))


def with_own(d, *, riichi=NONE, discards=(), order=None):
    players = list(d.input.players)
    players[0] = replace(
        players[0],
        riichi=riichi,
        discards=tuple(discards),
        riichi_declaration_discard_order=order,
    )
    i = d.input
    return replace(
        d, input=PolicyInput(i.self_seat, i.round, tuple(players), i.own_hand)
    )


def only(d, actions):
    return replace(d, legal_actions=tuple(actions))


def discard_of(d, kind, *, tsumogiri=False):
    return next(
        a
        for a in d.legal_actions
        if type(a) is DiscardAction
        and _kind(a.tile.tile_type) == kind
        and a.tsumogiri == tsumogiri
        and not a.tile.is_red
    )


def declaration(kinds, drawn, keep):
    """The declaration discard: own riichi declared, `keep` = legal (kind, tsumogiri)."""
    d = with_own(turn(kinds, drawn), riichi=DECLARED)
    return only(d, [discard_of(d, k, tsumogiri=t) for k, t in keep])


def accepted(kinds, drawn, *, tsumo=False):
    """After an accepted riichi (declared on 9s, then one tsumogiri): tsumogiri only."""
    d = turn(kinds, drawn)
    own = river(26, 33) + (Discard(tile(30), True, 2, None),)
    d = with_own(d, riichi=ACCEPTED, discards=own, order=0)
    legal = [a for a in d.legal_actions if type(a) is DiscardAction and a.tsumogiri]
    if tsumo:
        legal.append(TsumoAction(S0, d.input.own_hand.drawn_tile))
    return only(d, legal)


def brute_reference(d):
    """E written out directly: every candidate's shanten and visible ukeire."""
    ev = StructuralShantenEvaluator()
    known = known_tile_counts(d.input)
    cands = [a for a in d.legal_actions if type(a) is DiscardAction]
    post = {e.action: e for e in evaluate_post_discard_hands(d.input, cands, ev)}
    low = min(e.post_discard_shanten for e in post.values())
    best = None
    for a in sorted(cands, key=_action):
        e = post[a]
        if e.post_discard_shanten != low:
            continue
        u = ukeire_count(e.post_discard_hand, known, low, ev)
        if best is None or u > best[0]:
            best = (u, a)
    return best[1]


class ExitPolicyTests(unittest.TestCase):
    def choose(self, d):
        return execute_policy(op.ExitPolicy(), d)

    def test_tsumo_wins_over_a_legal_riichi(self):
        d = turn(PRE_TENPAI, 13)  # 5p completes the hand
        win = TsumoAction(S0, d.input.own_hand.drawn_tile)
        d = only(d, d.legal_actions + (RiichiAction(S0), win))
        self.assertEqual(self.choose(d), win)

    def test_riichi_as_soon_as_it_is_legal(self):
        d = turn(PRE_TENPAI, 33)
        d = only(d, d.legal_actions + (RiichiAction(S0),))
        self.assertEqual(self.choose(d), RiichiAction(S0))

    def test_declaration_prefers_unseen_copies_then_kinds_then_lowest_id(self):
        # Same unseen count (4): the 5p tsumogiri shanpon (two kinds) beats the kanchan.
        d = declaration(SHANPON_OR_KANCHAN, 13, [(11, False), (13, True)])
        self.assertEqual(self.choose(d), discard_of(d, 13, tsumogiri=True))
        # Several discards reach 9 unseen copies on three kinds: the lowest ID wins.
        keep = [(0, False), (3, False), (8, False), (11, False)]
        d = declaration(TENPAI_MANY, 13, keep)
        self.assertEqual(self.choose(d), discard_of(d, 0))
        # A river makes the 1m-4m-7m wait thinner than the 3m-6m-9m one.
        d = with_own(d, riichi=DECLARED, discards=river(3, 6))
        self.assertEqual(self.choose(d), discard_of(d, 8))

    def test_declaration_counts_waits_with_no_unseen_copy(self):
        # Both waits fully visible: the two-kind shanpon still beats the one-kind kanchan.
        d = declaration(SHANPON_OR_KANCHAN, 13, [(11, False), (13, True)])
        seen = river(12, 12, 12, 12, 9, 9, 11, 11)  # every wait copy is visible
        d = with_own(d, riichi=DECLARED, discards=seen)
        self.assertEqual(self.choose(d), discard_of(d, 13, tsumogiri=True))

    def test_declaration_candidates_must_leave_a_wait(self):
        d = with_own(turn(FAR, 31), riichi=DECLARED)  # nothing is tenpai
        with self.assertRaises(ValueError):
            self.choose(d)
        # A single wait on four held 1m is not tenpai for lisjong: refused as well.
        d = with_own(turn(FOUR_HELD, 33), riichi=DECLARED)
        d = only(d, [discard_of(d, 33, tsumogiri=True)])
        with self.assertRaises(ValueError):
            self.choose(d)

    def test_after_an_accepted_riichi_only_tsumogiri_or_tsumo(self):
        d = accepted(FAR, 31)
        self.assertTrue(self.choose(d).tsumogiri)
        d = accepted(PRE_TENPAI, 13, tsumo=True)
        self.assertIs(type(self.choose(d)), TsumoAction)
        d = accepted(FAR, 31)
        d = only(d, d.legal_actions + (discard_of(turn(FAR, 31), 0),))
        with self.assertRaises(ValueError):
            self.choose(d)

    def test_each_stage_refuses_actions_it_cannot_have(self):
        d = declaration(TENPAI_MANY, 13, [(0, False), (8, False)])
        win = TsumoAction(S0, d.input.own_hand.drawn_tile)
        for extra in (win, RiichiAction(S0)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.choose(only(d, d.legal_actions + (extra,)))
        d = accepted(FAR, 31)
        for extra in (RiichiAction(S0), KyuushuKyuuhaiAction(S0)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.choose(only(d, d.legal_actions + (extra,)))
        d = accepted((0, 0, 0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 30), 0)
        kan = AnkanAction(S0, tuple(tile(0) for _ in range(4)))
        self.assertTrue(self.choose(only(d, d.legal_actions + (kan,))).tsumogiri)

    def test_otherwise_the_e_rule_and_never_a_kan_or_nine_terminals(self):
        d = turn(FAR, 31)
        d = only(d, d.legal_actions + (KyuushuKyuuhaiAction(S0),))
        self.assertEqual(self.choose(d), brute_reference(d))
        d = turn((0, 0, 0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 30), 0)  # four 1m
        kan = AnkanAction(S0, tuple(tile(0) for _ in range(4)))
        d = only(d, d.legal_actions + (kan,))
        self.assertIsInstance(self.choose(d), DiscardAction)

    def test_foreign_decisions_fail_closed(self):
        d = turn(FAR, 31)
        with self.assertRaises(ValueError):
            self.choose(only(d, d.legal_actions + (PassAction(S0),)))
        with self.assertRaises(ValueError):
            self.choose(only(d, (RiichiAction(S0), PassAction(S0))))


class ReferenceTests(unittest.TestCase):
    def test_lowest_shanten_then_most_visible_ukeire_then_lowest_id(self):
        for kinds, drawn in ((FAR, 31), (ONE_AWAY, 11), (TENPAI_MANY, 13), (FAR, 13)):
            d = turn(kinds, drawn)
            self.assertEqual(
                op.reference_choice(d, list(d.legal_actions)), brute_reference(d)
            )
        # Ukeire is Policy-visible: a river can change the choice.
        d = turn(TENPAI_MANY, 13)
        self.assertEqual(
            op.reference_choice(d, list(d.legal_actions)), discard_of(d, 0)
        )
        d = with_own(d, discards=river(3, 6))
        self.assertEqual(
            op.reference_choice(d, list(d.legal_actions)), discard_of(d, 8)
        )

    def test_red_and_tsumogiri_copies_tie_to_the_lowest_id(self):
        d = turn(FAR[:-1] + (13,), 13, red=True)  # red 5p in hand, plain 5p drawn
        fives = [a for a in d.legal_actions if _kind(a.tile.tile_type) == 13]
        self.assertEqual(len(fives), 2)
        self.assertEqual(op.reference_choice(d, fives), min(fives, key=_action))


class ArmTests(unittest.TestCase):
    def test_arm_e_uses_e_inside_g_and_x_outside(self):
        arm = op.create_arm("E")
        d = turn(FAR, 31)
        decision = arm.choose_action_with_analysis(d)
        self.assertEqual(decision.action, brute_reference(d))
        a = decision.analysis
        self.assertEqual(
            (a.arm, a.stage, a.tenpai_discard), ("E", op.Stage.TURN, False)
        )
        self.assertEqual((a.gate.gate, a.gate.reason), (GATE_VERSION, Reason.IN_G))
        d = only(
            turn(PRE_TENPAI, 33),
            turn(PRE_TENPAI, 33).legal_actions + (RiichiAction(S0),),
        )
        decision = arm.choose_action_with_analysis(d)
        self.assertEqual(decision.action, RiichiAction(S0))
        self.assertEqual(decision.analysis.gate.reason, Reason.NON_DISCARD)
        self.assertTrue(decision.analysis.tenpai_discard)

    def test_ordinal_nine_is_g_and_ten_is_x(self):
        own = river(27, 28, 29, 30, 32, 33, 27, 28)  # eight discards: ordinal 9
        arm = op.create_arm("E")
        d = with_own(turn(FAR[:9] + (19, 20, 22, 23), 25), discards=own)
        self.assertEqual(
            arm.choose_action_with_analysis(d).analysis.gate.reason, Reason.IN_G
        )
        d = with_own(d, discards=own + river(29))
        self.assertEqual(
            arm.choose_action_with_analysis(d).analysis.gate.reason, Reason.LATE_TURN
        )

    def test_stages_follow_the_own_riichi_state(self):
        arm = op.create_arm("E")
        d = declaration(TENPAI_MANY, 13, [(0, False), (8, False)])
        a = arm.choose_action_with_analysis(d).analysis
        self.assertEqual(
            (a.stage, a.tenpai_discard, a.gate.reason),
            (op.Stage.DECLARATION, None, Reason.SELF_RIICHI),
        )
        a = arm.choose_action_with_analysis(accepted(FAR, 31)).analysis
        self.assertEqual((a.stage, a.gate.reason), (op.Stage.RIICHI, Reason.FORCED))

    def test_arm_e_refuses_a_worker_and_unknown_arms_fail(self):
        with self.assertRaises(ValueError):
            op.create_arm("E", timeout=5)
        with self.assertRaises(ValueError):
            op.create_arm("E", worker=WORKER)
        with self.assertRaises(ValueError):
            op.create_arm("C1")
        with self.assertRaises(ValueError):
            op.GateSummary("parent")

    def test_a_turn_with_a_meld_is_refused(self):
        # X can answer it (G-v1 sends it out as meld_or_kan); the arm then refuses.
        drawn = tile(30)
        hand = [tile(k) for k in FAR[:10]] + [drawn]
        d = synthetic.context(S0, hand, drawn, synthetic.discards(S0, hand, drawn))
        kan = PublicMeld(MeldKind.ANKAN, (tile(32),) * 4, None, None)
        players = list(d.input.players)
        players[0] = replace(players[0], melds=(kan,))
        i = d.input
        d = replace(
            d, input=PolicyInput(i.self_seat, i.round, tuple(players), i.own_hand)
        )
        self.assertIsInstance(op.ExitPolicy().choose_action(d), DiscardAction)
        with self.assertRaisesRegex(ValueError, "drawn tile and no melds"):
            op.create_arm("E").choose_action_with_analysis(d)

    def test_same_arm_twice_is_identical(self):
        decisions = [turn(FAR, 31), turn(ONE_AWAY, 11), turn(TENPAI_MANY, 30)]
        runs = []
        for _ in range(2):
            arm, summary = op.create_arm("E"), op.GateSummary("E")
            runs.append(
                (
                    [execute_policy_with_trace(arm, d, summary) for d in decisions],
                    summary.document(),
                )
            )
        self.assertEqual(runs[0], runs[1])


class SummaryTests(unittest.TestCase):
    def test_counts_stages_reasons_and_reentries(self):
        arm, summary = op.create_arm("E"), op.GateSummary("E")
        late = river(27, 28, 29, 30, 32, 33, 27, 28, 29)  # ordinal 10
        sequence = [
            turn(FAR, 31),  # G
            # Tenpai discard but riichi not legal (e.g. the last draw): X, tenpai seen.
            turn(ONE_AWAY, 11),
            turn(FAR, 31),  # G again: a re-entry
            with_own(turn(FAR, 31), discards=late),  # late turn
            only(
                turn(PRE_TENPAI, 33),
                turn(PRE_TENPAI, 33).legal_actions + (RiichiAction(S0),),
            ),
            declaration(TENPAI_MANY, 13, [(0, False), (8, False)]),
            accepted(FAR, 31),  # forced
            accepted(PRE_TENPAI, 13, tsumo=True),  # own riichi route: tsumo
        ]
        for d in sequence:
            execute_policy_with_trace(arm, d, summary)
        doc = summary.document()
        self.assertEqual(doc["schema"], op.SUMMARY_SCHEMA)
        self.assertEqual(
            (doc["arm"], doc["gate"], doc["decisions"]), ("E", GATE_VERSION, 8)
        )
        self.assertEqual(doc["stages"], {"turn": 5, "declaration": 1, "riichi": 2})
        self.assertEqual(doc["g_decisions"], 2)
        self.assertEqual(doc["reentries"], 1)
        self.assertEqual(
            {k: v for k, v in doc["reasons"].items() if v},
            {
                "in_g": 2,
                "tenpai_discard_available": 1,
                "late_turn": 1,
                "parent_non_discard_available": 1,
                "parent_riichi": 2,
                "parent_forced": 1,
            },
        )
        self.assertEqual(sum(doc["stages"].values()), sum(doc["reasons"].values()))

    def test_foreign_analyses_are_refused(self):
        summary = op.GateSummary("C2")
        arm = op.create_arm("E")
        with self.assertRaises(ValueError):
            execute_policy_with_trace(arm, turn(FAR, 31), summary)  # wrong arm
        bad = op.ArmAnalysis(
            "C2", GateAnalysis(GATE_VERSION, Reason.IN_G), op.Stage.RIICHI, None
        )
        trace = type("T", (), {"analysis": bad})()
        with self.assertRaises(ValueError):
            summary.on_decision(trace)
        trace.analysis = op.ArmAnalysis(
            "C2", GateAnalysis(GATE_VERSION, Reason.IN_G), op.Stage.TURN, None
        )
        with self.assertRaises(ValueError):
            summary.on_decision(trace)
        self.assertEqual(summary.document()["decisions"], 0)


def g_rows():
    """Synthetic model-route decisions and their T1 / T3 rows (fixture teacher)."""
    out = []
    for game in synthetic.games(4):
        for seat in Seat:
            for d, teacher, kind, _ in synthetic.decisions(game.game_id, seat):
                if kind != "turn" or _route(d) is not Route.MODEL:
                    continue
                try:
                    v3 = training_row_v3(d, teacher)
                except ValueError:
                    # A random hand holding four plain fives leaves a red five with no
                    # unseen five: no real hand, refused by tile conservation. Skipped.
                    continue
                out.append((d, training_row(d, teacher), v3))
    return out


class ModelArmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rows = g_rows()
        cls.decisions = [d for d, _, _ in rows]
        cls.models = {
            "C0": fit_model(
                WORKER, [r for _, r, _ in rows], root / "c0", timeout=30, version=C0
            ),
            "C2": fit_model(
                WORKER, [r for _, _, r in rows], root / "c2", timeout=30, version=C2
            ),
        }
        cls.v1 = fit_model(
            WORKER, [r for _, r, _ in rows], root / "v1", timeout=30, version=V1
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def arm(self, name, model=None, worker=WORKER, **kwargs):
        model = self.models[name] if model is None else model
        return op.create_arm(
            name,
            worker=worker,
            model=model,
            expected_sha256=sha256(model).hexdigest(),
            timeout=5,
            **kwargs,
        )

    def direct(self, name, requests):
        """The #19 scoring path: one stream, raw requests, the S1 choice."""
        with ScoreProcess(WORKER, timeout=5) as proc:
            proc.write(self.models[name])
            proc.flush()
            self.assertEqual(proc.readline(16), b"READY1\n")
            out = []
            for request, actions in requests:
                proc.write(request)
                proc.flush()
                out.append(actions[parse_scores(proc.readline(8192), actions)[0]])
        return out

    def test_model_arms_send_the_19_requests_and_take_its_choice(self):
        g = [d for d in self.decisions if evaluate(d).in_g][:12]
        self.assertGreaterEqual(len(g), 5)
        for name, build in (("C0", _request), ("C2", request_v3)):
            requests = [build(d) for d in g]
            expected = self.direct(name, requests)
            with self.arm(name, record=True) as arm:
                chosen = [arm.choose_action_with_analysis(d) for d in g]
                sent = list(arm.process.sent)
            self.assertEqual([c.action for c in chosen], expected)
            self.assertEqual(sent, [self.models[name]] + [r for r, _ in requests])
            for c in chosen:
                self.assertIs(c.analysis.gate.reason, Reason.IN_G)
                self.assertIs(c.analysis.gate.inner.route, Route.MODEL)
            self.assertIsNotNone(arm.usage)
        assert_no_children(self)

    def test_outside_g_the_worker_is_not_asked(self):
        d = only(
            turn(PRE_TENPAI, 33),
            turn(PRE_TENPAI, 33).legal_actions + (RiichiAction(S0),),
        )
        for name in ("C0", "C2"):
            with self.arm(name, record=True) as arm:
                self.assertEqual(arm.choose_action(d), RiichiAction(S0))
                self.assertEqual(
                    arm.choose_action(accepted(FAR, 31)),
                    accepted(FAR, 31).legal_actions[0],
                )
                self.assertEqual(arm.process.sent, [self.models[name]])
        assert_no_children(self)

    def test_model_identity_is_checked_before_spawning(self):
        c0, c2 = self.models["C0"], self.models["C2"]
        big = c2[:-1] + b" 0" * 600 + b"\n"
        cases = [
            ("C0", c2, sha256(c2).hexdigest()),  # the other version
            ("C2", c0, sha256(c0).hexdigest()),
            ("C0", self.v1, sha256(self.v1).hexdigest()),  # the play-path v1 model
            ("C0", c0, sha256(c2).hexdigest()),  # wrong digest
            ("C2", c2 + c2, sha256(c2 + c2).hexdigest()),  # two lines
            ("C2", c2[:-1], sha256(c2[:-1]).hexdigest()),  # no newline
            ("C2", big, sha256(big).hexdigest()),  # over the worker's line limit
            ("C2", bytearray(c2), sha256(c2).hexdigest()),  # not bytes
        ]
        for name, model, digest in cases:
            with self.subTest(name=name), self.assertRaises(ValueError):
                op.create_arm(
                    name,
                    worker=("/nonexistent",),
                    model=model,
                    expected_sha256=digest,
                    timeout=5,
                )
        with self.assertRaises(ValueError):
            op.create_arm(
                "C2", worker=WORKER, model=c2, expected_sha256=sha256(c2).hexdigest()
            )
        assert_no_children(self)

    def test_worker_faults_abort_and_nothing_falls_back(self):
        g = next(d for d in self.decisions if evaluate(d).in_g)
        for mode in ("garbage", "nan", "exit", "oversize"):
            with self.subTest(mode=mode):
                arm = self.arm("C2", worker=fake(mode))
                with self.assertRaises((ValueError, WorkerError)):
                    arm.choose_action(g)
                self.assertIsNotNone(arm.process.returncode)
                with self.assertRaises(WorkerError):
                    arm.choose_action(g)
        with self.assertRaises(WorkerError):
            self.arm("C0", worker=fake("no_ready"))
        arm = op.create_arm(
            "C0",
            worker=fake("hang"),
            model=self.models["C0"],
            expected_sha256=sha256(self.models["C0"]).hexdigest(),
            timeout=0.5,
        )
        with self.assertRaises(WorkerError):
            arm.choose_action(g)
        assert_no_children(self)

    def test_a_policy_error_aborts_the_worker(self):
        arm = self.arm("C0")
        bad = only(turn(FAR, 31), turn(FAR, 31).legal_actions + (PassAction(S0),))
        with self.assertRaises(ValueError):
            arm.choose_action(bad)
        self.assertIsNotNone(arm.process.returncode)
        assert_no_children(self)


class InterfaceTests(unittest.TestCase):
    def test_public_names_and_versions(self):
        self.assertEqual(
            host_one_player.INTERFACE_VERSION, "lisjong-learning-one-player-host-v1"
        )
        self.assertEqual(
            host_one_player.SUMMARY_SCHEMA,
            "lisjong-learning-one-player-gate-summary-v1",
        )
        self.assertEqual(host_one_player.ARMS, ("C2", "C0", "E"))
        self.assertEqual(
            host_one_player.MODEL_HEADERS,
            {"C0": b"discard-batch-local-v1 ", "C2": b"discard-batch-semantic-v1 "},
        )
        for name in host_one_player.__all__:
            self.assertTrue(hasattr(host_one_player, name))
        # host-v1 is untouched.
        self.assertEqual(host.INTERFACE_VERSION, "lisjong-learning-host-v1")
        self.assertNotIn("create_arm", host.__all__)


if __name__ == "__main__":
    unittest.main()
