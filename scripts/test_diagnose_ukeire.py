"""Issue #12 stage C diagnosis on hand-made decisions and Arena fixture logs. No real data.

Run from the Learning root after `cargo build --locked`, with the pinned Arena checkout's
tests directory on PYTHONPATH (as for `scripts.test_initial10`). Linux only.
"""

import gzip
import json
import subprocess
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import _lisjong_native
import _riichilab_source_pilot_fixtures as fixtures
from lisjong.policy_contract import (
    Discard,
    MeldKind,
    PlayerPublicState,
    PolicyInput,
    PublicMeld,
    RiichiState,
    Seat,
)
from lisjong_arena.riichilab_source_pilot import materialization

from adapters import run as learning
from adapters import synthetic
from adapters.discard_policy import training_row
from adapters.games import Example, split_order
from adapters.run import PLAN, RIICHILAB_SOURCE, Stop, _file_digest, split_row
from adapters.test_process import WORKER, assert_no_children
from scripts import diagnose_shanten as stage_a
from scripts import diagnose_ukeire as uk
from scripts.diagnose_ukeire import (
    Config,
    Expected,
    Rule,
    UkeireFacts,
    UkeireTally,
    judge,
    pair_contexts,
    ukeire_facts,
)

S0, S1, S2 = Seat(0), Seat(1), Seat(2)
_PROVENANCE = learning._provenance
t = synthetic.tile
# 123m 456m 789m 123p 5p + drawn 9s: discarding 5p waits on 9s, discarding 9s on 5p.
HAND = [t(k) for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13)] + [t(26)]
NINE_S, FIVE_P, ONE_M = 2 * 26 + 1, 2 * 13, 0


def setUpModule():
    from adapters import test_process

    test_process.setUpModule()


def decision(**others):
    """Seat 0 to discard from HAND; others[seat] = (discards, melds, riichi, order)."""
    d = synthetic.context(S0, HAND, HAND[-1], synthetic.discards(S0, HAND, HAND[-1]))
    players = list(d.input.players)
    for seat, (discards, melds, riichi, order) in others.items():
        players[int(seat[1:])] = PlayerPublicState(
            25000, tuple(discards), tuple(melds), riichi, order
        )
    i = d.input
    return replace(
        d, input=PolicyInput(i.self_seat, i.round, tuple(players), i.own_hand)
    )


def facts(d, teacher, chosen):
    _, request, _ = split_row(training_row(d, d.legal_actions[0]))
    _, hand, legal = stage_a.parse_request(request)
    return ukeire_facts(d, teacher, chosen, stage_a.post_discard_shanten(hand, legal))


def discard(tile, order, called_by=None):
    return Discard(tile, False, order, called_by)


class UkeireFactTests(unittest.TestCase):
    def test_equal_waits_are_not_distinguishable(self):
        f = facts(decision(), NINE_S, FIVE_P)
        # each wait has 4 - 1 (own copy) visible-remaining tiles
        self.assertEqual((f.teacher_u, f.v1_u, f.u_star), (3, 3, 3))
        self.assertFalse(f.distinguishable)
        self.assertEqual(f.max_types, 2)
        self.assertFalse(f.riichi or f.conflict)

    def test_river_tiles_reduce_visible_remaining(self):
        d = decision(
            s1=([discard(t(13), 0), discard(t(13), 1)], [], RiichiState.NONE, None)
        )
        f = facts(d, NINE_S, FIVE_P)
        self.assertEqual((f.teacher_u, f.v1_u, f.u_star), (1, 3, 3))
        self.assertTrue(f.distinguishable)
        self.assertEqual(f.max_types, 1)

    def test_called_discard_counts_once_in_the_meld(self):
        pon = PublicMeld(MeldKind.PON, (t(26), t(26), t(26)), S1, t(26))
        d = decision(
            s1=([discard(t(26), 0, called_by=S2)], [], RiichiState.NONE, None),
            s2=([], [pon], RiichiState.NONE, None),
        )
        f = facts(d, FIVE_P, NINE_S)  # own 9s + 3 in the pon: none left to wait on
        self.assertEqual((f.teacher_u, f.v1_u, f.u_star), (0, 3, 3))

    def test_non_minimum_choice_has_no_ukeire(self):
        f = facts(decision(), ONE_M, FIVE_P)
        self.assertIsNone(f.teacher_u)
        self.assertEqual(f.v1_u, 3)

    def test_genbutsu_conflict_and_choices(self):
        riichi = ([discard(t(0), 0)], [], RiichiState.ACCEPTED, 0)
        f = facts(decision(s1=riichi), ONE_M, FIVE_P)
        self.assertTrue(f.riichi and f.genbutsu_legal and f.conflict)
        self.assertEqual((f.teacher_genbutsu, f.v1_genbutsu), (True, False))
        self.assertEqual(
            (f.teacher_conflict_choice, f.v1_conflict_choice),
            ("genbutsu", "max_ukeire"),
        )
        # A maximum-ukeire discard that is genbutsu: no conflict.
        safe = ([discard(t(0), 0), discard(t(26), 1)], [], RiichiState.ACCEPTED, 0)
        f = facts(decision(s1=safe), ONE_M, NINE_S)
        self.assertTrue(f.genbutsu_legal)
        self.assertFalse(f.conflict)
        self.assertIsNone(f.teacher_conflict_choice)

    def test_genbutsu_must_be_in_every_riichi_river(self):
        d = decision(
            s1=([discard(t(0), 0)], [], RiichiState.ACCEPTED, 0),
            s2=([discard(t(1), 1)], [], RiichiState.ACCEPTED, 1),
        )
        f = facts(d, ONE_M, FIVE_P)
        self.assertTrue(f.riichi)
        self.assertFalse(f.genbutsu_legal or f.teacher_genbutsu or f.conflict)

    def test_passed_tiles_after_riichi_are_not_genbutsu(self):
        # 1m passed after seat 1's riichi (seat 2's discard): omitted on purpose.
        d = decision(
            s1=([discard(t(30), 0)], [], RiichiState.ACCEPTED, 0),
            s2=([discard(t(0), 1)], [], RiichiState.NONE, None),
        )
        self.assertFalse(facts(d, ONE_M, FIVE_P).teacher_genbutsu)

    def test_context_must_match_row_shanten(self):
        d = decision()
        with self.assertRaises(Stop):
            ukeire_facts(d, NINE_S, FIVE_P, {NINE_S: 0})


def row_facts(t_delta, v_delta, relation="different_type", min_types=2, low=1):
    return stage_a.RowFacts(low, t_delta, v_delta, 2, min_types, relation, False, False)


def u_facts(t_u, v_u, star, *, distinguishable=True, max_types=1, conflict=None):
    riichi = conflict is not None
    return UkeireFacts(
        distinguishable,
        max_types,
        star,
        t_u,
        v_u,
        riichi,
        riichi,
        conflict == "teacher",
        False,
        bool(conflict),
        "genbutsu" if conflict == "teacher" else None,
        "max_ukeire" if conflict else None,
    )


class TallyAndRuleTests(unittest.TestCase):
    def test_denominators(self):
        tally = UkeireTally()
        tally.add(row_facts(0, 0), u_facts(5, 3, 5))  # D3, teacher more
        tally.add(row_facts(0, 0), u_facts(3, 5, 5))  # D3, v1 more
        tally.add(row_facts(0, 0, "same_action"), u_facts(5, 5, 5))  # D2 only
        tally.add(row_facts(0, 0, low=3), u_facts(4, 4, 6, conflict="teacher"))
        tally.add(row_facts(0, 1, min_types=1), u_facts(5, None, 5))  # excluded
        doc = tally.document()
        c = doc["counts"]
        self.assertEqual(
            (c["rows"], c["d1_rows"], c["d2_rows"], c["d3_rows"]), (5, 4, 4, 3)
        )
        self.assertEqual((c["d2_teacher_max"], c["d2_v1_max"]), (2, 2))
        self.assertEqual(
            [
                c[k]
                for k in (
                    "d2_both_max",
                    "d2_teacher_only_max",
                    "d2_v1_only_max",
                    "d2_neither_max",
                )
            ],
            [1, 1, 1, 1],
        )
        self.assertEqual(
            (c["d3_teacher_more"], c["d3_v1_more"], c["d3_equal"]), (1, 1, 1)
        )
        self.assertEqual(c["excluded_teacher_only_min"], 1)
        self.assertEqual((c["r_rows"], c["r_conflict"]), (1, 1))
        self.assertEqual(doc["conflict_choices"]["teacher"]["genbutsu"], 1)
        self.assertEqual(doc["histograms"]["d2_teacher_gap"]["0"], 2)
        self.assertEqual(doc["histograms"]["d2_teacher_gap"]["1-2"], 2)
        self.assertEqual(doc["exploratory_min_shanten_strata"]["2+"]["rows"], 1)
        empty = UkeireTally().document()["rates"]
        self.assertTrue(all(v is None for v in empty.values()))

    def test_membership_must_match_stage_a(self):
        with self.assertRaises(Stop):
            UkeireTally().add(row_facts(0, 0), u_facts(None, 3, 3))

    def doc(
        self, rows, d2, t_max, v_max, more, less, r_rows=0, conflicts=0, genbutsu=0
    ):
        counts = dict.fromkeys(uk.COUNT_KEYS, 0)
        counts.update(
            rows=rows,
            d2_rows=d2,
            d2_teacher_max=t_max,
            d2_v1_max=v_max,
            d3_teacher_more=more,
            d3_v1_more=less,
            r_rows=r_rows,
            r_conflict=conflicts,
        )
        choices = {"genbutsu": genbutsu, "max_ukeire": 0, "other": conflicts - genbutsu}
        return {"counts": counts, "conflict_choices": {"teacher": choices}}

    def games(self, higher):
        return [self.doc(10, 10, 6 if i < higher else 5, 5, 0, 0) for i in range(8)]

    def test_c1_c3_boundaries_on_exact_integers(self):
        rule = Rule()
        # 3,536 rows: 283 unequal rows meet 8%, 282 do not. 60% of 283 needs 170.
        met = judge(self.doc(3536, 3095, 1000, 845, 170, 113), self.games(6), rule)
        self.assertEqual(met["recommendation"], "propose_ukeire_comparison")
        self.assertTrue(met["c1_room"]["met"] and met["c2_direction"]["met"])
        cases = {
            "hold_stage_c_little_room": (self.doc(3536, 3095, 1000, 845, 170, 112), 6),
            "hold_stage_c_no_teacher_alignment": (
                self.doc(3536, 3095, 1000, 846, 170, 113),  # 154 < 5% of 3,095
                6,
            ),
        }
        for want, (doc, higher) in cases.items():
            self.assertEqual(
                judge(doc, self.games(higher), rule)["recommendation"], want
            )
        for doc, higher in (
            (self.doc(3536, 3095, 1000, 845, 169, 114), 6),  # 169/283 < 60%
            (self.doc(3536, 3095, 1000, 845, 170, 113), 5),  # 5 of 8 games
        ):
            self.assertEqual(
                judge(doc, self.games(higher), rule)["recommendation"],
                "hold_stage_c_no_teacher_alignment",
            )

    def test_zero_denominators_fail_and_caution_needs_conflicts(self):
        out = judge(self.doc(0, 0, 0, 0, 0, 0), self.games(0), Rule())
        self.assertEqual(out["recommendation"], "hold_stage_c_little_room")
        self.assertFalse(out["c2_direction"]["met"])
        self.assertIsNone(out["riichi_genbutsu_caution"])
        caution = judge(self.doc(100, 0, 0, 0, 0, 0, 5, 2, 1), self.games(0), Rule())
        self.assertTrue(caution["riichi_genbutsu_caution"])
        caution = judge(self.doc(100, 0, 0, 0, 0, 0, 4, 2, 1), self.games(0), Rule())
        self.assertFalse(caution["riichi_genbutsu_caution"])


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.d1, self.d2 = (
            decision(),
            synthetic.context(
                S1, HAND, HAND[-1], synthetic.discards(S1, HAND, HAND[-1])
            ),
        )
        self.seen = [
            (self.d1, self.d1.legal_actions[0]),
            (self.d2, self.d2.legal_actions[1]),
        ]
        self.examples = [
            Example(None, S0, 0, training_row(*self.seen[0])),
            Example(None, S1, 1, training_row(*self.seen[1])),
        ]

    def test_pairs_by_ordinal(self):
        self.assertEqual(
            [d for _, d in pair_contexts(self.examples, self.seen)], [self.d1, self.d2]
        )

    def test_swapped_or_missing_context_stops(self):
        for seen in (self.seen[::-1], self.seen[:1]):
            with self.subTest(len(seen)), self.assertRaises(Stop):
                pair_contexts(self.examples, seen)


FIXTURES = (
    "riichi_stick_log",
    "riichi_stale_ron_offer_log",
    "daiminkan_log",
    "red_five_log",
    "pon_log",
    "chi_log",
    "explicit_pass_log",
    "normal_discard_log",
)


def raw_log(game_id: str, name: str) -> bytes:
    events = getattr(fixtures, name)()
    events[0].update(game_uuid=game_id, names=["A", "B", "C", "D"])
    return gzip.compress(b"\n".join(json.dumps(e).encode() for e in events), mtime=0)


class FixtureRunTests(unittest.TestCase):
    """Initial-run shape from Arena fixture logs, then stage A, then stage C."""

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.object(learning, "_provenance", cls.provenance))
        cls.enterClassContext(patch.object(stage_a, "_provenance", cls.provenance))
        cls.enterClassContext(patch.object(uk, "_provenance", cls.provenance))
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.raw = cls.root / "source/raw"
        cls.raw.mkdir(parents=True)
        ids = [f"fixture-{i}" for i in range(10)]
        stub = [NS(game_id=i) for i in ids]
        order = [g.game_id for g in split_order(stub)]
        names = dict(zip(order, ("normal_discard_log",) * 2 + FIXTURES, strict=True))
        cls.validation_ids = order[:2]
        data = {i: raw_log(i, names[i]) for i in ids}
        for i in ids:
            (cls.raw / f"{i}.jsonl.gz").write_bytes(data[i])
        manifest = json.dumps(
            {
                "schema": learning.MANIFEST_SCHEMA,
                "data_kind": "riichilab",
                "source": {
                    **RIICHILAB_SOURCE,
                    "attribution": "fixture",
                    "changes": "fixture",
                },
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
        cls.run_dir = cls.root / "run"
        learning.run(manifest, cls.replay, cls.run_dir, WORKER)
        rows = (cls.run_dir / "train.rows").read_bytes().splitlines()
        cls.a_config = stage_a.Config(
            expected=replace(
                stage_a.Expected(),
                run_json=_file_digest(cls.run_dir / "run.json"),
                manifest=_file_digest(cls.run_dir / "manifest.json"),
                train_rows=_file_digest(cls.run_dir / "train.rows"),
                model=_file_digest(cls.run_dir / "model.txt"),
                worker=_file_digest(WORKER[0]),
                train_rows_count=len(rows),
            )
        )
        cls.enterClassContext(patch.object(stage_a, "CONFIG", cls.a_config))
        cls.a_result = cls.root / "diag-a/result.json"
        stage_a.diagnose(cls.run_dir, cls.a_result.parent, WORKER, cls.a_config)
        arena = Path(materialization.__file__).resolve().parents[3]
        extension = import_module("_lisjong_native._lisjong_native").__file__
        cls.config = Config(
            stage_a=cls.a_config,
            expected=replace(
                Expected(),
                stage_a_result=_file_digest(cls.a_result),
                arena_revision=subprocess.check_output(
                    ["git", "-C", str(arena), "rev-parse", "HEAD"], text=True
                ).strip(),
                native_source_revision=_lisjong_native.SOURCE_REVISION,
                native_extension=_file_digest(extension),
            ),
        )
        cls.enterClassContext(patch.object(uk, "CONFIG", cls.config))
        # VALIDATION is never needed: remove its rows and raw logs.
        (cls.run_dir / "validation.rows").unlink()
        for i in cls.validation_ids:
            (cls.raw / f"{i}.jsonl.gz").unlink()

    @staticmethod
    def provenance(worker, require_clean):
        # Tests run in an uncommitted tree; the real records still come from git.
        return _PROVENANCE(worker, False)

    @classmethod
    def replay(cls, game, observe):
        raw = (cls.raw / f"{game.game_id}.jsonl.gz").read_bytes()
        events = uk.events_for(game.game_id, learning.require_content(game, raw))
        return materialization.materialize_game(
            events,
            game_id=game.game_id,
            target_seats=dict(game.teachers),
            game_mode=PLAN.game_mode,
            decision_observer=observe,
        )

    def setUp(self):
        self.out = self.root / f"out-{self._testMethodName}"

    def diagnose(self, config=None, **kwargs):
        return uk.diagnose(
            self.run_dir,
            self.a_result,
            self.raw,
            self.out,
            WORKER,
            config=config or self.config,
            **kwargs,
        )

    def test_completes_reproduces_stage_a_and_reads_only_train(self):
        opened = []
        real = materialization.materialize_game

        def spy(events, **kw):
            opened.append(kw["game_id"])
            return real(events, **kw)

        result = self.diagnose(materialize_game=spy)
        assert_no_children(self)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["stage_a_reproduced"])
        self.assertEqual(
            json.loads((self.out / "result.json").read_bytes()),
            json.loads(json.dumps(result)),  # rule fractions are JSON lists
        )
        a = json.loads(self.a_result.read_bytes())
        train = [g["game_id"] for g in a["games"]]
        self.assertEqual(opened, train)
        self.assertFalse(set(opened) & set(self.validation_ids))
        c = result["overall"]["counts"]
        self.assertEqual(c["rows"], self.config.stage_a.expected.train_rows_count)
        self.assertEqual(c["d2_rows"], a["overall"]["counts"]["both_min"])
        self.assertEqual(
            c["d3_rows"], a["overall"]["counts"]["both_min_different_type"]
        )
        self.assertGreater(c["r_rows"], 0)  # riichi fixtures are in TRAIN
        self.assertNotIn("native_module_sha256", result["identity"])
        self.assertEqual([g["game_id"] for g in result["reconstruction"]], train)

    def test_non_train_game_is_refused(self):
        _, games = learning.load_manifest((self.run_dir / "manifest.json").read_bytes())
        game = next(g for g in games if g.game_id == self.validation_ids[0])
        with self.assertRaises(Stop):
            uk.collect_game(
                game,
                self.raw,
                materialization.materialize_game,
                frozenset(),
                lambda: None,
            )

    def test_swapped_notifications_stop_and_are_recorded(self):
        real = materialization.materialize_game

        def swapping(events, *, decision_observer, **kw):
            held = []

            def observer(obs):
                held.append(obs)

            result = real(events, decision_observer=observer, **kw)
            if len(held) > 1:
                held[0], held[1] = held[1], held[0]
            for obs in held:
                decision_observer(obs)
            return result

        with self.assertRaises(Exception):
            self.diagnose(materialize_game=swapping)
        assert_no_children(self)
        result = json.loads((self.out / "result.json").read_bytes())
        self.assertEqual(result["status"], "stopped")
        self.assertNotIn("overall", result)

    def test_changed_reconstruction_stops(self):
        real = materialization.materialize_game

        def dropping(events, *, decision_observer, **kw):
            def observer(obs):
                if obs.decision.input.self_seat is not Seat(3):
                    decision_observer(obs)

            return real(events, decision_observer=observer, **kw)

        with self.assertRaises(Exception):
            self.diagnose(materialize_game=dropping)
        self.assertEqual(
            json.loads((self.out / "result.json").read_bytes())["status"], "stopped"
        )

    def test_identity_mismatches_stop_before_output(self):
        for name, change in {
            "stage_a": {"stage_a_result": "0" * 64},
            "arena": {"arena_revision": "0" * 40},
            "riichienv": {"riichienv": "0.4.11"},
            "native": {"native_extension": "0" * 64},
            "revision": {"native_source_revision": "x"},
            "safe_tiles": {"riichi_safe_tiles": "0" * 64},
        }.items():
            config = replace(
                self.config, expected=replace(self.config.expected, **change)
            )
            with (
                self.subTest(name),
                patch.object(uk, "CONFIG", config),
                self.assertRaisesRegex(Stop, "differs|not the clean"),
            ):
                self.diagnose(config)
            self.assertFalse(self.out.exists())

    def test_arena_module_must_be_tracked_in_its_checkout(self):
        self.assertIn(
            "arena_revision", uk._check_environment(self.config, materialization)
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git = ("git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t")
            tracked = repo / "src/pkg/materialization.py"
            installed = repo / ".venv/lib/pkg/materialization.py"
            for path in (tracked, installed):
                path.parent.mkdir(parents=True)
                path.write_text("")
            (repo / ".gitignore").write_text(".venv/\n")
            subprocess.run((*git, "init", "-q"), check=True)
            subprocess.run((*git, "add", "."), check=True)
            subprocess.run((*git, "commit", "-qm", "x"), check=True)
            head = subprocess.check_output((*git, "rev-parse", "HEAD"), text=True)
            config = replace(
                self.config,
                expected=replace(self.config.expected, arena_revision=head.strip()),
            )
            uk._check_environment(config, NS(__file__=str(tracked)))
            with self.assertRaisesRegex(Stop, "not the clean"):
                uk._check_environment(config, NS(__file__=str(installed)))

    def test_fixed_config_refuses_other_inputs(self):
        with patch.object(uk, "CONFIG", Config()), self.assertRaises(Stop):
            self.diagnose()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
