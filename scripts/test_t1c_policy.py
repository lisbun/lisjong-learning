"""T1 stage C: the networks with their parent, on synthetic walls and tiny random models.

Run it with either engine, beside a checkout of lisjong-arena: the synthetic walls and
the restoring of a round come from the tests there. No ledger seed, log or real model.
"""

import copy
import json
import random
import subprocess
import sys
import unittest
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import lisjong_arena
from lisjong.action_vocabulary import encode_action
from lisjong.policies import PlacementAwareSpeedCallPolicy
from lisjong.policy_contract import (
    ChiAction,
    DecisionContext,
    DiscardAction,
    PassAction,
    PonAction,
    RiichiAction,
    RonAction,
    execute_policy,
)
from lisjong_arena.miai_teacher.own_seat import OwnSeat, read_record
from lisjong_arena.miai_teacher.riichi_waits import hand_declarations
from lisjong_arena.riichienv.adapter.tile_conversion import tile_from_mjai
from lisjong_engine.driver import run_hanchan
from lisjong_engine.rules import RiichiAnkanPolicy, RuleSet

from adapters import miai_inputs as inputs
from scripts import t1b_fit as fit
from scripts import t1c_policy as tp

ARENA_TESTS = Path(lisjong_arena.__file__).resolve().parents[2] / "tests"
sys.path.append(str(ARENA_TESTS))

from _miai_teacher_legal import SEATS, scripted_wall  # noqa: E402
from _miai_teacher_positions import (  # noqa: E402
    FULL_WALL,
    SyntheticMatch,
    random_wall,
)
from _miai_teacher_table_log import play_scene, restore  # noqa: E402
from _miai_teacher_whole_rounds import play_rounds  # noqa: E402

STAGE_A = hasattr(RiichiAnkanPolicy, "PRESERVE_CONCEALED_WAIT_ONLY")
PARENT = {"identity": "placement-aware-speed-call"}
E, S, W, N = SEATS


def rules() -> RuleSet:
    if not STAGE_A:
        return RuleSet.default()
    from lisjong_arena.miai_teacher.rules import stage_a_rules

    return stage_a_rules()


def model_files(seed: int) -> dict[str, bytes]:
    return {
        head: fit.to_bytes(
            {
                name: value.detach()
                for name, value in fit.parameters(
                    inputs.SHARED, inputs.COLUMNS[head], 8, seed
                ).items()
            }
        )
        for head in tp.HEADS
    }


def digests(files) -> dict[str, str]:
    return {head: sha256(data).hexdigest() for head, data in files.items()}


def new_policy(seed: int = 0, *, wall=tp.Wall.LIVE, compare=False):
    files = model_files(seed)
    return tp.NetworkPolicy(
        tp.Models(files, digests(files)),
        PlacementAwareSpeedCallPolicy(),
        wall=wall,
        parent_document=PARENT,
        compare=compare,
    )


class Parent:
    """The parent alone, asked at the same decisions."""

    def __init__(self, policy: tp.NetworkPolicy) -> None:
        self.policy, self.alone = policy, PlacementAwareSpeedCallPolicy()
        self.checked = 0

    def choose_action(self, decision):
        chosen = self.policy.choose_action(decision)
        item = self.policy.log[-1]
        if "reason" in item and "removed" not in item:
            self.checked += 1
            if chosen != execute_policy(self.alone, decision):
                raise AssertionError("the parent decides otherwise alone")
        return chosen


def play(style: str, models: int, *, compare=False):
    """One hanchan of four such seats. Returns the records, the logs and the policies."""
    rng = random.Random(f"t1c {style}")

    def walls():
        while True:
            yield random_wall(rng, style, live=FULL_WALL)

    policies = [new_policy(models, compare=compare) for _ in SEATS]
    parents = [Parent(p) for p in policies]
    seats = [OwnSeat(seat, p) for seat, p in zip(SEATS, parents, strict=True)]

    def deliver(items):
        for seat in seats:
            seat.on_delivery(items)

    match = SyntheticMatch(walls(), rules=rules())
    run_hanchan(match, dict(zip(SEATS, seats, strict=True)), on_delivery=deliver)
    if not sum(p.checked for p in parents):
        raise AssertionError("the parent never decided")
    return [seat.close() for seat in seats], policies


def without_yaku(left: str, called: str = "1m"):
    """South called 3s, 3p and 6s, holds `left`, and East discards `called`."""
    hands = {
        E: "9m 9m 1p 4p 7p 2s 5s 8s E S W N 6p",
        S: f"3s 3s 3p 3p 6s 6s 9p 9p 9s {left}",
        W: "7m 8m 1p 4p 7p 2s 5s 8s E S W N 6p",
        N: "6m 8m 1p 4p 7p 2s 5s 8s E S W N 6p",
    }
    steps = (
        *((E, "discard 3s drawn"), (S, "pon"), (S, "discard 9s")),
        *((W, "discard 3p drawn"), (S, "pon"), (S, "discard 9p")),
        *((W, "discard 6s drawn"), (S, "pon"), (S, "discard 9p")),
        (E, f"discard {called} drawn"),
    )
    wall = scripted_wall(hands, f"3s 3p 6s E W {called}")
    played = play_scene(wall, steps, rules(), left_tiles=64)
    key = max((k for k in played.choices if k[0] == 1), key=lambda k: k[1])
    found = played.choices[key]
    return with_pass(found.input, sorted(found.actions, key=encode_action))


def with_pass(seen, actions) -> DecisionContext:
    return DecisionContext(seen, (*actions, PassAction(seen.self_seat)))


class GamesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The random models are bad players; several of them reach every kind of choice.
        cls.games = [("calls", 0), ("riichi", 1), ("mixed", 2)]
        cls.played = {game: play(*game) for game in cls.games}

    def test_every_request_has_one_entry_and_returns(self):
        reasons, heads, chosen = Counter(), Counter(), Counter()
        for (_, models), (records, policies) in self.played.items():
            for record, policy in zip(records, policies, strict=True):
                saved = self._through_json(record.seat, policy)
                log = saved.decisions
                self.assertEqual(len(log), len(record.decisions))
                pairs = [(d.decision, d.chosen) for d in record.decisions]
                count = tp.replay(pairs, saved, lambda m=models: new_policy(m))
                self.assertEqual(count, sum("head" in item for item in log))
                for item, own in zip(log, record.decisions, strict=True):
                    reasons[item.get("reason")] += 1
                    heads[item.get("head")] += 1
                    if "head" in item:
                        chosen[type(own.chosen)] += 1
                    self.assertEqual(item["chosen"], encode_action(own.chosen))
        for reason in tp.Reason:
            with self.subTest(reason=reason):
                self.assertGreater(reasons[reason.value], 0)
        self.assertGreater(heads["turn"], 50)
        self.assertGreater(heads["response"], 15)
        kinds = {DiscardAction, RiichiAction, ChiAction, PonAction, PassAction}
        self.assertEqual(set(chosen), kinds)

    def _through_json(self, seat, policy):
        document = tp.log_document(seat, policy.participant, policy.log)
        return tp.read_log(
            json.loads(json.dumps(document)),
            seat=seat,
            participant=policy.participant,
            compare=False,
        )

    def test_the_replay_finds_any_change(self):
        records, policies = self.played[self.games[0]]
        pairs = [(d.decision, d.chosen) for d in records[0].decisions]
        log = policies[0].log
        saved = self._through_json(0, policies[0])
        self.assertEqual(list(saved.decisions), log)
        at = next(i for i, item in enumerate(log) if "head" in item)
        parent = next(i for i, item in enumerate(log) if "reason" in item)
        other = next(i for i in log[at]["ids"] if i != log[at]["chosen"])
        changes = {
            "a lost entry": log[:-1],
            "an extra entry": [*log, log[-1]],
            "swapped entries": [*log[:at], *reversed(log[at : at + 2]), *log[at + 2 :]],
        }
        for index, name, value in (
            *((at, "chosen", other), (at, "head", "other"), (at, "ids", [1, 2])),
            *((at, "input_sha256", "0" * 64), (at, "removed", [1])),
            (parent, "reason", "other"),
        ):
            changed = copy.deepcopy(log)
            changed[index][name] = value
            changes[f"{index} {name}"] = changed
        for name, changed in changes.items():
            with self.subTest(name=name), self.assertRaises(tp.PolicyStop):
                tp.replay(pairs, replace(saved, decisions=tuple(changed)), new_policy)
        decision, _ = pairs[at]
        different = next(a for a in decision.legal_actions if a != pairs[at][1])
        applied = [*pairs[:at], (decision, different), *pairs[at + 1 :]]
        for name, given in (
            ("another model", lambda: new_policy(1)),
            ("the parent asked too", lambda: new_policy(compare=True)),
        ):
            with self.subTest(name=name), self.assertRaises(tp.PolicyStop):
                tp.replay(pairs, saved, given)
        for name, given in (
            ("a lost decision", pairs[1:]),
            ("another applied action", applied),
            ("a decision twice", [pairs[0], *pairs]),
        ):
            with self.subTest(name=name), self.assertRaises(tp.PolicyStop):
                tp.replay(given, saved, new_policy)

    def test_another_process_decides_the_same(self):
        records, policies = self.played[self.games[0]]
        given = {
            "log": tp.log_document(0, policies[0].participant, policies[0].log),
            "record": records[0].to_document(),
        }
        code = (
            "import json, sys\n"
            "from scripts import test_t1c_policy as t\n"
            "t.replay_document(json.load(sys.stdin))\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            input=json.dumps(given),
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parent.parent,
        )
        self.assertEqual((done.returncode, done.stdout), (0, "same\n"), done.stderr)

    def test_the_parent_beside_the_networks_changes_nothing(self):
        plain_records, plain = self.played[self.games[0]]
        records, policies = play(*self.games[0], compare=True)
        self.assertEqual(
            [r.to_document() for r in records],
            [r.to_document() for r in plain_records],
        )
        same = Counter()
        for one, other in zip(policies, plain, strict=True):
            for item, before in zip(one.log, other.log, strict=True):
                compared = {
                    k: item.pop(k) for k in ("parent", "as_parent") if k in item
                }
                self.assertEqual(item, before)
                self.assertEqual(bool(compared), "head" in item)
                if compared:
                    same[compared["as_parent"]] += 1
                    if compared["parent"] == item["chosen"]:
                        self.assertTrue(compared["as_parent"])
        self.assertGreater(min(same.values()), 0)
        self.assertEqual(len(same), 2)


def replay_document(given: dict) -> None:
    """In a process of its own: only saved values and the model files."""
    record = read_record(given["record"])
    policy = new_policy()
    log = tp.read_log(
        given["log"], seat=record.seat, participant=policy.participant, compare=False
    )
    tp.replay([(d.decision, d.chosen) for d in record.decisions], log, new_policy)
    print("same")


class RestoredTest(unittest.TestCase):
    """The same round from the engine and from its log: every input and choice agrees."""

    def test_the_networks_read_the_same(self):
        live, dead = tp.Reader(tp.Wall.LIVE), tp.Reader(tp.Wall.WITH_DEAD)
        files = model_files(0)
        models = tp.Models(files, digests(files))
        seen, left = Counter(), set()
        name = "A" if STAGE_A else "S"
        for style in ("calls", "riichi", "mixed", "last tiles"):
            rng = random.Random(f"t1c restored {style}")
            for played in play_rounds(rng, style, rules(), name, rounds=2)[0]:
                restored = restore(played.events)
                for key, one in played.choices.items():
                    other = restored.choices.get(key)
                    if other is None or one.actions != other.actions:
                        continue  # the table of exceptions is checked in Arena
                    pair = [
                        self._decision(c, played.events[key[1]]) for c in (one, other)
                    ]
                    if pair[0] is None or tp.reason(pair[0]) is not None:
                        continue
                    ours, theirs = live.read(pair[0]), dead.read(pair[1])
                    self.assertEqual(ours, theirs)
                    if one.declarations:
                        self.assertEqual(
                            set(hand_declarations(pair[0])), set(one.declarations)
                        )
                        seen["riichi"] += 1
                    self.assertEqual(
                        models.scores(ours.inputs), models.scores(theirs.inputs)
                    )
                    seen[ours.inputs.head] += 1
                    walls = [p.input.round.live_wall_tiles_remaining for p in pair]
                    self.assertEqual(walls[1] - walls[0], 14)
                    left.add(walls[0])
        self.assertGreater(seen["turn"], 100)
        self.assertGreater(seen["response"], 30)
        self.assertGreater(seen["riichi"], 2)
        # A count that would still be possible after adding 14 twice
        self.assertTrue(any(14 <= x <= 56 for x in left))

    @staticmethod
    def _decision(choice, event):
        if not choice.actions:
            return None
        legal = tuple(sorted(choice.actions, key=encode_action))
        decision = DecisionContext(choice.input, legal)
        if any(type(a) is DiscardAction for a in legal):
            return decision
        return with_pass(choice.input, legal)


class ReaderTest(unittest.TestCase):
    def test_the_count_must_be_named_and_fit(self):
        decision = without_yaku("2m 3m 4m 5m")
        for wrong in (None, "live-70", 14):
            with self.assertRaises(tp.PolicyStop):
                tp.Reader(wrong)
        with self.assertRaises(TypeError):
            new_policy_without_a_count()

        def left(count):
            round_ = replace(decision.input.round, live_wall_tiles_remaining=count)
            return replace(decision, input=replace(decision.input, round=round_))

        for wall, good, bad in (
            (tp.Wall.LIVE, (0, 14, 70), (71, 84)),
            (tp.Wall.WITH_DEAD, (14, 70, 84), (0, 13, 85)),
        ):
            for count in good:
                self.assertIsNotNone(tp.Reader(wall).read(left(count)))
            for count in bad:
                with self.subTest(wall=wall, count=count):
                    with self.assertRaises(tp.PolicyStop):
                        tp.Reader(wall).read(left(count))

    def test_inputs_are_never_counted_twice(self):
        """What comes out is not a decision, whatever its count is."""
        reader = tp.Reader(tp.Wall.LIVE)
        read = reader.read(without_yaku("2m 3m 4m 5m"))
        for again in (read, read.inputs):
            with self.assertRaises(tp.PolicyStop):
                reader.read(again)

    def test_the_digest_covers_everything_that_is_read(self):
        found = tp.Reader(tp.Wall.LIVE).read(without_yaku("2m 3m 4m 5m")).inputs
        first, *rest = found.rows
        changes = (
            {"head": "turn"},
            {"ids": (found.ids[0], found.ids[1] + 1)},
            {"shared": (*found.shared[:-1], found.shared[-1] + 1)},
            {"rows": ((*first[:-1], first[-1] + 1), *rest)},
            {"rows": (*rest, first)},
        )
        every = {tp._digest(found), *(tp._digest(replace(found, **c)) for c in changes)}
        self.assertEqual(len(every), len(changes) + 1)

    def test_a_tile_drawn_or_held_is_the_same_move(self):
        records, _ = play("riichi", 1)
        discard = next(
            d.chosen for d in records[0].decisions if type(d.chosen) is DiscardAction
        )
        other = replace(discard, tsumogiri=not discard.tsumogiri)
        self.assertTrue(tp._same_move(discard, other))
        self.assertFalse(tp._same_move(discard, PassAction(discard.actor)))
        five, red = (tile_from_mjai(name) for name in ("5p", "5pr"))
        self.assertFalse(
            tp._same_move(replace(discard, tile=five), replace(discard, tile=red))
        )

    def test_the_parents_decisions_are_refused(self):
        decision = without_yaku("2m 3m 4m 5m")
        call = next(a for a in decision.legal_actions if type(a) is ChiAction)
        ron = RonAction(call.actor, call.target, call.called_tile)
        for given, why in (
            (with_pass(decision.input, (call, ron)), tp.Reason.WIN),
            (with_pass(decision.input, ()), tp.Reason.SINGLE),
        ):
            self.assertIs(tp.reason(given), why)
            with self.assertRaises(tp.PolicyStop):
                tp.Reader(tp.Wall.LIVE).read(given)


def new_policy_without_a_count():
    files = model_files(0)
    return tp.NetworkPolicy(
        tp.Models(files, digests(files)),
        PlacementAwareSpeedCallPolicy(),
        parent_document=PARENT,
        compare=False,
    )


class CallWithoutADiscardTest(unittest.TestCase):
    """2344m cannot go on after a chi of 1m, 2345m can."""

    def _decisions(self):
        for left in ("2m 3m 4m 4m", "2m 3m 4m 5m"):
            decision = without_yaku(left)
            calls = [a for a in decision.legal_actions if type(a) is ChiAction]
            yield left, decision, calls

    def test_the_engines_differ_as_in_the_table(self):
        found = {left: len(calls) for left, _, calls in self._decisions()}
        self.assertEqual(found["2m 3m 4m 5m"], 1)
        self.assertEqual(found["2m 3m 4m 4m"], 0 if STAGE_A else 1)

    @unittest.skipIf(STAGE_A, "this engine never offers the call")
    def test_the_networks_never_see_the_call(self):
        for left, decision, [call] in self._decisions():
            policy = new_policy(compare=True)
            chosen = execute_policy(policy, decision)
            [item] = policy.log
            alone = execute_policy(PlacementAwareSpeedCallPolicy(), decision)
            self.assertEqual(type(alone), PassAction)
            if left == "2m 3m 4m 5m":
                self.assertIn(encode_action(call), item["ids"])
                self.assertEqual(item["removed"], [])
                continue
            self.assertEqual(type(chosen), PassAction)
            self.assertEqual(
                item,
                {
                    "chosen": encode_action(chosen),
                    "reason": "single",
                    "removed": [encode_action(call)],
                },
            )

    @unittest.skipIf(STAGE_A, "this engine never offers the call")
    def test_the_other_candidates_stay(self):
        """1m can also be taken by a pon, which can go on."""
        _, decision, [call] = next(iter(self._decisions()))
        own = decision.input.own_hand
        held = (*own.concealed_tiles[:2], call.called_tile, call.called_tile)
        self.assertEqual(len(own.concealed_tiles), 4)
        changed = replace(decision.input, own_hand=replace(own, concealed_tiles=held))
        pon = PonAction(
            call.actor, call.target, call.called_tile, (call.called_tile,) * 2
        )
        given = DecisionContext(changed, (call, pon, decision.legal_actions[-1]))
        read = tp.Reader(tp.Wall.LIVE).read(given)
        self.assertEqual(read.removed, (call,))
        self.assertEqual(
            {type(a) for a in read.inputs.actions}, {PonAction, PassAction}
        )


class DeclarationTest(unittest.TestCase):
    def test_other_declaration_tiles_stop(self):
        records, _ = play("riichi", 1)
        pairs = next(
            (one, two)
            for record in records
            for one, two in zip(record.decisions, record.decisions[1:], strict=False)
            if type(one.chosen) is RiichiAction
        )
        turn, tile = (own.decision for own in pairs)

        def after_riichi(decision):
            policy = new_policy(1)
            self.assertEqual(execute_policy(policy, turn), pairs[0].chosen)
            return execute_policy(policy, decision)

        self.assertIn(after_riichi(tile), tile.legal_actions)
        other = next(
            a
            for a in turn.legal_actions
            if type(a) is DiscardAction and a not in tile.legal_actions
        )
        more = replace(tile, legal_actions=(*tile.legal_actions, other))
        for wrong in (more, replace(tile, legal_actions=(other,)), turn):
            with self.assertRaisesRegex(tp.PolicyStop, "declaration tiles"):
                after_riichi(wrong)
        with self.assertRaisesRegex(tp.PolicyStop, "declaration tiles"):
            execute_policy(new_policy(1), tile)  # a tile without its riichi


class ReplayedModelTest(unittest.TestCase):
    """One decision of the turn network, so the other model cannot change anything."""

    @classmethod
    def setUpClass(cls):
        records, policies = play("calls", 0)
        cls.pair, cls.item = next(
            ((own.decision, own.chosen), item)
            for record, policy in zip(records, policies, strict=True)
            for own, item in zip(record.decisions, policy.log, strict=True)
            if item.get("head") == "turn"
        )

    @staticmethod
    def _policy(files, kind=tp.NetworkPolicy):
        return kind(
            tp.Models(files, digests(files)),
            PlacementAwareSpeedCallPolicy(),
            wall=tp.Wall.LIVE,
            parent_document=PARENT,
            compare=False,
        )

    def _saved(self, files):
        policy = self._policy(files)
        document = tp.log_document(0, policy.participant, [self.item])
        given = {"participant": policy.participant, "compare": False}
        return tp.read_log(document, seat=0, **given)

    def test_another_model_that_decides_the_same_is_refused(self):
        files = model_files(0)
        other = {**files, "response": model_files(1)["response"]}
        for given in (files, other):
            # The same decision is saved for both, and each returns with its own models.
            count = tp.replay(
                [self.pair], self._saved(given), lambda g=given: self._policy(g)
            )
            self.assertEqual(count, 1)
        for saved, used in ((files, other), (other, files)):
            with self.assertRaisesRegex(tp.PolicyStop, "another model"):
                tp.replay(
                    [self.pair], self._saved(saved), lambda u=used: self._policy(u)
                )

    def test_a_model_that_changes_meanwhile_is_refused(self):
        class Changing(tp.NetworkPolicy):
            def choose_action(self, decision):
                chosen = super().choose_action(decision)
                self._models._weights["response"]["bias"][0] += 1
                return chosen

        files = model_files(0)
        with self.assertRaisesRegex(tp.PolicyStop, "changed"):
            tp.replay(
                [self.pair], self._saved(files), lambda: self._policy(files, Changing)
            )


class ModelsTest(unittest.TestCase):
    def test_only_the_fixed_files_are_read(self):
        files, others = model_files(0), model_files(1)
        good = digests(files)
        self.assertEqual(tp.Models(files, good).digests(), good)
        swapped = dict(zip(files, reversed(files.values()), strict=True))
        for given, expected in (
            (others, good),
            ({**files, "turn": others["turn"]}, good),
            (swapped, digests(swapped)),  # each has the columns of the other head
            ({"turn": files["turn"]}, {"turn": good["turn"]}),
        ):
            with self.assertRaises(tp.PolicyStop):
                tp.Models(given, expected)

    def test_the_participant_follows_the_weights_in_memory(self):
        files = model_files(0)
        models = tp.Models(files, digests(files))
        policy = tp.NetworkPolicy(
            models,
            PlacementAwareSpeedCallPolicy(),
            wall=tp.Wall.LIVE,
            parent_document=PARENT,
            compare=False,
        )
        before = policy.participant
        self.assertEqual(before["configuration"]["model_sha256"], digests(files))
        models._weights["turn"]["bias"][0] += 1
        self.assertNotEqual(policy.participant, before)

    def test_a_log_of_something_else_is_refused(self):
        decision = without_yaku("2m 3m 4m 5m")
        policy = new_policy(compare=True)
        execute_policy(policy, decision)
        good = tp.log_document(1, policy.participant, policy.log)
        given = {"seat": 1, "participant": policy.participant, "compare": True}
        self.assertEqual(list(tp.read_log(good, **given).decisions), policy.log)
        for changes in (
            {"seat": 0},
            {"compare": False},
            {"participant": new_policy(1).participant},
            {"participant": new_policy(wall=tp.Wall.WITH_DEAD).participant},
        ):
            with self.subTest(changes=changes), self.assertRaises(tp.PolicyStop):
                tp.read_log(good, **{**given, **changes})
        [item] = policy.log
        for name, value in (
            *(("schema", "v0"), ("seat", True), ("seat", 1.0), ("more", 1)),
            *(("decisions", None), ("decisions", [None]), ("decisions", [{}])),
        ):
            with self.subTest(name=name), self.assertRaises(tp.PolicyStop):
                tp.read_log({**good, name: value}, **given)
        for changes in (
            {"chosen": True},
            {"chosen": 10**6},
            {"head": "other"},
            {"ids": item["ids"][::-1]},
            {"ids": [float(i) for i in item["ids"]]},
            {"ids": [item["chosen"]]},
            {"removed": [item["ids"][0]]},
            {"removed": None},
            {"input_sha256": "0"},
            {"parent": 1.0},
            {"as_parent": 1},
            {"reason": "win"},
            {"more": 1},
        ):
            with self.subTest(changes=changes), self.assertRaises(tp.PolicyStop):
                tp.read_log({**good, "decisions": [{**item, **changes}]}, **given)
        for wrong in (
            {"chosen": 1, "reason": "other"},
            {"chosen": 1, "reason": "win", "removed": [1]},
            {"chosen": 1, "reason": "single", "removed": []},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(tp.PolicyStop):
                tp.read_log({**good, "decisions": [wrong]}, **given)


if __name__ == "__main__":
    unittest.main()
