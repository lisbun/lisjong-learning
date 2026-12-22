"""Project #155 T0: both arms on synthetic games. No real game is read.

Run from the Learning root with the pinned lisjong, Arena and Arena's tests directory on
PYTHONPATH (as for `scripts.test_diagnose_monzen`). Linux only.
"""

import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import _riichilab_source_pilot_fixtures as fx
from lisjong.policy_contract import Seat
from lisjong_arena.riichilab_source_pilot.materialization import (
    GameUnsupportedReason,
    materialize_game,
)

from adapters.games import Game
from adapters.run import Stop
from scripts import t0_fixture as fixture
from scripts import t0_restore as t0
from scripts import t0_stats as stats
from scripts.s2_fixture import encode, game_id

ALL = {Seat(n): 900 + n for n in range(4)}
SCENES = {
    "discard": fx.normal_discard_log,
    "riichi": fx.riichi_log,
    "riichi sticks": fx.riichi_stick_log,
    "riichi, ankan offered": fx.riichi_duplicate_tile_ankan_log,
    "riichi, tsumo offered": fx.riichi_duplicate_tile_tsumo_log,
    "riichi furiten": fx.riichi_stale_ron_offer_log,
    "chi": fx.chi_log,
    "pon": fx.pon_log,
    "daiminkan": fx.daiminkan_log,
    "ankan": fx.ankan_log,
    "kakan": lambda: fx.kakan_log(with_chankan_ron=False),
    "chankan": lambda: fx.kakan_log(with_chankan_ron=True),
    "two kans": lambda: fx.kakan_log(with_chankan_ron=False, consecutive=True),
    "tsumo": fx.tsumo_win_log,
    "ron": fx.ron_log,
    "double ron": fx.multi_ron_log,
    "kyuushu": fx.kyuushu_log,
    "explicit pass": fx.explicit_pass_log,
    "red five": fx.red_five_log,
}


def restored(events, seats=None, game="g"):
    """(result, what was observed, the records of all its seats)."""
    seats = ALL if seats is None else seats
    result, seen, _ = t0.replay(materialize_game, events, game, seats)
    assert result.supported, result.unsupported_reason
    return result, seen, t0.seat_records(result, seen, seats, {int(s) for s in seats})


def whole_games() -> dict[str, bytes]:
    """Games with calls, kans, riichi and wins, as S2's own loader accepts them."""
    logs = [fx.generated_game_log(seed)[0] for seed in (245, 246)]
    logs += [SCENES[k]() for k in ("riichi", "kakan", "ankan", "double ron", "chi")]
    out = {}
    for n, events in enumerate(logs):
        gid = game_id(n, 155)
        start = {**events[0], "game_uuid": gid, "names": list("ABCD")}
        out[gid] = encode([start, *events[1:]])
    return out


def wrecked(reason, events, **kw):
    """The real replay, reported as an unsupported game."""
    return replace(
        materialize_game(events, **kw),
        supported=False,
        unsupported_reason=reason,
        rows=(),
        forced_rows=0,
        rounds=0,
        decision_opportunities=0,
        unresolved_reasons=(),
    )


def only_b(kw):
    return len(kw["target_seats"]) == 4 and kw["game_id"] != t0.WARMUP


# `spawn` finds these by name.
def bad_in_b(events, **kw):
    allowed = GameUnsupportedReason.REPLAY_DECISION_ALIGNMENT_FAILED
    lost = only_b(kw) and os.environ.get("T0_TEST_LOST", kw["game_id"]) == kw["game_id"]
    return wrecked(allowed, events, **kw) if lost else materialize_game(events, **kw)


def lost_in_b(events, **kw):
    if only_b(kw):
        return wrecked(GameUnsupportedReason.MALFORMED_EVENT, events, **kw)
    return materialize_game(events, **kw)


class SeatTests(unittest.TestCase):
    def test_added_seats_do_not_change_a_decision(self):
        for name, scene in SCENES.items():
            events = scene()
            _, _, together = restored(events)
            for chosen in ((0,), (1,), (2,), (3,), (0, 2), (1, 3), (1, 2, 3)):
                with self.subTest(name, seats=chosen):
                    some = {Seat(n): ALL[Seat(n)] for n in chosen}
                    _, _, alone = restored(events, some)
                    self.assertEqual(alone, {n: together[n] for n in chosen})

    def test_every_action_family_is_covered(self):
        chosen = set()
        for scene in SCENES.values():
            for seat in restored(scene())[2].values():
                chosen |= {f for f, (_, taken) in seat["support"].items() if taken}
        self.assertEqual(chosen, {*stats.FAMILIES, "pass"})

    def test_hidden_tiles_of_others_are_not_in_a_decision(self):
        a, b = fx.hidden_variant_logs()
        self.assertNotEqual(a, b)
        self.assertEqual(restored(a)[2][0], restored(b)[2][0])

    def test_the_future_is_not_in_a_decision(self):
        short, long = fx.future_divergent_logs()
        one = {Seat(1): 1}
        _, _, before = restored(short, one)
        result, seen, whole = restored(long, one)
        self.assertEqual((before[1]["choices"], whole[1]["choices"]), (1, 2))
        self.assertNotEqual(whole[1]["digest"], before[1]["digest"])
        early = replace(result, rows=result.rows[:1], decision_opportunities=1)
        self.assertEqual(t0.seat_records(early, seen[:1], one, {1}), before)

    def test_the_kinds_of_a_pass_stay_apart(self):
        said = restored(fx.explicit_pass_log())[2]
        self.assertEqual(said[1]["explicit_passes"], 1)
        silent = restored(fx.normal_discard_log())[2]
        self.assertEqual(sum(s["replayed_passes"] for s in silent.values()), 1)
        self.assertEqual(sum(s["explicit_passes"] for s in silent.values()), 0)

    def test_an_unknown_pass_is_counted_and_never_a_row(self):
        """The authority of the replay is taken away from a pass beside a ron."""
        from lisjong_arena.riichilab_source_pilot import materialization as m

        real = m._replay_decisions

        def without_passes(events):
            by_prefix, by_teacher = real(events)
            kept = {
                k: v for k, v in by_prefix.items() if v.action_type != m.ActionType.PASS
            }
            return kept, by_teacher

        with patch.object(m, "_replay_decisions", without_passes):
            result, _, seats = restored(fx.ron_log())
        self.assertEqual(result.unresolved_reasons, ((stats.AMBIGUOUS_PASS, 1),))
        self.assertIsNone(t0.refused(result, "a"))
        self.assertEqual(sum(s["replayed_passes"] for s in seats.values()), 0)
        taken = [s["support"].get("pass", (0, 0))[1] for s in seats.values()]
        self.assertEqual(sum(taken), 0)

    def test_every_changed_field_changes_the_digest_or_stops(self):
        result, seen, whole = restored(fx.chi_log(), {Seat(1): 7})
        seats, row = {Seat(1): 7}, result.rows[0]

        def digest(rows, observed=seen):
            n = len(rows) + result.forced_rows
            changed = replace(result, rows=tuple(rows), decision_opportunities=n)
            return t0.seat_records(changed, observed, seats, {1})[1]["digest"]

        rest = result.rows[1:]
        self.assertEqual(digest(result.rows), whole[1]["digest"])
        feature = bytes([row.feature_payload[0] ^ 1]) + row.feature_payload[1:]
        for change in (
            {"feature_payload": feature},
            {"round_ordinal": row.round_ordinal + 1},
            {"implicit_pass": not row.implicit_pass},
        ):
            with self.subTest(change=list(change)):
                self.assertNotEqual(
                    digest([replace(row, **change), *rest]), whole[1]["digest"]
                )
        other = next(
            i
            for i, bit in enumerate(row.legal_mask_payload)
            if bit and i != row.teacher_action_index
        )
        for rows in (
            [replace(row, teacher_action_index=other), *rest],
            [*rest, row],
            rest,
            [row, *result.rows],
            [*result.rows, result.rows[-1]],
        ):
            with self.assertRaises(Stop):
                digest(rows)
        with self.assertRaisesRegex(Stop, "another game, seat or bot"):
            digest(result.rows, [replace(seen[0], bot_id=8), *seen[1:]])
        o = next(o for o in seen if o.teacher_action != o.decision.legal_actions[0])
        swapped = replace(o, teacher_action=o.decision.legal_actions[0])
        with self.assertRaises(Stop):
            digest(result.rows, [swapped if x is o else x for x in seen])

    def test_the_whole_context_is_in_the_digest_also_when_forced(self):
        """A forced decision has no row: only its context can show a difference."""
        kinds = set()
        for scene in (fx.riichi_log, fx.riichi_stick_log, fx.chi_log):
            result, seen, whole = restored(scene())
            for n, o in enumerate(seen):
                state = o.decision.input
                table = replace(state.round, honba=state.round.honba + 1)
                decision = replace(o.decision, input=replace(state, round=table))
                changed = [*seen[:n], replace(o, decision=decision), *seen[n + 1 :]]
                got = t0.seat_records(result, changed, ALL, {0, 1, 2, 3})
                differs = {k for k in got if got[k]["digest"] != whole[k]["digest"]}
                self.assertEqual(differs, {int(o.actor_seat)})
                kinds.add(o.legal_action_count == 1)
        self.assertEqual(kinds, {True, False})

    def test_an_unknown_type_has_no_digest(self):
        with self.assertRaisesRegex(Stop, "no canonical form"):
            t0.canonical((1, {"a": 1}))
        self.assertNotEqual(t0.canonical(1.0), t0.canonical(1))
        self.assertNotEqual(t0.canonical(Seat(1)), t0.canonical(1))


class RuleTests(unittest.TestCase):
    def failed(self, reason):
        return NS(supported=False, unsupported_reason=reason, unresolved_reasons=())

    def test_only_two_reasons_and_only_in_b(self):
        for reason in GameUnsupportedReason:
            with self.subTest(reason.value):
                with self.assertRaisesRegex(Stop, reason.value):
                    t0.refused(self.failed(reason), "a")
                if reason.value in t0.ONLY_IN_B:
                    self.assertEqual(t0.refused(self.failed(reason), "b"), reason.value)
                else:
                    with self.assertRaisesRegex(Stop, reason.value):
                        t0.refused(self.failed(reason), "b")
        with self.assertRaises(Stop):
            t0.refused(self.failed(None), "b")

    def test_a_contradicting_or_unknown_row_reason_stops(self):
        def row(reason):
            return NS(supported=True, unresolved_reasons=((reason, 1),))

        for reason in ("meld_provenance_mismatch", stats.AMBIGUOUS_PASS):
            self.assertIsNone(t0.refused(row(reason), "b"))
        for reason in ("teacher_action_not_in_exact_legal_set", "something_new"):
            with self.assertRaisesRegex(Stop, reason):
                t0.refused(row(reason), "b")

    def test_the_ninth_game_and_the_sixth_seat_stop(self):
        def lost(*bots, supported=False):
            seats = [{"bot": b, "category": stats.SELECTED} for b in bots]
            seats.append({"bot": 1, "category": stats.OTHER})
            return {"supported": supported, "seats": seats}

        plan = t0.CONFIG.data
        losses = t0.Losses(plan)
        for bot in (245, 357, 358, 552) * 2:
            losses.add(lost(bot))
        losses.add(lost(245, supported=True))
        with self.assertRaisesRegex(Stop, "too many"):
            losses.add(lost(245))
        losses = t0.Losses(plan)
        for _ in range(5):
            losses.add(lost(245))
        with self.assertRaisesRegex(Stop, "one teacher"):
            losses.add(lost(245))

    def test_missing_unresolved_decisions_and_other_order_stop(self):
        seat = {"seat": 0, "bot": 1, "category": "c", "choices": 1, "forced": 0}
        a = {
            "game_id": "g",
            "supported": True,
            "rounds": 1,
            "events": 2,
            "seats": [{**seat, "digest": "x"}],
            "unresolved": [["r", 1]],
        }
        t0.same_as_a(a, a)
        t0.same_as_a({**a, "unresolved": [["r", 2], ["s", 1]]}, a)
        for change, reason in (
            ({"unresolved": [["s", 9]]}, "missing in arm B"),
            ({"game_id": "h"}, "order"),
            ({"events": 3}, "different events"),
            ({"seats": [{**seat, "digest": "y"}]}, "differs"),
            ({"seats": [{**seat}]}, "differs"),
        ):
            with self.subTest(reason), self.assertRaisesRegex(Stop, reason):
                t0.same_as_a({**a, **change}, a)
        excluded = {**a, "supported": False, "seats": [], "unresolved": []}
        t0.same_as_a(excluded, a)


class RawTests(unittest.TestCase):
    """What a TRAIN name may stand for. Nothing refused here is ever read."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.folder = self.root / "source/raw/games"
        self.folder.mkdir(parents=True)
        self.train, self.select = game_id(0), game_id(1)
        self.secret = self.folder / f"{self.select}.jsonl.gz"
        self.secret.write_bytes(b"SELECT")
        self.path = self.folder / f"{self.train}.jsonl.gz"
        self.game = Game(self.train, sha256(b"TRAIN").hexdigest(), ((Seat(0), 1),))
        self.tables = [NS(game=self.game)]
        self.opened, self.got = [], []

    def read(self, folder=None):
        """(content, or the reason of the refusal); notes each file opened or read."""
        real_open, real_check = os.open, t0.require_content

        def opening(path, flags, *args, **kw):
            if not flags & os.O_DIRECTORY:
                self.opened.append(path)
            return real_open(path, flags, *args, **kw)

        def checking(game, raw):
            self.got.append(raw)
            return real_check(game, raw)

        with (
            patch.object(t0.os, "open", opening),
            patch.object(t0, "require_content", checking),
        ):
            try:
                with t0.Raws(folder or self.folder, self.tables) as raws:
                    raws.check()
                    return raws.read(self.game)
            except Stop as error:
                return str(error)

    def refused(self, reason, folder=None):
        self.assertRegex(self.read(folder), reason)
        self.assertEqual((self.opened, self.got), ([], []))

    def test_a_plain_train_log_is_read_once(self):
        self.path.write_bytes(b"TRAIN")
        self.assertEqual(self.read(), b"TRAIN")
        self.assertEqual(self.opened, [self.path.name])

    def test_a_link_to_a_select_log_is_refused_unopened(self):
        self.path.symlink_to(self.secret)
        self.refused("is a link")
        self.path.unlink()
        self.path.hardlink_to(self.secret)
        self.refused("is a link")

    def test_a_link_that_appears_after_the_check_is_not_read(self):
        """The name changes between the look and the opening."""
        for link in (self.path.symlink_to, self.path.hardlink_to):
            with self.subTest(link.__name__):
                self.path.write_bytes(b"TRAIN")
                with t0.Raws(self.folder, self.tables) as raws:
                    look = raws._closed

                    def swap(name, look=look, link=link):
                        look(name)
                        self.path.unlink()
                        link(self.secret)

                    with (
                        patch.object(raws, "_closed", swap),
                        patch.object(t0, "require_content", self.fail),
                        self.assertRaises((Stop, OSError)),
                    ):
                        raws.read(self.game)
                self.path.unlink()

    def test_no_directory_on_the_way_may_be_a_link(self):
        self.path.write_bytes(b"TRAIN")
        for part in ("source", "source/raw", "source/raw/games"):
            with self.subTest(part):
                real = self.root / part
                moved = real.with_name("moved")
                real.rename(moved)
                real.symlink_to(moved)
                self.refused("missing or a link")
                real.unlink()
                moved.rename(real)
        self.refused("absolute", Path("source/raw/games"))
        self.refused("absolute", self.root / "source/../source/raw/games")
        self.refused("missing or a link", self.root / "nowhere")
        self.assertEqual(self.read(), b"TRAIN")

    def test_something_else_than_a_file_is_refused(self):
        self.path.mkdir()
        self.refused("no regular file")
        self.path.rmdir()
        os.mkfifo(self.path)
        self.refused("no regular file")

    def test_a_select_game_and_changed_bytes_are_refused(self):
        self.path.write_bytes(b"TRAIN")
        with t0.Raws(self.folder, self.tables) as raws:
            with self.assertRaisesRegex(Stop, "stays closed"):
                raws.read(replace(self.game, game_id=self.select))
            self.path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "digest"):
                raws.read(self.game)


class RunTests(unittest.TestCase):
    """Whole runs: seven games with calls, riichi or kans and three simple deals."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.root)
        cls.fixture = cls.root / "fixture"
        cls.config = fixture.build(cls.fixture, logs=whole_games())
        cls.source, cls.s2 = cls.fixture / "source", cls.fixture / "s2.json"
        parent = (cls.source / "manifest.json").read_bytes()
        cls.tables = t0.tables(parent, cls.config.data)
        cls.train = [t.game.game_id for t in cls.tables]
        # From here on the raw logs of the SELECT games do not even exist.
        cls.select = []
        for path in (cls.source / "raw/games").iterdir():
            if path.name.split(".")[0] not in cls.train:
                cls.select.append(path)
                path.unlink()
        cls.cores = os.sched_getaffinity(0)

    def tearDown(self):
        os.sched_setaffinity(0, self.cores)

    def go(self, name, config=None, **kw):
        out = self.root / name
        config = config or self.config
        # The limit belongs to a run in its own service, not to this test process.
        with patch.object(t0.resource, "setrlimit"):
            return out, t0.run(
                self.source, self.s2, out, config=config, check_cgroup=False, **kw
            )

    def stops(self, name, reason, **kw):
        out = self.root / name
        with self.assertRaises(Stop):
            self.go(name, **kw)
        self.assertRegex(
            json.loads((out / "stopped.json").read_text())["reason"], reason
        )
        self.assertFalse((out / "result.json").exists())
        with self.assertRaises((Stop, OSError)):
            t0.verify(self.source, self.s2, out, config=kw.get("config", self.config))
        return out

    def test_a_run_and_its_verification(self):
        self.assertEqual(len(self.select), 3)
        self.assertEqual(fixture.load_config(self.fixture), self.config)
        out, result = self.go("good")
        self.assertEqual(
            result["compared"], {"a_with_s2": 7, "b_with_a": 7, "b_excluded": 0}
        )
        self.assertTrue(
            t0.verify(self.source, self.s2, out, config=self.config)["verified"]
        )
        judged = result["judgement"]
        self.assertEqual(judged["population"]["a"][stats.OTHER]["target_seats"], 0)
        b = judged["population"]["b_diagnostic_only"]
        self.assertEqual(sum(v["target_seats"] for v in b.values()), 28)
        self.assertEqual(sum(v["restored_seats"] for v in b.values()), 28)
        chosen = judged["support"]["7_games"]["all_teachers"]
        offered = {f for f in stats.FAMILIES if chosen[f]["offered"]}
        self.assertLessEqual({"discard", "chi", "pon"}, offered)
        self.assertIn("4_games", judged["support"])
        self.assertEqual(
            {p.name for p in out.iterdir()},
            {"a.jsonl", "b.jsonl", "a.done.json", "b.done.json", "result.json"},
        )
        # Totals, digests and times only: no tile and no action list is stored.
        for record in t0._lines(out / "b.jsonl"):
            self.assertFalse({"rows", "decision", "legal_actions"} & set(record))
        with self.assertRaises(ValueError):
            self.go("good")  # an output is used once

        def tampered(name, change):
            copy = self.root / f"tampered-{len(list(self.root.iterdir()))}"
            shutil.copytree(out, copy)
            path = copy / name
            text = path.read_text()
            new = change(text)
            self.assertNotEqual(text, new)
            path.write_text(new)
            with self.assertRaises(Stop):
                t0.verify(self.source, self.s2, copy, config=self.config)

        def digest(text):
            first = json.loads(text.splitlines()[0])
            old = next(s["digest"] for s in first["seats"] if "digest" in s)
            return text.replace(old, "0" * 64)

        tampered("a.jsonl", digest)
        tampered("b.jsonl", digest)
        tampered("b.jsonl", lambda t: t.replace('"wall": 0.', '"wall": 1.', 1))
        tampered("a.jsonl", lambda t: "\n".join(t.splitlines()[::-1]))
        tampered(
            "result.json",
            lambda t: t.replace('"day_decisions": ', '"day_decisions": 1'),
        )
        with self.assertRaisesRegex(Stop, "another config"):
            other = replace(
                self.config, max_output_bytes=self.config.max_output_bytes + 1
            )
            t0.verify(self.source, self.s2, out, config=other)

    def test_an_allowed_exclusion_is_missing_and_not_zero(self):
        with patch.dict(os.environ, {"T0_TEST_LOST": self.train[1]}):
            out, result = self.go("one-lost", materialize=bad_in_b)
        self.assertEqual(
            result["compared"], {"a_with_s2": 7, "b_with_a": 6, "b_excluded": 1}
        )
        judged = result["judgement"]
        self.assertEqual(judged["cost"]["games"], {"all": 7, "both_arms": 6})
        b = judged["population"]["b_diagnostic_only"].values()
        self.assertEqual(sum(v["target_seats"] for v in b), 28)
        self.assertEqual(sum(v["restored_seats"] for v in b), 24)
        lost = t0._lines(out / "b.jsonl")[1]["seats"]
        self.assertEqual(
            {tuple(sorted(s)) for s in lost}, {("bot", "category", "seat")}
        )
        self.assertEqual(
            judged["b_excluded"]["by_reason"], {"replay_decision_alignment_failed": 1}
        )
        self.assertEqual(
            sum(judged["b_excluded"]["teacher_seats"].values()),
            len(self.tables[1].game.teachers),
        )
        t0.verify(self.source, self.s2, out, config=self.config)

    def test_stops_of_an_arm(self):
        self.stops("lost", "arm b cannot restore.*malformed", materialize=lost_in_b)
        out = self.stops("bad", "too many|one teacher", materialize=bad_in_b)
        self.assertTrue((out / "a.jsonl").is_file())
        self.assertFalse((out / "b.done.json").exists())
        small = replace(self.config, max_output_bytes=2000)
        self.stops("full", "output limit|OSError", config=small)

    def test_other_counts_than_s2_stop_before_b(self):
        recorded = json.loads(self.s2.read_text())
        recorded["games"][2]["decisions"] += 1
        other = self.root / "other-s2.json"
        other.write_text(json.dumps(recorded))
        config = replace(self.config, s2_result=t0._file_digest(other))
        with patch.object(self, "s2", other):
            out = self.stops("s2", "counts of S2", config=config)
        self.assertFalse((out / "b.jsonl").exists())

    def test_verification_judges_reasons_itself(self):
        """Also when a changed record and the result agree with each other."""
        out, _ = self.go("reasons")
        found = t0.tables(
            (self.source / "manifest.json").read_bytes(), self.config.data
        )
        for name, change, reason in (
            ("b", {"unresolved": [["something_new", 1]]}, "unresolved decision that"),
            ("b", {"reason": "replay_decision_alignment_failed"}, "exclusion"),
            ("b", {"supported": False}, "exclusion"),
            ("b", {"supported": False, "reason": "malformed_event"}, "exclusion"),
            ("a", {"supported": False}, "exclusion"),
        ):
            with self.subTest(change):
                copy = self.root / f"reasons-{len(list(self.root.iterdir()))}"
                shutil.copytree(out, copy)
                records = t0._lines(copy / f"{name}.jsonl")
                records[0] |= change
                lines = "".join(json.dumps(x, sort_keys=True) + "\n" for x in records)
                (copy / f"{name}.jsonl").write_text(lines)
                result = json.loads((copy / "result.json").read_text())
                result |= t0.derived(copy, found, self.config)
                result["files"] = {
                    f"{n}.jsonl": t0._file_digest(copy / f"{n}.jsonl") for n in t0.ARMS
                }
                (copy / "result.json").write_text(json.dumps(result))
                with self.assertRaisesRegex(Stop, reason):
                    t0.verify(self.source, self.s2, copy, config=self.config)

    def test_the_fixed_config_belongs_to_the_real_games_only(self):
        with self.assertRaisesRegex(Stop, "fixed config"):
            t0.identities(self.source, self.s2, None, t0.CONFIG)
        with self.assertRaisesRegex(Stop, "lisjong-engine"):
            t0.identities(
                self.source, self.s2, None, replace(self.config, engine_tree="0")
            )
        with self.assertRaisesRegex(Stop, "S2 result"):
            t0.identities(
                self.source, self.s2, None, replace(self.config, s2_result="0")
            )
        aliased = self.root / "aliased"
        shutil.copytree(self.source, aliased)
        one = aliased / "raw/games" / f"{self.train[0]}.jsonl.gz"
        one.unlink()
        one.symlink_to(self.source / "raw/games" / one.name)
        with self.assertRaisesRegex(Stop, "is a link"):  # seen before any run
            t0.identities(aliased, self.s2, None, self.config)
        linked = self.root / "linked"
        linked.symlink_to(self.source)
        with self.assertRaisesRegex(Stop, "missing or a link"):
            t0.identities(linked, self.s2, None, self.config)
        with self.assertRaises(Stop):  # not inside the fixed memory cgroup
            t0.run(self.source, self.s2, self.root / "free", config=self.config)
        self.assertFalse((self.root / "free").exists())

    def test_the_fixed_numbers(self):
        c = t0.CONFIG
        self.assertEqual((c.data.train_games, c.data.train_seats), (140, 161))
        self.assertEqual((c.data.max_unsupported, c.data.half_games), (8, 70))
        self.assertEqual(c.data.max_lost_seats_per_teacher, 5)
        self.assertEqual(c.max_output_bytes, 16 << 20)
        self.assertEqual(c.limits.cgroup_memory_bytes, 2 << 30)
        self.assertEqual(c.limits.cgroup_swap_bytes, 0)
        self.assertEqual(
            c.rule, stats.Rule(1000, 50, 0.05, 1965, (492, 1965), 8.0, 0.2)
        )


if __name__ == "__main__":
    unittest.main()
