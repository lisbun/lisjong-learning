"""T1 stage C: the comparison with Stable from end to end, with invented walls and models.

One small stage goes through the measuring, a stopped and repeated screening, its
verdict, and a main comparison of two segments. It needs the standard engine and the
tests of lisjong-arena. The finished rounds before it are stand-ins; `test_t1c_rounds`
makes real ones with the other engine. No ledger seed, log or real model, and the points
of invented walls say nothing about strength.
"""

import contextlib
import itertools
import json
import random
import shutil
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from lisjong_arena.miai_teacher import block, stable_games
from lisjong_arena.miai_teacher.errors import TeacherStop
from lisjong_arena.miai_teacher.log_answers import analyzing

from scripts import t1c_games as tg
from scripts import t1c_limits as limits
from scripts import t1c_plan as plan
from scripts import t1c_policy as tp
from scripts import t1c_rounds as rounds
from scripts import t1c_stable as ts
from scripts import t1c_store as store
from scripts import t1c_verdict as tv
from scripts import test_t1c_teach as small
from scripts.test_t1c_policy import (
    FULL_WALL,
    STAGE_A,
    SyntheticMatch,
    digests,
    model_files,
    random_wall,
)

from _engine_aabb_protocol_fixtures import CANDIDATE  # noqa: E402  isort:skip

SIZES = ts.Sizes(measured=1, screening=2, least=3, most=3, segment=2, workers=4)
# Numbers of invented walls whose hanchans are short.
MEASURED, SCREENING, MAIN = (719,), (715, 718), (704, 723, 745)
FILES = model_files(2)
MODEL = digests(FILES)
KW = {"used_seconds": 0, "stored_bytes": 0, "started": 0, "boot": "synthetic"}


def _match(seed, rules):
    rng = random.Random(f"t1c stable {seed}")
    walls = (random_wall(rng, "mixed", live=FULL_WALL) for _ in itertools.count())
    return SyntheticMatch(walls, seed=seed, rules=rules)


@contextlib.contextmanager
def world():
    measured = small.stable_test.MEASURED
    with (
        mock.patch.object(block, "measure_environment", lambda _path: measured),
        mock.patch.object(stable_games, "MatchState", _match),
    ):
        yield


def _stopping(seed, rules):
    _stopping.made += seed == SCREENING[1]
    if _stopping.made == 3:
        raise OSError("the computer went away")
    return _match(seed, rules)


_stopping.made = 0


@contextlib.contextmanager
def stopping_world():
    with world(), mock.patch.object(stable_games, "MatchState", _stopping):
        yield


def finished_rounds(folder: Path) -> rounds.Run:
    """Confirmed segments of the right names; only the last model in them is used."""
    seeds = tuple(tuple(range(100 * n, 100 * n + 2)) for n in (1, 2, 3))
    bot = small.own_test.BOT
    sealed = rounds.Plan(
        measured=MEASURED,
        rounds=seeds,
        m0={head: "0" * 64 for head in tp.HEADS},
        stage_b={},
        stable=small.STABLE,
        teacher=rounds._digest(analyzing(bot).to_document()),
        arena_revision=small.own_test.ARENA_REVISION,
        environment="unused",
        sizes=rounds.Sizes(seeds=2, measured=1),
    )
    root = folder / "root"
    (root / "journal").mkdir(parents=True)
    names = ("measure", "repeat-m0", "round-1-front", "round-1-back")
    for name in names:
        one = store.begin(root, name, inputs="i", plan="p", **KW)
        files = {"sets": json.dumps({"schema": rounds.SETS}).encode()}
        if name == names[-1]:
            files = {f"model-{h}": data for h, data in FILES.items()}
        for key, data in files.items():
            store.save(one.folder(root), key, data, rounds.canonical)
        store.confirm(root, one, rounds.canonical, list(files))
    nowhere = folder / "nowhere"
    return rounds.Run(
        plan=sealed,
        root=root,
        work=folder / "work",
        m0=nowhere,
        stage_b=nowhere,
        bot=bot,
        wheel_path="unused",
    )


def the_rounds(run: rounds.Run, model=MODEL, following=None) -> rounds.State:
    """What `rounds.state` says of finished rounds."""
    learned = plan.Learned(frozenset(), "data", "model")
    after = rounds.confirmations(run)
    return rounds.State(({}, model), learned, (1,), after, following)


def begin(run: ts.Run) -> store.Attempt:
    at = ts.state(run)
    return store.begin(run.root, at.next, **ts.identity(run, at), **KW)


def go(run: ts.Run) -> dict:
    """With the last word of a launcher that counts 1,000 seconds for everything."""
    one = begin(run)
    with mock.patch.object(rounds, "state", the_rounds):
        said = ts.perform(run, one)
    time_ = one.started + 1_000
    limits.start(run.root, limits.Start(one.number, one.digest, 0, 9, 5, "c", {}))
    limits.end(run.root, limits.End(one.number, one.digest, time_, 1_000, 0))
    return said


def copied(run: ts.Run, name: str) -> ts.Run:
    to = run.root.parent / f"{name}-{time.monotonic_ns()}"
    shutil.copytree(run.root, to / "root")
    asked = replace(run.asked, root=to / "root", work=to / "work")
    return replace(run, asked=asked)


@unittest.skipIf(STAGE_A, "the standard engine is needed")
class StableComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        asked = finished_rounds(Path(temporary.name))
        sealed = ts.StablePlan(
            asking=asked.plan.digest,
            asked=rounds.confirmations(asked),
            model=MODEL,
            measured=MEASURED,
            screening=SCREENING,
            stable=small.STABLE,
            arena_revision=small.stable_test.ARENA_REVISION,
            environment=small.canonical_line(small.stable_test.MEASURED),
            sizes=SIZES,
        )
        run = ts.Run(sealed, asked, "unused", around=world)
        cls.at_first = copied(run, "at-first")
        cls.said = [go(run)]
        cls.stopped = begin(run)
        try:
            ts.perform(replace(run, around=stopping_world), cls.stopped)
        except OSError as error:
            cls.error = error
        cls.before_retry = copied(run, "before-retry")
        cls.said.append(go(run))
        cls.before_verdict = copied(run, "before-verdict")
        cls.said.append(go(run))
        cls.screened = copied(run, "screened")
        main = ts.seal_main(run, MAIN)
        cls.run_ = run = replace(run, main=main)
        cls.said.append(go(run))
        cls.half_way = copied(run, "half-way")
        cls.said.append(go(run))
        cls.said.append(go(run))

    # -- the way through ---------------------------------------------------------------

    def test_the_order_of_the_segments(self):
        self.assertIn("went away", str(self.error))
        names = [said["segment"] for said in self.said]
        self.assertEqual(
            names,
            [
                *("measure-stable", "screening", "screening-verdict"),
                *("main-1", "main-2", "main-verdict"),
            ],
        )
        counts = [said["counts"] for said in self.said]
        self.assertEqual(
            counts,
            [
                *({"hanchans": 12}, {"hanchans": 12}, {"blocks": 2}),
                *({"hanchans": 12}, {"hanchans": 6}, {"blocks": 3}),
            ],
        )
        for said in self.said:  # no points and no verdict
            self.assertEqual(set(said), {"counts", "seconds", "segment"})
        self.assertIsNone(ts.state(self.run_).next)

    def test_the_verdict_is_that_of_the_records(self):
        found = ts.result(self.run_)
        points = []
        for name, seeds in (("main-1", MAIN[:2]), ("main-2", MAIN[2:])):
            folder = rounds._last(self.run_, name).folder(self.run_.root) / "results"
            for seed in seeds:
                sums = {"A": 0, "B": 0}
                for placement in range(6):
                    data = (folder / f"game-{seed}-{placement}-1").read_bytes()
                    row = json.loads(data)["hanchan"]
                    for seat, score in zip(
                        row["seats"], row["final_score"], strict=True
                    ):
                        sums[seat["role"]] += score["final_points"]
                points.append(sums["A"] - sums["B"])
        self.assertEqual(found["judged"], tv.main(points))
        self.assertGreater(len(set(points)), 1)
        self.assertEqual(found["judged"]["blocks"], 3)
        self.assertEqual(ts.state(self.run_).verdict, found["judged"]["verdict"])

    def test_the_rest_is_estimated_from_these_records(self):
        """`t1c_limits` finds in the real results what its own tests make up."""
        root, said = self.run_.root, {s["segment"]: s for s in self.said}
        for segment, blocks in {
            **{"measure-stable": 2, "screening": 2, "main-1": 2, "main-2": 1}
        }.items():
            seconds = said[segment]["seconds"]
            found = limits._played(limits._needed(root, segment))
            with self.subTest(segment=segment):
                self.assertEqual(found.blocks, blocks)
                self.assertEqual(found.slowest, seconds["slowest_block"])
                self.assertEqual(found.game_seconds, seconds["games"])
                self.assertAlmostEqual(found.fixed, 1_000 - seconds["games"])
        judged = limits._needed(root, "screening-verdict")
        self.assertEqual(judged.read("verdict")["judged"]["next_blocks"], 3)
        left = limits.left(self.before_retry.root, "screening", 9.0)
        seconds = said["measure-stable"]["seconds"]
        first = 5 * seconds["slowest_block"] + 1_000 - seconds["games"]
        self.assertAlmostEqual(left[0], first)
        self.assertEqual(left[1:], [9.0])

    def test_the_diagnostics(self):
        found = ts.result(self.run_)["diagnostics"]
        network, choices = found["network"], found["choices"]
        self.assertEqual(network["decisions"], choices["A"]["decisions"])
        parts = network["by_action"].values()
        self.assertEqual(sum(p["decisions"] for p in parts), network["network"])
        other = sum(p["other_than_stable"] for p in parts)
        self.assertEqual(network["other_than_stable"], other / network["network"])
        self.assertTrue(0 < network["decided"] < 1)
        self.assertGreater(set(network["by_action"]), {"discard", "pass"})
        for side, role in (("candidate", "A"), ("stable", "B")):
            self.assertEqual(found["rates"][side], ts.choice_rates(choices[role]))
        self.assertNotEqual(*found["rates"].values())

    def test_the_rates(self):
        row = {
            **dict.fromkeys(stable_games.CHOICES, 0),
            **{"decisions": 100, "riichi": 4, "riichi_offered": 8},
            **{"riichi_declared": 2, "riichi_offered_to_nn": 5},
            **{"riichi_declared_by_nn": 1, "calls_offered": 25},
            **{"calls_continuable": 20, "calls_passed": 10, "calls_chi": 6},
            **{"calls_pon": 4, "chi_chosen": 7, "pon_chosen": 5},
            **{"chi_formed": 4, "pon_formed": 5},
        }
        expected = {
            **{"riichi": 0.25, "riichi_as_network": 0.2},
            **{"pass": 0.5, "chi": 0.3, "pon": 0.2},
            **{"formed": 0.75, "lost_to_others": 0.25},
        }
        self.assertEqual(ts.choice_rates(row), expected)
        nothing = dict.fromkeys(stable_games.CHOICES, 0)
        self.assertEqual(set(ts.choice_rates(nothing).values()), {None})

    # -- nothing before everything is there --------------------------------------------

    def test_the_games_are_never_added_up_early(self):
        """Between the segments nothing can say how the comparison stands."""
        run = self.half_way
        self.assertEqual(ts.state(run).next, "main-2")
        self.assertIsNone(ts.state(run).verdict)
        with self.assertRaisesRegex(ts.RoundStop, "not over"):
            ts.result(run)
        with (
            mock.patch.object(stable_games, "summarize", side_effect=AssertionError),
            self.assertRaisesRegex(ts.RoundStop, "not every segment"),
        ):
            ts._summary(run, ts.MAIN_VERDICT)
        # The first segment alone, with the conditions of the whole plan.
        games = ts.games_of(run)
        specs = [ts._spec(run, "main-1", s) for s in run.main.seeds]
        one = rounds._last(run, "main-1")
        given = {
            h: (rounds._read(run, one, ts._key("game", *h, 1)), rounds.run_id(one))
            for h in rounds.hanchans(games["main-1"])
        }
        with self.assertRaisesRegex(TeacherStop, "exactly the planned"):
            stable_games.summarize(specs, given)
        # And as if it were all: the plan of the main comparison has K blocks.
        with self.assertRaisesRegex(ts.RoundStop, "does not follow"):
            ts.state(replace(run, main=replace(run.main, seeds=MAIN[:2])))
        # A verdict that is begun too early.
        early = copied(run, "early")
        at = replace(ts.state(early), next=ts.MAIN_VERDICT)
        one = store.begin(early.root, at.next, **ts.identity(early, at), **KW)
        with self.assertRaisesRegex(ts.RoundStop, "not the attempt"):
            ts.perform(early, one)

    def test_the_screening_is_never_part_of_the_main_comparison(self):
        segments = ts._segments_of(self.run_, ts.MAIN_VERDICT)
        self.assertEqual(segments, ["main-1", "main-2"])
        games = ts.games_of(self.run_)
        self.assertEqual(sum((games[s] for s in segments), ()), MAIN)
        self.assertEqual(ts._segments_of(self.run_, "screening-verdict"), ["screening"])

    # -- the plans ---------------------------------------------------------------------

    def test_the_main_comparison_is_sealed_after_the_screening(self):
        at = ts.state(self.screened)
        self.assertEqual((at.next, at.seal, at.verdict), (None, 3, None))
        self.assertIsNotNone(ts.state(self.run_).verdict)
        good = ts.seal_main(self.screened, MAIN)
        self.assertEqual(good, self.run_.main)
        for seeds in (MAIN[:2], (*MAIN, 799), (704, 704, 723), (704, 723, -1)):
            with self.subTest(seeds=seeds), self.assertRaises(ts.RoundStop):
                ts.seal_main(self.screened, seeds)
        with self.assertRaisesRegex(ts.RoundStop, "nothing to seal"):
            ts.seal_main(self.before_verdict, MAIN)
        for change in ({"before": "0" * 64}, {"screening": "0" * 64}):
            other = replace(self.screened, main=replace(good, **change))
            with self.assertRaisesRegex(ts.RoundStop, "does not follow"):
                ts.state(other)
        with self.assertRaisesRegex(ts.RoundStop, "before the screening"):
            ts.state(replace(self.before_verdict, main=good))
        for used in (MEASURED[0], SCREENING[0], 100, 301):
            with self.assertRaisesRegex(ts.RoundStop, "used before"):
                replace(self.screened, main=replace(good, seeds=(704, 723, used)))

    def test_no_go_ends_it(self):
        run = copied(self.before_verdict, "no-go")
        with mock.patch.object(tv, "WORTH_IT", 1e9):
            go(run)
            at = ts.state(run)
            self.assertEqual((at.next, at.seal, at.verdict), (None, None, tv.NO_GO))
            self.assertEqual(ts.result(run)["judged"]["verdict"], tv.NO_GO)
            with self.assertRaises(ts.RoundStop):
                ts.seal_main(run, MAIN)
            with self.assertRaisesRegex(ts.RoundStop, "after NO-GO"):
                ts.state(replace(run, main=self.run_.main))

    def test_no_result_of_another_plan_is_taken_over(self):
        sealed = self.run_.plan
        changes = [
            {"screening": (715, 798)},
            {"model": digests(model_files(1))},
            {"sizes": replace(SIZES, most=4)},
        ]
        for name, run in {
            "screening": self.before_retry,
            "verdict": self.before_verdict,
            "sealing": self.screened,
            "main": self.half_way,
            "over": self.run_,
        }.items():
            ts.state(run)
            for change in changes:
                other = replace(run, plan=replace(sealed, **change))
                with (
                    self.subTest(name=name, change=change),
                    self.assertRaisesRegex(ts.RoundStop, "something else"),
                ):
                    ts.state(other)
        # Other seeds that no segment used yet.
        main = replace(self.half_way.main, seeds=(704, 723, 799))
        with self.assertRaisesRegex(ts.RoundStop, "something else"):
            ts.state(replace(self.half_way, main=main))

    def test_the_rounds_keep_their_plan(self):
        """The seeds of the rounds are taken from it, so it cannot be exchanged."""
        plans = self.run_.asked.plan
        others = [
            replace(plans, rounds=((102, 101), *plans.rounds[1:])),
            replace(plans, measured=(797,)),
            replace(plans, m0=dict.fromkeys(tp.HEADS, "1" * 64)),
        ]
        for name, run, following in (
            ("first", self.at_first, "measure-stable"),
            ("screening", self.before_retry, "screening"),
            ("verdict", self.before_verdict, "screening-verdict"),
            ("sealing", self.screened, None),
            ("main", self.half_way, "main-2"),
            ("over", self.run_, None),
        ):
            self.assertEqual(ts.state(run).next, following)
            for number, other in enumerate(others):
                changed = replace(run, asked=replace(run.asked, plan=other))
                with (
                    self.subTest(name=name, number=number),
                    self.assertRaisesRegex(ts.RoundStop, "another plan of the rounds"),
                ):
                    ts.state(changed)
        # A seed that was learned from, in a main comparison after the screening.
        used = replace(self.run_.main, seeds=(704, 723, 100))
        asked = replace(self.screened.asked, plan=others[0])
        with self.assertRaisesRegex(ts.RoundStop, "another plan of the rounds"):
            ts.state(replace(self.screened, asked=asked, main=used))
        with self.assertRaisesRegex(ts.RoundStop, "another plan of the rounds"):
            ts.seal_main(replace(self.screened, asked=asked), used.seeds)
        with self.assertRaisesRegex(ts.RoundStop, "used before"):
            replace(self.screened, main=used)

    def test_the_plan_of_the_ticket(self):
        real = ts.Sizes()
        self.assertEqual((real.measured, real.screening), (2, 20))
        self.assertEqual((real.least, real.most, real.segment), (200, 500, 40))
        sealed = self.run_.plan
        for change in (
            {"screening": (715,)},
            {"screening": (715, 715)},
            {"screening": (715, 718, 718)},
            {"screening": (715, True)},
            {"screening": (715, 719)},
            {"measured": (719, 797)},
        ):
            with self.subTest(change=change), self.assertRaises(ts.RoundStop):
                replace(sealed, **change)
        for change in ({"screening": (715, 100)}, {"measured": (301,)}):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ts.RoundStop, "a seed of the rounds"),
            ):
                replace(self.screened, plan=replace(sealed, **change))
        # The rounds were timed with a seed that this plan does not name itself.
        other = replace(sealed, measured=(797,))
        with self.assertRaisesRegex(ts.RoundStop, "a seed of the rounds"):
            replace(self.screened, plan=replace(other, screening=(715, MEASURED[0])))
        main = ts.MainPlan("a", "b", (704, 723, MEASURED[0]))
        with self.assertRaisesRegex(ts.RoundStop, "used before"):
            replace(self.screened, plan=other, main=main)
        whole = replace(sealed, sizes=real, measured=(1, 2), screening=(*range(3, 23),))
        run = replace(self.screened, plan=whole)
        main = ts.MainPlan("a", "b", tuple(range(1000, 1252)))
        games = ts.games_of(replace(run, main=main))
        sizes = [len(seeds) for name, seeds in games.items() if name[:4] == "main"]
        self.assertEqual(sizes, [40] * 6 + [12])
        self.assertEqual(
            sum(
                len(ts.expected(replace(run, main=main), n)) - 1
                for n in games
                if n[:4] == "main"
            ),
            252 * 12,
        )

    # -- the opponent and the model ----------------------------------------------------

    def test_the_opponent_is_the_parent(self):
        other = {**small.STABLE, "policy_identity": "other"}
        with self.assertRaisesRegex(ts.RoundStop, "not the parent"):
            replace(self.run_, plan=replace(self.run_.plan, stable=other))
        spec = ts._spec(self.run_, "main-1", 704)
        seat = tg.Seat(tp.Models(FILES, MODEL), small.STABLE, compare=True)
        given = {"wheel_path": "x", "check": lambda: None}
        with world():
            tg.Player(ts.StableGames, spec, seat, **given)
            with self.assertRaisesRegex(tg.GameStop, "the parent is compared"):
                tg.Player(ts.StableGames, spec, replace(seat, compare=False), **given)
        changed = replace(spec, stable=small.canonical_line(CANDIDATE.to_document()))
        with self.assertRaisesRegex(tg.GameStop, "opponent is not"):
            tg.Player(ts.StableGames, changed, seat, **given)

    def test_the_comparison_needs_finished_rounds_with_this_model(self):
        for name, at in {
            "another model": lambda r: the_rounds(r, model=digests(model_files(1))),
            "not finished": lambda r: the_rounds(r, following="round-2-front"),
            "other": lambda r: replace(the_rounds(r), after="0" * 64),
        }.items():
            run = copied(self.at_first, "rounds")
            one = begin(run)
            with (
                self.subTest(name=name),
                mock.patch.object(rounds, "state", at),
                mock.patch.object(rounds, "_pool", side_effect=AssertionError),
                self.assertRaisesRegex(ts.RoundStop, "did not end with this model"),
            ):
                ts.perform(run, one)
        run = copied(self.run_, "changed-rounds")
        path = run.root / "round-1-back" / "confirmed.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ts.RoundStop, "other rounds"):
            ts.state(run)

    # -- a stopped attempt, and records that were changed --------------------------------

    def test_a_retry_repeats_what_was_there(self):
        run = self.run_
        attempts = [a for a in store.journal(run.root) if a.segment == "screening"]
        self.assertEqual([a.first for a in attempts], [True, False])
        keys = ts.expected(run, "screening")
        old, new = (
            store.inspect(a.folder(run.root), rounds.canonical, keys) for a in attempts
        )
        self.assertGreaterEqual(len(old.counted), 4)
        self.assertEqual(old.counted.items() - new.counted.items(), set())
        found = json.loads((run.root / "screening" / "confirmed.json").read_bytes())
        self.assertEqual(found["compared"], len(old.every()))

    def test_a_retry_does_not_start_after_a_changed_attempt(self):
        name = f"game-{SCREENING[1]}-0-1"

        def another_run(folder):
            document = json.loads((folder / "results" / name).read_bytes())
            document["run"]["run_id"] = "0" * 32
            for kind in ("results", "receipts"):
                (folder / kind / name).unlink()
            data = small.canonical_line(document).encode()
            store.save(folder, name, data, rounds.canonical)

        def no_game(folder):
            for kind in ("results", "receipts"):
                (folder / kind / name).unlink()

        for change in (another_run, no_game):
            run = copied(self.before_retry, "tampered")
            change(self.stopped.folder(run.root))
            one = begin(run)
            with (
                self.subTest(change=change.__name__),
                mock.patch.object(ts, "_games", side_effect=AssertionError("started")),
                self.assertRaises((store.Broken, TeacherStop, ts.RoundStop)),
            ):
                ts.perform(run, one)

    def test_a_changed_record_is_found_before_the_next_segment(self):
        run = copied(self.half_way, "changed")
        one = rounds._last(run, "main-1")
        path = one.folder(run.root) / "results" / f"game-{MAIN[0]}-0-1"
        path.write_bytes(path.read_bytes().replace(b'"placement":0', b'"placement":1'))
        with self.assertRaises(store.Broken):
            ts.state(run)

    def test_the_measured_hanchans_come_out_twice_the_same(self):
        run, asked = copied(self.at_first, "twice"), []

        def compared(_run, _one, names):
            asked.extend(names)

        here = rounds._Here(begin(run), {}, (MODEL,), FILES)
        with (
            mock.patch.object(rounds, "state", the_rounds),
            mock.patch.object(rounds, "_pool", return_value=[1.0, 2.0]) as pool,
            mock.patch.object(rounds, "_same_twice", compared),
        ):
            clock = rounds._Clock()
            ts._games(run, here, clock)
        self.assertEqual(clock.seconds["slowest_block"], 2.0)
        self.assertEqual(
            [job[1:] for job in pool.call_args[0][2]], [(719, 1), (719, 2)]
        )
        self.assertEqual(
            asked, [(k, 719, p) for k in ("game", "logs") for p in range(6)]
        )

    def test_a_verdict_that_does_not_follow_is_refused(self):
        run, read = self.run_, rounds._read
        one = rounds._last(run, ts.MAIN_VERDICT)

        def judged(change):
            document = json.loads(read(run, one, "verdict"))
            change(document)
            data = json.dumps(document, sort_keys=True).encode()
            with mock.patch.object(ts, "_read", lambda *_: data):
                return ts._judged(run, one)

        judged(lambda d: None)
        for name, change in {
            "verdict": lambda d: d["judged"].update(verdict="other"),
            "a difference": lambda d: d["differences_internal"].__setitem__(0, 10**6),
            "a block less": lambda d: (
                d["differences_internal"].pop(),
                d.update(judged=tv.main(d["differences_internal"])),
            ),
            "segment": lambda d: d.update(segment="screening-verdict"),
            "a field": lambda d: d.update(more=1),
        }.items():
            with self.subTest(name=name), self.assertRaises(ts.RoundStop):
                judged(change)

    def test_logs_that_lost_a_decision_are_missed(self):
        summary = {"choices": {"A": {"decisions": 5}}}
        counts = [ts.Counter(decisions=4)]
        with (
            mock.patch.object(rounds, "_pool", return_value=counts),
            self.assertRaisesRegex(ts.RoundStop, "another number of decisions"),
        ):
            ts._diagnostics(self.run_, summary, [])


if __name__ == "__main__":
    unittest.main()
