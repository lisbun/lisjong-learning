"""T1 stage C: the rounds of asking again from end to end, with invented games.

One small stage goes through the measuring, M0 again, round 1, a stopped and repeated
second round, and both ends of round 2. It needs the engine of stage A and the tests of
lisjong-arena. No ledger seed, log, real model or real teacher.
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
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from unittest import mock

from lisjong_arena.miai_teacher import block, own_games
from lisjong_arena.miai_teacher.errors import TeacherStop
from lisjong_arena.miai_teacher.log_answers import analyzing
from lisjong_arena.miai_teacher.own_seat import teacher_script

from scripts import t1c_limits as limits
from scripts import t1c_plan as plan
from scripts import t1c_policy as tp
from scripts import t1c_rounds as rounds
from scripts import t1c_store as store
from scripts import t1c_teach as tt
from scripts import test_t1c_teach as small
from scripts.test_t1c_policy import FULL_WALL, STAGE_A, SyntheticMatch, random_wall

BOT = small.own_test.BOT
SIZES = rounds.Sizes(
    seeds=2,
    measured=1,
    asked_twice=3,
    widths={"turn": 8, "response": 8},
    epochs={"turn": 2, "response": 2},
)
# Numbers of invented walls whose hanchans are short.
MEASURED, ROUNDS = (922,), ((918, 912), (911, 907), (930, 931))


def _match(seed, rules):
    rng = random.Random(f"t1c rounds {seed}")
    walls = (random_wall(rng, "calls", live=FULL_WALL) for _ in itertools.count())
    return SyntheticMatch(walls, seed=seed, rules=rules)


@contextlib.contextmanager
def _teacher(_run, _seat, record):
    yield small.FakeTeacher(teacher_script(record))


@contextlib.contextmanager
def world():
    """The invented walls and teacher, in whichever process this is entered."""
    environment = small.own_test.ENVIRONMENT
    with (
        mock.patch.multiple(
            block,
            SandboxedBot=small.own_test.InProcessBot,
            measure_environment=lambda _path: environment,
        ),
        mock.patch.multiple(own_games, MatchState=_match, own_scope=lambda: "x.scope"),
        mock.patch.multiple(rounds, _teacher=_teacher, teacher_units=lambda: []),
    ):
        yield


def _stopping(seed, rules):
    _stopping.made += seed == ROUNDS[1][1]
    if _stopping.made == 3:
        raise OSError("the computer went away")
    return _match(seed, rules)


_stopping.made = 0


@contextlib.contextmanager
def stopping_world():
    """The third hanchan of the second seed never starts."""
    with world(), mock.patch.object(own_games, "MatchState", _stopping):
        yield


@contextlib.contextmanager
def silent_world():
    """The teacher leaves out a riichi."""

    def without(_step, found):
        return [a for a in found if a["type"] != "reach_dahai"]

    @contextlib.contextmanager
    def teacher(_run, _seat, record):
        yield small.FakeTeacher(teacher_script(record), order=without)

    with world(), mock.patch.object(rounds, "_teacher", teacher):
        yield


def begin(run: rounds.Run) -> store.Attempt:
    at = rounds.state(run)
    return store.begin(
        run.root,
        at.next,
        **rounds.identity(run, at),
        used_seconds=0,
        stored_bytes=0,
        started=time.time(),
        boot="synthetic",
    )


def go(run: rounds.Run) -> dict:
    """With the last word of a launcher that counts 1,000 seconds for everything."""
    one = begin(run)
    said = rounds.perform(run, one)
    time_ = one.started + 1_000
    limits.start(run.root, limits.Start(one.number, one.digest, 0, 9, 5, "c", {}))
    limits.end(run.root, limits.End(one.number, one.digest, time_, 1_000, 0))
    return said


def _slow(_run, number: int, seconds: float) -> int:
    time.sleep(seconds)
    return number


def _fails(_run, wait: bool) -> None:
    if not wait:
        raise OSError("one of them stops")
    until = time.monotonic() + 60
    while time.monotonic() < until:
        rounds._check()
        time.sleep(0.01)


def synthetic(folder: Path) -> rounds.Run:
    """The data of stage B and M0, both small, and the plan that names them."""
    placement = 2
    spec, game, logs = small.play_own("calls", placement, 0)
    items = []
    for record, log in small.tg.read_own(game, logs, spec, placement, small.RUN):
        found = small.answers(small.ask(record), record)
        items += tt.joined((1, 0, placement), record, log, found)[2]
    base = small.write_base(folder / "b", items)
    (folder / "m0").mkdir()
    m0 = {}
    for head in tp.HEADS:
        sizes = {"width": SIZES.widths[head], "epochs": SIZES.epochs[head]}
        data = tt.relearn(base, head, **sizes)
        (folder / "m0" / f"{head}.bin").write_bytes(data)
        m0[head] = sha256(data).hexdigest()
    sealed = rounds.Plan(
        measured=MEASURED,
        rounds=ROUNDS,
        m0=m0,
        stage_b=base.files,
        stable=small.STABLE,
        teacher=rounds._digest(analyzing(BOT).to_document()),
        arena_revision=small.own_test.ARENA_REVISION,
        environment=small.canonical_line(small.own_test.ENVIRONMENT),
        sizes=SIZES,
    )
    (folder / "root" / "journal").mkdir(parents=True)
    return rounds.Run(
        plan=sealed,
        root=folder / "root",
        work=folder / "work",
        m0=folder / "m0",
        stage_b=folder / "b",
        bot=BOT,
        wheel_path="unused",
        around=world,
    )


def copied(run: rounds.Run, name: str) -> rounds.Run:
    to = run.root.parent / name
    shutil.copytree(run.root, to / "root")
    return replace(run, root=to / "root", work=to / "work")


@unittest.skipUnless(STAGE_A, "the engine of stage A is needed")
class RoundsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.run_ = run = synthetic(Path(temporary.name))
        cls.said = [go(run) for _ in range(4)]  # up to the end of round 1
        cls.first = rounds.state(run)
        cls.stopped = begin(run)
        try:
            rounds.perform(replace(run, around=stopping_world), cls.stopped)
        except OSError as error:
            cls.error = error
        cls.before_retry = copied(run, "before-retry")
        cls.said.append(go(run))
        cls.before_back = copied(run, "before-back")
        cls.ends = {}
        for update in (True, False):
            end = copied(run, f"update-{update}")
            with mock.patch.object(plan, "better", lambda *_, u=update: u):
                said = go(end)
                cls.ends[update] = (end, said, rounds.state(end))

    # -- the way through ---------------------------------------------------------------

    def test_the_order_of_the_segments(self):
        names = [said["segment"] for said in self.said]
        self.assertEqual(
            names,
            [
                *("measure", "repeat-m0", "round-1-front", "round-1-back"),
                "round-2-front",
            ],
        )
        self.assertEqual(self.first.next, "round-2-front")
        self.assertEqual(rounds.state(self.run_).next, "round-2-back")
        self.assertEqual(self.said[0]["counts"], {"hanchans": 12, "asked": 12})
        self.assertEqual(self.said[2]["counts"], {"hanchans": 12, "asked": 27})
        self.assertGreaterEqual(
            set(self.said[2]["seconds"]), {"games", "asking", "sets", "slowest_block"}
        )
        for said in self.said:  # nothing that was found out is shown
            self.assertLessEqual(set(said), {"counts", "seconds", "segment"})
            self.assertLessEqual(set(said["counts"]), {"hanchans", "asked", "compared"})

    def _verdict(self, run, number):
        one = rounds._last(run, rounds.back(number))
        return json.loads(rounds._read(run, one, "verdict"))

    def test_round_one_always_learns(self):
        verdict = self._verdict(self.run_, 1)
        self.assertEqual((verdict["update"], verdict["old"]), (True, None))
        self.assertIsNone(verdict["agreed"])
        self.assertEqual(verdict["new"], self.run_.plan.m0)
        self.assertEqual(self.first.models[0], self.run_.plan.m0)
        self.assertEqual(len(self.first.models), 2)
        self.assertEqual(verdict["added"], len(self.first.learned.added))
        self.assertEqual({k.round for k in self.first.learned.added}, {1})

    def test_the_rest_is_estimated_from_these_records(self):
        """`t1c_limits` finds in the real results what its own tests make up."""
        self.said_ = {said["segment"]: said for said in self.said}
        measured, again = self.said_["measure"], self.said_["repeat-m0"]
        found = limits._measured(self.run_.root)
        seconds, sets = measured["seconds"], self._sets("measure")
        self.assertEqual(found.block, seconds["slowest_block"])
        self.assertEqual(found.ask, seconds["asking"] / 12)
        self.assertEqual(found.decisions["turn"], Fraction(sets["counts"]["turn"], 12))
        steps = ("games", "asking", "sets")
        self.assertAlmostEqual(
            found.fixed_front, 1_000 - sum(seconds[s] for s in steps)
        )
        fits = {h: again["seconds"][f"fit_{h}"] for h in tp.HEADS}
        for head, taken in fits.items():
            count = plan.BASE[head] * plan.EPOCHS[head]
            self.assertAlmostEqual(found.unit[head], taken / count)
        compared = again["counts"]["compared"]
        self.assertEqual(found.compare, again["seconds"]["compare"] / compared)
        for update, (run, said, _) in self.ends.items():
            with self.subTest(update=update):
                one, two = limits._rounds(run.root)
                counts = [self._sets(f"round-{n}-front")["counts"] for n in (1, 2)]
                for found, count in zip((one, two), counts, strict=True):
                    added = {h: count.get(h, 0) for h in plan.EPOCHS}
                    self.assertEqual((found.front_seconds, found.added), (1_000, added))
                self.assertEqual((one.back.compared, one.back.updated), (0, True))
                self.assertIs(two.back.updated, update)
                self.assertEqual(two.back.compared, said["counts"]["compared"])
                booked = [v for k, v in said["seconds"].items() if k != "earlier"]
                self.assertAlmostEqual(two.back.fixed, 1_000 - sum(booked))
                if update:
                    trained = {
                        h: plan.BASE[h] + sum(c.get(h, 0) for c in counts)
                        for h in plan.EPOCHS
                    }
                    self.assertEqual(two.back.trained, trained)
                    left = limits.left(run.root, "round-3-front", 1.0)
                    self.assertEqual((len(left), left[0]), (2, 1_000))
                else:
                    with self.assertRaises(limits.LimitStop):
                        limits.left(run.root, "round-3-front", 1.0)

    def _sets(self, segment: str) -> dict:
        run = self.ends[True][0]
        return json.loads(rounds._read(run, rounds._last(run, segment), "sets"))

    def test_an_update_learns_from_every_round(self):
        run, said, at = self.ends[True]
        verdict = self._verdict(run, 2)
        self.assertEqual((verdict["new"], verdict["old"]), at.models[1::-1])
        self.assertEqual(at.next, "round-3-front")
        self.assertEqual((len(at.models), at.updated), (3, (1, 2)))
        self.assertGreater(at.learned.added, self.first.learned.added)
        self.assertEqual(said["counts"]["compared"], verdict["added"])
        # The data is stage B, round 1, round 2, each in the order of the plan.
        base = rounds._base(run)
        parts = []
        for number in (1, 2):
            one = rounds._last(run, rounds.front(number))
            for seed in ROUNDS[number - 1]:
                for placement in range(6):
                    for seat in rounds.own_seats(placement):
                        name = f"lesson-{seed}-{placement}-{seat}"
                        parts.append(one.folder(run.root) / "results" / name)
        self.assertEqual(len(parts), 48)
        with tempfile.TemporaryDirectory() as folder:
            made = [p.read_bytes() for p in parts]
            whole = tt.with_lessons(base, made, Path(folder) / "whole")
            self.assertEqual(whole.digest, at.learned.data)
            turned = tt.with_lessons(base, made[::-1], Path(folder) / "turned")
            self.assertNotEqual(turned.digest, at.learned.data)
            for head in tp.HEADS:
                again = tt.relearn(whole, head, width=8, epochs=2)
                digest = sha256(again).hexdigest()
                self.assertEqual(digest, at.models[2][head])

    def test_no_update_is_a_normal_end(self):
        run, _, at = self.ends[False]
        verdict = self._verdict(run, 2)
        self.assertEqual((verdict["update"], verdict["added"]), (False, 0))
        self.assertIsNone(at.next)
        self.assertEqual(at.models, self.first.models)
        self.assertEqual(at.learned, self.first.learned)
        self.assertEqual(verdict["models"], self.first.models[1])
        # What the comparison with Stable is bound to.
        self.assertEqual(rounds.confirmations(run), at.after)
        other = copied(run, "without-one")
        (other.root / "measure" / "confirmed.json").unlink()
        self.assertNotEqual(rounds.confirmations(other), at.after)
        with self.assertRaises(ValueError):
            store.begin(
                run.root,
                "",
                inputs="x",
                plan="x",
                used_seconds=0,
                stored_bytes=0,
                started=0,
                boot="x",
            )
        # The same rows in both ends: only the rule differed.
        rows = [
            rounds._read(r, rounds._last(r, "round-2-back"), "comparison")
            for r, _, _ in self.ends.values()
        ]
        self.assertEqual(*rows)

    def test_the_second_round_plays_with_the_new_model(self):
        run, m1 = self.run_, self.first.models[1]
        one = rounds._last(run, "round-2-front")
        self.assertEqual(len(rounds._pairs(run, one, m1, ROUNDS[1][0], 0)), 2)
        with self.assertRaises(TeacherStop):
            rounds._pairs(run, one, run.plan.m0, ROUNDS[1][0], 0)

    # -- a stopped attempt -------------------------------------------------------------

    def test_a_retry_repeats_what_was_there(self):
        self.assertIn("went away", str(self.error))
        run = self.run_
        attempts = [a for a in store.journal(run.root) if a.segment == "round-2-front"]
        self.assertEqual([a.first for a in attempts], [True, False])
        keys = rounds.expected(run, "round-2-front")
        old, new = (
            store.inspect(a.folder(run.root), rounds.canonical, keys) for a in attempts
        )
        self.assertGreaterEqual(len(old.counted), 4)
        self.assertLess(len(old.counted), 24)
        self.assertEqual(old.counted.items() - new.counted.items(), set())
        path = run.root / "round-2-front" / "confirmed.json"
        found = json.loads(path.read_bytes())
        self.assertEqual(found["compared"], len(old.every()))
        # The games carry the run of their own attempt.
        key = min(old.counted)
        self.assertNotEqual(
            *((a.folder(run.root) / "results" / key).read_bytes() for a in attempts)
        )

    def _retry(self, change) -> None:
        run = copied(self.before_retry, f"tampered-{self.id()}-{time.monotonic_ns()}")
        change(self.stopped.folder(run.root))
        one = begin(run)
        with (
            mock.patch.object(rounds, "_front", side_effect=AssertionError("started")),
            self.assertRaises(
                (store.Broken, TeacherStop, rounds.RoundStop, small.tg.GameStop)
            ),
        ):
            rounds.perform(run, one)

    def test_a_retry_does_not_start_after_a_changed_attempt(self):
        def receipted(folder, key, data):
            """The same as if the attempt itself had written it."""
            for name in ("results", "receipts"):
                (folder / name / key).unlink()
            store.save(folder, key, data, rounds.canonical)

        def another_run(folder):
            path = folder / "results" / f"game-{ROUNDS[1][1]}-0-1"
            document = json.loads(path.read_bytes())
            document["run"]["run_id"] = "0" * 32
            data = small.canonical_line(document).encode()
            receipted(folder, path.name, data)

        def another_hanchan(folder):
            data = (folder / "results" / f"logs-{ROUNDS[1][1]}-1-1").read_bytes()
            receipted(folder, f"logs-{ROUNDS[1][1]}-0-1", data)

        def logs_only(folder):
            for name in ("results", "receipts"):
                (folder / name / f"game-{ROUNDS[1][1]}-0-1").unlink()

        def cut(folder):
            path = folder / "results" / f"game-{ROUNDS[1][1]}-0-1"
            path.write_bytes(path.read_bytes()[:-2])

        for change in (another_run, another_hanchan, logs_only, cut):
            with self.subTest(change=change.__name__):
                self._retry(change)

    def test_another_result_in_the_retry_stops_at_once(self):
        here = rounds._Here(self.stopped, {"sets": "0" * 64}, (), {})
        with tempfile.TemporaryDirectory() as folder:
            run = replace(self.run_, root=Path(folder))
            path = self.stopped.folder(run.root)
            for name in ("results", "receipts"):
                (path / name).mkdir(parents=True)
            data = json.dumps({"schema": rounds.SETS}).encode()
            with self.assertRaisesRegex(store.Broken, "differs from an earlier"):
                here.save(run, "sets", data)

    # -- what may start ----------------------------------------------------------------

    def test_only_the_next_segment_of_the_plan_starts(self):
        at = rounds.state(self.before_back)
        good = rounds.identity(self.before_back, at)
        more = {"used_seconds": 0, "stored_bytes": 0, "started": 0, "boot": "x"}
        for number, (segment, given) in enumerate(
            (
                ("round-3-front", good),
                ("round-2-back", {**good, "plan": "0" * 64}),
                ("round-2-back", {**good, "inputs": "0" * 64}),
            )
        ):
            with self.subTest(number=number):
                run = copied(self.before_back, f"start-{number}")
                one = store.begin(run.root, segment, **given, **more)
                with self.assertRaises(rounds.RoundStop):
                    rounds.perform(run, one)
                self.assertFalse(run.work.exists())
        # The right segment and inputs, but another attempt was recorded after it.
        run = copied(self.before_retry, "start-old")
        begin(run)
        with self.assertRaisesRegex(rounds.RoundStop, "not the attempt"):
            rounds.perform(run, self.stopped)
        with self.assertRaises(rounds.RoundStop):  # an attempt of before
            rounds.perform(self.before_back, self.stopped)

    def _until(self, count: int) -> rounds.Run:
        """The same stage right after so many segments were confirmed."""
        run = copied(self.run_, f"until-{count}-{time.monotonic_ns()}")
        names = [said["segment"] for said in self.said]
        kept = [a for a in store.journal(run.root) if a.segment in names[:count]]
        for path in (run.root / "journal").iterdir():
            if int(path.stem) > len(kept):
                path.unlink()
        for name in names[count:]:
            shutil.rmtree(run.root / name)
        return run

    def _other_plans(self, run) -> list[rounds.Run]:
        sealed, sizes = run.plan, run.plan.sizes
        return [
            replace(run, plan=replace(sealed, **change))
            for change in (
                {"rounds": (*ROUNDS[:2], (930, 932))},  # not used by any result yet
                {"sizes": replace(sizes, epochs={"turn": 2, "response": 3})},
            )
        ]

    def test_no_result_of_another_plan_is_taken_over(self):
        names = [said["segment"] for said in self.said]
        for count in range(1, len(names) + 1):
            run = self._until(count)
            with self.subTest(count=count):
                following = [*names, "round-2-back"][count]
                self.assertEqual(rounds.state(run).next, following)
                one = begin(run)  # the same plan goes on, also in a retry
                self.assertTrue(one.first)
                self.assertFalse(begin(run).first)
                self.assertEqual(rounds.state(run).next, following)
                for other in self._other_plans(run):
                    with self.assertRaisesRegex(rounds.RoundStop, "something else"):
                        rounds.state(other)
                    with self.assertRaisesRegex(rounds.RoundStop, "something else"):
                        rounds.perform(other, one)
        # Also when nothing follows any more.
        run, _, at = self.ends[False]
        self.assertIsNone(at.next)
        with mock.patch.object(plan, "better", lambda *_: False):
            self.assertIsNone(rounds.state(run).next)
            for other in self._other_plans(run):
                with self.assertRaisesRegex(rounds.RoundStop, "something else"):
                    rounds.state(other)

    def test_no_result_of_other_inputs_is_taken_over(self):
        for count in range(1, 5):
            run = self._until(count)
            one = store.journal(run.root)[-1]
            path = run.root / "journal" / f"{one.number:06d}.json"
            value = {**json.loads(path.read_bytes()), "inputs": "0" * 64}
            path.write_bytes(json.dumps(value).encode())
            changed = store.journal(run.root)[-1]
            path = run.root / one.segment / "confirmed.json"
            said = {**json.loads(path.read_bytes()), "attempt_digest": changed.digest}
            path.write_bytes(json.dumps(said).encode())
            with self.subTest(count=count):
                # The store alone finds nothing wrong with it.
                self.assertEqual(rounds._confirmed(run, one.segment), changed)
                with self.assertRaisesRegex(rounds.RoundStop, "something else"):
                    rounds.state(run)

    def test_the_plan_names_every_seed_once(self):
        sealed = self.run_.plan
        for change in (
            {"measured": (918,)},
            {"measured": ()},
            {"rounds": ROUNDS[:2]},
            {"rounds": (*ROUNDS[:2], (930,))},
            {"rounds": (*ROUNDS[:2], (930, 930))},
            {"rounds": (*ROUNDS[:2], (930, 911))},
            {"rounds": (*ROUNDS[:2], (930, -1))},
            {"rounds": (*ROUNDS[:2], (930, True))},
        ):
            with self.subTest(change=change), self.assertRaises(rounds.RoundStop):
                replace(sealed, **change)
        self.assertEqual(replace(sealed).digest, sealed.digest)
        self.assertNotEqual(replace(sealed, measured=(901,)).digest, sealed.digest)
        with self.assertRaisesRegex(rounds.RoundStop, "another teacher"):
            replace(self.run_, plan=replace(sealed, teacher="0" * 64))

    def test_the_numbers_of_the_ticket(self):
        real = rounds.Sizes()
        given = {"measured": (1, 2), "sizes": real}
        seeds = tuple(tuple(range(100 * n, 100 * n + 34)) for n in (1, 2, 3))
        run = replace(self.run_, plan=replace(self.run_.plan, rounds=seeds, **given))
        found = rounds.expected(run, "round-1-front")
        kinds = {
            k: sum(f.startswith(f"{k}-") for f in found)
            for k in ("game", "logs", "answers", "lesson")
        }
        self.assertEqual(
            kinds, {"game": 204, "logs": 204, "answers": 428, "lesson": 408}
        )
        found = rounds.expected(run, "measure")
        self.assertEqual(sum(f.startswith("game-") for f in found), 24)
        self.assertEqual(sum(f.startswith("answers-") for f in found), 24)
        self.assertEqual((real.widths, real.epochs), (tt.WIDTHS, plan.EPOCHS))
        self.assertEqual(real.workers, 4)

    # -- the sets and the models -------------------------------------------------------

    def test_a_seat_that_is_nowhere_is_missed(self):
        run, one = self.run_, rounds._last(self.run_, "round-1-front")
        here = rounds._Here(one, {}, self.first.models[:1], {})
        rows = [
            [((s, p, n), [], [], [], {}) for n in rounds.own_seats(p)]
            for s in ROUNDS[0]
            for p in range(6)
        ]
        for change in (rows[1:], [rows[0][:1], *rows[1:]], rows[::-1]):
            with (
                mock.patch.object(rounds, "_pool", return_value=change),
                self.assertRaisesRegex(rounds.RoundStop, "not the seats"),
            ):
                rounds._sets(run, here, 1, ROUNDS[0], 3)
        with (
            mock.patch.object(rounds, "_pool", return_value=rows),
            self.assertRaisesRegex(plan.PlanStop, "nothing to learn"),
        ):
            rounds._sets(run, here, 1, ROUNDS[0], 3)

    def test_the_models_cannot_be_exchanged(self):
        run, at = self.before_back, rounds.state(self.before_back)
        one = rounds._last(run, "round-2-front")
        new, old = at.models[1], at.models[0]
        files = [rounds._files_of(run, d, at) for d in (new, old)]
        where = (run, one, 2, ROUNDS[1][0], 0)
        with world():
            rows = rounds._compare(*where, (new, old), files)
            self.assertGreater(len(rows), 20)
            for digests, given in (
                ((new, old), files[::-1]),
                ((new, old), [files[0]] * 2),  # it would show no improvement at all
            ):
                with self.assertRaisesRegex(tp.PolicyStop, "another model"):
                    rounds._compare(*where, digests, given)
            with self.assertRaises(TeacherStop):  # the old one did not play
                rounds._compare(*where, (old, new), files[::-1])

    def _changed(self, change):
        """`_read` with the results of an attempt changed by `change(key, data)`."""
        read = rounds._read
        return mock.patch.object(
            rounds, "_read", lambda r, o, key: change(key, read(r, o, key))
        )

    def test_a_front_that_does_not_hold_together_is_refused(self):
        run, one = self.run_, rounds._last(self.run_, "round-1-front")
        folder = one.folder(run.root) / "results"
        found = {
            p.name: tt.read_lesson(p.read_bytes()) for p in folder.glob("lesson-*")
        }
        some = sorted(name for name, f in found.items() if f.keys["turn"])[:2]
        turned = dict(zip(some, some[::-1], strict=True))

        def exchanged(key, data):  # the same keys in all, of other seats
            return (folder / turned.get(key, key)).read_bytes()

        def sets(**change):
            def changed(key, data):
                if key != "sets":
                    return data
                return json.dumps({**json.loads(data), **change}).encode()

            return changed

        self.assertTrue(rounds._candidates(run, 1, one))
        for change, message in (
            (exchanged, "of another seat"),
            (sets(keys="0" * 64), "not those that were compared"),
            (sets(round=2), "not those that were compared"),
        ):
            with (
                self.subTest(message=message),
                self._changed(change),
                self.assertRaisesRegex(rounds.RoundStop, message),
            ):
                rounds._candidates(run, 1, one)

    def test_nothing_follows_another_m0(self):
        m1 = self.first.models[1]
        for change in ({"models": m1}, {"data": "0" * 64}):

            def changed(key, data, change=change):
                return json.dumps({**json.loads(data), **change}).encode()

            with (
                self.subTest(change=change),
                self._changed(changed),
                self.assertRaisesRegex(rounds.RoundStop, "M0 was not repeated"),
            ):
                rounds.state(self.run_)

    def test_a_verdict_that_does_not_follow_is_refused(self):
        run, _, at = self.ends[True]
        one = rounds._last(run, "round-2-back")
        read = rounds._read
        front = rounds._last(run, "round-2-front")
        candidates = rounds._candidates(run, 2, front)
        good = (candidates, list(self.first.models), self.first.learned)

        def judged(change, kind="verdict"):
            def changed(run_, one_, key):
                data = read(run_, one_, key)
                if key != kind:
                    return data
                document = json.loads(data)
                change(document)
                return json.dumps(document, sort_keys=True).encode()

            with (
                mock.patch.object(rounds, "_read", changed),
                mock.patch.object(plan, "better", lambda *_: True),
            ):
                return rounds._judged(run, 2, one, *good)

        self.assertEqual(judged(lambda d: None)[0], at.learned)
        m0, m1 = self.first.models
        for name, change in {
            "old is new": lambda d: d.update(old=m1),
            "exchanged": lambda d: d.update(old=m1, new=m0),
            "new is old": lambda d: d.update(new=m0),
            "another round": lambda d: d.update(round=1),
            "no update": lambda d: d.update(update=False),
            "agreed": lambda d: d["agreed"].reverse() or d["agreed"].append(0),
            "added": lambda d: d.update(added=d["added"] - 1),
            "keys": lambda d: d.update(keys="0" * 64),
            "models": lambda d: d.update(models=m1),
            "a field": lambda d: d.update(more=1),
        }.items():
            with self.subTest(name=name), self.assertRaises(rounds.RoundStop):
                judged(change)
        for name, change in {
            "a lost row": lambda d: d["rows"].pop(),
            "a row twice": lambda d: d["rows"].append(d["rows"][0]),
            "no rows": lambda d: d.update(rows=None),
        }.items():
            with self.subTest(name=name), self.assertRaises(plan.PlanStop):
                judged(change, "comparison")
        with self.assertRaises(rounds.RoundStop):
            judged(lambda d: d.update(round=3), "comparison")
        same = {"data": self.first.learned.data}
        with self.assertRaises(plan.PlanStop):
            judged(lambda d: d.update(same))

    def test_a_changed_lesson_is_found_before_it_is_learned(self):
        run = copied(self.before_back, "lesson")
        one = rounds._last(run, "round-2-front")
        name = f"lesson-{ROUNDS[1][0]}-0-{rounds.own_seats(0)[0]}"
        path = one.folder(run.root) / "results" / name
        data = bytearray(path.read_bytes())
        data[-200] ^= 1
        path.write_bytes(bytes(data))
        with self.assertRaises(rounds.RoundStop):
            rounds._read(run, one, name)
        with self.assertRaises(store.Broken):
            rounds.state(run)

    def test_the_saved_lesson_is_made_again(self):
        run, at = self.before_back, rounds.state(self.before_back)
        one = rounds._last(run, "round-2-front")
        digests = at.models[1::-1]
        files = [rounds._files_of(run, d, at) for d in digests]
        lesson = tt.lesson
        with (
            world(),
            mock.patch.object(tt, "lesson", lambda i, n: lesson(i[1:], n)),
            self.assertRaisesRegex(rounds.RoundStop, "saved lesson"),
        ):
            rounds._compare(run, one, 2, ROUNDS[1][0], 0, digests, files)

    # -- the processes -----------------------------------------------------------------

    def test_the_order_is_that_of_the_jobs(self):
        run = replace(self.run_, around=contextlib.nullcontext)
        jobs = [(0, 1.0), (1, 0.5), (2, 0.0), (3, 0.2), (4, 0.0)]
        self.assertEqual(rounds._pool(run, _slow, jobs), [0, 1, 2, 3, 4])

    def test_the_first_failure_stops_the_others(self):
        run = replace(self.run_, around=contextlib.nullcontext)
        began = time.monotonic()
        with self.assertRaises((OSError, TeacherStop)):
            rounds._pool(run, _fails, [(True,), (True,), (False,), (True,)])
        self.assertLess(time.monotonic() - began, 40)

    def test_a_stopped_teacher_leaves_the_reason_outside_the_results(self):
        run = copied(self.run_, "silent")
        one = rounds._last(run, "round-1-front")
        rounds._work(run, one).mkdir(parents=True)
        here = rounds._Here(one, {}, self.first.models[:1], {})
        stopped = 0
        with silent_world():
            for seed, placement, seat in rounds._seats(ROUNDS[0]):
                try:
                    rounds._ask(run, here, seed, placement, seat, 2)
                except TeacherStop as error:
                    self.assertEqual(error.reason, "action_mismatch")
                    stopped = (seed, placement, seat)
                    break
                except FileExistsError:
                    continue
        self.assertTrue(stopped)
        name = "-".join(map(str, ("stop-answers", *stopped, 2)))
        note = json.loads((rounds._work(run, one) / f"{name}.json").read_bytes())
        self.assertEqual(note["reason"], "action_mismatch")
        self.assertIn("legal", note["context"])

    def test_the_canonical_form(self):
        self.assertEqual(rounds.canonical(_times(1.0)), rounds.canonical(_times(2.0)))
        self.assertNotEqual(
            rounds.canonical(_times(1.0)), rounds.canonical(_times(1.0, asked=2))
        )
        model = self.run_.m0 / "turn.bin"
        for data in (
            model.read_bytes()[:-4],
            b'{"schema": "other"}',
            b"[]",
            b"",
            b"\x00\n\x00",
        ):
            with self.subTest(data=data[:20]), self.assertRaises(ValueError):
                rounds.canonical(data)


def _times(seconds: float, asked: int = 1) -> bytes:
    value = {"counts": {"asked": asked}, "seconds": {"games": seconds}}
    return json.dumps({**value, "schema": rounds.TIMES}).encode()


if __name__ == "__main__":
    unittest.main()
