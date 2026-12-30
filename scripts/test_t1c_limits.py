"""Stage C: the used time, and the rest of it from the records. Standard library only."""

import json
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest import mock

from scripts import t1c_limits as tl
from scripts import t1c_plan as plan
from scripts import t1c_store as store

HOUR = 3600.0
SEATS = 24
COUNTS = {"turn": 2_400, "response": 720}  # of the 24 measured seats
ADDED = {"turn": 40_000, "response": 12_000}  # of a round
JUDGEMENT = 9.0


def same(data: bytes) -> bytes:
    return data


def fits(counts: dict, unit: float) -> dict[str, float]:
    return {f"fit_{h}": counts[h] * plan.EPOCHS[h] * unit for h in plan.EPOCHS}


def started(one: store.Attempt, **change) -> tl.Start:
    given = {"prepared_seconds": 0.0, "allowed_seconds": 9.0, "windows_boot": 5.0}
    given |= {"attempt_digest": one.digest, "config": "c", "bindings": {"MAIN": {}}}
    return tl.Start(**{"attempt": one.number, **given, **change})


class Stage:
    """Records as the segments and the launcher leave them, with chosen times."""

    def __init__(self, root: Path) -> None:
        (root / "journal").mkdir(parents=True)
        self.root, self.now = root, 1_000_000.0

    def begin(
        self, segment: str, used: float | None = None, stored=0, prepared=0.0
    ) -> store.Attempt:
        """`prepared` is None: the record of the start is missing."""
        total = tl.used(self.root).total if used is None else used
        one = store.begin(
            self.root,
            segment,
            inputs="i",
            plan="p",
            used_seconds=total,
            stored_bytes=stored,
            started=self.now,
            boot="b",
        )
        if prepared is not None:
            tl.start(self.root, started(one, prepared_seconds=prepared))
        return one

    def results(self, one: store.Attempt, **documents) -> None:
        folder = one.folder(self.root)
        for key, value in documents.items():
            store.save(folder, key, json.dumps(value).encode(), same)
        store.confirm(self.root, one, same, list(documents))

    def end(self, one: store.Attempt, took: float, **more) -> tl.End:
        self.now += took
        given = {"elapsed": took, "stored_bytes": one.stored_bytes, **more}
        record = tl.End(one.number, one.digest, self.now, **given)
        tl.end(self.root, record)
        return record

    def failed(self, segment: str, took: float) -> None:
        """Stopped from outside, and judged."""
        one = self.begin(segment)
        self.end(one, took, reasons=("clock jump",))
        tl.judge(self.root, tl.Judged(one.number, one.digest, "sleep", took))

    def cut_off(self, segment: str, took: float) -> None:
        """Confirmed, but the power went before the last word of the launcher."""
        one = self.begin(segment)
        self.results(one, times={})
        cause = "power loss or restart"
        tl.judge(self.root, tl.Judged(one.number, one.digest, cause, took))
        self.now += took

    def done(self, segment: str, took: float, seconds, counts, **documents) -> None:
        one = self.begin(segment)
        times = {"counts": counts, "seconds": seconds}
        self.results(one, times=times, **documents)
        self.end(one, took)

    def measured(self) -> None:
        self.done(
            "measure",
            4_000.0,
            {"earlier": 0.0, "games": 1_100.0, "slowest_block": 900.0}
            | {"asking": 240.0, "sets": 48.0},
            {"hanchans": 24, "asked": SEATS},
            sets={"counts": COUNTS, "seats": [[0]] * SEATS},
        )
        seconds = {"compare": 31.2, **fits(plan.BASE, 0.001)}
        self.done("repeat-m0", sum(seconds.values()) + 7, seconds, {"compared": 3_120})

    def front(self, number: int, took: float, added=ADDED) -> None:
        sets = {"counts": added, "seats": [[0]] * plan.SEATS}
        self.done(f"round-{number}-front", took, {}, {}, sets=sets)

    def back(self, number: int, update: bool, trained: dict, unit: float) -> None:
        compared = 0 if number == 1 else sum(ADDED.values())
        seconds = fits(trained, unit) if update else {}
        if compared:
            seconds["compare"] = compared * 0.02
        took = sum(seconds.values()) + 11
        verdict = {"update": update}
        name = f"round-{number}-back"
        self.done(name, took, seconds, {"compared": compared}, verdict=verdict)

    def games(self, segment: str, blocks: int, slowest=500.0, games=None, fixed=60.0):
        games = plan.turns(blocks) * slowest if games is None else games
        seconds = {"games": games, "slowest_block": slowest}
        self.done(segment, games + fixed, seconds, {"hanchans": 6 * blocks})

    def verdict(self, segment: str, took: float, blocks: int | None) -> None:
        document = {"judged": {"next_blocks": blocks}}
        self.done(segment, took, {}, {}, verdict=document)

    def left(self, segment: str):
        return tl.left(self.root, segment, JUDGEMENT)

    def may(self, segment: str, **more) -> float:
        given = {"judgement": JUDGEMENT, "now": self.now, "stored": 0, "prepared": 0.0}
        given |= more
        return tl.may_start(self.root, segment, **given)


class Case(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top, self.count = Path(temporary.name), 0
        self.stage = self.new()

    def new(self) -> Stage:
        self.count += 1
        return Stage(self.top / str(self.count))

    def same(self, found, expected):
        self.assertEqual(len(found), len(expected))
        for one, other in zip(found, expected, strict=True):
            self.assertAlmostEqual(one, other, places=5)


class UsedTest(Case):
    def test_every_attempt_counts_in_its_part(self):
        stage = self.stage
        self.assertEqual(tl.used(stage.root).total, 0.0)
        stage.done("measure", 100.0, {}, {})
        one = stage.begin("repeat-m0", stored=50)
        stage.end(one, 30.0, reasons=("clock jump",), jump=(1.0, 40.0), stored_bytes=70)
        with self.assertRaises(tl.NotSettled):
            tl.used(stage.root)
        with self.assertRaises(tl.NotSettled):
            stage.may("repeat-m0", stored=70)
        tl.judge(stage.root, tl.Judged(one.number, one.digest, "sleep", 33.0))
        found = tl.used(stage.root)
        self.assertEqual(found.seconds, {"asking": 133.0, "stable": 0.0})
        self.assertEqual((found.total, found.stored_bytes), (133.0, 70))
        retry = stage.begin("repeat-m0", stored=70)
        stage.results(retry, times={})
        stage.end(retry, 5.0)
        stage.now += 1_000.0  # waiting is not used time
        stable = stage.begin("measure-stable", stored=70)
        stage.results(stable, times={})
        stage.end(stable, 8.0)
        found = tl.used(stage.root)
        self.assertEqual(found.seconds, {"asking": 138.0, "stable": 8.0})

    def test_the_larger_clock_counts(self):
        for elapsed, ticked, expected in (
            (90.0, 0.0, 100.0),  # the clock on the wall went on
            (120.0, 0.0, 120.0),
            (90.0, 130.0, 130.0),
        ):
            with self.subTest(elapsed=elapsed, ticked=ticked):
                stage = self.new()
                one = stage.begin("measure")
                ticks = store.Ticks(one.folder(stage.root))
                given = {"time": 1.0, "counted": 0, "last": None, "healthy": True}
                ticks.add(elapsed=ticked, **given)
                ticks.close()
                stage.results(one, times={})
                stage.end(one, 100.0, elapsed=elapsed)
                self.assertEqual(tl.used(stage.root).total, expected)

    def test_the_checks_before_the_attempt_count(self):
        """In the limits, and in what is fixed for each segment."""
        for prepared in (0.0, 40.0):
            stage = self.new()
            one = stage.begin("measure-stable", prepared=prepared)
            record = started(one, prepared_seconds=prepared)
            self.assertEqual(tl.read_start(stage.root, one), record)
            times = {"games": 60.0, "slowest_block": 30.0}
            stage.results(one, times={"counts": {"hanchans": 24}, "seconds": times})
            stage.end(one, 100.0)
            with self.subTest(prepared=prepared):
                self.assertEqual(tl.used(stage.root).total, 100.0 + prepared)
                played = tl._played(tl._needed(stage.root, "measure-stable"))
                self.assertEqual(played.fixed, 40.0 + prepared)
        for change in (
            {"prepared_seconds": -1.0},
            {"allowed_seconds": None},
            {"windows_boot": True},
            {"config": ""},
            {"bindings": []},
            {"attempt_digest": "0" * 64},
        ):
            stage = self.new()
            one = stage.begin("measure", prepared=None)
            with self.subTest(change=change), self.assertRaises(store.Broken):
                tl.start(stage.root, started(one, **change))

    def test_a_start_that_is_missing_is_not_zero_seconds(self):
        """28,700 seconds and 101 for the checks: too long, and it has to show."""
        for prepared, error in ((101.0, tl.LimitStop), (100.0, None)):
            stage = self.new()
            one = stage.begin("measure", prepared=prepared)
            stage.results(one, times={})
            stage.end(one, 28_700.0)
            with self.subTest(prepared=prepared):
                if error:
                    with self.assertRaises(error):
                        tl.within(stage.root)
                else:
                    tl.within(stage.root)
            (stage.root / "starts/000001.json").unlink()
            for ask in (tl.within, tl.used):
                with self.assertRaisesRegex(store.Broken, "no record of its start"):
                    ask(stage.root)
            with self.assertRaisesRegex(store.Broken, "no record of its start"):
                stage.may("repeat-m0")
        stage = self.new()
        one = stage.begin("measure", prepared=None)
        judged = tl.Judged(1, one.digest, "power loss or restart", 50.0)
        with self.assertRaisesRegex(store.Broken, "no record of its start"):
            tl.judge(stage.root, judged)

    def test_the_checks_of_now_have_to_fit_too(self):
        """55,800 seconds are used, and 25,390 are left: 30,468 with the spare."""
        used = mock.Mock(
            seconds={tl.ASKING: 0.0, tl.STABLE: 55_800.0}, stored_bytes=0, attempts=()
        )
        rest = [5_000.0, 20_390.0]
        with (
            mock.patch.object(tl, "within", lambda _root: used),
            mock.patch.object(tl, "left", lambda *_: rest),
        ):
            self.assertEqual(self.stage.may("main-1", prepared=132.0), 28_668.0)
            for prepared in (133.0, 180.0, -1.0, float("nan"), None):
                with self.subTest(prepared=prepared), self.assertRaises(tl.LimitStop):
                    self.stage.may("main-1", prepared=prepared)
            used.seconds[tl.STABLE], rest[:] = 0.0, [23_900.0]  # 28,680
            self.assertEqual(self.stage.may("main-1", prepared=120.0), 28_680.0)
            with self.assertRaisesRegex(tl.LimitStop, "after its checks"):
                self.stage.may("main-1", prepared=121.0)

    def test_the_checks_are_not_behind_the_attempt_on_the_calendar(self):
        for took, error in ((40.0, None), (51.0, tl.LimitStop)):
            stage = self.new()
            one = stage.begin("round-1-front")
            stage.results(one, times={})
            stage.end(one, 10.0)
            stage.now += tl.DAYS - 60.0  # fifty seconds are left
            one = stage.begin("round-1-back", prepared=30.0)
            stage.results(one, times={})
            stage.end(one, took)
            with self.subTest(took=took):
                if error:
                    with self.assertRaisesRegex(error, "last day"):
                        tl.within(stage.root)
                else:
                    tl.within(stage.root)

    def test_an_attempt_without_a_last_word(self):
        """Also a segment that was confirmed: its time is not known, nor the cause."""
        stage = self.stage
        one = stage.begin("measure")
        stage.results(one, times={})
        with self.assertRaises(tl.NotSettled):
            tl.used(stage.root)
        tl.judge(stage.root, tl.Judged(1, one.digest, "power loss or restart", 77.0))
        self.assertEqual(tl.used(stage.root).total, 77.0)
        self.assertEqual(store.retries(store.journal(stage.root)), 0)

    def test_what_does_not_belong_together(self):
        def refused(stage, action, kind=store.Broken):
            with self.assertRaises(kind):
                action(stage)

        def unconfirmed(stage):
            stage.end(stage.begin("measure"), 1.0)
            tl.used(stage.root)

        def other_time(stage):
            stage.done("measure", 10.0, {}, {})
            one = stage.begin("repeat-m0", used=9.0)
            stage.results(one, times={})
            stage.end(one, 1.0)
            tl.used(stage.root)

        def backwards(stage):
            one = stage.begin("measure")
            stage.results(one, times={})
            stage.end(one, -5.0, elapsed=1.0)
            tl.used(stage.root)

        def too_little(stage):
            one = stage.begin("measure")
            stage.end(one, 10.0, reasons=("x",))
            tl.judge(stage.root, tl.Judged(1, one.digest, "sleep", 9.0))

        def no_stop(stage):
            one = stage.begin("measure")
            stage.end(one, 10.0)
            tl.judge(stage.root, tl.Judged(1, one.digest, "sleep", 10.0))

        def another(stage):
            one = stage.begin("measure")
            tl.end(stage.root, tl.End(1, "0" * 64, one.started, 1.0, 0))

        def not_the_last(stage):
            one = stage.begin("measure")
            stage.end(one, 1.0, reasons=("x",))
            tl.judge(stage.root, tl.Judged(1, one.digest, "sleep", 1.0))
            stage.begin("measure")
            tl.judge(stage.root, tl.Judged(1, one.digest, "sleep", 2.0))

        def lost_space(stage):
            stage.done("measure", 1.0, {}, {})
            one = stage.begin("repeat-m0", stored=9)
            stage.results(one, times={})
            stage.end(one, 1.0, stored_bytes=5)
            tl.used(stage.root)
            stage.may("round-1-front", stored=4)

        def given_back(stage):
            one = stage.begin("measure")
            stage.results(one, times={})
            stage.end(one, 1.0, stored_bytes=70)
            one = stage.begin("repeat-m0", stored=60)
            stage.results(one, times={})
            stage.end(one, 1.0)
            tl.used(stage.root)

        def judged_anyway(stage):
            stage.done("measure", 1.0, {}, {})
            [one] = store.journal(stage.root)
            (stage.root / "judged").mkdir()
            value = {"attempt": 1, "attempt_digest": one.digest}
            value |= {"cause": "sleep", "used_seconds": 9.0}
            (stage.root / "judged" / "000001.json").write_text(json.dumps(value))
            tl.used(stage.root)

        def less_than_a_tick(stage):
            one = stage.begin("measure")
            ticks = store.Ticks(one.folder(stage.root))
            given = {"time": 1.0, "counted": 0, "last": None, "healthy": True}
            ticks.add(elapsed=50.0, **given)
            ticks.close()
            tl.judge(stage.root, tl.Judged(1, one.digest, "sleep", 40.0))
            tl.used(stage.root)

        def another_confirmation(stage):
            stage.done("measure", 1.0, {}, {})
            path = stage.root / "measure" / "confirmed.json"
            value = json.loads(path.read_bytes())
            path.write_text(json.dumps({**value, "attempt_digest": "0" * 64}))
            tl.used(stage.root)

        def half_a_block(stage):
            seconds = {"games": 1.0, "slowest_block": 1.0}
            stage.done("measure-stable", 2.0, seconds, {"hanchans": 25})
            stage.left("screening")

        for action in (given_back, judged_anyway, less_than_a_tick):
            with self.subTest(action=action.__name__):
                refused(self.new(), action)
        for action in (another_confirmation, half_a_block):
            with self.subTest(action=action.__name__):
                refused(self.new(), action)
        for action in (unconfirmed, other_time, backwards, too_little, no_stop):
            with self.subTest(action=action.__name__):
                refused(self.new(), action)
        for action in (another, not_the_last):
            with self.subTest(action=action.__name__):
                refused(self.new(), action)
        refused(self.new(), lost_space, tl.LimitStop)
        stage = self.new()
        one = stage.begin("measure")
        stage.end(one, 1.0, reasons=("x",))
        with self.assertRaises(FileExistsError):
            stage.end(one, 1.0)

    def test_a_record_of_another_kind(self):
        good = {
            **{"attempt": 1, "time": 1_000_001.0, "elapsed": 1.0, "stored_bytes": 0},
            **{"reasons": [], "before_a_step": False, "jump": None},
        }
        for change in (
            {"time": None},
            {"elapsed": True},
            {"stored_bytes": 1.0},
            {"stored_bytes": -1},
            {"reasons": "sleep"},
            {"reasons": [""]},
            {"before_a_step": 0},
            {"jump": [1.0]},
            {"jump": [1.0, None]},
            {"attempt": 2},
            {"more": 1},
        ):
            stage = self.new()
            one = stage.begin("measure")
            stage.results(one, times={})
            (stage.root / "ends").mkdir()
            path = stage.root / "ends" / "000001.json"
            value = {**good, "attempt_digest": one.digest}
            path.write_text(json.dumps(value))
            tl.used(stage.root)
            path.write_text(json.dumps({**value, **change}))
            with self.subTest(change=change), self.assertRaises(store.Broken):
                tl.used(stage.root)
        for cause, seconds in (("", 1.0), ("sleep", -1.0), ("sleep", True)):
            stage = self.new()
            one = stage.begin("measure")
            with self.subTest(cause=cause), self.assertRaises(store.Broken):
                tl.judge(stage.root, tl.Judged(1, one.digest, cause, seconds))


class LeftTest(Case):
    def test_the_values_of_section_seven(self):
        self.stage.measured()
        found = tl._measured(self.stage.root)
        self.assertEqual((found.block, found.ask, found.replay), (900.0, 10.0, 2.0))
        self.assertEqual(
            found.decisions, {"turn": Fraction(100), "response": Fraction(30)}
        )
        for head in plan.EPOCHS:
            self.assertAlmostEqual(found.unit[head], 0.001)
        self.assertAlmostEqual(found.compare, 0.01)
        # All that is not booked elsewhere: 4,000 - 1,100 - 240 - 48.
        self.assertAlmostEqual(found.fixed_front, 2_612.0)
        self.assertAlmostEqual(found.fixed_back, 7.0, places=5)

    def test_the_rounds_as_they_go_on(self):
        stage = self.stage
        for early in ("round-1-front", "screening"):
            with self.assertRaisesRegex(tl.LimitStop, "not measured"):
                stage.left(early)
        self.assertIsNone(stage.left("measure"))
        stage.measured()
        measured = tl._measured(stage.root)
        self.assertEqual(stage.left("round-1-front"), plan.relearn_left(measured, []))
        self.assertEqual(len(stage.left("round-1-front")), 6)
        stage.front(1, 9_000.0)
        one = plan.Round(9_000.0, ADDED)
        self.assertEqual(stage.left("round-1-back"), plan.relearn_left(measured, [one]))
        trained = {h: plan.BASE[h] + ADDED[h] for h in ADDED}
        stage.back(1, True, trained, 0.003)
        found = stage.left("round-2-front")
        self.assertEqual(len(found), 4)
        self.assertEqual(found[0], 9_000.0)
        # The slower learning and the larger rest of round one replace the measure.
        expected = {h: Fraction(plan.SEATS * 100) for h in ADDED}
        expected["response"] = Fraction(plan.SEATS * 30)
        fit = sum(
            float(trained[h] + expected[h]) * plan.EPOCHS[h] * 0.003 for h in ADDED
        )
        self.assertAlmostEqual(
            found[1], float(sum(expected.values())) * 0.01 + fit + 11, places=3
        )
        stage.front(2, 9_500.0)
        self.assertEqual(len(stage.left("round-2-back")), 3)
        after = {h: trained[h] + ADDED[h] for h in ADDED}
        stage.back(2, True, after, 0.001)
        backs = [r.back for r in tl._rounds(stage.root)]
        self.assertEqual([b.trained for b in backs], [trained, after])
        self.assertAlmostEqual(backs[1].fixed, 11.0, places=4)
        left = stage.left("round-3-front")
        self.assertEqual((len(left), left[0]), (2, 9_500.0))
        stage.front(3, 9_000.0)
        [last] = stage.left("round-3-back")
        fit = sum((after[h] + ADDED[h]) * plan.EPOCHS[h] * 0.003 for h in ADDED)
        self.assertAlmostEqual(last, 52_000 * 0.02 + fit + 11, places=3)
        for wrong in ("round-3-front", "round-2-back"):
            with self.assertRaisesRegex(tl.LimitStop, "another segment"):
                stage.left(wrong)

    def test_no_round_after_an_end_without_an_update(self):
        stage = self.stage
        stage.measured()
        stage.front(1, 9_000.0)
        trained = {h: plan.BASE[h] + ADDED[h] for h in ADDED}
        stage.back(1, True, trained, 0.001)
        stage.front(2, 9_000.0)
        stage.back(2, False, {}, 0.0)
        with self.assertRaisesRegex(tl.LimitStop, "another segment"):
            stage.left("round-3-front")

    def test_the_games_against_stable(self):
        stage = self.stage
        self.assertIsNone(stage.left("measure-stable"))
        stage.games("measure-stable", 4, slowest=480.0, fixed=20.0)
        self.same(stage.left("screening"), [5 * 480 + 20, JUDGEMENT])
        with self.assertRaisesRegex(tl.LimitStop, "another segment"):
            stage.left("screening-verdict")
        stage.games("screening", 20, slowest=500.0, games=2_300.0, fixed=60.0)
        self.assertEqual(stage.left("screening-verdict"), [JUDGEMENT])
        with self.assertRaisesRegex(tl.LimitStop, "not measured"):
            stage.left("main-1")
        stage.verdict("screening-verdict", 40.0, 210)
        parts = [10 * 500 + 60] * 5 + [3 * 500 + 60]
        self.same(stage.left("main-1"), [*parts, 40.0 * 210 / 20])
        stage.games("main-1", 40, slowest=700.0, games=6_000.0, fixed=90.0)
        # The whole time of a finished segment counts now, not its slowest block.
        parts = [10 * 600 + 90] * 4 + [3 * 600 + 90]
        self.same(stage.left("main-2"), [*parts, 420.0])
        for number in range(2, 6):
            stage.games(f"main-{number}", 40, games=5_000.0)
        with self.assertRaisesRegex(tl.LimitStop, "another segment"):
            stage.left("main-verdict")
        stage.games("main-6", 10, games=1_500.0)
        self.same(stage.left("main-verdict"), [420.0])

    def test_nothing_after_no_go(self):
        stage = self.stage
        stage.games("measure-stable", 4)
        stage.games("screening", 20)
        stage.verdict("screening-verdict", 40.0, None)
        with self.assertRaisesRegex(tl.LimitStop, "ended the comparison"):
            stage.left("main-1")

    def test_a_changed_record_is_no_estimate(self):
        stage = self.stage
        stage.games("measure-stable", 4)
        one = store.journal(stage.root)[0]
        path = one.folder(stage.root) / "results" / "times"
        path.write_bytes(path.read_bytes().replace(b"500.0", b"400.0"))
        with self.assertRaisesRegex(store.Broken, "differs"):
            stage.left("screening")
        path.unlink()
        with self.assertRaisesRegex(store.Broken, "missing"):
            stage.left("screening")
        with self.assertRaisesRegex(store.Broken, "unknown segment"):
            stage.left("round-4-front")

    def test_seats_that_were_not_asked(self):
        stage = self.stage
        times = {"slowest_block": 1.0, "games": 1.0, "asking": 1.0, "sets": 1.0}
        sets = {"counts": COUNTS, "seats": [[0]] * 23}
        stage.done("measure", 9.0, times, {"asked": SEATS}, sets=sets)
        seconds = {"compare": 1.0, **fits(plan.BASE, 0.0001)}
        stage.done("repeat-m0", HOUR, seconds, {"compared": 1})
        with self.assertRaisesRegex(store.Broken, "another number"):
            stage.left("round-1-front")

    def test_nothing_was_compared(self):
        stage = self.stage
        times = {"slowest_block": 1.0, "games": 1.0, "asking": 1.0, "sets": 1.0}
        sets = {"counts": COUNTS, "seats": [[0]] * SEATS}
        stage.done("measure", 9.0, times, {"asked": SEATS}, sets=sets)
        seconds = {"compare": 1.0, **fits(plan.BASE, 0.0001)}
        stage.done("repeat-m0", HOUR, seconds, {"compared": 0})
        with self.assertRaises(plan.PlanStop):
            stage.left("round-1-front")


class StartTest(Case):
    def test_the_time_that_a_segment_gets(self):
        stage = self.stage
        self.assertEqual(stage.may("measure"), 8 * HOUR)
        stage.failed("measure", 8 * HOUR)
        stage.failed("measure", 7 * HOUR)
        self.assertEqual(stage.may("measure"), 5 * HOUR)
        # The games against Stable have their own time.
        self.assertEqual(stage.may("measure-stable"), 8 * HOUR)
        stage.failed("measure", 5 * HOUR)
        with self.assertRaisesRegex(tl.LimitStop, "time is over"):
            stage.may("measure")
        self.assertEqual(stage.may("measure-stable"), 8 * HOUR)

    def test_the_rest_has_to_fit(self):
        """At the border of the whole time, and at the one of a segment."""
        for used, slowest, fits_in in (
            (0.0, 4_700.0, True),  # 1.2 x 5 x 4,700 is just inside eight hours
            (0.0, 4_900.0, False),
            (16.5 * HOUR, 4_400.0, True),
            (16.8 * HOUR, 4_400.0, False),
        ):
            stage = self.new()
            while used:
                took = min(used, 8 * HOUR)
                stage.failed("measure-stable", took)
                used -= took
            stage.games("measure-stable", 4, slowest=slowest, games=100.0, fixed=1.0)
            with self.subTest(used=used, slowest=slowest):
                if fits_in:
                    self.assertGreater(stage.may("screening"), 5 * slowest)
                else:
                    with self.assertRaisesRegex(tl.LimitStop, "does not fit"):
                        stage.may("screening")

    def test_two_weeks_from_the_first_round(self):
        stage = self.stage
        stage.measured()
        began = stage.now = stage.now + 30 * 86_400  # before it, no day counts
        self.assertEqual(stage.may("round-1-front"), 8 * HOUR)
        stage.failed("round-1-front", 5.0)
        stage.now += 86_400  # a retry does not give the days back
        stage.front(1, 9_000.0)
        end = began + tl.DAYS
        need = 1.2 * sum(stage.left("round-1-back"))
        self.assertLess(need + 1, 8 * HOUR)
        found = stage.may("round-1-back", now=end - need - 1)
        self.assertAlmostEqual(found, need + 1, places=5)
        for now, reason in (
            (end - need + 1, "before the last day"),
            (end, "before the last day"),
            (began - 1.0, "backwards"),
        ):
            with self.subTest(now=now), self.assertRaisesRegex(tl.LimitStop, reason):
                stage.may("round-1-back", now=now)
        # What is measured has no estimate, but it still ends with the last day.
        self.assertEqual(stage.may("measure-stable", now=end - 100.0), 100.0)
        with self.assertRaisesRegex(tl.LimitStop, "time is over"):
            stage.may("measure-stable", now=end)

    def test_the_whole_comparison_has_to_fit_into_the_days(self):
        """Asked before K seeds are reserved: one segment that fits is not enough."""
        stage = self.stage
        stage.measured()
        stage.front(1, 9_000.0)
        [began] = [
            a.started for a in store.journal(stage.root) if a.segment == tl.FIRST_ROUND
        ]
        stage.games("measure-stable", 4)
        stage.games("screening", 20)
        stage.verdict("screening-verdict", 9.0, 200)
        left = stage.left("main-1")
        self.assertAlmostEqual(sum(left), 25_390.0)
        end = began + tl.DAYS
        for rest, fits_in in (
            (60.0, False),
            (1.2 * left[0] + 1, False),
            (sum(left) + 1, False),
            (1.2 * sum(left) - 1, False),
            (1.2 * sum(left) + 1, True),
            (9 * HOUR, True),
        ):
            with self.subTest(rest=rest):
                if fits_in:
                    self.assertAlmostEqual(
                        stage.may("main-1", now=end - rest), min(rest, 8 * HOUR)
                    )
                else:
                    with self.assertRaisesRegex(tl.LimitStop, "before the last day"):
                        stage.may("main-1", now=end - rest)

    def test_a_limit_that_was_passed_ends_the_stage(self):
        """Also when the segment was confirmed, and also for the other part."""
        stage = self.stage
        stage.cut_off("measure", 8 * HOUR)
        self.assertEqual(stage.may("repeat-m0"), 8 * HOUR)
        for action in ("cut_off", "failed"):
            stage = self.new()
            getattr(stage, action)("measure", 8 * HOUR + 1)
            for segment in ("repeat-m0", "measure", "measure-stable"):
                with (
                    self.subTest(action=action, segment=segment),
                    self.assertRaisesRegex(tl.LimitStop, "longer than a segment"),
                ):
                    stage.may(segment)
        for over in (0.0, 1.0):
            stage = self.new()
            stage.cut_off("measure", 8 * HOUR)
            stage.cut_off("repeat-m0", 8 * HOUR)
            stage.cut_off("round-1-front", 4 * HOUR + over)
            with self.subTest(over=over):
                if over:
                    with self.assertRaisesRegex(tl.LimitStop, "asking took longer"):
                        stage.may("measure-stable")
                else:
                    self.assertEqual(stage.may("measure-stable"), 8 * HOUR)
        stage = self.new()
        for _ in range(3):
            stage.failed("measure-stable", 8 * HOUR)
        tl.within(stage.root)
        stage.failed("measure-stable", 1.0)
        with self.assertRaisesRegex(tl.LimitStop, "stable took longer"):
            tl.within(stage.root)

    def test_the_last_segment_has_to_keep_the_limits_too(self):
        """Nothing starts after it, so the history is asked on its own."""
        for late, stored, reason in (
            (0.0, 0, None),
            (1.0, 0, "after the last day"),
            (0.0, tl.STORED_BYTES + 1, "too much was stored"),
        ):
            stage = self.new()
            stage.failed("round-1-front", 10.0)
            stage.now += tl.DAYS - 30.0
            one = stage.begin("main-verdict")
            stage.results(one, times={})
            stage.end(one, 20.0 + late, stored_bytes=stored)
            with self.subTest(late=late, stored=stored):
                if reason is None:
                    self.assertEqual(tl.within(stage.root).total, 30.0)
                else:
                    with self.assertRaisesRegex(tl.LimitStop, reason):
                        tl.within(stage.root)

    def test_the_space(self):
        self.stage.may("measure", stored=tl.STORED_BYTES - 1)
        for wrong in (tl.STORED_BYTES, -1, 1.0):
            with self.subTest(wrong=wrong), self.assertRaises(tl.LimitStop):
                self.stage.may("measure", stored=wrong)

    def test_a_confirmed_segment_does_not_start_again(self):
        self.stage.done("measure", 1.0, {}, {})
        with self.assertRaisesRegex(tl.LimitStop, "is over"):
            self.stage.may("measure")

    def test_the_limits_of_the_ticket(self):
        self.assertEqual(tl.LIMITS, {"asking": 20 * HOUR, "stable": 24 * HOUR})
        self.assertEqual((tl.STORED_BYTES, tl.DAYS), (20_000_000_000, 1_209_600))
        self.assertEqual(replace(tl.End(1, "x", 1.0, 1.0, 0)).reasons, ())


if __name__ == "__main__":
    unittest.main()
