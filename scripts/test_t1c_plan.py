"""Stage C: which decisions are learned from, and which work may still start."""

import unittest
from dataclasses import replace
from fractions import Fraction

from scripts import t1c_plan as tp


def keys(number: int, count: int, head: str = "turn") -> frozenset[tp.Key]:
    return frozenset(tp.Key(number, 1, 0, 0, 0, n, head) for n in range(count))


def compared(found, new: int, old: int) -> list:
    return [(key, n < new, n < old) for n, key in enumerate(sorted(found))]


START = tp.Learned(frozenset(), "data0", "model0")


class RoundTest(unittest.TestCase):
    def test_one_point_in_whole_numbers(self):
        for count, gain, expected in (
            (1_000, 10, True),
            (1_000, 9, False),
            (1_000, 0, False),
            (1_000, -1, False),
            (1_001, 10, False),
            (1_001, 11, True),
        ):
            for number in (2, 3):
                with self.subTest(count=count, gain=gain, number=number):
                    known = tp.front_half(number, *[keys(number, count)] * 3)
                    votes = compared(known, 500 + gain, 500)
                    self.assertIs(tp.decide(number, known, votes), expected)

    def test_every_path_to_its_end(self):
        """Three updates; or a normal end after round two or three, nothing added."""
        for last_gain, rounds in ((None, 3), (9, 2), (9, 3)):
            with self.subTest(last_gain=last_gain, rounds=rounds):
                state, follows = START, True
                for number in range(1, rounds + 1):
                    self.assertTrue(follows)
                    known = tp.front_half(number, *[keys(number, 1_000)] * 3)
                    gain = (
                        last_gain if number == rounds and last_gain is not None else 10
                    )
                    votes = None if number == 1 else compared(known, 100 + gain, 100)
                    update = tp.decide(number, known, votes)
                    after = state
                    if update:
                        name = str(number)
                        after = tp.Learned(
                            state.added | known, "data" + name, "m" + name
                        )
                    added = known if update else ()
                    follows = tp.back_half(number, update, known, added, state, after)
                    state = after
                self.assertFalse(follows)
                learned = rounds - (last_gain is not None)
                self.assertEqual(len(state.added), 1_000 * learned)
                self.assertEqual(state.model, f"m{learned}")

    def test_one_decision_too_few_twice_or_too_many(self):
        good = sorted(keys(2, 50))
        wrong = {
            "missing": good[1:],
            "twice": [*good, good[0]],
            "extra": [*good, good[0]._replace(line=99)],
            "another round": [good[0]._replace(round=1), *good[1:]],
            "another kind": [good[0]._replace(head="kan"), *good[1:]],
            "one line off": [good[-1]._replace(line=50), *good[:-1]],
        }
        known = tp.front_half(2, good, good, good)
        after = tp.Learned(START.added | known, "data1", "model1")
        for name, bad in wrong.items():
            for place in range(3):
                given = [good] * 3
                given[place] = bad
                with (
                    self.subTest(name=name, place=place),
                    self.assertRaises(tp.PlanStop),
                ):
                    tp.front_half(2, *given)
            with (
                self.subTest(name=name, place="compared"),
                self.assertRaises(tp.PlanStop),
            ):
                tp.decide(2, known, [(key, True, False) for key in bad])
            with self.subTest(name=name, place="added"), self.assertRaises(tp.PlanStop):
                tp.back_half(2, True, known, bad, START, after)
            with (
                self.subTest(name=name, place="all data"),
                self.assertRaises(tp.PlanStop),
            ):
                whole = replace(after, added=frozenset(bad))
                if name == "twice":  # a set cannot hold it twice; one is lost instead
                    whole = replace(after, added=frozenset(good[2:]))
                tp.back_half(2, True, known, good, START, whole)

    def test_a_loss_that_is_the_same_everywhere(self):
        """The added decisions and all the data agree, but not with what was asked."""
        known = tp.front_half(2, *[keys(2, 50)] * 3)
        fewer = known - {min(known)}
        with self.assertRaises(tp.PlanStop):
            tp.back_half(2, True, known, fewer, START, tp.Learned(fewer, "d", "m"))

    def test_nothing_changes_without_an_update(self):
        known = keys(2, 5)
        self.assertFalse(tp.back_half(2, False, known, (), START, START))
        for added, after in (
            (list(known)[:1], START),
            ((), replace(START, data="x")),
            ((), replace(START, model="x")),
            ((), replace(START, added=known)),
        ):
            with self.assertRaises(tp.PlanStop):
                tp.back_half(2, False, known, added, START, after)

    def test_what_a_round_may_not_do(self):
        known = keys(1, 5)
        after = tp.Learned(known, "data1", "model1")
        for wrong in (
            lambda: tp.front_half(1, [], [], []),
            lambda: tp.front_half(0, *[keys(0, 5)] * 3),
            lambda: tp.front_half(4, *[keys(4, 5)] * 3),
            lambda: tp.decide(1, known, compared(known, 1, 0)),
            lambda: tp.decide(2, keys(2, 5), None),
            lambda: tp.decide(2, keys(2, 1), [(*keys(2, 1), 1, 0)]),
            lambda: tp.better(1, 0, 0),
            lambda: tp.better(6, 0, 5),
            lambda: tp.better(1.0, 0, 5),
            lambda: tp.back_half(1, False, known, (), START, START),
            lambda: tp.back_half(1, True, known, known, after, after),
            lambda: tp.back_half(
                1, True, known, known, START, replace(after, data="data0")
            ),
            lambda: tp.back_half(
                1, True, known, known, START, replace(after, model="model0")
            ),
        ):
            with self.assertRaises(tp.PlanStop):
                wrong()


MEASURED = tp.Measured(
    block=100.0,
    ask=10.0,
    replay=1.0,
    decisions={"turn": Fraction(100), "response": Fraction(30)},
    unit={"turn": 0.001, "response": 0.002},
    compare=0.01,
    fixed_front=5.0,
    fixed_back=7.0,
)
ADD = {"turn": 40_800, "response": 12_240}


def fit(rounds: int, turn=0.001, response=0.002) -> float:
    counts = {h: tp.BASE[h] + rounds * ADD[h] for h in ADD}
    return counts["turn"] * 6 * turn + counts["response"] * 18 * response


def back(updated=True, **changes) -> tp.Back:
    trained = {h: tp.BASE[h] + ADD[h] for h in ADD}
    seconds = {h: trained[h] * tp.EPOCHS[h] * 0.0005 for h in ADD}
    given = tp.Back(0, 0.0, trained, seconds, 3.0, updated)
    return replace(given, **changes)


class RelearnTimeTest(unittest.TestCase):
    def _same(self, found, expected):
        self.assertEqual(len(found), len(expected))
        for one, other in zip(found, expected, strict=True):
            self.assertAlmostEqual(one, other, places=6)

    def test_before_the_first_round(self):
        front = 9 * 100 + 428 * 10 + 408 * 1 + 5
        check = 53_040 * 0.01
        self._same(
            tp.relearn_left(MEASURED, []),
            [front, fit(1) + 7, front, check + fit(2) + 7, front, check + fit(3) + 7],
        )

    def test_real_counts_and_seconds_replace_the_estimate(self):
        fewer = {"turn": 40_000, "response": 12_000}
        half = tp.relearn_left(MEASURED, [tp.Round(6_000.0, fewer)])
        # the count of round one is known; the rounds to come keep the larger measure
        counts = {h: tp.BASE[h] + fewer[h] for h in ADD}
        first = counts["turn"] * 6 * 0.001 + counts["response"] * 18 * 0.002
        self.assertAlmostEqual(half[0], first + 7)
        self.assertEqual(half[1], 6_000.0)

        more = {"turn": 81_600, "response": 12_240}
        slow = back(fit_seconds={"turn": 9_000.0, "response": 0.0}, fixed=11.0)
        left = tp.relearn_left(MEASURED, [tp.Round(6_000.0, more, slow)])
        self.assertEqual(len(left), 4)
        unit = 9_000.0 / (slow.trained["turn"] * 6)
        self.assertGreater(unit, 0.001)
        turn, response = tp.BASE["turn"] + 2 * 81_600, tp.BASE["response"] + 2 * 12_240
        expected = turn * 6 * unit + response * 18 * 0.002
        self.assertAlmostEqual(left[1], (81_600 + 12_240) * 0.01 + expected + 11)

    def test_a_faster_round_does_not_lower_the_units(self):
        left = tp.relearn_left(MEASURED, [tp.Round(100.0, ADD, back())])
        self.assertAlmostEqual(left[1], 53_040 * 0.01 + fit(2) + 7)

    def test_an_end_without_an_update(self):
        done = [
            tp.Round(1.0, ADD, back()),
            tp.Round(1.0, ADD, back(False, compared=10, compare_seconds=1.0)),
        ]
        self.assertEqual(tp.relearn_left(MEASURED, done), [])
        with self.assertRaises(tp.PlanStop):
            tp.relearn_left(MEASURED, [*done, tp.Round(1.0, ADD)])
        with self.assertRaises(tp.PlanStop):
            tp.relearn_left(MEASURED, [tp.Round(1.0, ADD)] * 2)

    def test_no_estimate_without_a_measurement(self):
        for wrong in (
            lambda: tp.per(1.0, 0),
            lambda: tp.per(float("nan"), 1),
            lambda: tp.relearn_left(replace(MEASURED, block=float("inf")), []),
            lambda: tp.relearn_left(replace(MEASURED, ask=-1.0), []),
        ):
            with self.assertRaises(tp.PlanStop):
                wrong()


SCREENING = tp.Played(20, 2_600.0, 60.0, 510.0)


class StableTimeTest(unittest.TestCase):
    def test_every_segment_rounds_up(self):
        for blocks, parts, together in (
            (200, 5, 50),
            (252, 7, 63),
            (315, 8, 79),
            (500, 13, 125),
        ):
            with self.subTest(blocks=blocks):
                plan = tp.segments(blocks)
                self.assertEqual((len(plan), sum(plan)), (parts, blocks))
                self.assertEqual(sum(map(tp.turns, plan)), together)
                *games, verdict = tp.main_left(blocks, SCREENING, 40.0)
                self.assertAlmostEqual(sum(games), together * 510 + parts * 60)
                self.assertAlmostEqual(verdict, 2.0 * blocks)

    def test_the_hours_of_the_ticket(self):
        for blocks, hours in ((252, 10.71), (315, 13.43), (500, 21.25)):
            games = replace(SCREENING, slowest=85.0 * 6, fixed=0.0)
            total = 1.2 * sum(tp.main_left(blocks, games, 0.0)) / 3600
            self.assertAlmostEqual(total, hours, places=2)

    def test_finished_segments_replace_the_screening(self):
        done = [
            tp.Played(40, 4_000.0, 90.0, 900.0),
            tp.Played(40, 5_000.0, 30.0, 700.0),
        ]
        left = tp.main_left(100, SCREENING, 40.0, done)
        self.assertEqual(left, [5 * 500.0 + 90, 200.0])
        with self.assertRaises(tp.PlanStop):
            tp.main_left(100, SCREENING, 40.0, [tp.Played(20, 1.0, 1.0, 1.0)])
        with self.assertRaises(tp.PlanStop):
            tp.main_left(100, replace(SCREENING, blocks=4), 40.0)

    def test_the_screening(self):
        self.assertEqual(tp.screening_left(500.0, 50.0, 9.0), [2_550.0, 9.0])

    def test_the_number_of_blocks(self):
        for deviation, blocks in (
            (0, 200),
            (15, 200),
            (17, 252),
            (19, 315),
            (24, 500),
        ):
            self.assertEqual(tp.blocks_for(Fraction(deviation**2)), blocks)
        for wrong in (float("nan"), 450.0, 450, Fraction(-1)):
            with self.subTest(wrong=wrong), self.assertRaises(tp.PlanStop):
                tp.blocks_for(wrong)

    def test_may_start(self):
        self.assertTrue(tp.may_start(0.0, [100.0, 900.0], 1_200))
        self.assertFalse(tp.may_start(0.1, [100.0, 900.0], 1_200))
        self.assertTrue(tp.may_start(0.0, [24_000.0], tp.STABLE_SECONDS))
        self.assertFalse(tp.may_start(0.0, [24_000.1], tp.STABLE_SECONDS))
        with self.assertRaises(tp.PlanStop):
            tp.may_start(0.0, [], 1)


if __name__ == "__main__":
    unittest.main()
