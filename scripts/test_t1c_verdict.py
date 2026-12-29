"""The interval and the verdicts. Standard library only."""

import math
import statistics
import unittest
from fractions import Fraction
from unittest import mock

from scripts import t1c_plan as plan
from scripts import t1c_verdict as tv


def spread(mean: int, by: int, count: int) -> list[int]:
    """`count` (even) differences around `mean`, all `by` away from it."""
    return [mean - by, mean + by] * (count // 2)


class VerdictTest(unittest.TestCase):
    def test_the_quantile_of_t(self):
        for freedom, expected in {
            1: 12.706205,
            2: 4.302653,
            3: 3.182446,
            4: 2.776445,
            10: 2.228139,
            19: 2.093024,
            30: 2.042272,
            100: 1.983972,
            120: 1.979930,
        }.items():
            with self.subTest(freedom=freedom):
                self.assertAlmostEqual(tv.t_critical(freedom), expected, places=6)
        # Between the normal quantile and its first correction, and always smaller.
        z = statistics.NormalDist().inv_cdf(0.975)
        found = [tv.t_critical(n) for n in range(19, 501)]
        self.assertEqual(found, sorted(found, reverse=True))
        for freedom in (199, 299, 499):
            near = z + (z**3 + z) / (4 * freedom)
            self.assertAlmostEqual(tv.t_critical(freedom), near, delta=1e-4)
        for wrong in (0, -1, 1.0, True):
            with self.subTest(wrong=wrong), self.assertRaises(tv.VerdictStop):
                tv.t_critical(wrong)

    def test_the_interval_is_over_blocks(self):
        values = [120, -240, 600, 0]
        found = tv.interval(values)
        points = [v / 120 for v in values]
        self.assertAlmostEqual(found.mean, statistics.mean(points))
        self.assertAlmostEqual(found.sd, statistics.stdev(points))
        half = 3.182446305 * statistics.stdev(points) / 2
        self.assertAlmostEqual(found.upper - found.mean, half, places=6)
        self.assertAlmostEqual(found.mean - found.lower, half, places=6)
        self.assertEqual(found.blocks, 4)
        for wrong in ([], [1], [1, 2.0], [1, True]):
            with self.subTest(wrong=wrong), self.assertRaises(tv.VerdictStop):
                tv.interval(wrong)

    def test_the_three_verdicts_in_order(self):
        for mean, by, expected in (
            (0, 120, tv.NO_GO),
            (120, 12, tv.NO_GO),  # better than Stable, but surely by less than 3 pt
            (600, 120, tv.GO),
            (360, 120, tv.GO),
            (0, 12_000, tv.INCONCLUSIVE),
            (120, 1_800, tv.INCONCLUSIVE),
            (-600, 120, tv.NO_GO),
        ):
            with self.subTest(mean=mean, by=by):
                found = tv.main(spread(mean, by, 200))
                self.assertEqual(found["verdict"], expected)
                self.assertIsNone(found["next_blocks"])

    def test_the_borders(self):
        """Exactly 3 pt is not below 3 pt, and exactly 0 is not above 0."""
        self.assertEqual(tv.main([360] * 200)["verdict"], tv.GO)
        self.assertEqual(tv.main([359] * 200)["verdict"], tv.NO_GO)
        self.assertEqual(tv.main([0] * 200)["verdict"], tv.NO_GO)
        for lower, upper, expected in (
            (0.0, 3.0, tv.INCONCLUSIVE),
            (0.0, 2.9, tv.NO_GO),
            (0.1, 3.0, tv.GO),
            (0.1, 2.9, tv.NO_GO),
        ):
            given = tv.Interval(200, 1.0, 1.0, lower, upper)
            with (
                self.subTest(lower=lower, upper=upper),
                mock.patch.object(tv, "interval", return_value=given),
            ):
                self.assertEqual(tv.main([])["verdict"], expected)

    def test_the_screening_never_says_go(self):
        for mean, by, verdict in (
            (0, 120, tv.NO_GO),
            (6_000, 120, tv.CONTINUE),
            (0, 3_000, tv.CONTINUE),
        ):
            found = tv.screening(spread(mean, by, 20), 200, 500)
            with self.subTest(mean=mean, by=by):
                self.assertEqual(found["verdict"], verdict)
                blocks = plan.blocks_for(Fraction(by**2 * 20, 19 * 120**2))
                wanted = blocks if verdict == tv.CONTINUE else None
                self.assertEqual(found["next_blocks"], wanted)

    def test_the_blocks_come_from_the_exact_variance(self):
        """A K that is a whole number stays it, and anything above is rounded up."""
        for values, blocks in (
            ([5400, 5400, 1800, -5400, -5400, -1800], 392),
            ([5400, 5400, 1800, -5400, -5400, -1800, 1, -1], 393),
            ([5400, 5399, 1800, -5400, -5399, -1800], 392),
            ([6300, 1800, 1800, -6300, -1800, -1800], 294),
            ([6300, 1800, 1800, -6300, -1800, -1800, 1, -1], 295),
        ):
            values = values + [0] * (20 - len(values))
            with self.subTest(values=values):
                found = tv.screening(values, 200, 500)
                self.assertEqual(found["next_blocks"], blocks)

    def test_the_blocks_of_the_main_comparison(self):
        for sd, blocks in ((0, 200), (15, 200), (17, 252), (19, 315), (30, 500)):
            with self.subTest(sd=sd):
                self.assertEqual(plan.blocks_for(Fraction(sd**2)), blocks)
        self.assertEqual(plan.blocks_for(Fraction(289), 3, 5), 5)
        self.assertEqual(plan.blocks_for(Fraction(0), 3, 5), 3)
        self.assertEqual(plan.segments(252), [40] * 6 + [12])
        self.assertEqual(plan.segments(5, 2), [2, 2, 1])
        self.assertTrue(math.isfinite(tv.interval(spread(0, 10**7, 500)).sd))


if __name__ == "__main__":
    unittest.main()
