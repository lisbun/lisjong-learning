"""T1 stage B: the scope, the plan and the verdicts. Stdlib only, so that CI runs it.

python -m unittest scripts.test_t1b_rules
"""

import math
import random
import unittest
from dataclasses import replace

from scripts import t1b_plan as tp
from scripts import t1b_scope as ts
from scripts import t1b_stats as stats

SMALL = replace(tp.Plan(), min_opportunities=4, min_tables=2)


def choices(families, chosen, tables=2, each=2):
    return [
        (f"t{t}", {*families}, chosen[i % len(chosen)])
        for t in range(tables)
        for i in range(each)
    ]


class ScopeTest(unittest.TestCase):
    def test_a_dropped_family_takes_whole_decisions_with_it(self):
        # Without the decisions with a kan, only one table is left that offers a riichi.
        some = [
            *choices(["discard"], ["discard"], each=4),
            *choices(["discard", "reach", "ankan"], ["reach", "discard"], tables=1),
            *[("t9", {"discard", "reach"}, c) for c in ("reach", "discard") * 2],
        ]
        scope = ts.decide(some, 0, SMALL)
        self.assertEqual(scope.kept, ("discard",))
        self.assertEqual(scope.heads, ("turn",))
        self.assertIn("ankan", scope.rounds[1]["dropped"])
        self.assertIsNone(scope.head({"discard", "reach"}))
        self.assertEqual(scope.head({"discard"}), "turn")
        self.assertIsNone(scope.head({"pass", "pon"}))

    def test_a_drop_can_cause_the_next_one(self):
        some = [
            *choices(["discard"], ["discard"], each=4),
            # chi is only there together with pon, and pon is never taken
            *choices(["pass", "chi", "pon"], ["chi", "pass"], each=4),
        ]
        scope = ts.decide(some, 0, SMALL)
        self.assertEqual(scope.kept, ("discard",))
        self.assertEqual([r["dropped"] for r in scope.rounds[2:]], [["chi"], []])

    def test_wins_are_the_parents(self):
        wins = choices(["discard", "tsumo"], ["discard", "tsumo"], each=50)
        self.assertEqual(ts.decide(wins, 0, SMALL).heads, ())
        both = [*wins, *choices(["discard"], ["discard"])]
        scope = ts.decide(both, 0, SMALL)
        self.assertEqual(scope.heads, ("turn",))
        self.assertIsNone(scope.head({"discard", "tsumo"}))
        self.assertIsNone(scope.head({"discard", "kyuushu_kyuuhai"}))

    def test_no_order_matters(self):
        rng = random.Random(1)
        names = list(ts.FAMILIES)
        plan = replace(SMALL, min_opportunities=12, min_tables=4)
        for _ in range(60):
            some = []
            for _ in range(120):
                turn = rng.random() < 0.6
                extra = [n for n in names[1:] if rng.random() < 0.25]
                families = [("discard" if turn else "pass"), *extra]
                some.append((rng.randrange(8), set(families), rng.choice(families)))
            first = ts.decide(some, 1, plan)
            rng.shuffle(some)
            self.assertEqual(ts.decide(some, 1, plan), first)

    def test_too_many_unresolved_decisions_drop_a_family_first(self):
        some = [
            *choices(["discard"], ["discard"], each=100),
            *choices(["pass", "pon"], ["pon", "pass"], each=10),
        ]
        self.assertEqual(ts.decide(some, 1, SMALL).kept, ("discard", "pon"))  # 1/21
        self.assertEqual(ts.decide(some, 2, SMALL).kept, ("discard",))  # 2/22
        self.assertEqual(ts.decide(some, 20, SMALL).kept, ())  # 20/220

    def test_the_limits_are_inclusive(self):
        some = choices(["discard"], ["discard"], tables=50, each=20)
        self.assertEqual(ts.decide(some, 0, tp.Plan()).kept, ("discard",))
        self.assertEqual(ts.decide(some[1:], 0, tp.Plan()).kept, ())


class PlanTest(unittest.TestCase):
    def test_the_parts_are_nested_and_repeatable(self):
        games = [f"g{n}" for n in range(140)]
        found = tp.holdout(games, 20)
        self.assertEqual(len(found), 20)
        self.assertEqual(found, tp.holdout(games[::-1], 20))
        seats = tp.replayed(games, 40)
        self.assertEqual(len(seats), 40)
        self.assertLessEqual({n for _, n in seats}, set(range(4)))
        self.assertEqual(tp.first_tables(games[::-1], 10), tp.first_tables(games, 10))
        self.assertEqual(len(tp.model_names(tp.Plan())), 12)

    def test_the_rest_of_the_time(self):
        plan = tp.Plan()
        zero = {h: dict.fromkeys(plan.widths, 0.0) for h in tp.HEADS}
        free = tp.Costs(0, 0, zero, 0, 0, 0, 0)
        # 10 first tables with 4 seats asked twice: 44 of 744 seats in 440 seconds.
        self.assertAlmostEqual(
            tp.remaining("ask-rest", free, {}, (440, 44), plan), 7000
        )
        self.assertAlmostEqual(tp.remaining("learn", free, {}, (440, 44), plan), 1440)
        one = replace(free, epoch={**zero, "turn": {256: 1e-3, 1024: 0}})
        spent = tp.learn_seconds(one, {"turn": 1000}, plan)
        self.assertAlmostEqual(spent, 2 * 3 * 20 * 1.5)
        limits = tp.Limits()
        self.assertTrue(tp.may_start(0, 24_000, limits))
        self.assertFalse(tp.may_start(1, 24_000, limits))


def scored(table, plan, *, teacher=1, parent=2, net=(0, 3, 0), other=(0, 0, 0), **more):
    names = [*tp.model_names(plan), tp.LINEAR]
    good = {tp.model_name(plan.tables, plan.widths[0], i) for i in tp.INITS}
    return {
        "table": table,
        "head": "turn",
        "ids": [1, 2, 5],
        "same": ["1", "2", "5"],
        "families": ["discard", "discard", "reach"],
        "target": [0.6, 0.1, 0.3],
        "teacher": teacher,
        "parent": parent,
        "scores": {n: list(net if n in good else other) for n in names},
        **more,
    }


class StatsTest(unittest.TestCase):
    plan = replace(tp.Plan(), bootstrap_reps=400)
    tables = tuple(f"t{n}" for n in range(6))

    def test_cross_entropy_and_choice(self):
        self.assertAlmostEqual(stats.cross_entropy([0, 0], [1, 0]), math.log(2))
        self.assertAlmostEqual(stats.cross_entropy([1000, 0], [1, 0]), 0)
        self.assertAlmostEqual(stats.cross_entropy([1000, 0], [0, 1]), 1000)
        self.assertEqual(stats.choice([3, 7, 9], [1.0, 2.0, 2.0]), 7)

    def test_the_order_of_the_verdicts(self):
        self.assertEqual(stats.verdict(0.001, 0.0199, 0.02), stats.NO_GO)
        self.assertEqual(stats.verdict(0.001, 0.02, 0.02), stats.GO)
        self.assertEqual(stats.verdict(0.0, 0.5, 0.02), stats.OPEN)

    def test_a_clear_result(self):
        some = [
            scored(t, self.plan, net=(1, -0.8, 0.3))
            for t in self.tables
            for _ in range(3)
        ]
        found = stats.result(some, self.tables, {"turn": 256}, self.plan)["turn"]
        self.assertTrue(found["enters_stage_c"])
        asked = found["questions"]
        self.assertEqual(asked["3 init-0 - parent, points"]["difference"], 100)
        self.assertEqual(asked["1 linear - network"]["verdict"], stats.GO)
        self.assertEqual(asked["2b 256 - 1024, 70 tables"]["verdict"], stats.NO_GO)
        self.assertEqual(found["reports"]["better_by_action"]["discard"], 18)

    def test_the_mean_of_the_starts_is_taken_after_the_loss(self):
        one = scored("t0", self.plan)
        name = tp.model_name(140, 256, 1)
        one["scores"][name] = [9, 0, 0]
        total = stats.table_sums([one], self.plan)["t0"]
        parts = [
            stats.cross_entropy(
                one["scores"][tp.model_name(140, 256, i)], one["target"]
            )
            for i in tp.INITS
        ]
        linear = stats.cross_entropy(one["scores"][tp.LINEAR], one["target"])
        self.assertAlmostEqual(
            stats.questions(total, 256, self.plan)["1 linear - network"],
            linear - sum(parts) / 3,
        )

    def test_an_empty_sample_gives_no_verdict(self):
        for some in ([], [scored("t0", self.plan)]):
            found = stats.judge(some, self.tables, 256, self.plan)
            self.assertEqual(found["verdict"], stats.NONE)
            self.assertFalse(found["enters_stage_c"])
        empty = stats.reports([], 256, self.plan)
        self.assertIsNone(empty["not_pass"]["network"])

    def test_the_same_tile_from_another_place_agrees(self):
        one = scored("t0", self.plan, net=(0, 3, 0), same=["a", "a", "r"], parent=5)
        self.assertEqual(
            stats.reports([one], 256, self.plan)["same_tile_other_source"], 1
        )
        sums = stats.table_sums([one], self.plan)["t0"]
        self.assertEqual(sums["agree nn-140-256-init-0"], 1)
        self.assertEqual(sums["agree parent"], 0)

    def test_the_reply_can_differ_from_the_largest_target(self):
        one = scored("t0", self.plan, target=[0.4, 0.0, 0.6], net=(3, 0, 0))
        found = stats.reports([one], 256, self.plan)["reply_is_not_the_largest_target"]
        self.assertEqual((found["decisions"], found["agreement_gained"]), (1, 1))
        self.assertEqual(found["equal_shares_apart"], 0)

    def test_equal_shares_are_not_the_sum_of_a_riichi(self):
        one = scored("t0", self.plan, target=[0.5, 0.5, 0.0], teacher=2)
        found = stats.reports([one], 256, self.plan)["reply_is_not_the_largest_target"]
        self.assertEqual((found["decisions"], found["equal_shares_apart"]), (0, 1))

    def test_what_the_left_out_riichi_adds_to_the_third_question(self):
        """Kinds apart; the teacher can still declare when only a part is left out."""
        plain = scored("t0", self.plan)
        *_, riichi = plain["ids"]
        first = plain["ids"][0]
        declares = scored("t1", self.plan, net=(3, 0, 0), teacher=riichi, parent=riichi)
        discards = scored("t2", self.plan, net=(3, 0, 0), teacher=first, parent=riichi)
        some = [
            plain | {"left_out": None},
            declares | {"left_out": "part"},
            discards | {"left_out": "all"},
            discards | {"left_out": "all"},
        ]
        found = stats.reports(some, 256, self.plan)["riichi_left_out"]
        part, whole = found["part"], found["all"]
        self.assertEqual((part["decisions"], part["tables"]), (1, 1))
        self.assertEqual((part["network_agrees"], part["parent_agrees"]), (0, 1))
        self.assertEqual(part["points_of_the_whole"], -25)
        self.assertEqual((whole["decisions"], whole["tables"]), (2, 1))
        self.assertEqual((whole["network_agrees"], whole["parent_agrees"]), (2, 0))
        self.assertEqual(whole["points_of_the_whole"], 50)
        empty = stats.reports([], 256, self.plan)["riichi_left_out"]["all"]
        self.assertIsNone(empty["points_of_the_whole"])

    def test_a_table_of_another_split_is_refused(self):
        with self.assertRaises(ValueError):
            stats.judge([scored("x", self.plan)], self.tables, 256, self.plan)


if __name__ == "__main__":
    unittest.main()
