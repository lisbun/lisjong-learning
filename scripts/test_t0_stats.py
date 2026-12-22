"""T0 cost and support rules on made-up records. Standard library only."""

import copy
import unittest

from scripts import t0_stats as st

RULE = st.Rule()
TEACHERS = ((1, "x"), (2, "y"))


def game(n, opportunities, per_game, per_decision, *, seats, supported=True, **kw):
    seconds = per_game + per_decision * opportunities
    clocks = {"wall": seconds, "cpu": seconds}
    return {
        "game_id": f"g{n}",
        "supported": supported,
        "reason": None if supported else "r",
        "rounds": 10,
        "opportunities": opportunities if supported else 0,
        "unresolved": [],
        "load": {"wall": 0.5, "cpu": 0.25},
        "materialize": clocks,
        "seats": seats,
        **kw,
    }


def seat(bot, support=None, *, category=st.SELECTED, n=0, **kw):
    return {
        "seat": n,
        "bot": bot,
        "category": category,
        "support": support or {},
        "forced_by_family": {},
        "choices": 100,
        "forced": 5,
        "explicit_passes": 1,
        "replayed_passes": 2,
        **kw,
    }


def arms(per_game, per_decision, games=10):
    """A: one seat with 100 decisions; B: four with 400 and up."""
    a = [game(n, 100, per_game, per_decision, seats=[seat(1)]) for n in range(games)]
    others = [seat(8, category=st.OTHER, n=k) for k in (1, 2, 3)]
    b = [
        game(n, 400 + n, per_game, per_decision, seats=[seat(1), *others])
        for n in range(games)
    ]
    return a, b


class CostTests(unittest.TestCase):
    def test_the_two_parts_and_the_scenarios(self):
        got = st.cost(*arms(2.0, 0.01), RULE)
        self.assertEqual(got["day_decisions"], 196500)
        for clock, load in (("wall", 0.5), ("cpu", 0.25)):
            c = got["clocks"][clock]
            self.assertAlmostEqual(c["fits"]["whole"]["per_game"], 2.0)
            self.assertAlmostEqual(c["fits"]["whole"]["per_decision"], 0.01)
            low, high = c["day_hours"]["whole"]
            self.assertAlmostEqual(low * 3600, 492 * (2 + load) + 1965)
            self.assertAlmostEqual(high * 3600, 1965 * (2 + load) + 1965)
            self.assertAlmostEqual(c["a"]["median"], 3.0)
        self.assertEqual(got["verdict"], st.FAST)

    def test_over_the_limit_and_across_it(self):
        self.assertEqual(st.cost(*arms(60.0, 0.01), RULE)["verdict"], st.SLOW)
        self.assertEqual(st.cost(*arms(20.0, 0.01), RULE)["verdict"], st.HOLD)

    def test_clocks_that_disagree_or_fits_that_make_no_sense_hold(self):
        a, b = arms(2.0, 0.01)
        slow = copy.deepcopy((a, b))
        for r in (*slow[0], *slow[1]):
            r["materialize"]["wall"] += 60
        self.assertEqual(st.cost(*slow, RULE)["verdict"], st.HOLD)
        for n, r in enumerate(b):  # B as fast as A: no cost per decision
            r["materialize"] = dict(a[n]["materialize"])
        self.assertEqual(st.cost(a, b, RULE)["verdict"], st.HOLD)
        a, b = arms(0.0, 0.01)
        for r in b:
            r["materialize"] = {k: v * 3 for k, v in r["materialize"].items()}
        got = st.cost(a, b, RULE)
        self.assertLess(got["clocks"]["cpu"]["fits"]["whole"]["per_game"], 0)
        self.assertEqual(got["verdict"], st.HOLD)

    def test_halves_that_disagree_hold(self):
        a, b = arms(2.0, 0.01)
        for r in b[::2]:
            r["materialize"] = {k: v + 6.0 for k, v in r["materialize"].items()}
        self.assertEqual(st.cost(a, b, RULE)["verdict"], st.HOLD)

    def test_an_excluded_game_is_in_no_difference(self):
        a, b = arms(2.0, 0.01)
        whole = st.cost(a, b, RULE)["clocks"]["cpu"]["fits"]["whole"]
        b[3] = game(3, 0, 999.0, 0.0, seats=b[3]["seats"], supported=False)
        got = st.cost(a, b, RULE)
        self.assertEqual(got["games"], {"all": 10, "both_arms": 9})
        fit = got["clocks"]["cpu"]["fits"]["whole"]
        for name, value in whole.items():
            self.assertAlmostEqual(fit[name], value)

    def test_nearest_rank(self):
        spread = st._spread(list(range(1, 141)))
        self.assertEqual((spread["p95"], spread["max"]), (133, 140))


class SupportTests(unittest.TestCase):
    def games(self, n, support, bot=1, **kw):
        return [game(i, 100, 1, 1, seats=[seat(bot, support)], **kw) for i in range(n)]

    def of(self, records, family, bots=(1, 2)):
        return st.support(records, set(bots), RULE)[family]

    def test_the_floors(self):
        for games, each, passes in (
            (50, (20, 5), True),
            (49, (30, 5), False),  # games
            (50, (19, 5), False),  # opportunities
            (60, (20, 0), False),  # never selected
            (60, (20, 20), False),  # never declined
        ):
            with self.subTest(games=games, each=each):
                got = self.of(self.games(games, {"pon": each}), "pon")
                self.assertIs(got["passes"], passes)
                self.assertEqual(got["offered"], games * each[0])

    def test_a_discard_needs_opportunities_and_games_only(self):
        got = self.of(self.games(50, {"discard": (20, 20)}), "discard")
        self.assertTrue(got["passes"])
        self.assertFalse(
            self.of(self.games(49, {"discard": (30, 30)}), "discard")["passes"]
        )

    def test_an_action_never_offered_does_not_pass(self):
        got = self.of(self.games(60, {}), "kakan")
        self.assertIsNone(got["max_unknown_rate"])
        self.assertFalse(got["passes"])

    def test_unknown_answers_count_against_responses_only(self):
        kw = {"unresolved": [[st.AMBIGUOUS_PASS, 1]]}
        support = {"ron": (20, 5), "reach": (20, 5)}
        records = self.games(50, support, **kw)
        ron, reach = self.of(records, "ron"), self.of(records, "reach")
        self.assertEqual((ron["unknown"], reach["unknown"]), (50, 0))
        self.assertAlmostEqual(ron["max_unknown_rate"], 50 / 1050)
        self.assertTrue(ron["passes"])
        for r in records[:3]:
            r["unresolved"][0][1] = 2
        self.assertFalse(self.of(records, "ron")["passes"])
        # A reason that does not say what was offered counts against everything.
        other = self.games(50, support, unresolved=[["something", 2]])
        self.assertFalse(self.of(other, "reach")["passes"])

    def test_two_teachers_at_a_table_share_one_unknown(self):
        both = [seat(1, {"ron": (10, 1)}), seat(2, {"ron": (10, 1)}, n=1)]
        records = [game(0, 1, 1, 1, seats=both, unresolved=[[st.AMBIGUOUS_PASS, 1]])]
        for bots, offered in (((1,), 10), ((2,), 10), ((1, 2), 20)):
            got = self.of(records, "ron", bots)
            self.assertEqual((got["unknown"], got["offered"]), (1, offered))
            self.assertEqual((got["games"]["offered"], got["seats"]), (1, len(bots)))

    def test_seats_that_were_not_selected_never_count(self):
        extra = seat(1, {"ron": (999, 9)}, category=st.KNOWN)
        records = [game(0, 1, 1, 1, seats=[extra])]
        self.assertEqual(self.of(records, "ron")["offered"], 0)


class JudgeTests(unittest.TestCase):
    def test_exclusions_are_said_with_both_denominators(self):
        a, b = arms(2.0, 0.01)
        b[0] = {**b[0], "supported": False, "reason": "r"}
        b[1]["unresolved"] = [["u", 2]]
        got = st.judge(a, b, {"g0", "g1"}, TEACHERS, RULE)
        self.assertEqual(
            got["b_excluded"],
            {"games": 1, "by_reason": {"r": 1}, "teacher_seats": {"1": 1}},
        )
        self.assertEqual(got["unresolved"], {"a": {}, "b": {"u": 2}})
        self.assertEqual(got["cost"]["games"], {"all": 10, "both_arms": 9})
        self.assertEqual(set(got["support"]), {"10_games", "2_games"})
        self.assertEqual(
            set(got["support"]["2_games"]),
            {"all_teachers", "operator_x", "operator_y", "bot_1", "bot_2"},
        )
        self.assertEqual(
            got["passes"], {"explicit": 10, "confirmed_by_replay": 20, "ambiguous": 0}
        )
        self.assertEqual(got["population"]["b_diagnostic_only"][st.OTHER]["seats"], 30)


if __name__ == "__main__":
    unittest.main()
