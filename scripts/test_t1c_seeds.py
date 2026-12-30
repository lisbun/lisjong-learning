"""Stage C: the seeds against a made-up ledger. No real ledger is read. Needs Arena."""

import tempfile
import unittest
from pathlib import Path

from lisjong_arena import seed_registry as registry

from scripts import t1c_seeds as ts

ARENA, LEARNING = "a" * 40, "b" * 40
# Numbers of this test only; nothing is played with them.
SEEDS = {
    "ROUND-1": tuple(range(100, 134)),
    "ROUND-2": tuple(range(134, 168)),
    "ROUND-3": tuple(range(168, 202)),
    "SCREENING": tuple(range(202, 222)),
    "MAIN": tuple(range(222, 422)),
}


def reserved(ledger, split: str, seeds, **change):
    given = {
        "owner_issue": ts.OWNER_ISSUE,
        "protocol": ts.PROTOCOL,
        "seed_domain": ts.SEED_DOMAIN,
        "purpose": "a test",
        "population": ts.POPULATION,
        "split": split,
        "seeds": seeds,
        "arena_revision": ARENA,
        "protocol_revision": LEARNING,
        "provenance_reference": "a test",
        "allocation_timestamp": "2026-01-01T00:00:00Z",
    }
    ledger, record = registry.reserve_allocation(ledger, **{**given, **change})
    return ledger, record["allocation_identity"]


class SeedsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "ledger.json"
        self.ledger, self.names = registry.new_ledger(), {}
        for split, seeds in SEEDS.items():
            self.ledger, self.names[split] = reserved(self.ledger, split, seeds)

    def authorize(self, segment: str, seeds=None, names=None, ledger=None, **more):
        registry.write_ledger(self.path, ledger or self.ledger)
        needed = ts.splits_of(segment)
        return ts.authorize(
            self.path,
            segment,
            {s: SEEDS[s] for s in needed} if seeds is None else seeds,
            {s: self.names[s] for s in needed} if names is None else names,
            **{"arena_revision": ARENA, "learning_revision": LEARNING, **more},
        )

    def test_each_part_needs_its_own(self):
        for segment, needed in {
            "measure": ts.ROUNDS,
            "round-3-back": ts.ROUNDS,
            "measure-stable": ("SCREENING",),
            "screening": ("SCREENING",),
            "screening-verdict": ("SCREENING",),
            "main-1": ("SCREENING", "MAIN"),
            "main-verdict": ("SCREENING", "MAIN"),
        }.items():
            with self.subTest(segment=segment):
                found = self.authorize(segment)
                self.assertEqual(tuple(found), needed)
                for split, binding in found.items():
                    self.assertEqual(binding["allocation_identity"], self.names[split])
                    registry.validate_binding_shape(binding, seeds=SEEDS[split])

    def test_seeds_that_are_not_those_of_the_plan(self):
        good = {s: SEEDS[s] for s in ts.ROUNDS}
        first = SEEDS["ROUND-1"]
        for name, seeds in {
            "one other": {**good, "ROUND-1": (99, *first[1:])},
            "one less": {**good, "ROUND-1": first[1:]},
            "another order": {**good, "ROUND-1": first[::-1]},
            "a split less": {s: good[s] for s in ts.ROUNDS[:2]},
            "exchanged": {**good, "ROUND-1": good["ROUND-2"], "ROUND-2": first},
        }.items():
            with self.subTest(name=name), self.assertRaises(ts.SeedStop):
                self.authorize("measure", seeds=seeds)

    def test_allocations_that_are_not_those_of_the_stage(self):
        good = {s: self.names[s] for s in ts.ROUNDS}
        for name, names in {
            "exchanged": {**good, "ROUND-1": good["ROUND-2"]},
            "unknown": {**good, "ROUND-1": "0" * 64},
            "no digest": {**good, "ROUND-1": "ROUND-1"},
            "one less": {s: good[s] for s in ts.ROUNDS[:2]},
            "one more": {**good, "MAIN": self.names["MAIN"]},
        }.items():
            with self.subTest(name=name), self.assertRaises(ts.SeedStop):
                self.authorize("measure", names=names)
        for name, change in {
            "issue": {"owner_issue": "lisbun/lisjong-arena#1"},
            "protocol": {"protocol": "other"},
            "population": {"population": "other"},
            "split": {"split": "MAIN"},
            "domain": {"seed_domain": registry.RIICHIENV_HALF_HANCHAN_SEED_DOMAIN},
            "Arena": {"arena_revision": "c" * 40},
            "scripts": {"protocol_revision": "c" * 40},
        }.items():
            seeds = SEEDS["SCREENING"]
            given = {"split": "SCREENING", **change}
            ledger, own = reserved(
                registry.new_ledger(), given.pop("split"), seeds, **given
            )
            with self.subTest(name=name), self.assertRaises(ts.SeedStop):
                self.authorize("screening", names={"SCREENING": own}, ledger=ledger)

    def test_only_unused_seeds(self):
        for state in (registry.COMMITTED, registry.RETIRED):
            ledger = registry.transition_allocation(
                self.ledger, self.names["SCREENING"], state=state
            )
            for segment in ("screening", "main-1"):
                with (
                    self.subTest(state=state, segment=segment),
                    self.assertRaises(ts.SeedStop),
                ):
                    self.authorize(segment, ledger=ledger)
            self.authorize("measure", ledger=ledger)

    def test_other_versions_than_those_that_run(self):
        for change in ({"arena_revision": "c" * 40}, {"learning_revision": "c" * 40}):
            with self.subTest(change=change), self.assertRaises(ts.SeedStop):
                self.authorize("screening", **change)

    def test_a_ledger_that_cannot_be_read(self):
        self.authorize("screening")
        for text in ("", "{}"):
            self.path.write_text(text)
            with self.subTest(text=text), self.assertRaises(ts.SeedStop):
                ts.authorize(
                    self.path,
                    "screening",
                    {"SCREENING": SEEDS["SCREENING"]},
                    {"SCREENING": self.names["SCREENING"]},
                    arena_revision=ARENA,
                    learning_revision=LEARNING,
                )

    def test_the_known_seeds_are_only_for_the_time(self):
        ts.require_measured((472_005, 472_006))
        for wrong in ((472_006, 472_005), (472_005,), (100, 101)):
            with self.subTest(wrong=wrong), self.assertRaises(ts.SeedStop):
                ts.require_measured(wrong)
        seeds = (*range(500, 519), 472_005)
        ledger, own = reserved(self.ledger, "SCREENING", seeds)
        with self.assertRaises(ts.SeedStop):
            self.authorize(
                "screening", {"SCREENING": seeds}, {"SCREENING": own}, ledger
            )


if __name__ == "__main__":
    unittest.main()
