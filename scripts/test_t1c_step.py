"""Stage C: what a step checks before it does anything, and what it may print.

Needs lisjong-arena with its tests. The plans are invented; the segments themselves are
tested in `test_t1c_rounds` and `test_t1c_stable`. No game, model, teacher or real ledger.
"""

import contextlib
import io
import json
import platform
import tempfile
import unittest
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from unittest import mock

import _lisjong_native
import lisjong_arena
from lisjong_arena import seed_registry as registry
from lisjong_arena.miai_teacher import block
from lisjong_arena.miai_teacher.log_answers import analyzing

from scripts import t1c_config as tc
from scripts import t1c_limits as limits
from scripts import t1c_plan as plan
from scripts import t1c_rounds as rounds
from scripts import t1c_seeds as seeds
from scripts import t1c_stable as stable
from scripts import t1c_step as ts
from scripts import t1c_store as store
from scripts import test_t1c_teach as small
from scripts.test_t1c_config import document
from scripts.test_t1c_seeds import ARENA, LEARNING, reserved

BOT = small.own_test.BOT
MEASURED = {"arena": "synthetic", "host": {}}
ENVIRONMENT = ts.canonical_line(MEASURED)
# Numbers of this test only; nothing is played with them.
ROUNDS = tuple(tuple(range(n, n + plan.SEEDS)) for n in (1000, 1100, 1200))
SCREENING = tuple(range(1300, 1300 + plan.SCREENING_BLOCKS))
MAIN = tuple(range(1400, 1600))
KW = {"used_seconds": 0, "stored_bytes": 0, "started": 0, "boot": "synthetic"}


def plain(sealed) -> dict:
    """As in a config: JSON, without the sizes."""
    found = json.loads(json.dumps(asdict(sealed)))
    found.pop("sizes", None)
    return found


def asking_plan(**change) -> rounds.Plan:
    given = {
        "measured": tuple(seeds.DEVELOPMENT_SEEDS),
        "rounds": ROUNDS,
        "m0": {"turn": "0" * 64, "response": "1" * 64},
        "stage_b": {},
        "stable": small.STABLE,
        "teacher": rounds._digest(analyzing(BOT).to_document()),
        "arena_revision": ARENA,
        "environment": ENVIRONMENT,
    }
    return rounds.Plan(**{**given, **change})


def stable_plan(**change) -> stable.StablePlan:
    given = {
        "asking": asking_plan().digest,
        "asked": "a",
        "model": {},
        "measured": tuple(seeds.DEVELOPMENT_SEEDS),
        "screening": SCREENING,
        "stable": small.STABLE,
        "arena_revision": ARENA,
        "environment": ENVIRONMENT,
    }
    return stable.StablePlan(**{**given, **change})


def asked(following: str | None) -> rounds.State:
    learned = plan.Learned(frozenset(), "data", "model")
    return rounds.State(({"turn": "x"},), learned, (), "after", following)


class StepTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        (self.top / "root" / "journal").mkdir(parents=True)
        ledger, self.names = registry.new_ledger(), {}
        splits = zip(seeds.ROUNDS, ROUNDS, strict=True)
        splits = {**dict(splits), "SCREENING": SCREENING, "MAIN": MAIN}
        for split, numbers in splits.items():
            ledger, self.names[split] = reserved(ledger, split, numbers)
        registry.write_ledger(self.top / "ledger", ledger)
        self.git = {
            ("learning", "rev-parse"): LEARNING,
            ("arena", "rev-parse"): ARENA,
            ("learning", "status"): "",
            ("arena", "status"): "",
        }
        self.places = {
            "learning": ts.ROOT,
            "arena": Path(lisjong_arena.__file__).resolve().parents[2],
        }

        def git(folder, command, *_):
            [name] = [n for n, path in self.places.items() if path == folder]
            return self.git[name, command]

        for target, name, value in (
            (ts.sl, "git", git),
            (ts.tr, "read_bot", lambda _path: BOT),
            (block, "measure_environment", lambda _path: MEASURED),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def config(self, part="asking", pins=(), paths=(), **change) -> tc.Config:
        found = document(self.top)
        found["paths"] |= {n: str(p) for n, p in self.places.items()} | dict(paths)
        found["pins"] = {
            "learning": LEARNING,
            "arena": ARENA,
            "lisjong": _lisjong_native.SOURCE_REVISION,
            "python": platform.python_version(),
            "torch": version("torch"),
            **dict(pins),
        }
        found |= {
            "part": part,
            "asking": plain(asking_plan()),
            "stable": plain(stable_plan()) if part == "stable" else None,
            "allocations": self.names,
            **change,
        }
        path = self.top / "config.json"
        path.write_text(json.dumps(found))
        return tc.load(path)

    def at(self, module, state):
        return mock.patch.object(module, "state", lambda _run: state)

    # -- the plans ---------------------------------------------------------------------

    def test_the_plans_come_back_from_the_config(self):
        main = stable.MainPlan("a", "b", MAIN)
        run = ts.comparison(self.config("stable", main=plain(main)))
        self.assertEqual(run.plan, stable_plan())
        self.assertEqual(run.asked.plan, asking_plan())
        self.assertEqual(run.main, main)
        self.assertEqual(run.plan.digest, stable_plan().digest)
        self.assertEqual(run.asked.plan.digest, asking_plan().digest)
        self.assertEqual(run.root, self.top / "root")

    def test_a_plan_with_other_fields(self):
        good = plain(asking_plan())
        for value in (
            {**good, "sizes": {"seeds": 1}},
            {**good, "more": 1},
            {k: v for k, v in good.items() if k != "teacher"},
            [],
        ):
            with self.subTest(value=str(value)[:40]), self.assertRaises(ts.StepStop):
                ts._plan(rounds.Plan, value, "measured", "rounds")

    # -- this computer -----------------------------------------------------------------

    def test_only_what_was_pinned(self):
        config = self.config()
        _, run = ts.run_of(config)
        self.assertEqual(ts.identities(config, run), dict(config.pins))
        for name in tc.PINS:
            with self.subTest(pin=name), self.assertRaisesRegex(ts.StepStop, name):
                ts.identities(self.config(pins={name: "other"}), run)
        for name in ("learning", "arena"):
            wrong = self.config(paths={name: str(self.top / "elsewhere")})
            with self.subTest(path=name), self.assertRaises(ts.StepStop):
                ts.identities(wrong, run)
            with (
                self.subTest(dirty=name),
                mock.patch.dict(self.git, {(name, "status"): " M x"}),
                self.assertRaisesRegex(ts.StepStop, "not clean"),
            ):
                ts.identities(config, run)
        for change in (
            {"arena_revision": "c" * 40},
            {"environment": "other"},
            {"measured": tuple(seeds.DEVELOPMENT_SEEDS)[::-1]},
        ):
            other = replace(run, plan=replace(run.plan, **change))
            with (
                self.subTest(change=change),
                self.assertRaises((ts.StepStop, seeds.SeedStop)),
            ):
                ts.identities(config, other)

    def test_every_command_asks_first(self):
        config = self.config(pins={"torch": "other"})
        never = mock.Mock(side_effect=AssertionError("read before the check"))
        for name, command in ts.COMMANDS.items():
            with (
                self.subTest(command=name),
                mock.patch.multiple(rounds, state=never, perform=never),
                mock.patch.object(limits, "within", never),
                self.assertRaisesRegex(ts.StepStop, "torch"),
            ):
                command(config)

    # -- what comes next ---------------------------------------------------------------

    def test_what_the_launcher_records(self):
        config = self.config()
        state = asked("round-1-front")
        with self.at(rounds, state):
            found = ts.following(config)
        self.assertEqual(found["segment"], "round-1-front")
        self.assertIsNone(found["seal"])
        self.assertEqual(tuple(found["bindings"]), seeds.ROUNDS)
        self.assertEqual(found["plan"], asking_plan().digest)
        one = store.begin(
            self.top / "root",
            found["segment"],
            inputs=found["inputs"],
            plan=found["plan"],
            **KW,
        )
        rounds._require_own(ts.run_of(config)[1], one, state)
        json.dumps(found)  # it goes through a file

    def test_each_segment_of_stable_with_its_seeds(self):
        main = plain(stable.MainPlan("a", "b", MAIN))
        for segment, sealed, splits in (
            ("measure-stable", None, ("SCREENING",)),
            ("screening-verdict", None, ("SCREENING",)),
            ("main-1", main, ("SCREENING", "MAIN")),
            ("main-verdict", main, ("SCREENING", "MAIN")),
        ):
            with (
                self.subTest(segment=segment),
                self.at(stable, stable.State("after", segment)),
            ):
                found = ts.following(self.config("stable", main=sealed))
                self.assertEqual(tuple(found["bindings"]), splits)
                for split, binding in found["bindings"].items():
                    self.assertEqual(binding["allocation_identity"], self.names[split])

    def test_nothing_follows_without_its_allocation(self):
        for names in ({}, {**self.names, "ROUND-2": self.names["ROUND-1"]}):
            with (
                self.subTest(names=len(names)),
                self.at(rounds, asked("measure")),
                self.assertRaises((ts.StepStop, seeds.SeedStop)),
            ):
                ts.following(self.config(allocations=names))

    def test_the_other_part(self):
        with (
            self.at(rounds, asked("screening")),
            self.assertRaisesRegex(ts.StepStop, "other part"),
        ):
            ts.following(self.config())

    def test_the_end_and_the_seal(self):
        with self.at(rounds, asked(None)):
            found = ts.following(self.config())
        self.assertEqual(found, {"segment": None, "seal": None})
        with self.at(stable, stable.State("after", None, seal=200)):
            found = ts.following(self.config("stable"))
        self.assertEqual(found, {"segment": None, "seal": 200})

    # -- the segment -------------------------------------------------------------------

    def test_the_last_attempt_is_performed(self):
        config = self.config()
        with self.assertRaisesRegex(ts.StepStop, "no attempt"):
            ts.perform(config)
        for segment in ("measure", "repeat-m0"):
            one = store.begin(self.top / "root", segment, inputs="i", plan="p", **KW)
        with mock.patch.object(rounds, "perform") as performed:
            ts.perform(config)
        self.assertEqual(performed.call_args[0][1], one)

    # -- the results -------------------------------------------------------------------

    def used(self):
        return mock.patch.object(
            limits,
            "within",
            lambda _root: mock.Mock(seconds={"asking": 5.0}, stored_bytes=7),
        )

    def test_no_result_over_a_limit(self):
        never = mock.Mock(side_effect=AssertionError("read before the limits"))
        over = mock.Mock(side_effect=limits.LimitStop("over"))
        for part, module in (("asking", rounds), ("stable", stable)):
            with (
                self.subTest(part=part),
                mock.patch.object(limits, "within", over),
                mock.patch.object(module, "state", never),
                mock.patch.object(stable, "result", never),
                self.assertRaises(limits.LimitStop),
            ):
                ts.report(self.config(part))

    def test_no_result_before_the_end(self):
        for part, module, state in (
            ("asking", rounds, asked("round-2-front")),
            ("stable", stable, stable.State("after", "screening")),
            ("stable", stable, stable.State("after", None, seal=200)),
        ):
            with (
                self.subTest(state=state),
                self.used(),
                self.at(module, state),
                mock.patch.object(stable, "result") as result,
                self.assertRaisesRegex(ts.StepStop, "not over"),
            ):
                ts.report(self.config(part))
            result.assert_not_called()

    def test_the_results(self):
        names = ("round", "update", "agreed", "added", "by_family", "models")
        verdict = {name: name for name in names}
        root = self.top / "root"
        one = store.begin(root, rounds.back(1), inputs="i", plan="p", **KW)
        data = {**verdict, "schema": rounds.VERDICT, "positions": ["secret"]}
        data = json.dumps(data).encode()
        store.save(one.folder(root), "verdict", data, rounds.canonical)
        store.confirm(root, one, rounds.canonical, ["verdict"])
        with self.used(), self.at(rounds, asked(None)):
            found = ts.report(self.config())
        self.assertEqual(found["rounds"], [verdict])
        self.assertEqual(found["model"], {"turn": "x"})
        self.assertEqual(found["used_seconds"], {"asking": 5.0})
        self.assertNotIn("secret", json.dumps(found))
        over = stable.State("after", None, verdict="NO-GO")
        with (
            self.used(),
            self.at(stable, over),
            mock.patch.object(stable, "result", lambda _run: {"judged": 1}),
        ):
            found = ts.report(self.config("stable"))
        self.assertEqual((found["judged"], found["stored_bytes"]), (1, 7))

    def test_the_command(self):
        self.config()
        said = io.StringIO()
        with (
            mock.patch.object(ts.tr, "forbid_network") as forbidden,
            mock.patch.object(ts.tr.fit, "one_thread") as threads,
            self.at(rounds, asked(None)),
            contextlib.redirect_stdout(said),
        ):
            self.assertEqual(ts.main(["next", str(self.top / "config.json")]), 0)
        forbidden.assert_called_once_with()
        threads.assert_called_once_with()
        self.assertEqual(json.loads(said.getvalue()), {"segment": None, "seal": None})


if __name__ == "__main__":
    unittest.main()
