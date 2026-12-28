"""T1 stage B from the first step to the last, on synthetic games and a fake teacher.

`cargo build --release --locked` first; needs torch, and the tests of the Arena checkout
on PYTHONPATH. The two classes are independent: run them at the same time.
PYTHONPATH=<arena>/tests python -m unittest scripts.test_t1b_run.WholeRunTest
PYTHONPATH=<arena>/tests python -m unittest scripts.test_t1b_run.PartsTest
"""

import gzip
import json
import multiprocessing
import os
import shutil
import signal
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from _miai_teacher_log_fixtures import FakeLogTeacher, riichi_log, script_of
from lisjong.action_vocabulary import encode_action
from lisjong.learning.l2a_encoding import ENCODING_M1
from lisjong.policy_contract import DecisionContext, DiscardAction, RiichiAction
from lisjong_arena.miai_teacher import log_answers as teacher
from lisjong_arena.miai_teacher.errors import TeacherStop
from lisjong_arena.policy_catalog import create_placement_aware_speed_call

from adapters import miai_inputs as inputs
from adapters.run import Stop
from scripts import s2_data
from scripts import t1b_data as td
from scripts import t1b_fit as fit
from scripts import t1b_fixture as fx
from scripts import t1b_plan as tp
from scripts import t1b_run as tr
from scripts import t1b_scope as ts

SPAWN = multiprocessing.get_context("spawn")


def _open(run, start, queue) -> None:
    start.wait()
    try:
        tr.open_select(run)
        queue.put("opened")
    except Stop as error:
        queue.put(str(error))


def _open_and_die(run) -> None:
    tr.open_select(run)
    os.kill(os.getpid(), signal.SIGKILL)


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fit.one_thread()
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name) / "fixture"
        fx.build(cls.root)
        cls.run_ = fx.run_of(cls.root)

    def copy(self, *without: str) -> tr.Run:
        """The run with a copy of its output, but for some files."""
        out = Path(tempfile.mkdtemp(dir=self.root)) / "out"
        shutil.copytree(
            self.run_.out, out, ignore=lambda _, names: {*without} & {*names}
        )
        return replace(self.run_, out=out)

    def assertStop(self, text, function, *args):
        with self.assertRaisesRegex(Stop, text):
            function(*args)


SELECTED = (tr.OPENED, "started-select.json", "step-select.json", "scores.jsonl.gz")
SELECTED += ("result.json", "started-verify.json", "step-verify.json")


class WholeRunTest(Case):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.records = {}
        for name in tr.STEPS:
            cls.records[name] = found = tr.step(cls.run_, name)
            if name == "learn":  # as the launcher does
                cls.run_ = replace(cls.run_, frozen=found["frozen"])

    def test_everything_was_asked_and_scored(self):
        found, plan = self.records, self.run_.config.plan
        self.assertEqual(found["ask-first"]["seats"], 4 * plan.first_tables)
        asked = found["ask-first"]["asked"] + found["ask-rest"]["asked"]
        self.assertEqual(asked, 4 * plan.tables + plan.replayed_seats)
        kept = td.load_json(self.run_.out / "scope.json")["kept"]
        self.assertEqual(kept, ["discard", "chi", "pon", "reach"])
        with gzip.open(self.run_.out / "scores.jsonl.gz") as handle:
            rows = [json.loads(line) for line in handle]
        self.assertEqual(len(rows), found["select"]["decisions"])
        self.assertEqual({r["head"] for r in rows}, set(tp.HEADS))
        self.assertEqual(
            {r["table"] for r in rows},
            {t.game.game_id for t in self.run_.tables(s2_data.SELECT)},
        )
        names = {*tp.model_names(plan), tp.LINEAR}
        for row in rows:
            self.assertEqual(set(row["scores"]), names)
            self.assertAlmostEqual(sum(row["target"]), 1, 9)
            self.assertIn(row["parent"], row["ids"])
        riichi = [r for r in rows if "reach" in r["families"]]
        self.assertTrue(riichi)
        for row in riichi:
            self.assertEqual(row["families"][row["ids"].index(row["parent"])], "reach")
            self.assertIn(row["parent_tile"], row["same"])

    def test_a_riichi_that_was_left_out_is_kept_with_a_zero(self):
        """Every game of the fixture has one: all tiles in the odd ones, else a part."""
        with gzip.open(self.run_.out / "scores.jsonl.gz") as handle:
            rows = [json.loads(line) for line in handle]
        left = [r for r in rows if r.get("left_out")]
        kinds = Counter(r["left_out"] for r in left)
        self.assertEqual(set(kinds), {"all", "part"})
        for row in left:
            at = row["families"].index("reach")
            self.assertEqual(row["target"][at] == 0, row["left_out"] == "all")
            self.assertEqual(row["parent"], row["ids"][at])
            if row["left_out"] == "all":
                self.assertNotEqual(row["teacher"], row["ids"][at])
        reports = td.load_json(self.run_.out / "result.json")["heads"]["turn"]
        for step, tables in (("learn", 7), ("select", 3)):
            found = self.records[step]["riichi_left_out"]
            self.assertEqual(sum(f["decisions"] for f in found.values()), tables)
            for kind, counts in found.items():
                self.assertEqual(counts["of_a_network"], counts["decisions"])
                self.assertEqual(counts["tables"], counts["decisions"])
                if step == "select":
                    report = reports["reports"]["riichi_left_out"][kind]
                    self.assertEqual(counts["of_a_network"], kinds[kind])
                    self.assertEqual(report["decisions"], kinds[kind])
                    self.assertEqual(report["tables"], counts["tables"])

    def test_verify_compares_the_mark_with_the_saved_answers(self):
        run = self.copy("started-verify.json", "step-verify.json")
        path = run.out / "scores.jsonl.gz"
        text = gzip.decompress(path.read_bytes())
        self.assertIn(b'"left_out": "part"', text)
        changed = text.replace(b'"left_out": "part"', b'"left_out": "all"', 1)
        path.write_bytes(gzip.compress(changed, 6, mtime=0))
        result = json.dumps(tr.judge(run, tr.frozen(run)), sort_keys=True)
        (run.out / "result.json").write_text(result)
        self.assertStop("scored decision differs", tr.verify, run)

    def test_the_frozen_record_binds_every_model(self):
        found = td.load_json(self.run_.out / tr.FROZEN)
        for head, record in found["heads"].items():
            files = {p.name for p in (self.run_.out / "models" / head).iterdir()}
            self.assertEqual(files, set(record["models"]))
            best = {
                w: min(
                    sum(c) / 3
                    for c in zip(
                        *(record["curves"][tp.model_name(7, w, i)] for i in tp.INITS),
                        strict=True,
                    )
                )
                for w in (8, 16)
            }
            self.assertEqual(record["width"], min(best, key=lambda w: (best[w], w)))
        self.assertStop("changed", tr.frozen, self._changed_model())

    def _changed_model(self) -> tr.Run:
        run = self.copy(*SELECTED)
        path = run.out / "models/turn" / tp.LINEAR
        path.write_bytes(path.read_bytes()[:-1] + b"\x01")
        return run

    def _refrozen(self, change) -> tr.Run:
        """The run with another frozen record, and the launcher believing in it."""
        run = self.copy(*SELECTED)
        document = td.load_json(run.out / tr.FROZEN)
        change(document)
        encoded = json.dumps(document, sort_keys=True).encode()
        (run.out / tr.FROZEN).write_bytes(encoded)
        return replace(run, frozen=sha256(encoded).hexdigest())

    def test_nothing_but_the_record_of_learn_opens_select(self):
        def other_width(d):
            turn = d["heads"]["turn"]
            turn["width"] = 24 - turn["width"]

        def other_epoch(d):
            epochs = d["heads"]["turn"]["epochs"]
            epochs["7-8"] = 3 - epochs["7-8"]

        cases = {
            "networks are not those": [
                lambda d: d.update(kept=["discard"], heads={}),
                lambda d: d.update(kept=[], heads={}),
                lambda d: d["heads"].pop("response"),
                lambda d: d.update(kept=["discard"]),
            ],
            "not one of the rules": [
                lambda d: d.update(kept=["chi", "discard", "pon", "reach"]),
                lambda d: d["kept"].append("kakan"),
            ],
            "does not follow": [other_width, other_epoch],
            "a model is missing": [lambda d: d["heads"]["turn"]["models"].popitem()],
            "another teacher": [lambda d: d.update(teacher="0" * 64)],
        }
        for text, changes in cases.items():
            for change in changes:
                run = self._refrozen(change)
                pins = {
                    "the launcher believes it": (run, text),
                    "the launcher does not": (
                        replace(run, frozen=self.run_.frozen),
                        "not the one that learn left",
                    ),
                }
                for name, (pinned, message) in pins.items():
                    with self.subTest(text, pin=name):
                        self.assertStop(message, tr.open_select, pinned)
                        self.assertFalse((run.out / tr.OPENED).exists())
        run = replace(self.copy(*SELECTED), frozen=None)
        self.assertStop("nobody says", tr.step, run, "select")
        self.assertFalse((run.out / tr.OPENED).exists())

    def test_a_record_changed_after_the_opening_stops_everything_later(self):
        run = self.copy(*SELECTED)
        tr.open_select(run)
        encoded = (run.out / tr.FROZEN).read_bytes()
        (run.out / tr.FROZEN).write_bytes(encoded.replace(b'"kept"', b'"kept" '))
        self.assertStop("not the one that learn left", tr.frozen, run)
        other = replace(run, frozen="0" * 64)
        self.assertStop("for other models", tr.select_raws, other, [])
        self.assertStop("for other models", tr.judge, other, {"heads": {}})
        (run.out / tr.FROZEN).write_bytes(encoded)
        found = tr.frozen(run)
        path = run.out / "models/turn" / tp.LINEAR
        path.write_bytes(path.read_bytes()[:-1] + b"\x01")
        table = self.run_.tables(s2_data.SELECT)[0]
        self.assertStop("model changed", tr._score, (run, table, found))

    def test_no_step_runs_twice_or_early(self):
        for name in tr.STEPS[1:]:
            self.assertStop("started before", tr.step, self.run_, name)
        self.assertStop(
            "ask-rest is not done", tr.step, self.copy("step-ask-rest.json"), "learn"
        )

    def test_select_stays_closed_before_the_models_are_frozen(self):
        run = self.copy(*SELECTED, tr.FROZEN)
        self.assertStop("not frozen", tr.step, run, "select")
        self.assertFalse((run.out / tr.OPENED).exists())
        # A changed model does not open it either.
        run = self._changed_model()
        self.assertStop("changed", tr.open_select, run)
        self.assertFalse((run.out / tr.OPENED).exists())

    def test_select_opens_once_even_for_many_at_once(self):
        run = self.copy(*SELECTED)
        start, queue = SPAWN.Event(), SPAWN.Queue()
        jobs = [SPAWN.Process(target=_open, args=(run, start, queue)) for _ in range(4)]
        for job in jobs:
            job.start()
        start.set()
        found = Counter(queue.get(timeout=60) for _ in jobs)
        for job in jobs:
            job.join()
        self.assertEqual(found.pop("opened"), 1)
        self.assertEqual(list(found.values()), [3])
        self.assertStop("another run", tr.select_raws, run, [])
        self.assertStop("opened before", tr.step, run, "select")

    def test_a_kill_right_after_the_mark_closes_it_for_good(self):
        run = self.copy(*SELECTED)
        job = SPAWN.Process(target=_open_and_die, args=(run,))
        job.start()
        job.join()
        self.assertEqual(job.exitcode, -signal.SIGKILL)
        self.assertStop("opened before", tr.step, run, "select")

    def test_verify_finds_a_change(self):
        later = ("started-verify.json", "step-verify.json")
        self.assertEqual(
            tr.verify(self.copy(*later))["result"], self.records["verify"]["result"]
        )
        run = self.copy(*later)
        text = (run.out / "result.json").read_text()
        (run.out / "result.json").write_text(text.replace("0.02", "0.03", 1))
        self.assertStop("does not follow", tr.verify, run)
        run = self.copy(*later)
        path = min(run.answers.glob("*.lines.gz"))
        path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()) + b" "))
        self.assertStop("changed after it was saved", tr.verify, run)

    def test_verify_wants_every_seat(self):
        later = ("started-verify.json", "step-verify.json")
        self.assertEqual(self.records["verify"]["seats"], 4 * (7 + 3))
        # A TRAIN seat is in no scored decision; its files count all the same.
        seat = f"{self.run_.tables()[0].game.game_id}.2"
        for lost in ((f"{seat}.json", f"{seat}.lines.gz"), (f"{seat}.lines.gz",)):
            run = self.copy(*later, *lost)
            self.assertStop("not those of every seat", tr.verify, run)
        run = self.copy(*later)
        path = run.answers / f"{seat}.json"
        path.write_text(path.read_text() + " ")
        self.assertStop("changed after it was saved", tr.verify, run)
        self.assertStop("changed after it was saved", tr.learn, run)

    def test_an_answer_that_does_not_fit_stops(self):
        table = self.run_.tables()[0]
        identity = td.load_json(self.run_.out / tr.FROZEN)["teacher"]
        gid = table.game.game_id

        def drop(d):
            del d["answers"][3]

        def share(d):
            d["answers"][3]["probabilities"][0][1] += 0.01

        def add(d):
            d["answers"].append(d["answers"][-1] | {"round_ordinal": 99})

        def left(d):
            return next(a for a in d["answers"] if a["supplied"])

        def round_(d):
            d["answers"][3]["round_ordinal"] += 50

        for text, change in (
            ("without an answer", drop),
            ("shares|does not follow", share),
            ("does not follow", add),
            ("without an answer", round_),
            ("does not follow", lambda d: left(d).update(supplied=[])),
            ("does not follow", lambda d: left(d)["declarations"].pop()),
            ("another teacher", lambda d: d.update(teacher="x")),
        ):
            with self.subTest(text):
                run = self.copy()
                path = td.answer_path(run.answers, gid, 0)
                document = td.load_json(path)
                change(document)
                path.write_text(json.dumps(document))
                with run.raws([table]) as raws:
                    self.assertStop(text, td.taught, table, raws, run.answers, identity)
        self.partly_lost(identity)
        # The restored hand has the last word, not the lines that the teacher got.
        with (
            patch.object(td, "living_declarations", lambda _t, _m, declared: declared),
            self.run_.raws([table]) as raws,
        ):
            self.assertStop(
                "supplied tiles",
                td.taught,
                table,
                raws,
                self.run_.answers,
                identity,
            )

    def partly_lost(self, identity: str) -> None:
        """A supplied tile lost with its mark, and one recorded twice, in both splits."""
        splits = (s2_data.TRAIN, s2_data.SELECT)
        found = set()
        for split, table in ((s, t) for s in splits for t in self.run_.tables(s)):
            gid = table.game.game_id
            path = td.answer_path(self.run_.answers, gid, 0)
            document = td.load_json(path)
            part = [
                a
                for a in document["answers"]
                if td.left_out(a["supplied"], a["declarations"]) == "part"
            ]
            if not part:
                continue
            found.add(split)
            [answer] = part
            [gone] = answer["supplied"]
            whole = answer["declarations"]
            for text, tiles, marks in (
                ("not all the legal", [x for x in whole if x[0] != gone], []),
                ("does not follow", [*whole, [gone, 0.0]], [gone]),
            ):
                with self.subTest(text, split=split):
                    run = self.copy()
                    answer.update(declarations=tiles, supplied=marks)
                    td.answer_path(run.answers, gid, 0).write_text(json.dumps(document))
                    if not marks:  # everything else about this record is in order
                        td.saved(run.answers, gid, 0, identity)
                    with run.raws([table]) as raws:
                        self.assertStop(
                            text, td.taught, table, raws, run.answers, identity
                        )
        self.assertEqual(found, {*splits})


class PartsTest(Case):
    def changed(self, name: str, old: str, new: str) -> tr.Run:
        """The run with one saved record changed, and its digest pinned again."""
        path = Path(tempfile.mkdtemp(dir=self.root)) / name
        path.write_text((self.root / name).read_text().replace(old, new, 1))
        digest = sha256(path.read_bytes()).hexdigest()
        field, pin = {
            "t0.jsonl": ("t0_records", "t0_records"),
            "s2.json": ("s2_result", "s2_result"),
        }[name]
        config = replace(self.run_.config, **{pin: digest})
        return replace(self.run_, **{field: path}, config=config)

    def test_a_train_game_that_differs_from_t0_stops(self):
        run = self.changed("t0.jsonl", '"choices": ', '"choices": 1')
        self.assertStop("differs from T0 in seats", tr.restore, run)

    def test_a_select_seat_that_differs_from_s2_stops(self):
        table = self.run_.tables(s2_data.SELECT)[0]
        saved = next(
            g
            for g in td.load_json(self.root / "s2.json")["games"]
            if g["game_id"] == table.game.game_id
        )
        saved = {
            k: saved[k]
            for k in ("decisions", "forced", "ordinary_discards", "unresolved")
        }
        with self.run_.raws([table]) as raws:
            self.assertGreater(td.same_as_s2(table, raws, saved)["choices"], 0)
            saved["forced"] += 1
            self.assertStop("counts of S2", td.same_as_s2, table, raws, saved)

    def test_train_readers_do_not_know_select(self):
        other = self.run_.tables(s2_data.SELECT)[0]
        with self.run_.raws(self.run_.tables()) as raws:
            self.assertStop("stays closed", raws.read, other.game)

    def test_the_real_games_need_the_fixed_config_and_the_real_teacher(self):
        real = json.dumps({"synthetic": "but called real"}).encode()
        digest = sha256(real).hexdigest()
        source = Path(tempfile.mkdtemp(dir=self.root))
        (source / "manifest.json").write_bytes(real)
        original = s2_data.DataPlan
        changed = replace(original(), parent_manifest=digest)
        self.addCleanup(setattr, s2_data, "DataPlan", original)
        s2_data.DataPlan = lambda: changed
        run = replace(self.run_, source=source)
        self.assertStop("fixed config", tr.identities, run)
        run = replace(run, config=td.CONFIG)
        self.assertStop("fixed config", tr.identities, run)  # an invented teacher
        self.assertStop("limits", tr.identities, replace(run, launch=None))
        s2_data.DataPlan = original
        self.assertStop(
            "fixed config", tr.identities, replace(self.run_, config=td.CONFIG)
        )

    def test_another_identity_stops(self):
        for name in tr.Pins.__dataclass_fields__:
            pins = replace(self.run_.pins, **{name: "0" * 40})
            with self.subTest(name):
                self.assertStop(name, tr.identities, replace(self.run_, pins=pins))

    def test_a_failing_seat_stops_the_others_and_is_the_reported_one(self):
        table = self.run_.tables()[0]
        with self.run_.raws([table]) as raws:
            script = td.script_of(table, raws)

        def wrong(step, answer):
            if answer["top_k"]:
                answer["top_k"].pop()

        @contextmanager
        def launch(seat):
            change = wrong if seat.seat == 2 else lambda *_: None
            bot = FakeLogTeacher(seat, change=change)
            bot.finish = lambda: None
            yield bot

        folder = Path(tempfile.mkdtemp(dir=self.root))
        asker = td.Asker(
            launch, "x", folder, start_seconds=5, reply_seconds=5, workers=4
        )
        games = ((f"g{n}", script) for n in range(50))
        with self.assertRaises(TeacherStop) as caught:
            asker.tables(games, set())
        self.assertNotEqual(caught.exception.reason, "cancelled")
        self.assertLess(len(list(folder.glob("*.json"))), 40)
        # The position is on the disk, and a cancelled seat leaves none.
        notes = [td.load_json(p) for p in folder.glob("*.stop.json")]
        self.assertTrue(notes)
        for note in notes:
            self.assertEqual(note["seat"], 2)
            self.assertNotIn("cancelled", note["error"])
            self.assertEqual(note["context"]["seat"], 2)
            self.assertIn("top_k", note["context"]["answer"])
            self.assertTrue(note["context"]["legal"])

    def test_the_note_is_written_before_the_others_are_cancelled(self):
        folder = Path(tempfile.mkdtemp(dir=self.root))

        @contextmanager
        def launch(_seat):
            raise TeacherStop("broken", "at the start")
            yield

        asker = td.Asker(
            launch, "x", folder, start_seconds=5, reply_seconds=5, workers=4
        )
        order = []
        write = td.create_json

        def slow(path, value):
            order.append(asker._stopped.is_set())
            write(path, value)

        script = SimpleNamespace(seat=1)
        with patch.object(td, "create_json", slow), self.assertRaises(TeacherStop):
            asker._seat("g", script, False)
        self.assertEqual(order, [False])
        self.assertTrue(asker._stopped.is_set())
        self.assertTrue(td.stop_path(folder, "g", 1).is_file())

        def full(_path, _value):
            raise OSError("no space")

        asker._stopped.clear()
        with patch.object(td, "create_json", full):
            with self.assertRaisesRegex(TeacherStop, "broken") as caught:
                asker._seat("g", script, False)
        self.assertIn("could not be saved", caught.exception.__notes__[0])
        self.assertTrue(asker._stopped.is_set())

    def _asked(self, table) -> tr.Run:
        run = replace(self.run_, out=Path(tempfile.mkdtemp(dir=self.root)))
        run.answers.mkdir()
        with run.raws([table]) as raws:
            tr.ask(run, [table], raws, set())
        return run

    def test_a_used_up_tile_that_the_teacher_lists_is_kept_as_it_is(self):
        table = self.run_.tables()[0]
        with patch("_miai_teacher_log_fixtures._keeps_a_wait", lambda *_: True):
            run = self._asked(table)
        identity = tr._json_digest(run.teacher().to_document())
        with run.raws([table]) as raws:
            found, _ = td.taught(table, raws, run.answers, identity)
        self.assertEqual([t for t in found if t.supplied], [])
        # The used-up riichi is there, and its tiles are all in the record.
        riichi = [t for t in found if t.declarations]
        used = [t for t in riichi if td._used_up(t.decision, t.declarations)]
        self.assertTrue(used)

    def test_a_tile_lost_with_its_mark_is_not_even_saved(self):
        table, [part] = next(
            (t, part)
            for t in self.run_.tables()
            if (
                part := [
                    a
                    for a in self._answers(t)
                    if td.left_out(a["supplied"], a["declarations"]) == "part"
                ]
            )
        )
        whole = teacher.SeatAnswers.to_document

        def lost(found, **names):
            document = whole(found, **names)
            for a in document["answers"]:
                a["declarations"] = [
                    x for x in a["declarations"] if x[0] not in a["supplied"]
                ]
                a["supplied"] = []
            return document

        run = replace(self.run_, out=Path(tempfile.mkdtemp(dir=self.root)))
        run.answers.mkdir()
        with (
            patch.object(teacher.SeatAnswers, "to_document", lost),
            run.raws([table]) as raws,
        ):
            self.assertStop("not all the legal", tr.ask, run, [table], raws, set())
        gid = table.game.game_id
        self.assertFalse(td.answer_path(run.answers, gid, 0).exists())
        note = td.load_json(td.stop_path(run.answers, gid, 0))
        self.assertEqual((note["game_id"], note["seat"]), (gid, 0))
        context = note["context"]
        for name in ("line", "round_ordinal", "prefix_event_index"):
            self.assertEqual(context[name], part[name])
        self.assertEqual(context["event_index"], part["prefix_event_index"])
        whole_ids = [i for i, _ in part["declarations"]]
        self.assertEqual(context["declarations"], whole_ids)
        self.assertEqual(context["supplied"], [])
        kept = [x for x in part["declarations"] if x[0] not in part["supplied"]]
        self.assertEqual(context["recorded"], kept)
        self.assertIn("reach_dahai", context["answer"])

    def test_a_tile_recorded_twice_is_twice_in_the_note(self):
        tiles = [SimpleNamespace(declarations=(), line=SimpleNamespace(event_index=7))]
        answer = {
            "line": 0,
            "round_ordinal": 1,
            "prefix_event_index": 7,
            "declarations": [[3, 0.0], [3, 0.0]],
            "supplied": [3],
        }
        with self.assertRaises(Stop) as caught:
            td._require_whole(
                {"answers": [answer]}, SimpleNamespace(steps=tiles), [("", "raw")]
            )
        self.assertEqual(caught.exception.context["recorded"], [[3, 0.0], [3, 0.0]])

    def _answers(self, table) -> list[dict]:
        run = self._asked(table)
        path = td.answer_path(run.answers, table.game.game_id, 0)
        return td.load_json(path)["answers"]

    def _seat_run(self, change=lambda *_: None, launch=None) -> tr.Run:
        @contextmanager
        def changed(script):
            bot = FakeLogTeacher(script, change=change)
            bot.finish = lambda: None
            yield bot

        out = Path(tempfile.mkdtemp(dir=self.root)) / "out-seat"
        return replace(self.run_, out=out, launch=launch or changed)

    def test_the_seat_before_the_run(self):
        run = self._seat_run()
        found = tr.step(run, tr.SEAT)
        self.assertEqual((found["seats"], found["left_out"]), (1, 1))
        self.assertEqual(found["target"], run.target_pin)
        self.assertEqual(found["identities"]["bot"], run.pins.bot)
        named = json.loads(run.target.read_bytes())[0]
        self.assertNotIn(named[1], json.dumps(found))  # the record names no game
        self.assertEqual(len(list(run.answers.glob("*.json"))), 1)
        with self.assertRaises(FileExistsError):  # its folder is the latch
            tr.step(run, tr.SEAT)
        # Its output is not the run's: nothing of the run can go on from it.
        self.assertStop("check is not done", tr.step, run, "restore")

    def test_a_seat_that_does_not_differ_as_expected_stops(self):
        named = json.loads(self.run_.target.read_bytes())[0]

        def whole(step, answer):
            """The teacher lists the riichi after all."""
            if step.line.event_index == named[4]:
                pai = step.line.event["pai"]
                tile = {
                    "type": "reach_dahai",
                    "actor": 0,
                    "pai": pai,
                    "tsumogiri": True,
                }
                last = answer["top_k"][-1]
                answer["top_k"].append(
                    last | {"action_id": 999, "mjai": tile, "prob": 0}
                )

        def another(step, answer):
            """Something else is missing at the same turn."""
            if step.line.event_index == named[4]:
                answer["top_k"][0]["prob"] += answer["top_k"].pop()["prob"]

        run = self._seat_run(whole)
        self.assertStop("does not differ as expected", tr.step, run, tr.SEAT)
        self.assertFalse((run.out / "step-seat.json").exists())
        run = self._seat_run(another)
        with self.assertRaisesRegex(TeacherStop, "action_mismatch"):
            tr.step(run, tr.SEAT)
        self.assertEqual(len(list(run.answers.glob("*.stop.json"))), 1)
        for change, text in (
            ({"target_pin": "0" * 64}, "not the seat that was fixed"),
            ({"target": self._moved(named)}, "does not differ as expected"),
        ):
            pin = {}
            if "target" in change:
                pin["target_pin"] = sha256(change["target"].read_bytes()).hexdigest()
            run = replace(self._seat_run(), **change, **pin)
            self.assertStop(text, tr.step, run, tr.SEAT)

    def _moved(self, named) -> Path:
        path = Path(tempfile.mkdtemp(dir=self.root)) / "target.json"
        path.write_text(json.dumps([[*named[:4], named[4] + 1, *named[5:]]]))
        return path

    def test_python_cannot_reach_a_network(self):
        job = SPAWN.Process(target=_reach_out)
        job.start()
        job.join()
        self.assertEqual(job.exitcode, 7)


def _reach_out() -> None:
    import socket

    tr.forbid_network()
    for call in (
        lambda: socket.create_connection(("127.0.0.1", 9), 1),
        lambda: socket.getaddrinfo("example.invalid", 80),
    ):
        try:
            call()
        except Stop:
            continue
        os._exit(1)
    os._exit(7)


class InputsTest(unittest.TestCase):
    """123456789m 99s 4p with a red and an ordinary 5p: three tiles can be declared."""

    @classmethod
    def setUpClass(cls):
        events = riichi_log("5pr", "5p", ("4p", False, True))
        steps = script_of(events).steps
        cls.step = next(s for s in steps if s.declarations)
        cls.decision = cls.step.decision.decision
        cls.found = inputs.encode(cls.decision, cls.step.declarations)

    def test_the_riichi_copies_the_best_legal_tile(self):
        legal = self.step.declarations
        self.assertEqual(len(legal), 3)
        self.assertTrue(any(a.tile.is_red for a in legal))
        discards = tuple(
            a for a in self.decision.legal_actions if type(a) is DiscardAction
        )
        plain = ENCODING_M1.encode(DecisionContext(self.decision.input, discards))
        rows = dict(zip(plain.actions, plain.vectors, strict=True))
        best = max(rows[a][inputs._UKEIRE] for a in legal)
        first = min(
            (a for a in legal if rows[a][inputs._UKEIRE] == best), key=encode_action
        )
        self.assertEqual(self.found.riichi_tile, first)
        for action, row in zip(self.found.actions, self.found.rows, strict=True):
            self.assertEqual(len(row), 91)
            if type(action) is RiichiAction:
                self.assertEqual(row, (*rows[first], 1.0))
            else:
                self.assertEqual(row, (*rows[action], 0.0))
        self.assertEqual(self.found.ids, tuple(sorted(self.found.ids)))
        self.assertEqual(len(self.found.shared), 350)

    def test_the_parent_discards_a_legal_tile_after_its_riichi(self):
        policy = create_placement_aware_speed_call()
        self.assertIs(type(policy.choose_action(self.decision)), RiichiAction)
        item = td.Taught(0, 0, 0, self.decision, 0, {}, self.step.declarations)
        self.assertIn(
            td.parents_tile(policy, item), map(encode_action, self.step.declarations)
        )

    def test_what_does_not_belong_is_refused(self):
        with self.assertRaises(inputs.InputError):
            inputs.encode(self.decision)  # a riichi without its tiles
        without = tuple(
            a for a in self.decision.legal_actions if type(a) is not RiichiAction
        )
        with self.assertRaises(inputs.InputError):
            inputs.encode(
                DecisionContext(self.decision.input, without), self.step.declarations
            )
        self.assertIsNone(ts.Scope(("discard",), ()).head(["discard", "reach"]))


if __name__ == "__main__":
    unittest.main()
