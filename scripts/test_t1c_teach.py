"""T1 stage C: play, ask, compare and learn, with invented walls, teacher and models.

Run it with either engine, beside a checkout of lisjong-arena. The hanchans against the
teacher need the engine of stage A, those against Stable the standard one. No ledger
seed, log, real model or real teacher.
"""

import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest import mock

from lisjong.action_vocabulary import encode_action
from lisjong_arena.heuristic_candidate_engine_aabb.kyoku_record import canonical_line
from lisjong_arena.miai_teacher.errors import TeacherStop
from lisjong_arena.miai_teacher.own_games import OwnGames
from lisjong_arena.miai_teacher.own_seat import teacher_script
from lisjong_arena.miai_teacher.stable_games import StableGames

from scripts import t1b_data as td
from scripts import t1b_fit as fit
from scripts import t1c_games as tg
from scripts import t1c_plan as plan
from scripts import t1c_policy as tp
from scripts import t1c_teach as tt

# Also makes the synthetic helpers of Arena's tests importable.
from scripts.test_t1c_policy import STAGE_A, digests, model_files

import _miai_teacher_log_fixtures as logs  # noqa: E402  isort:skip
import test_miai_teacher_own_games as own_test  # noqa: E402  isort:skip
import test_stage_c_stable_games as stable_test  # noqa: E402  isort:skip
from _engine_aabb_protocol_fixtures import INCUMBENT  # noqa: E402  isort:skip

RUN, STABLE = "0" * 32, INCUMBENT.to_document()
GAME, TEACHER = "synthetic", "4" * 64
SECONDS = {"start_seconds": 5.0, "reply_seconds": 5.0}
ROOT = Path(__file__).resolve().parents[1]


class FakeTeacher(logs.FakeLogTeacher):
    finished = False

    def finish(self) -> None:
        self.finished = True


def seat_of(models: int, *, compare: bool = False) -> tg.Seat:
    files = model_files(models)
    return tg.Seat(tp.Models(files, digests(files)), STABLE, compare)


def own_line(models: int) -> str:
    return canonical_line(tg.own_document(digests(model_files(models)), STABLE))


def play_own(style: str, placement: int, models: int):
    spec = dataclasses.replace(own_test.SPEC, own=own_line(models))
    first, second = own_test.playing(style)
    with first, second:
        player = tg.Player(
            OwnGames,
            spec,
            seat_of(models),
            wheel_path="unused",
            check=lambda: None,
        )
        return spec, *player.play(placement, RUN)


def ask(record, teacher=None) -> bytes:
    bot = teacher or FakeTeacher(teacher_script(record))
    given = {"game": GAME, "teacher": TEACHER, **SECONDS, "check": lambda: None}
    found = tt.ask(record, bot, **given)
    if not bot.finished:
        raise AssertionError("nobody looked at the end of the teacher")
    return found


def answers(data: bytes, record):
    return tt.read_answers(data, record, game=GAME, teacher=TEACHER)


@unittest.skipUnless(STAGE_A, "the engine of stage A is needed")
class AskingTest(unittest.TestCase):
    MODELS = 0

    @classmethod
    def setUpClass(cls):
        cls.placement = 2
        cls.spec, cls.game, cls.logs = play_own("calls", cls.placement, cls.MODELS)
        cls.pairs = tg.read_own(cls.game, cls.logs, cls.spec, cls.placement, RUN)
        cls.asked = [ask(record) for record, _ in cls.pairs]
        cls.joined = [
            tt.joined((1, 0, cls.placement), r, log, answers(data, r))
            for (r, log), data in zip(cls.pairs, cls.asked, strict=True)
        ]
        cls.items = [item for _, _, items in cls.joined for item in items]

    def test_the_three_sets_are_the_same(self):
        played = [k for p, _, _ in self.joined for k in p]
        asked = [k for _, a, _ in self.joined for k in a]
        keys = [item.key for item in self.items]
        found = plan.front_half(1, played, asked, keys)
        self.assertEqual(len(found), len(self.items))
        heads = Counter(key.head for key in found)
        self.assertGreater(heads["turn"], 50)
        self.assertGreater(heads["response"], 10)
        for change in (keys[1:], [*keys, keys[0]]):
            with self.assertRaises(plan.PlanStop):
                plan.front_half(1, played, asked, change)

    def test_a_played_decision_that_was_not_asked_is_missing(self):
        (record, log), data = self.pairs[0], self.asked[0]
        found = answers(data, record)
        keys = {k.line for k in self.joined[0][0]}
        at = next(i for i, a in enumerate(found.answers) if a.line in keys)
        fewer = (*found.answers[:at], *found.answers[at + 1 :])
        less = dataclasses.replace(found, answers=fewer)
        played, asked, items = tt.joined((1, 0, 2), record, log, less)
        self.assertEqual(len(played), len(asked) + 1)
        with self.assertRaisesRegex(plan.PlanStop, "asked: 1 missing"):
            plan.front_half(1, played, asked, [i.key for i in items])

    def test_an_asked_decision_that_the_network_left_is_extra(self):
        (record, log), data = self.pairs[0], self.asked[0]
        changed = list(log.decisions)
        at = next(i for i, d in enumerate(changed) if "head" in d)
        changed[at] = {"chosen": changed[at]["chosen"], "reason": "win"}
        other = dataclasses.replace(log, decisions=tuple(changed))
        played, asked, items = tt.joined(
            (1, 0, 2), record, other, answers(data, record)
        )
        self.assertEqual((len(asked), len(items)), (len(played) + 1, len(played)))
        with self.assertRaisesRegex(plan.PlanStop, "asked: 0 missing, 1 extra"):
            plan.front_half(1, played, asked, [i.key for i in items])

    def test_other_inputs_than_in_the_game_are_refused(self):
        (record, log), data = self.pairs[0], self.asked[0]
        at = next(i for i, d in enumerate(log.decisions) if "head" in d)
        for change in ({"input_sha256": "0" * 64}, {"ids": [1, 2]}):
            changed = list(log.decisions)
            changed[at] = {**changed[at], **change}
            other = dataclasses.replace(log, decisions=tuple(changed))
            with self.subTest(change=change), self.assertRaises(tt.TeachStop):
                tt.joined((1, 0, 2), record, other, answers(data, record))
        short = dataclasses.replace(log, decisions=log.decisions[:-1])
        with self.assertRaisesRegex(tt.TeachStop, "different decisions"):
            tt.joined((1, 0, 2), record, short, answers(data, record))

    # -- the games and the logs --------------------------------------------------------

    def _logs(self, change) -> None:
        document = json.loads(self.logs)
        change(document)
        data = canonical_line(document).encode()
        with self.assertRaises((tg.GameStop, tp.PolicyStop)):
            tg.read_own(self.game, data, self.spec, self.placement, RUN)

    def test_logs_of_something_else_are_refused(self):
        def swap(d):
            d["logs"].reverse()

        def other_choice(d):
            item = next(i for i in d["logs"][0]["decisions"] if "head" in i)
            item["chosen"] = next(i for i in item["ids"] if i != item["chosen"])

        changes = {
            "seed": lambda d: d.update(seed=1),
            "placement": lambda d: d.update(placement=3),
            "placement as text": lambda d: d.update(placement="2"),
            "spec": lambda d: d.update(spec_digest="0" * 64),
            "schema": lambda d: d.update(schema="other"),
            "a field": lambda d: d.update(more=1),
            "one log": lambda d: d["logs"].pop(),
            "swapped": swap,
            "a lost decision": lambda d: d["logs"][1]["decisions"].pop(),
            "a choice": other_choice,
        }
        for name, change in changes.items():
            with self.subTest(name=name):
                self._logs(change)
        spaced = json.dumps(json.loads(self.logs), sort_keys=True, indent=1).encode()
        for data in (spaced, b"\xff", b"[]"):
            with self.assertRaises(tg.GameStop):
                tg.read_own(self.game, data, self.spec, self.placement, RUN)
        self.assertEqual(
            len(tg.read_own(self.game, self.logs, self.spec, self.placement, RUN)), 2
        )

    def test_a_player_of_another_model_or_parent_is_refused(self):
        other = canonical_line(tg.own_document(digests(model_files(0)), {"other": 1}))
        for spec in (
            dataclasses.replace(self.spec, own=own_line(1)),
            dataclasses.replace(self.spec, own=other),
        ):
            with self.assertRaisesRegex(tg.GameStop, "another model or parent"):
                tg.Player(
                    OwnGames, spec, seat_of(0), wheel_path="x", check=lambda: None
                )

    def test_a_seat_is_made_once(self):
        first, second = own_test.playing("calls")
        with first, second:
            player = tg.Player(
                OwnGames, self.spec, seat_of(0), wheel_path="x", check=lambda: None
            )
        player._policy(0)
        with self.assertRaisesRegex(tg.GameStop, "made twice"):
            player._policy(0)

    def test_the_parent_is_the_fixed_one(self):
        policy = seat_of(0).policy()
        given = policy.participant["configuration"]
        self.assertEqual(given["parent"], STABLE)
        self.assertEqual(given["wall"], "live-70")
        self.assertIs(
            type(policy._parent), type(tg.resolve_factory(INCUMBENT)()), "the parent"
        )

    def test_another_process_decides_the_same(self):
        """Models, ids, inputs and choices, from the bytes on the disk alone."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "game").write_bytes(self.game)
            (root / "logs").write_bytes(self.logs)
            started = {
                models: subprocess.Popen(
                    [sys.executable, "-c", REPLAY, folder, str(models)],
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for models in (0, 1)
            }
            done = {m: (*p.communicate(timeout=120), p) for m, p in started.items()}
        out, error, process = done[0]
        self.assertEqual(process.returncode, 0, error[-500:])
        self.assertEqual(int(out), len(self.items))
        _, error, process = done[1]
        self.assertEqual(process.returncode, 1)
        self.assertIn("another model", error)

    # -- the teacher -------------------------------------------------------------------

    def test_a_second_asking_is_the_same_bytes(self):
        self.assertEqual(ask(self.pairs[1][0]), self.asked[1])
        seats = [(1, s, p, n) for s in range(34) for p in range(6) for n in (0, 1)]
        first = tt.asked_twice(seats, 20)
        self.assertEqual(len(set(first)), 20)
        self.assertEqual(first, tt.asked_twice(reversed(seats), 20))
        self.assertNotEqual(first, sorted(first))
        for wrong, count in ((seats + seats[:1], 20), (seats[:5], 20), (seats, 0)):
            with self.assertRaises(tt.TeachStop):
                tt.asked_twice(wrong, count)

    def test_changed_answers_are_refused(self):
        record, data = self.pairs[0][0], self.asked[0]

        def at_choice(document):
            return next(
                i
                for i, (_, raw) in enumerate(document["lines"])
                if '"top_k": [{' in raw
            )

        def raw(document, change):
            at = at_choice(document)
            reply = json.loads(document["lines"][at][1])
            change(reply)
            document["lines"][at][1] = json.dumps(reply)

        def chosen(document):
            document["answers"]["answers"][0]["chosen"] += 1

        def share(document):
            document["answers"]["answers"][0]["probabilities"][0][1] /= 2

        changes = {
            "a choice": chosen,
            "a share": share,
            "a raw share": lambda d: raw(d, lambda r: r["top_k"][0].update(prob=0.0)),
            "a raw candidate": lambda d: raw(d, lambda r: r["top_k"].pop()),
            "a lost line": lambda d: d["lines"].pop(),
            "a lost answer": lambda d: d["answers"]["answers"].pop(),
            "another line": lambda d: d["lines"][1].__setitem__(0, "{}"),
            "another field": lambda d: d.update(more=1),
            "no lines": lambda d: d.pop("lines"),
        }
        for name, change in changes.items():
            document = json.loads(data)
            change(document)
            text = json.dumps(document, sort_keys=True).encode()
            with (
                self.subTest(name=name),
                self.assertRaises((tt.TeachStop, TeacherStop)),
            ):
                answers(text, record)
        # Another line, with every digest of the document made to fit.
        document = json.loads(data)
        document["lines"][1][0] = "{}"
        text = json.dumps(document["lines"]).encode("ascii")
        document["answers"]["transcript_sha256"] = sha256(text).hexdigest()
        with self.assertRaisesRegex(tt.TeachStop, "asked about another line"):
            answers(json.dumps(document, sort_keys=True).encode(), record)
        for given in ({"game": "x"}, {"teacher": "5" * 64}):
            with self.assertRaises(tt.TeachStop):
                tt.read_answers(
                    data, record, **({"game": GAME, "teacher": TEACHER} | given)
                )
        with self.assertRaises((tt.TeachStop, TeacherStop)):
            answers(data, self.pairs[1][0])

    def test_nothing_is_supplied_for_the_teacher(self):
        """The teacher does not list a riichi: a STOP, never a share of zero."""
        for record, _ in self.pairs:
            for step in teacher_script(record).steps:
                if step.declarations:
                    break
            else:
                continue
            break
        else:
            self.fail("no riichi in the synthetic hanchan")

        def without(at, found):
            if at.line.event_index != step.line.event_index:
                return found
            return [a for a in found if a["type"] != "reach_dahai"]

        with self.assertRaises(TeacherStop) as caught:
            ask(record, FakeTeacher(teacher_script(record), order=without))
        self.assertEqual(caught.exception.reason, "action_mismatch")

    # -- two models --------------------------------------------------------------------

    def test_two_models_are_compared_on_the_same_inputs(self):
        new, old = (seat_of(n).models for n in (0, 1))
        rows = tt.compared(self.items, new, old)
        self.assertEqual([r[0] for r in rows], [i.key for i in self.items])
        by_hand = []
        for item in self.items:
            to = {
                i: td.same_move(a)
                for i, a in zip(
                    item.read.inputs.ids, item.read.inputs.actions, strict=True
                )
            }
            by_hand.append(
                tuple(
                    to[m.choose(item.read.inputs)] == to[item.teacher]
                    for m in (new, old)
                )
            )
        self.assertEqual([r[1:3] for r in rows], by_hand)
        self.assertIn((True, False), by_hand)
        self.assertIn((False, True), by_hand)
        counts = tt.by_family(rows)
        self.assertEqual(sum(c["decisions"] for c in counts.values()), len(rows))
        self.assertGreater(len(counts), 2)
        pairs = Counter(by_hand)
        for name, expected in {
            "new": pairs[True, True] + pairs[True, False],
            "old": pairs[True, True] + pairs[False, True],
            "better": pairs[True, False],
            "worse": pairs[False, True],
        }.items():
            self.assertEqual(sum(c[name] for c in counts.values()), expected)
        self.assertGreater(pairs[True, True], 0)
        # `decide` gets the same rows, with nothing lost on the way.
        keys = frozenset(r[0]._replace(round=2) for r in rows)
        given = [(r[0]._replace(round=2), *r[1:3]) for r in rows]
        gain = sum(n - o for n, o in by_hand)
        self.assertEqual(plan.decide(2, keys, given), 100 * gain >= len(rows))
        with self.assertRaisesRegex(tt.TeachStop, "chooses another action now"):
            tt.compared(self.items, old, new)

    def test_the_same_tile_drawn_or_held_agrees(self):
        found = 0
        for item in self.items:
            moves = Counter(map(td.same_move, item.read.inputs.actions))
            move, count = moves.most_common(1)[0]
            if count < 2:
                continue
            found += 1
            ids = [
                encode_action(a)
                for a in item.read.inputs.actions
                if td.same_move(a) == move
            ]
            same = dataclasses.replace(item, teacher=ids[0])
            self.assertTrue(tt._agrees(same, ids[1]))
        self.assertGreater(found, 0)

    # -- lessons and data --------------------------------------------------------------

    def test_a_lesson_is_the_data_of_stage_b(self):
        data = tt.lesson(self.items, 7)
        self.assertEqual(data, tt.lesson(self.items, 7))
        found = tt.read_lesson(data)
        self.assertEqual(
            sorted(k for keys in found.keys.values() for k in keys),
            sorted(item.key for item in self.items),
        )
        columns = td.flat(((i, i.read.inputs) for i in self.items), 7)
        self.assertEqual({h: dict(c) for h, c in found.columns.items()}, columns)
        item = self.items[0]
        other = item.key._replace(head="response")
        self.assertEqual(item.key.head, "turn")
        with self.assertRaisesRegex(tt.TeachStop, "another network"):
            tt.lesson([dataclasses.replace(item, key=other)], 7)
        # The shares are those of the saved answers.
        targets = [
            x
            for h in tp.HEADS
            for i in self.items
            if i.key.head == h
            for x in (i.shares[n] for n in i.read.inputs.ids)
        ]
        packed = b"".join(columns[h]["target"] for h in tp.HEADS)
        self.assertEqual(tt.array("d", packed).tolist(), targets)
        for name, wrong in {
            "cut": data[:-1],
            "longer": data + b"\0",
            "a lost key": _head(data, lambda h: h["keys"]["turn"].pop()),
            "another network": _head(
                data, lambda h: h["keys"]["turn"][0].__setitem__(6, "response")
            ),
            "schema": _head(data, lambda h: h.update(schema="x")),
            "inputs": _head(data, lambda h: h["versions"].reverse()),
            "sizes": _head(data, _shift),
            "no line": b"{}",
        }.items():
            with self.subTest(name=name), self.assertRaises(tt.TeachStop):
                tt.read_lesson(wrong)

    def test_lessons_follow_the_data_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = write_base(root / "base", self.items)
            half = len(self.items) // 2
            parts = [tt.lesson(self.items[:half], 1), tt.lesson(self.items[half:], 2)]
            whole = tt.with_lessons(base, parts, root / "one")
            again = tt.with_lessons(base, parts, root / "two")
            self.assertEqual(whole.digest, again.digest)
            self.assertEqual(whole.keys, {i.key for i in self.items})
            self.assertNotEqual(whole.digest, base.digest)
            step = tt.with_lessons(base, parts[:1], root / "three")
            step = tt.with_lessons(step, parts[1:], root / "four")
            self.assertEqual(step.digest, whole.digest)
            turned = tt.with_lessons(base, parts[::-1], root / "five")
            self.assertNotEqual(turned.digest, whole.digest)
            for name in base.files:
                old = (base.folder / name).read_bytes()
                new = (whole.folder / name).read_bytes()
                self.assertTrue(new.startswith(old))
            with self.assertRaisesRegex(tt.TeachStop, "learned twice"):
                tt.with_lessons(whole, parts[:1], root / "six")
            with self.assertRaises(FileExistsError):
                tt.with_lessons(base, parts, root / "one")
            path = base.folder / "turn" / "count.i64"
            path.write_bytes(path.read_bytes()[:-8])
            with self.assertRaisesRegex(tt.TeachStop, "not the fixed file"):
                tt.with_lessons(base, parts, root / "seven")

    def test_learning_starts_again_from_the_same_start(self):
        small = {"width": 8, "epochs": 2}

        def learned(data, head):
            return tt.relearn(data, head, **small)

        fit.one_thread()  # as every process of stage B: the sums depend on it
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = write_base(root / "base", self.items)
            more = tt.with_lessons(base, [tt.lesson(self.items, 1)], root / "more")
            for head in tp.HEADS:
                with self.subTest(head=head):
                    # What stage B did with all of its tables.
                    by_b = fit.Head(
                        base.folder / head,
                        tt.inputs.SHARED,
                        tt.inputs.COLUMNS[head],
                    )
                    every = by_b.of_tables(set(by_b.table.tolist()))
                    weights, _ = fit.train(by_b, every, 8, 0, 2)
                    m0 = sha256(fit.to_bytes(weights)).hexdigest()
                    model = tt.require_m0(base, head, m0, learned)
                    self.assertEqual(sha256(model).hexdigest(), m0)
                    self.assertNotEqual(learned(more, head), model)
                    with self.assertRaisesRegex(tt.TeachStop, "come out the same"):
                        tt.require_m0(base, head, "0" * 64, learned)
                    with self.assertRaisesRegex(tt.TeachStop, "more than"):
                        tt.require_m0(more, head, m0, learned)
            path = more.folder / "turn" / "target.f64"
            path.write_bytes(bytes(8) + path.read_bytes()[8:])
            with self.assertRaisesRegex(tt.TeachStop, "not the fixed file"):
                learned(more, "turn")
        calls = []
        with (
            mock.patch.object(tt, "require_data"),
            mock.patch.object(fit, "Head", lambda *a: mock.Mock(count=[1, 2])),
            mock.patch.object(fit, "to_bytes"),
            mock.patch.object(
                fit, "train", lambda h, d, *a: (calls.append((d.tolist(), *a)), 0)
            ),
        ):
            for head in tp.HEADS:
                tt.relearn(tt.Data(Path("x"), {}, frozenset()), head)
        self.assertEqual(calls, [([0, 1], 1024, 0, 6), ([0, 1], 256, 0, 18)])


def _shift(head) -> None:
    head["sizes"][0] -= 4
    head["sizes"][1] += 4


def _head(data: bytes, change) -> bytes:
    line, body = data.split(b"\n", 1)
    head = json.loads(line)
    change(head)
    return json.dumps(head, sort_keys=True).encode() + b"\n" + body


def write_base(folder: Path, items) -> tt.Data:
    """Files like those that stage B left: some of the decisions, of two tables."""
    files = {}
    folder.mkdir()
    for head, columns in td.flat(((i, i.read.inputs) for i in items[:60]), 0).items():
        (folder / head).mkdir()
        for name, data in columns.items():
            path = folder / head / fit.file_name(name)
            path.write_bytes(data)
            files[f"{head}/{path.name}"] = sha256(data).hexdigest()
    with_one_less = dict(list(files.items())[1:])
    try:
        tt.stage_b_data(folder, with_one_less)
    except tt.TeachStop:
        return tt.stage_b_data(folder, files)
    raise AssertionError("a file less was accepted")


REPLAY = """
import dataclasses, sys
from pathlib import Path
from scripts import test_t1c_teach as t
root, models = Path(sys.argv[1]), int(sys.argv[2])
spec = dataclasses.replace(t.own_test.SPEC, own=t.own_line(0))
files = [(root / n).read_bytes() for n in ("game", "logs")]
pairs = t.tg.read_own(*files, spec, 2, t.RUN)
print(sum(t.tg.replay(r, log, t.seat_of(models)) for r, log in pairs))
"""


@unittest.skipIf(STAGE_A, "the standard engine is needed")
class StableTest(unittest.TestCase):
    def test_a_hanchan_against_stable(self):
        spec = dataclasses.replace(stable_test.SPEC, own=own_line(2), stable=_text())
        first, second = stable_test.patches("mixed")
        with first, second:
            player = tg.Player(
                StableGames,
                spec,
                seat_of(2, compare=True),
                wheel_path="unused",
                check=lambda: None,
            )
            game, logs = player.play(1, RUN)
        found = tg.read_stable(game, logs, spec, 1, RUN)
        self.assertEqual(sorted(found), tg.own_seats(spec, 1))
        network = [d for log in found.values() for d in log.decisions if "head" in d]
        self.assertGreater(len(network), 30)
        self.assertEqual({d["as_parent"] for d in network}, {True, False})
        with self.assertRaises(tp.PolicyStop):  # logs without the parent's choices
            tg.read_logs(logs, spec, 1, compare=False)

        document = json.loads(logs)
        document["logs"][0]["decisions"].pop()
        with self.assertRaisesRegex(tg.GameStop, "does not follow"):
            tg.read_stable(game, canonical_line(document).encode(), spec, 1, RUN)


def _text() -> str:
    return canonical_line(STABLE)


if __name__ == "__main__":
    unittest.main()
