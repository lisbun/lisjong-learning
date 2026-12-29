"""Stage C: what a crash leaves behind, at every point of every write. Synthetic only.

A crash is a child process that ends with `os._exit` at a named point, so nothing is
flushed or cleaned up. That keeps what the kernel already had. What a power cut can lose
on top is built by hand: a missing, empty or half-written file.
"""

import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from scripts import t1c_store as ts

POINTS = ("opened", "written", "synced", "named", "kept")
GIVEN = {
    "inputs": "i",
    "plan": "p",
    "used_seconds": 0.0,
    "stored_bytes": 0,
    "started": 1.0,
    "boot": "b",
}
OTHER_KINDS = {
    # 1 is not True and 3.0 is not 3, although they are equal
    "first": (1, 0, "false", None),
    "number": (3.0, "3"),
    "segment": ("", "../up", 1),
    "inputs": ("", None),
    "plan": (1,),
    "boot": (None,),
    "used_seconds": (True, "2", -1.0, float("nan"), float("inf")),
    "stored_bytes": (False, 0.0, -1),
    "started": (True, float("nan"), None),
}
KEYS = [f"game-{number}" for number in range(12)]


def whole(data: bytes) -> bytes:
    """A result is {"score": ..., "seconds": ...}; the seconds do not have to repeat."""
    value = json.loads(data)
    if value.keys() != {"score", "seconds"}:
        raise ValueError("not a result")
    return json.dumps(value["score"]).encode()


def result(number: int, seconds: float = 1.0, score: int | None = None) -> bytes:
    score = number * 100 if score is None else score
    return json.dumps({"score": score, "seconds": seconds}).encode()


class StoreTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name)
        self.root = self._root("one")

    def _root(self, name: str) -> Path:
        root = self.top / name
        (root / "journal").mkdir(parents=True)
        return root

    def _crash(self, action, point: str, count: int = 1) -> bool:
        """Run `action` in a child that dies at `point`, the `count`-th time."""
        child = os.fork()
        if not child:
            left = [count]

            def reached(name):
                if name == point:
                    left[0] -= 1
                    if not left[0]:
                        os._exit(7)

            try:
                with mock.patch.object(ts, "_reached", reached):
                    action()
            except BaseException:
                os._exit(9)
            os._exit(0)
        code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
        self.assertIn(code, (0, 7))
        return code == 7

    def _begin(self, root=None, segment="front-1", **changes) -> ts.Attempt:
        return ts.begin(root or self.root, segment, **{**GIVEN, **changes})

    def _save(self, one, numbers, root=None, **more) -> None:
        for number in numbers:
            folder = one.folder(root or self.root)
            ts.save(folder, KEYS[number], result(number, **more), whole)

    def _count(self, one, counted, root=None) -> None:
        """The last tick had seen this many results."""
        log = ts.Ticks(one.folder(root or self.root))
        last = "x" if counted else None
        log.add(time=1.0, elapsed=1.0, counted=counted, last=last, healthy=True)
        log.close()

    def _inspect(self, one, root=None) -> ts.Found:
        return ts.inspect(one.folder(root or self.root), whole, KEYS)

    # -- one write -----------------------------------------------------------------

    def test_a_write_is_there_whole_or_not_at_all(self):
        for point in POINTS:
            with self.subTest(point=point):
                path = self.top / f"at-{point}"
                self.assertTrue(
                    self._crash(lambda p=path: ts.commit(p, b"data"), point)
                )
                named = point in ("named", "kept")
                self.assertEqual(path.exists(), named)
                if named:
                    self.assertEqual(path.read_bytes(), b"data")
                else:
                    ts.commit(path, b"later")  # the leftover is not in the way

    def test_the_order_of_a_write(self):
        """A killed process cannot show a missing sync, so the calls are looked at."""
        calls, real = [], {n: getattr(os, n) for n in ("fsync", "link", "unlink")}

        def sync(handle):
            folder = os.path.isdir(f"/proc/self/fd/{handle}")
            calls.append("sync folder" if folder else "sync file")
            real["fsync"](handle)

        def noted(name):
            return lambda *given: (calls.append(name), real[name](*given))[1]

        with (
            mock.patch.object(ts.os, "fsync", sync),
            mock.patch.object(ts.os, "link", noted("link")),
            mock.patch.object(ts.os, "unlink", noted("unlink")),
        ):
            ts.commit(self.top / "file", b"data")
            self.assertEqual(calls, ["sync file", "link", "unlink", "sync folder"])
            calls.clear()
            one = self._begin()
            self.assertEqual(calls[:4], ["sync file", "link", "unlink", "sync folder"])
            self.assertEqual(calls[4:], ["sync folder"] * 4)  # and four new folders
            log = ts.Ticks(one.folder(self.root))
            calls.clear()
            log.add(time=1.0, elapsed=1.0, counted=0, last=None, healthy=True)
            log.close()
            self.assertEqual(calls, ["sync file"])

    def test_a_name_is_never_taken_twice(self):
        path = self.top / "once"
        ts.commit(path, b"first")
        with self.assertRaises(FileExistsError):
            ts.commit(path, b"second")
        self.assertEqual(path.read_bytes(), b"first")

    # -- attempts ------------------------------------------------------------------

    def test_attempts_are_chained_and_retries_counted(self):
        self._begin()
        self._begin(used_seconds=5.0, stored_bytes=3)
        self._begin(segment="back-1", used_seconds=5.0, stored_bytes=3)
        found = ts.journal(self.root)
        self.assertEqual([a.first for a in found], [True, False, True])
        self.assertEqual(ts.retries(found), 1)
        for changes in ({"used_seconds": 4.0}, {"stored_bytes": 2}):
            with self.subTest(changes=changes), self.assertRaises(ts.Broken):
                self._begin(
                    segment="next", **{"used_seconds": 9.0, "stored_bytes": 9} | changes
                )
            shutil.rmtree(self.root)
            self.root = self._root("one")
            self._begin(used_seconds=5.0, stored_bytes=3)

    def test_a_crash_around_the_record_of_an_attempt(self):
        """Before its name the attempt never was. After it, it costs a retry."""
        for point in POINTS:
            with self.subTest(point=point):
                root = self._root(f"attempt-{point}")
                first = self._begin(root)
                self.assertTrue(self._crash(lambda r=root: self._begin(r), point))
                began = point in ("named", "kept")
                self.assertEqual(ts.retries(ts.journal(root)), int(began))
                if began:
                    second = ts.journal(root)[-1]
                    self.assertEqual(self._inspect(second, root=root), ts.Found({}, {}))
                self.assertEqual(self._begin(root).number, 2 + began)
                self.assertEqual(self._inspect(first, root=root), ts.Found({}, {}))

    def test_a_retry_that_calls_itself_first(self):
        """`"first": 1` is neither a first attempt nor a retry. It counted as none."""
        self._begin()
        self._begin()
        path = self.root / "journal/000002.json"
        value = json.loads(path.read_bytes())
        path.write_bytes(json.dumps({**value, "first": 1}).encode())
        with self.assertRaisesRegex(ts.Broken, "another kind"):
            ts.journal(self.root)

    def test_a_segment_outside_of_the_folder(self):
        self._begin()
        path = self.root / "journal/000001.json"
        value = json.loads(path.read_bytes())
        path.write_bytes(json.dumps({**value, "segment": "../up"}).encode())
        with self.assertRaisesRegex(ts.Broken, "another kind"):
            ts.journal(self.root)

    def test_retries_are_counted_from_the_segments(self):
        self._begin()
        self._begin()
        first, second = ts.journal(self.root)
        self.assertEqual(ts.retries((first, replace(second, first=True))), 1)

    def test_a_wrong_value_never_gets_into_the_journal(self):
        for changes in (
            {"used_seconds": -1.0},
            {"stored_bytes": True},
            {"stored_bytes": -1},
            {"started": float("nan")},
            {"inputs": ""},
        ):
            with self.subTest(changes=changes), self.assertRaises(ts.Broken):
                self._begin(**changes)
        self.assertEqual(ts.journal(self.root), ())

    def test_a_first_attempt_that_stopped_before_its_folder(self):
        self.assertTrue(self._crash(self._begin, "kept"))
        again = self._begin()
        self.assertEqual((again.number, again.first), (2, False))

    def test_a_broken_journal(self):
        for number in range(3):
            self._begin(used_seconds=float(number))
        journal = self.root / "journal"
        names = [f"{n:06d}.json" for n in (1, 2, 3)]
        saved = {n: (journal / n).read_bytes() for n in names}

        def changed(name, **values):
            return json.dumps({**json.loads(saved[name]), **values}).encode()

        cases = {
            "a gap": {names[1]: None},
            "the first is gone": {names[0]: None},
            "empty": {names[2]: b""},
            "half": {names[2]: saved[names[2]][:40]},
            "a changed middle": {names[1]: changed(names[1], started=2.0)},
            "another number": {names[2]: changed(names[2], number=2)},
            "another field": {names[2]: changed(names[2], more=1)},
            "other inputs": {names[2]: changed(names[2], inputs="x")},
            "another plan": {names[2]: changed(names[2], plan="x")},
            "a second first one": {names[2]: changed(names[2], first=True)},
            "a stranger": {"note": b"{}"},
            **{
                f"{field} = {value!r}": {names[2]: changed(names[2], **{field: value})}
                for field, values in OTHER_KINDS.items()
                for value in values
            },
        }
        for name, files in cases.items():
            with self.subTest(name=name):
                for file, data in files.items():
                    if data is None:
                        (journal / file).unlink()
                    else:
                        (journal / file).write_bytes(data)
                with self.assertRaises(ts.Broken):
                    ts.journal(self.root)
                for file in files:
                    if file in saved:
                        (journal / file).write_bytes(saved[file])
                    else:
                        (journal / file).unlink()
                self.assertEqual(len(ts.journal(self.root)), 3)

    # -- results -------------------------------------------------------------------

    def test_a_crash_at_every_point_of_a_result(self):
        """Without a receipt it is no result, but it still has to come out the same."""
        for count, writing in ((1, "result"), (2, "receipt")):
            for point in POINTS:
                with self.subTest(writing=writing, point=point):
                    root = self._root(f"{writing}-{point}")
                    one = self._begin(root)
                    self._save(one, [0], root)
                    self._count(one, 1, root)
                    crashed = self._crash(
                        lambda o=one, r=root: self._save(o, [1], r), point, count
                    )
                    self.assertTrue(crashed)
                    found = self._inspect(one, root)
                    named = point in ("named", "kept")
                    receipt = writing == "receipt" and named
                    data = writing == "receipt" or named
                    self.assertEqual(set(found.counted), set(KEYS[: 1 + receipt]))
                    self.assertEqual(
                        set(found.unreceipted),
                        {KEYS[1]} if data and not receipt else set(),
                    )
                    self.assertEqual(KEYS[1] in ts.union([found]), data)

    def test_what_a_power_cut_can_lose(self):
        def lose(folder, change):
            for path in folder.iterdir():
                if path.name == KEYS[1]:
                    change(path)

        half = lambda path: path.write_bytes(path.read_bytes()[:10])  # noqa: E731
        empty = lambda path: path.write_bytes(b"")  # noqa: E731
        other = lambda path: path.write_bytes(result(1, score=5))  # noqa: E731
        times = lambda path: path.write_bytes(result(1, seconds=2.0))  # noqa: E731
        cases = {
            "receipt gone": ("receipts", Path.unlink, "unreceipted"),
            "receipt empty": ("receipts", empty, None),
            "receipt half": ("receipts", half, None),
            "result gone": ("results", Path.unlink, None),
            "result empty": ("results", empty, None),
            "result half": ("results", half, None),
            "another result": ("results", other, None),
            "only the time changed": ("results", times, None),
        }
        for number, (name, (part, change, expected)) in enumerate(cases.items()):
            with self.subTest(name=name):
                root = self._root(f"lost-{number}")
                one = self._begin(root)
                self._save(one, range(3), root)
                lose(one.folder(root) / part, change)
                if expected is None:
                    with self.assertRaises(ts.Broken):
                        self._inspect(one, root=root)
                else:
                    self._count(one, 2, root)
                    self.assertEqual(
                        set(self._inspect(one, root).unreceipted), {KEYS[1]}
                    )
                    # the last tick had counted all three: something was lost
                    (one.folder(root) / "ticks").unlink()
                    self._count(one, 3, root)
                    with self.assertRaisesRegex(ts.Broken, "were lost"):
                        self._inspect(one, root)

    def test_a_receipt_is_compared_byte_by_byte(self):
        one = self._begin()
        self._save(one, [0])
        path = one.folder(self.root) / "receipts" / KEYS[0]
        value = json.loads(path.read_bytes())
        path.write_bytes(json.dumps({**value, "size": float(value["size"])}).encode())
        with self.assertRaisesRegex(ts.Broken, "differs from its receipt"):
            self._inspect(one)

    def test_an_unreadable_result_without_a_receipt(self):
        one = self._begin()
        (one.folder(self.root) / "results" / KEYS[0]).write_bytes(b"{")
        with self.assertRaisesRegex(ts.Broken, "cannot be read"):
            self._inspect(one)

    def test_strangers_are_refused(self):
        one = self._begin()
        folder = one.folder(self.root)
        ts.save(folder, "game-99", result(99), whole)
        with self.assertRaisesRegex(ts.Broken, "nobody asked"):
            self._inspect(one)
        (folder / "results/game-99").unlink()
        (folder / "receipts/game-99").unlink()
        (folder / "note").write_bytes(b"")
        with self.assertRaisesRegex(ts.Broken, "unknown file"):
            self._inspect(one)

    # -- two stops -----------------------------------------------------------------

    def _two_stops(self, **second) -> ts.Attempt:
        """Ten games, then three games, then the last attempt."""
        self._save(self._begin(), range(10))
        self._save(self._begin(), range(3), seconds=2.0, **second)
        return self._begin()

    def _known(self) -> dict[str, str]:
        last = ts.journal(self.root)[-1]
        return ts.finished_before(self.root, last, whole, KEYS)

    def test_the_last_attempt_is_compared_with_every_earlier_one(self):
        last = self._two_stops()
        known = self._known()
        self.assertEqual(set(known), set(KEYS[:10]))
        self._save(last, range(12), seconds=3.0)
        ts.confirm(self.root, last, whole, KEYS)
        found = ts.confirmed(self.root, "front-1", whole, KEYS)
        self.assertEqual(set(found), set(KEYS))

    def test_a_difference_from_the_first_attempt_alone(self):
        """Games 4 to 10 are only in the first attempt."""
        for number in range(3, 10):
            with self.subTest(number=number):
                self.root = self._root(f"other-{number}")
                last = self._two_stops()
                known = self._known()
                self._save(last, [n for n in range(12) if n != number])
                own = ts.save(
                    last.folder(self.root), KEYS[number], result(number, score=1), whole
                )
                with self.assertRaisesRegex(ts.Broken, "differs"):
                    ts.require_known(known, KEYS[number], own)
                with self.assertRaisesRegex(ts.Broken, "differs"):
                    ts.confirm(self.root, last, whole, KEYS)
                self.assertIsNone(ts.confirmed(self.root, "front-1", whole, KEYS))

    def test_earlier_attempts_that_disagree(self):
        self._two_stops(score=1)
        with self.assertRaisesRegex(ts.Broken, "disagree"):
            self._known()

    def test_a_result_without_a_receipt_is_compared_too(self):
        first = self._begin()
        self.assertTrue(self._crash(lambda: self._save(first, [0]), "named"))
        last = self._begin()
        self.assertEqual(set(self._known()), {KEYS[0]})
        self._save(last, range(12), score=1)
        with self.assertRaisesRegex(ts.Broken, "differs"):
            ts.confirm(self.root, last, whole, KEYS)

    # -- the segment ---------------------------------------------------------------

    def _ready(self, root) -> ts.Attempt:
        one = self._begin(root)
        self._save(one, range(12), root)
        return one

    def test_a_crash_at_every_point_of_the_confirmation(self):
        for point in POINTS:
            with self.subTest(point=point):
                root = self._root(f"confirm-{point}")
                one = self._ready(root)
                end = lambda r=root, o=one: ts.confirm(r, o, whole, KEYS)  # noqa: E731
                self.assertTrue(self._crash(end, point))
                found = ts.confirmed(root, "front-1", whole, KEYS)
                if point in ("named", "kept"):
                    self.assertEqual(set(found), set(KEYS))
                    with self.assertRaisesRegex(ts.Broken, "never run again"):
                        self._begin(root)
                else:
                    self.assertIsNone(found)
                    self.assertEqual(self._begin(root).number, 2)

    def test_an_incomplete_segment_is_not_confirmed(self):
        one = self._begin()
        self._save(one, range(11))
        with self.assertRaisesRegex(ts.Broken, "not complete"):
            ts.confirm(self.root, one, whole, KEYS)
        self._save(one, [11])
        (one.folder(self.root) / "receipts" / KEYS[4]).unlink()
        with self.assertRaisesRegex(ts.Broken, "not complete"):
            ts.confirm(self.root, one, whole, KEYS)

    def test_only_the_last_attempt_can_end_it(self):
        one = self._ready(self.root)
        self._begin()
        with self.assertRaisesRegex(ts.Broken, "not the last"):
            ts.confirm(self.root, one, whole, KEYS)

    def test_a_confirmation_does_not_stand_alone(self):
        one = self._ready(self.root)
        ts.confirm(self.root, one, whole, KEYS)
        path = self.root / "front-1/confirmed.json"
        saved = path.read_bytes()
        value = json.loads(saved)
        for changes in (
            {"attempt": 2},
            {"attempt_digest": "x"},
            {"segment": "back-1"},
            {"more": 1},
            {"attempt": True},
            {"compared": 1},
            {"compared": False},
            {"results": {**value["results"], KEYS[0]: "x"}},
            {"results": {k: v for k, v in value["results"].items() if k != KEYS[0]}},
        ):
            with self.subTest(changes=list(changes)), self.assertRaises(ts.Broken):
                path.write_bytes(json.dumps({**value, **changes}).encode())
                ts.confirmed(self.root, "front-1", whole, KEYS)
        path.write_bytes(saved)
        with self.assertRaises(ts.Broken):
            ts.confirmed(self.root, "front-1", whole, [*KEYS, "game-12"])
        with self.assertRaises(ts.Broken):
            ts.confirmed(self.root, "front-1", whole, KEYS[:-1])
        (one.folder(self.root) / "results" / KEYS[0]).unlink()
        with self.assertRaises(ts.Broken):
            ts.confirmed(self.root, "front-1", whole, KEYS)

    # -- ticks ---------------------------------------------------------------------

    def _ticks(self) -> Path:
        folder = self._begin().folder(self.root)
        log = ts.Ticks(folder)
        for number in range(3):
            log.add(
                time=float(number),
                elapsed=float(number),
                counted=number,
                last="x" if number else None,
                healthy=True,
            )
        log.close()
        return folder / "ticks"

    def test_ticks(self):
        path = self._ticks()
        self.assertEqual([t.sequence for t in ts.ticks(path.parent)], [1, 2, 3])
        saved = path.read_bytes()
        lines = saved.splitlines(keepends=True)
        path.write_bytes(saved + lines[2][:20])  # the next one was being written
        self.assertEqual(len(ts.ticks(path.parent)), 3)
        back = json.loads(lines[2]) | {"counted": 0}
        for name, data in {
            "a gap": lines[0] + lines[2],
            "out of order": lines[1] + lines[0],
            "a changed line": saved.replace(b'"counted": 1', b'"counted": 2'),
            "a broken line": lines[0] + b"{\n" + lines[2],
            "an empty line": lines[0] + b"\n",
            **{
                f"{name} = {value!r}": lines[0]
                + lines[1]
                + json.dumps(json.loads(lines[2]) | {name: value}).encode()
                + b"\n"
                for name, value in (
                    ("sequence", 3.0),
                    ("healthy", 1),
                    ("healthy", "true"),
                    ("counted", 2.0),
                    ("counted", True),
                    ("time", float("nan")),
                    ("time", None),
                    ("elapsed", float("inf")),
                    ("last", None),
                    ("last", 1),
                )
            },
            "fewer seconds": lines[0]
            + lines[1]
            + json.dumps(json.loads(lines[2]) | {"elapsed": 0.5}).encode()
            + b"\n",
            "fewer results": lines[0]
            + lines[1]
            + json.dumps(json.loads(lines[2]) | {"counted": 0, "last": None}).encode()
            + b"\n",
            "backwards": lines[0] + lines[1] + json.dumps(back).encode() + b"\n",
        }.items():
            with self.subTest(name=name), self.assertRaises(ts.Broken):
                path.write_bytes(data)
                ts.ticks(path.parent)


if __name__ == "__main__":
    unittest.main()
