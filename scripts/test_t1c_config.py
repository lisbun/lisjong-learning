"""Stage C: the config, and the files shared with Windows. Standard library only."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts import t1c_config as tc


def document(top: Path, **change) -> dict:
    """A config whose paths are all below `top`. Nothing in it is real."""
    return {
        "schema": tc.SCHEMA,
        "part": "asking",
        "asking": {},
        "stable": None,
        "main": None,
        "allocations": {},
        "judgement": 9.0,
        "paths": {name: str(top / name) for name in tc.PATHS},
        "pins": dict.fromkeys(tc.PINS, "x"),
        **change,
    }


def written(top: Path, **change) -> Path:
    path = top / "config.json"
    path.write_text(json.dumps(document(top, **change)))
    return path


class ConfigTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()

    def test_one_clear_thing(self):
        found = tc.load(written(self.top))
        self.assertEqual((found.part, found.judgement), ("asking", 9.0))
        names = ("root", "work", "logs", "watch")
        self.assertEqual(found.stored, tuple(self.top / n for n in names))
        other = tc.load(written(self.top, judgement=10.0))
        self.assertNotEqual(found.digest, other.digest)
        plans = {"stable": {}, "main": {"seeds": []}}
        self.assertEqual(
            tc.load(written(self.top, part="stable", **plans)).main, plans["main"]
        )

    def test_anything_else_is_refused(self):
        paths = document(self.top)["paths"]
        pins = document(self.top)["pins"]
        for change in (
            {"schema": "other"},
            {"more": 1},
            {"part": "both"},
            {"part": "stable"},
            {"stable": {}},
            {"main": {"seeds": []}},
            {"judgement": 0},
            {"judgement": -1.0},
            {"judgement": True},
            {"judgement": None},
            {"paths": {**paths, "select": "/x"}},
            {"paths": {k: v for k, v in paths.items() if k != "watch"}},
            {"paths": {**paths, "root": "relative"}},
            {"paths": {**paths, "root": 1}},
            {"paths": {**paths, "work": paths["root"]}},
            {"paths": {**paths, "logs": paths["root"] + "/logs"}},
            {"paths": {**paths, "watch": paths["work"] + "/../root/x"}},
            {"pins": {**pins, "torch": ""}},
            {"pins": {k: v for k, v in pins.items() if k != "torch"}},
        ):
            with self.subTest(change=change), self.assertRaises(tc.ConfigStop):
                tc.load(written(self.top, **change))
        path = self.top / "config.json"
        for text in ("", "[]", '{"part": 1, "part": 2}'):
            path.write_text(text)
            with self.subTest(text=text), self.assertRaises(tc.ConfigStop):
                tc.load(path)

    def test_only_whole_lines(self):
        path = tc.beats(self.top, 3)
        self.assertEqual(path.name, "beats-000003.jsonl")
        self.assertIsNone(tc.last_line(path))
        path.write_bytes(b'{"a": 1')
        self.assertIsNone(tc.last_line(path))
        path.unlink()
        for number in range(200):  # longer than what is read of it
            tc.add_line(path, {"number": number, "text": "x" * 50})
        self.assertEqual(tc.last_line(path)["number"], 199)
        with open(path, "ab") as handle:
            handle.write(b'{"number": 200')
        self.assertEqual(tc.last_line(path)["number"], 199)

    def test_what_the_watcher_wrote(self):
        good = {"attempt": 2, "windows_boot": 5.0, "time": 9.0, "sequence": 1}
        self.assertIsNone(tc.last_seen(self.top, 2))
        tc.add_line(tc.seen_path(self.top, 2), good)
        self.assertEqual(tc.last_seen(self.top, 2).sequence, 1)
        for change in (
            {"attempt": 1},
            {"sequence": -1},
            {"sequence": True},
            {"time": None},
            {"windows_boot": "x"},
        ):
            tc.add_line(tc.seen_path(self.top, 2), {**good, **change})
            with self.subTest(change=change), self.assertRaises(tc.ConfigStop):
                tc.last_seen(self.top, 2)


if __name__ == "__main__":
    unittest.main()
