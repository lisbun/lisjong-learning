"""T0 stage 1 on made-up records. Standard library only."""

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from scripts import t0_inventory as inv

SECRETS = ("game-", "rank", "score", "SELECT-", "agreement", "somebody")


def fixture() -> tuple[dict, dict]:
    def game(n, chosen):
        bots = [245, 357, 357, 900 + n]
        owners = ["nanomena", "KoutaChan", "KoutaChan", "somebody"]
        return {
            "game_id": f"game-{n}",
            "selected_for": [{"seat": s, "bot_id": bots[s]} for s in chosen],
            "seats": [
                {"seat": s, "bot_id": b, "owner_name": o, "rank": s, "score": 1}
                for s, (b, o) in enumerate(zip(bots, owners, strict=True))
            ],
        }

    train = {"split": "train", "teachers": [[0, 245], [1, 357]], "g_rows": 7}
    counts = {"decisions": 100, "forced": 3, "ordinary_discards": 80}
    stage = {k: 1.23456 for k in inv.STAGE}
    result = {
        "games": [
            {**train, **counts, "game_id": "game-0", "unresolved": []},
            {**train, **counts, "game_id": "game-1", "unresolved": [["x", 2]]},
            {"split": "select", "game_id": "game-2", "decisions": "SELECT-counts"},
        ],
        "resources": {"stages": {"reconstruct": stage}, "cgroup_peak": 5},
        "evaluation": {"agreement": 0.5},
    }
    games = [game(0, (0, 1)), game(1, (0, 1)), game(2, (0,))]
    return {"games": games}, result


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest, result = fixture()
        self.paths = [self.tmp / "manifest.json", self.tmp / "result.json"]
        for path, value in zip(self.paths, (manifest, result), strict=True):
            path.write_text(json.dumps(value))
        digests = [sha256(p.read_bytes()).hexdigest() for p in self.paths]
        ids = sha256(b"game-0\ngame-1").hexdigest()
        self.pins = {"MANIFEST": digests[0], "S2_RESULT": digests[1], "TRAIN_IDS": ids}

    def out(self, **pins) -> str:
        fixed = patch.multiple(inv, **{**self.pins, **pins})
        with fixed, redirect_stdout(io.StringIO()) as said:
            inv.main([str(p) for p in self.paths])
        return said.getvalue()

    def test_only_totals_are_said(self):
        before = {p: p.read_bytes() for p in self.tmp.iterdir()}
        said = self.out()
        got = json.loads(said)
        pilot = got["pilot"]
        self.assertEqual((pilot["games"], pilot["seats"]), (3, 12))
        self.assertEqual(
            pilot["by_category"]["train"],
            {"other_bot": 2, "other_seat_of_a_teacher": 2, "selected_for": 4},
        )
        self.assertEqual(pilot["selected_by_teacher"]["select"], {"245": 1})
        self.assertEqual(pilot["other_bots"]["distinct"], 3)
        self.assertEqual(got["s2"]["train_counts"]["decisions"], 200)
        self.assertEqual(got["s2"]["train_unresolved"], {"x": 2})
        self.assertEqual(got["s2"]["train_seats"], 4)
        for word in SECRETS:
            self.assertNotIn(word, said)
        self.assertEqual({p: p.read_bytes() for p in self.tmp.iterdir()}, before)

    def test_another_file_or_split_stops_without_a_count(self):
        for name in self.pins:
            with self.subTest(name), self.assertRaisesRegex(SystemExit, "^STOP"):
                self.out(**{name: "0" * 64})

    def test_the_windows_side_is_optional(self):
        with patch.object(inv.shutil, "which", return_value=None):
            self.assertIsNone(inv.windows())
        late = subprocess.TimeoutExpired("powershell.exe", 30)
        with (
            patch.object(inv.shutil, "which", return_value="powershell.exe"),
            patch.object(inv.subprocess, "run", side_effect=late),
        ):
            self.assertIsNone(inv.windows())


if __name__ == "__main__":
    unittest.main()
