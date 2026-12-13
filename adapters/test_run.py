"""The initial-run script on synthetic games with the real worker. No real data or matches."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from adapters import synthetic
from adapters.games import prepare_games
from adapters.run import (
    DATED_MANIFEST_SCHEMA,
    NEW_LICENSE_CUTOFF,
    PLAN,
    RIICHILAB_SOURCE,
    ROOT,
    Stop,
    load_manifest,
    require_content,
    run,
    split_row,
    synthetic_manifest,
    verify,
)
from adapters.test_process import WORKER, assert_no_children


def setUpModule():
    from adapters import test_process

    test_process.setUpModule()


def manifest(**changes) -> dict:
    m = json.loads(synthetic_manifest())
    m.update(changes)
    return m


def riichilab() -> dict:
    return manifest(
        data_kind="riichilab",
        source={**RIICHILAB_SOURCE, "attribution": "RiichiLab", "changes": "replayed"},
        replay={
            "riichienv": "0.4.12",
            "arena_revision": "a" * 40,
            "lisjong_revision": "b" * 40,
        },
    )


NOW = datetime(2026, 12, 14, tzinfo=UTC)  # tests do not depend on the wall clock


def encode(m: dict) -> bytes:
    return json.dumps(m).encode()


class RehearsalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rehearsal_records_metrics_resources_and_verifies(self):
        out = self.dir / "run"
        record = run(
            synthetic_manifest(), synthetic.replay, out, WORKER, require_clean=False
        )
        self.assertEqual(json.loads((out / "run.json").read_bytes()), record)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(
            sorted(p.name for p in out.iterdir()),
            ["manifest.json", "model.txt", "run.json", "train.rows", "validation.rows"],
        )
        part = prepare_games(synthetic.games(10), 2, synthetic.replay)
        self.assertEqual(
            (out / "train.rows").read_bytes(), b"".join(e.row for e in part.train)
        )
        splits = [(g["game_id"], g["split"]) for g in record["games"]]
        self.assertEqual(splits, [(s.game.game_id, s.split) for s in part.summaries])
        self.assertEqual([s for _, s in splits].count("validation"), 2)
        for name, n in (
            ("train", len(part.train)),
            ("validation", len(part.validation)),
        ):
            m = record["metrics"][name]
            self.assertEqual(m["rows"], n)
            self.assertTrue(0 <= m["accuracy"] <= 1)
            self.assertLess(m["loss"], m["uniform_loss"])  # designed synthetic teacher
        self.assertEqual(
            set(record["resources"]["stages"]),
            {"preflight", "replay", "fit", "evaluate"},
        )
        for stage in record["resources"]["stages"].values():
            self.assertTrue(all(v >= 0 for v in stage.values()))
        self.assertGreater(record["resources"]["host_peak_rss_bytes"], 0)
        for stage in ("fit", "evaluate"):
            worker = record["resources"]["worker"][stage]
            self.assertGreater(worker["peak_rss_bytes"], 0)
            self.assertGreaterEqual(worker["cpu_seconds"], 0)
        self.assertGreater(record["resources"]["run_dir_bytes"], 0)
        self.assertEqual(record["plan"]["fields"]["games"], 10)
        self.assertEqual(len(record["code"]["worker_sha256"]), 64)
        self.assertEqual(
            verify(out, WORKER)["model_sha256"], record["files"]["model.txt"]["sha256"]
        )
        assert_no_children(self)

        for name, data in (
            ("model.txt", b"discard-linear-v1 0 0 0 0 0 0 0 0\n"),
            ("train.rows", b""),
        ):
            copy = self.dir / f"tampered-{name}"
            shutil.copytree(out, copy)
            (copy / name).write_bytes(data)
            with self.assertRaises(ValueError):
                verify(copy, WORKER)
        copy = self.dir / "tampered-split"
        shutil.copytree(out, copy)
        tampered = json.loads((copy / "run.json").read_bytes())
        first, second = tampered["games"][1:3]  # one validation, one train game
        first["split"], second["split"] = second["split"], first["split"]
        (copy / "run.json").write_text(json.dumps(tampered))
        with self.assertRaises(ValueError):
            verify(copy, WORKER)
        with self.assertRaises(ValueError):
            verify(out, (sys.executable,))

    def test_labels_stay_on_the_host(self):
        part = prepare_games(synthetic.games(10), 2, synthetic.replay)
        for e in part.train + part.validation:
            label, request, legal = split_row(e.row)
            self.assertEqual(e.row, f"T1 {label} ".encode() + request)
            self.assertTrue(request.startswith(b"D1 ") and label in legal)
            self.assertNotIn(e.game.game_id.encode(), request)

    def test_output_must_be_new_and_outside_git(self):
        for out in (
            self.dir,
            ROOT / "runs-must-not-be-here",
            self.dir / "missing" / "run",
        ):
            with self.assertRaises(ValueError):
                run(
                    synthetic_manifest(),
                    synthetic.replay,
                    out,
                    WORKER,
                    require_clean=False,
                )
        self.assertFalse((ROOT / "runs-must-not-be-here").exists())
        os.symlink(ROOT / "docs", self.dir / "link")
        with self.assertRaises(ValueError):  # resolved before the Git check
            run(
                synthetic_manifest(),
                synthetic.replay,
                self.dir / "link" / "run",
                WORKER,
                require_clean=False,
            )
        self.assertFalse((ROOT / "docs" / "run").exists())
        out = self.dir / "real"
        # Real data never runs from a dirty tree or under another plan.
        for plan, clean in ((PLAN, False), (replace(PLAN, fit_cpu_seconds=600), True)):
            with self.assertRaisesRegex(ValueError, "fixed plan and a clean"):
                run(
                    encode(riichilab()),
                    synthetic.replay,
                    out,
                    WORKER,
                    plan=plan,
                    require_clean=clean,
                    now=NOW,
                )
            self.assertFalse(out.exists())

    def test_stops_are_recorded_and_final(self):
        out = self.dir / "limit"
        plan = replace(PLAN, max_rows_per_split=10)
        with self.assertRaises(Stop):
            run(
                synthetic_manifest(),
                synthetic.replay,
                out,
                WORKER,
                plan=plan,
                require_clean=False,
            )
        record = json.loads((out / "run.json").read_bytes())
        self.assertEqual(record["status"], "stopped")
        self.assertIn("teacher rows exceed", record["stop_reason"])
        self.assertFalse((out / "model.txt").exists())
        with self.assertRaises(ValueError):
            verify(out, WORKER)

        def unsupported(game, observe):
            result = synthetic.replay(game, observe)
            if game.game_id == "synthetic-03":
                result.supported = False
            return result

        out = self.dir / "replay"
        with self.assertRaises(ValueError):
            run(synthetic_manifest(), unsupported, out, WORKER, require_clean=False)
        record = json.loads((out / "run.json").read_bytes())
        self.assertEqual(record["status"], "stopped")
        self.assertEqual(
            sorted(p.name for p in out.iterdir()), ["manifest.json", "run.json"]
        )

        class SourceError(Exception):  # e.g. a host-side replay error type
            pass

        def failing(game, observe):
            raise SourceError("replay failed")

        out = self.dir / "any-error"
        with self.assertRaises(SourceError):
            run(synthetic_manifest(), failing, out, WORKER, require_clean=False)
        record = json.loads((out / "run.json").read_bytes())
        self.assertEqual(
            (record["status"], record["stop_reason"]),
            ("stopped", "SourceError: replay failed"),
        )

        for plan in (
            replace(PLAN, max_run_seconds=0),
            replace(PLAN, max_host_rss_bytes=1),
        ):
            out = self.dir / "early"
            with self.assertRaises(Stop):
                run(
                    synthetic_manifest(),
                    synthetic.replay,
                    out,
                    WORKER,
                    plan=plan,
                    require_clean=False,
                )
            self.assertFalse(out.exists())


class ManifestTests(unittest.TestCase):
    def test_valid_riichilab_manifest_and_content_check(self):
        kind, games = load_manifest(encode(riichilab()), now=NOW)
        with self.assertRaises(ValueError):  # acquired after "now": not yet possible
            load_manifest(encode(riichilab()), now=datetime(2026, 12, 12, tzinfo=UTC))
        self.assertEqual((kind, len(games)), ("riichilab", 10))
        self.assertEqual({len(g.teachers) for g in games}, {4})
        game = games[0]
        self.assertEqual(
            require_content(game, game.game_id.encode()), game.game_id.encode()
        )
        with self.assertRaises(ValueError):
            require_content(game, b"other bytes")

    def test_dated_manifest_preserves_available_precision(self):
        m = riichilab()
        m["schema"] = DATED_MANIFEST_SCHEMA
        for i, e in enumerate(m["games"]):
            e["ended_at"] = (
                "2026-12-13",
                "2026-12-13T00:00Z",
                "2026-12-13T00:00:00Z",
            )[i % 3]
            e["end_date_source"] = (
                f"https://logs.riichi.dev/mjai-logs/2026/12/13/{e['game_id']}.jsonl.gz"
            )
        kind, games = load_manifest(encode(m), now=NOW)
        self.assertEqual((kind, len(games)), ("riichilab", 10))
        self.assertEqual(games, load_manifest(encode(riichilab()), now=NOW)[1])
        # The manifest bytes retain the reported precision.
        self.assertEqual(m["games"][0]["ended_at"], "2026-12-13")

    def test_dated_manifest_fail_closed(self):
        def dated(**changes):
            m = riichilab()
            m["schema"] = DATED_MANIFEST_SCHEMA
            for e in m["games"]:
                e["ended_at"] = "2026-12-13"
                e["end_date_source"] = (
                    f"https://logs.riichi.dev/mjai-logs/2026/12/13/{e['game_id']}.jsonl.gz"
                )
            m["games"][0].update(changes)
            return m

        e = dated()["games"][0]
        url = e["end_date_source"]
        cases = [
            dated(ended_at="2026-12-12", end_date_source=url.replace("/13/", "/12/")),
            dated(ended_at="2026-12-14", end_date_source=url.replace("/13/", "/14/")),
            dated(
                ended_at="2026-02-30",
                end_date_source=url.replace("/12/13/", "/02/30/"),
            ),
            dated(ended_at="2026-12-13T00:01Z"),
            dated(ended_at="2026-12-13T00:00"),
            dated(ended_at="2026-12-13T00:00:00+09:00"),
            dated(ended_at=None),
            dated(end_date_source=url.replace("/13/", "/12/")),
            dated(end_date_source=url.replace(e["game_id"], "another-id")),
            dated(end_date_source=url.replace("logs.riichi.dev", "example.org")),
            dated(end_date_source=url + "?download=1"),
            dated(acquired_at="2026-12-12T23:59:59Z"),
            dated(acquired_at="2026-12-15T00:00:00Z"),
        ]
        missing = dated()
        del missing["games"][0]["end_date_source"]
        cases.append(missing)
        v1 = riichilab()
        v1["games"][0]["ended_at"] = "2026-12-13"
        cases.append(v1)
        for m in cases:
            with self.subTest(m=m["games"][0]), self.assertRaises(ValueError):
                load_manifest(encode(m), now=NOW)
        with self.assertRaises(ValueError):
            load_manifest(encode(manifest(schema=DATED_MANIFEST_SCHEMA)), now=NOW)
        with self.assertRaises(ValueError):
            load_manifest(encode(manifest(schema="lisjong-learning-game-manifest-v3")), now=NOW)

    def test_fail_closed(self):
        def game(**changes):
            m = riichilab()
            m["games"][0].update(changes)
            return m

        early = "2026-12-12T23:59:59Z"
        cases = [
            manifest(schema="lisjong-learning-game-manifest-v2"),
            manifest(data_kind="tenhou"),
            manifest(extra=1),
            {
                **riichilab(),
                "source": {**riichilab()["source"], "license": "CC-BY-SA-4.0"},
            },
            {**riichilab(), "source": {**riichilab()["source"], "attribution": ""}},
            {
                **riichilab(),
                "replay": {**riichilab()["replay"], "arena_revision": "main"},
            },
            manifest(
                data_kind="riichilab"
            ),  # synthetic source cannot pass as RiichiLab
            game(ended_at=early, acquired_at=early),
            game(acquired_at=early),
            game(ended_at="2026-12-13 00:00:00"),
            game(game_mode="4p-red-east"),
            game(game_id="has space"),
            game(content_sha256="A" * 64),
            game(teachers=[[0, 1], [1, 2], [2, 3]]),
            game(teachers=[[0, 1], [1, 2], [2, 3], [2, 4]]),
            game(teachers=[[0, True], [1, 2], [2, 3], [3, 4]]),
            game(teachers=[[0, -1], [1, 2], [2, 3], [3, 4]]),
            game(note="x"),
            game(acquired_at="2099-01-01T00:00:00Z"),
        ]
        relabeled = manifest()
        relabeled["games"][0]["game_id"] = "real-looking-id"
        cases.append(relabeled)
        for m in cases:
            with self.subTest(m=json.dumps(m)[:80]), self.assertRaises(ValueError):
                load_manifest(encode(m), now=NOW)
        with self.assertRaises(ValueError):
            load_manifest(b'{"schema": 1, "schema": 2}')
        short = riichilab()
        short["games"].pop()
        with self.assertRaises(Stop):  # never topped up
            load_manifest(encode(short), now=NOW)
        self.assertEqual(NEW_LICENSE_CUTOFF, "2026-12-13T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
