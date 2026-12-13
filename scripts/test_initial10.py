"""Synthetic only. Add the pinned Arena tests directory to PYTHONPATH."""

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from _riichilab_source_pilot_fixtures import normal_discard_log
from lisjong_arena.riichilab_corpus.models import CorpusError

from adapters import run as learning
from adapters import synthetic
from adapters.games import Game, prepare_games, split_order
from scripts import initial10 as host


def log(gid):
    events = normal_discard_log()
    events[0].update(game_uuid=gid, names=["A", "B", "C", "D"])
    return gzip.compress(b"\n".join(json.dumps(e).encode() for e in events), mtime=0)


def metadata(gid):
    return {
        "ok": True,
        "data": {
            "id": gid,
            "game_type": "ranked",
            "player_count": 4,
            "played_at": "2026-12-13 00:10:00",
            "players": [{"game_id": gid, "seat": s, "bot_id": 900 + s} for s in reversed(range(4))],
        },
    }


def response(url, limit, media):
    name = url.split("/")[-1]
    if url.startswith(host.API):
        data = json.dumps(metadata(name)).encode()
    else:
        data = log(name.removesuffix(".jsonl.gz"))
    return data, {
        "url": url,
        "received": host.FIRST_TIME,
        "status": 200,
        "sha256": host.digest(data),
        "bytes": len(data),
        "media": media,
    }


def project(manifest, replay, out, worker):
    _, games = learning.load_manifest(manifest)
    return prepare_games(games, 2, replay)


def stand_in(events, *, game_id, target_seats, game_mode, decision_observer):
    if events[0]["game_uuid"] != game_id or game_mode != "4p-red-half":
        raise AssertionError
    return synthetic.replay(Game(game_id, "0" * 64, tuple(target_seats.items())), decision_observer)


class HTTPTests(unittest.TestCase):
    def test_no_redirect_retry_or_oversize(self):
        with (
            patch.object(host, "HTTPSConnection") as conn,
            patch.object(host.signal, "alarm", create=True),
        ):
            for status in (301, 429, 500, 200):
                conn.reset_mock()
                response = conn.return_value.getresponse.return_value
                response.status = status
                response.headers.get_content_type.return_value = "application/json"
                response.getheader.return_value = "identity"
                response.read.return_value = b"oversize"
                with self.assertRaises(learning.Stop):
                    host.get(host.API + "fixture", 2, "application/json")
                conn.return_value.request.assert_called_once_with("GET", "/api/v1/games/fixture")
                conn.return_value.close.assert_called_once()
                if status != 200:
                    response.read.assert_not_called()


class InitialTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.source = self.root / "source"
        raw = self.source / "raw"
        raw.mkdir(parents=True)
        self.ids = tuple(f"fixture-{i}" for i in range(10))
        gid = self.ids[0]
        data = log(gid)
        self.enterContext(
            patch.multiple(host, IDS=self.ids, FIRST_HASH=host.digest(data), FIRST_BYTES=len(data))
        )
        self.raw = raw / (gid + ".jsonl.gz")
        self.raw.write_bytes(data)
        (self.source / "acquisition.json").write_text(
            json.dumps(
                {
                    "schema": "lisjong-learning-single-log-acquisition-v1",
                    "game_id": gid,
                    "source_url": host.LOG + self.raw.name,
                    "get": {
                        "status": 200,
                        "byte_count": len(data),
                        "sha256": host.digest(data),
                        "response_completed_at_utc": host.FIRST_TIME,
                    },
                }
            )
        )
        self.get = self.enterContext(patch.object(host, "get", side_effect=response))
        self.sleep = self.enterContext(patch.object(host, "sleep"))

    def test_fixed_ids_and_split(self):
        with patch.object(host, "IDS", ORIGINAL):
            self.assertEqual(
                host.digest(("\n".join(host.IDS) + "\n").encode()),
                "dd37aac1dc418f63d27e7a91ee1719b6e3ba0105839b6ae045c2a3b297e7b691",
            )
            rows = [SimpleNamespace(game_id=i) for i in host.IDS]
            self.assertEqual(
                [rows.index(r) + 1 for r in split_order(rows)], [10, 1, 9, 6, 7, 8, 4, 5, 2, 3]
            )
            self.assertEqual(learning.PLAN.digest(), host.PLAN_HASH)

    def test_batch(self):
        key = host.acquire(self.source)
        self.assertEqual(
            [c.args[0] for c in self.get.call_args_list],
            [host.API + i for i in self.ids] + [host.LOG + i + ".jsonl.gz" for i in self.ids[1:]],
        )
        self.assertEqual([c.args for c in self.sleep.call_args_list], [(2,)] * 18)
        with self.assertRaises(FileExistsError):
            host.acquire(self.source)
        self.assertEqual(self.get.call_count, 19)
        games = json.loads(host.manifest(self.source, key))["games"]
        self.assertEqual([g["game_id"] for g in games], list(self.ids))
        for g in games:
            self.assertEqual(g["ended_at"], "2026-12-13")
            self.assertEqual(g["teachers"], [[i, 900 + i] for i in range(4)])
        with patch.object(learning, "run", side_effect=project):
            part = host.train(self.root, key, stand_in)
        self.assertEqual((len(part.train), len(part.validation)), (192, 48))

    def test_cache_required_before_network(self):
        self.raw.write_bytes(b"tampered")
        with self.assertRaises(learning.Stop):
            host.acquire(self.source)
        self.get.assert_not_called()

    def test_failed_metadata_never_requests_raw(self):
        self.get.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            host.acquire(self.source)
        self.assertEqual(self.get.call_count, 1)
        self.assertFalse((self.source / "initial/receipts.json").exists())

    def test_invalid_identity_and_mode(self):
        gid = self.ids[0]
        for changes in (
            {"id": "other"},
            {"game_type": "validation"},
            {"player_count": 3},
            {"player_count": 4.0},
            {"game_mode": "4p-red-east"},
            {"players": []},
            {"players": [{"game_id": gid, "seat": 1, "bot_id": 1}] * 4},
        ):
            m = metadata(gid)
            m["data"].update(changes)
            with self.assertRaises(learning.Stop):
                host.teachers(gid, json.dumps(m).encode())
        for uid in (None, "other"):
            with self.assertRaises(learning.Stop):
                host.events_for(gid, log(uid))
        with self.assertRaises(CorpusError):
            host.events_for(gid, b"not gzip")

    def test_binding(self):
        key = host.acquire(self.source)
        with self.assertRaises(learning.Stop):
            host.manifest(self.source, "a" * 64)
        other = self.source / "raw/fixture-1.jsonl.gz"
        other.write_bytes(log("other"))
        with patch.object(learning, "run", side_effect=project), self.assertRaises(ValueError):
            host.train(self.root, key, stand_in)
        (self.source / "initial/fixture-1.json").write_bytes(b"{}")
        with self.assertRaises(learning.Stop):
            host.manifest(self.source, key)

    def test_unsupported_is_final(self):
        key = host.acquire(self.source)
        _, games = learning.load_manifest(host.manifest(self.source, key))
        first_id = split_order(games)[0].game_id
        fail = Mock(return_value=SimpleNamespace(game_id=first_id, supported=False))
        with patch.object(learning, "run", side_effect=project), self.assertRaises(ValueError):
            host.train(self.root, key, fail)
        self.assertEqual(fail.call_count, 1)

    @unittest.skipUnless(sys.platform == "linux", "Linux Arena and real worker")
    def test_linux_arena_worker_and_verify(self):
        from lisjong_arena.riichilab_source_pilot.materialization import (
            materialize_game,
        )

        key = host.acquire(self.source)
        record = host.train(self.root, key, materialize_game)
        out = self.root / "run"
        self.assertEqual(record["status"], "completed")
        self.assertEqual((out / "manifest.json").read_bytes(), host.manifest(self.source, key))
        self.assertTrue(learning.verify(out, (str(host.WORKER),))["verified"])


ORIGINAL = host.IDS
