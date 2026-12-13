"""One initial batch. Requires separate execution approval. Run from the Learning root on WSL2."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPSConnection
from importlib.metadata import version
from pathlib import Path
from time import sleep
from urllib.parse import urlsplit

from lisjong_arena.riichilab_corpus.models import strict_json_loads
from lisjong_arena.riichilab_corpus.validation import (
    parse_jsonl_gzip,
    validate_mjai_log,
)

from adapters import run as learning

# Issue #1, comments 7662882442 (selection) and 7663043177 (first receipt).
IDS = (
    "b38be9eb-15eb-471e-985a-a69885dfc61c",
    "61e085d0-d5f6-4a77-9fc3-843009b5017b",
    "10eeb043-37d7-4e43-837a-3d8f72d1328f",
    "ba774509-65ab-4c99-8399-bbd23dc5c2c1",
    "5da678ad-31f7-4136-929f-78523c7c41c4",
    "f1321cf7-f924-4ade-9d0e-197bb21749bf",
    "d3515086-7dae-4905-a7cf-e9ad271dba28",
    "c434c5b7-a522-4863-894e-95d031e4e8ef",
    "401bbf51-f105-425c-8861-c048a70d71c4",
    "29503fb0-1194-4657-952f-49290aae2857",
)
FIRST_HASH = "832f4a62a3ac1652b665279a86a6937232ae80c23612a808a3c5fe6462a00afd"
FIRST_BYTES = 4370
FIRST_TIME = "2026-12-13T00:41:27.200465Z"
API = "https://api.riichi.dev/api/v1/games/"
LOG = "https://logs.riichi.dev/mjai-logs/2026/12/13/"
ARENA = "265ce0576af423e9a9c8a3cd555a006b9cc10488"
CORE = "c0bf758d30696296839d67bad9ad4b95b4385651"
PLAN_HASH = "820a7490995ff798bc9cac6f81c29f38486ea496a8c69f7bdca6dcffae9a037a"
ROOT = Path.home() / "projects/lisjong-run-artifacts/discard-v1-initial-10"
WORKER = learning.ROOT / "target/release/lisjong-learning"


def require(condition, reason):
    if not condition:
        raise learning.Stop(reason)


def save(path, data):
    with path.open("xb") as file:
        file.write(data)


def digest(data):
    return sha256(data).hexdigest()


def get(url, limit, media):
    """Direct HTTPS, no credentials, redirects or retries."""
    u = urlsplit(url)
    conn = HTTPSConnection(u.hostname, timeout=15)
    signal.alarm(15)
    try:
        conn.request("GET", u.path)
        response = conn.getresponse()
        require(response.status == 200, f"HTTP {response.status}")
        require(response.headers.get_content_type() == media, "unexpected media type")
        require(response.getheader("Content-Encoding", "identity") == "identity", "encoding")
        data = response.read(limit + 1)
        size = response.getheader("Content-Length")
        require(0 < len(data) <= limit and (size is None or int(size) == len(data)), "size")
        return data, {
            "url": url,
            "status": response.status,
            "media": media,
            "received": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "bytes": len(data),
            "sha256": digest(data),
        }
    finally:
        signal.alarm(0)
        conn.close()


def first(source):
    record = (source / "acquisition.json").read_bytes()
    a = strict_json_loads(record, "first acquisition")
    g = a["get"]
    url = LOG + IDS[0] + ".jsonl.gz"
    require(
        a["schema"] == "lisjong-learning-single-log-acquisition-v1"
        and a["game_id"] == IDS[0]
        and a["source_url"] == url
        and g["status"] == 200
        and g["byte_count"] == FIRST_BYTES
        and g["response_completed_at_utc"] == FIRST_TIME
        and g["sha256"] == FIRST_HASH,
        "first acquisition differs",
    )
    raw = (source / "raw" / (IDS[0] + ".jsonl.gz")).read_bytes()
    require(len(raw) == FIRST_BYTES and digest(raw) == FIRST_HASH, "first raw differs")
    events_for(IDS[0], raw)
    return {
        "url": url,
        "status": 200,
        "received": FIRST_TIME,
        "sha256": FIRST_HASH,
        "bytes": len(raw),
        "acquisition_sha256": digest(record),
    }


def teachers(game_id, data):
    result = strict_json_loads(data, "game metadata")
    d = result["data"]
    players = d["players"]
    require(
        result["ok"] is True
        and d["id"] == game_id
        and d["game_type"] == "ranked"
        and type(d["player_count"]) is int
        and d["player_count"] == 4
        and len(players) == 4
        and d.get("game_mode", learning.PLAN.game_mode) == learning.PLAN.game_mode,
        "not the expected four-player ranked game",
    )
    seats = []
    for p in players:
        seat, bot = p["seat"], p["bot_id"]
        require(
            p["game_id"] == game_id and type(seat) is int and type(bot) is int and bot >= 0,
            "invalid player identity",
        )
        seats.append([seat, bot])
    require(sorted(s for s, _ in seats) == list(range(4)), "missing or duplicate seat")
    return sorted(seats)


def events_for(game_id, raw):
    validate_mjai_log(raw, seats=(0, 1, 2, 3))
    events = list(parse_jsonl_gzip(raw))
    start = events[0]
    require(start.get("game_uuid") == game_id, "missing or different game UUID")
    require(
        isinstance(start.get("names"), list)
        and len(start["names"]) == 4
        and start.get("game_mode", learning.PLAN.game_mode) == learning.PLAN.game_mode
        and all(len(e["tehais"]) == 4 for e in events if e["type"] == "start_kyoku"),
        "inconsistent game mode",
    )
    return events


def acquire(source):
    batch = source / "initial"
    batch.mkdir()  # also the one-shot marker on failure
    receipts = {"metadata": [], "raw": [first(source)]}
    require(
        {p.name for p in (source / "raw").iterdir()} == {IDS[0] + ".jsonl.gz"},
        "unexpected raw cache",
    )
    try:
        collect(source, batch, receipts)
    except Exception:
        save(batch / "stopped.json", json.dumps(receipts, indent=2).encode())
        raise
    data = json.dumps(receipts, sort_keys=True, indent=2).encode()
    save(batch / "receipts.json", data)
    return digest(data)


def collect(source, batch, receipts):
    for index, gid in enumerate(IDS):
        if index:
            sleep(2)
        print("metadata", index + 1, flush=True, file=sys.stderr)
        data, receipt = get(API + gid, 1 << 20, "application/json")
        save(batch / (gid + ".json"), data)
        receipts["metadata"].append(receipt)
        teachers(gid, data)
    for index, gid in enumerate(IDS[1:], 2):
        sleep(2)
        print("raw", index, flush=True, file=sys.stderr)
        name = gid + ".jsonl.gz"
        data, receipt = get(LOG + name, 16 << 20, "application/gzip")
        save(source / "raw" / name, data)
        receipts["raw"].append(receipt)
        events_for(gid, data)


def manifest(source, expected):
    batch = source / "initial"
    raw = (batch / "receipts.json").read_bytes()
    require(digest(raw) == expected, "receipts changed")
    ledger = strict_json_loads(raw, "receipts")
    require(ledger["raw"][0] == first(source), "first receipt changed")
    games = []
    for gid, meta, log in zip(IDS, ledger["metadata"], ledger["raw"], strict=True):
        data = (batch / (gid + ".json")).read_bytes()
        url = LOG + gid + ".jsonl.gz"
        require(
            meta["url"] == API + gid
            and log["url"] == url
            and meta["status"] == log["status"] == 200
            and digest(data) == meta["sha256"],
            "source receipt mismatch",
        )
        received = datetime.fromisoformat(log["received"])
        require(received.tzinfo == UTC, "expected UTC receipt")
        games.append(
            {
                "game_id": gid,
                "teachers": teachers(gid, data),
                "game_mode": learning.PLAN.game_mode,
                "ended_at": "2026-12-13",
                "end_date_source": url,
                "source_ref": url,
                "acquired_at": received.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "content_sha256": log["sha256"],
            }
        )
    return json.dumps(
        {
            "schema": learning.DATED_MANIFEST_SCHEMA,
            "data_kind": "riichilab",
            "games": games,
            "replay": {"riichienv": "0.4.12", "arena_revision": ARENA, "lisjong_revision": CORE},
            "source": dict(
                learning.RIICHILAB_SOURCE,
                attribution="RiichiLab (https://riichi.dev/) CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
                changes="lisjong: selected ten games, reconstructed legal actions, extracted ordinary discards and split by game.",
            ),
        },
        sort_keys=True,
        indent=2,
    ).encode()


def train(root, expected, materialize_game):
    source = root / "source"

    def replay(game, observe):
        print("replay", IDS.index(game.game_id) + 1, flush=True)
        data = (source / "raw" / (game.game_id + ".jsonl.gz")).read_bytes()
        events = events_for(game.game_id, learning.require_content(game, data))
        return materialize_game(
            events,
            game_id=game.game_id,
            target_seats=dict(game.teachers),
            game_mode=learning.PLAN.game_mode,
            decision_observer=observe,
        )

    return learning.run(manifest(source, expected), replay, root / "run", (str(WORKER),))


def main():
    import _lisjong_native
    from lisjong_arena.riichilab_source_pilot import materialization as arena

    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("acquire")
    commands.add_parser("train").add_argument("receipts_sha256")
    args = cli.parse_args()
    os.umask(0o077)
    root = ROOT.resolve(strict=True)
    require(
        root == ROOT
        and not (root / "source/initial").is_symlink()
        and not any((p / ".git").exists() for p in (root, *root.parents))
        and all(not p.is_symlink() for p in (root / "source", root / "source/raw", root / "run"))
        and not (root / "run").exists(),
        "unsafe source or existing run",
    )
    require(shutil.disk_usage(root).free >= learning.PLAN.min_free_disk_bytes, "disk")
    require(
        learning.PLAN.digest() == PLAN_HASH
        and version("riichienv") == "0.4.12"
        and _lisjong_native.SOURCE_REVISION == CORE
        and WORKER.is_file(),
        "environment",
    )
    for repo in (learning.ROOT, Path(arena.__file__).resolve().parents[3]):

        def git(*args, repo=repo):
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

        require(not git("status", "--porcelain"), "dirty checkout")
        if repo != learning.ROOT:
            require(git("rev-parse", "HEAD") == ARENA, "wrong Arena revision")
    if args.action == "acquire":
        print(acquire(root / "source"))
    else:
        print(train(root, args.receipts_sha256, arena.materialize_game)["status"])


if __name__ == "__main__":
    main()
