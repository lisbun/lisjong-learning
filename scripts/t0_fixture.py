"""Synthetic inputs of the T0 measurement, for its tests and the service rehearsal.

The deals are those of `s2_fixture` (no third-party byte, no calls). The layout, the code
path and the limits are those of the real run; identities and counts differ, and
`t0_restore` refuses the real games under any config but the fixed one.

    python -B -m scripts.t0_fixture build ROOT [--full]
    python -B -m scripts.t0_fixture run ROOT OUT
    python -B -m scripts.t0_fixture verify ROOT OUT
"""

import argparse
import importlib
import json
import platform
import random
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import _lisjong_native
import lisjong
import lisjong_engine
from lisjong_arena.riichilab_source_pilot import materialization

from adapters.run import _file_digest, _tree_digest
from scripts import compare_s2 as s2
from scripts import s2_data as data
from scripts import s2_fixture as deals
from scripts import t0_restore as t0
from scripts import t0_stats as stats
from scripts.diagnose_ukeire import _git

SMALL = {
    "games": 10,
    "seats_per_teacher": 3,
    "train_games": 7,
    "half_games": 4,
    "max_unsupported": 2,
    "max_lost_seats_per_teacher": 1,
}


def expected_here() -> s2.Expected:
    arena = Path(materialization.__file__).resolve().parent
    extension = importlib.import_module("_lisjong_native._lisjong_native").__file__
    return replace(
        s2.Expected(),
        arena_revision=_git(arena, "rev-parse", "HEAD"),
        python=platform.python_version(),
        riichienv=version("riichienv"),
        lisjong_revision=_lisjong_native.SOURCE_REVISION,
        native_extension=_file_digest(extension),
        lisjong_tree=_tree_digest(lisjong),
    )


def s2_result(root: Path, manifest: dict, plan: data.DataPlan) -> bytes:
    """What S2 records of these games, by S2's own functions. SELECT is marked."""
    records = []
    for entry in manifest["games"]:
        record = {k: entry[k] for k in ("game_id", "split")}
        if entry["split"] == data.SELECT:
            records.append(record | {"never": "read"})
            continue
        path = root / "source/raw/games" / f"{entry['game_id']}.jsonl.gz"
        _, _, counts = data.reconstruct(
            data.game_of(entry), path, materialization.materialize_game, lambda: None
        )
        records.append(record | {"supported": True, "reason": None, **counts})
    return json.dumps({"games": records}).encode()


def build(root: Path, *, full: bool = False, logs: dict | None = None) -> t0.Config:
    """Write `source/`, `s2.json` and `config.json` under a new root.

    `logs` (game ID to raw log) replaces the first deals, for games with calls.
    """
    root.mkdir()
    plan = data.DataPlan() if full else replace(data.DataPlan(), **SMALL)
    raws = root / "source/raw/games"
    raws.mkdir(parents=True)
    logs = dict(logs or {})
    n = 0
    while len(logs) < plan.games:
        gid = deals.game_id(n)
        logs[gid] = deals.game_log(gid, gid, 10 if full else 2)
        n += 1
    for gid, raw in logs.items():
        (raws / f"{gid}.jsonl.gz").write_bytes(raw)
    parent = deals.parent_manifest(logs, plan, random.Random("t0-fixture-seats"))
    plan = deals.pin(root / "source", parent, plan)
    encoded = (root / "source/manifest.json").read_bytes()
    recorded = s2_result(root, data.convert_manifest(encoded, plan), plan)
    (root / "s2.json").write_bytes(recorded)
    config = t0.Config(
        expected=expected_here(),
        data=plan,
        s2_result=sha256(recorded).hexdigest(),
        engine_tree=_tree_digest(lisjong_engine),
    )
    (root / "config.json").write_text(json.dumps(asdict(config)), encoding="utf-8")
    return config


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, list) else value


def load_config(root: Path) -> t0.Config:
    raw = json.loads((root / "config.json").read_bytes())

    def made(kind, name):
        return kind(**{k: _tuples(v) for k, v in raw.pop(name).items()})

    return t0.Config(
        expected=made(s2.Expected, "expected"),
        data=made(data.DataPlan, "data"),
        limits=made(s2.Limits, "limits"),
        rule=made(stats.Rule, "rule"),
        **raw,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "run", "verify"):
        p = commands.add_parser(name)
        p.add_argument("root", type=Path)
        if name == "build":
            p.add_argument("--full", action="store_true")
        else:
            p.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(json.dumps({"config": build(args.root, full=args.full).digest()}))
        return 0
    config = load_config(args.root)
    inputs = (args.root / "source", args.root / "s2.json", args.out)
    if args.command == "run":
        result = t0.run(*inputs, config=config)
        done = {"status": result["status"], "compared": result["compared"]}
    else:
        t0.confine(config)
        done = t0.verify(*inputs, config=config)
    print(json.dumps(done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
