"""T1 stage B with synthetic games and an invented teacher, from the first step to the last.

    PYTHONPATH=<arena>/tests python -B -m scripts.t1b_fixture build ROOT
    PYTHONPATH=<arena>/tests python -B -m scripts.t1b_fixture step STEP ROOT
    PYTHONPATH=<arena>/tests python -B -m scripts.t1b_fixture measure ROOT

The games are played by a noisy rule in RiichiEnv, the teacher is Arena's fake one: no
third-party byte. Both come from the tests of the Arena checkout. `t1b_run` refuses the
real games under this config. `measure` gives the times that the launcher plans with.
"""

import argparse
import gzip
import json
import multiprocessing
import random
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import _lisjong_native
import lisjong_arena
import torch
from lisjong_arena.policy_catalog import create_placement_aware_speed_call
from lisjong_arena.riichilab_source_pilot.materialization import materialize_game

from adapters import miai_inputs as inputs
from adapters.run import ROOT, _file_digest, _json_digest
from scripts import s2_data
from scripts import s2_fixture as deals
from scripts import t0_restore as t0
from scripts import t1b_data as td
from scripts import t1b_fit as fit
from scripts import t1b_plan as tp
from scripts import t1b_run as tr
from scripts import t1b_stats as stats
from scripts.diagnose_ukeire import _git

SMALL_DATA = {
    "games": 10,
    "seats_per_teacher": 3,
    "train_games": 7,
    "half_games": 4,
}
SMALL_PLAN = {
    "tables": 7,
    "half_tables": 4,
    "select_tables": 3,
    "first_tables": 2,
    "replayed_seats": 3,
    "holdout": 2,
    "half_holdout": 1,
    "epochs": 2,
    "widths": (8, 16),
    "min_opportunities": 15,
    "min_tables": 1,
    "bootstrap_reps": 400,
}
MIB = 1 << 20
ROUNDS = 3  # of each game: the whole test stays short
FULL_DECISIONS = 120_000  # about what 140 real tables hold (T0)
BOT = {
    "identity": "fixture",
    "argv": ["/bot/fake", "--seat", "{seat}"],
    "files": [{"source": "/bot-source", "target": "/bot/fake", "sha256": "0" * 64}],
    "system_files": [],
    "limits": {
        "memory_bytes": 1024 * MIB,
        "tasks": 8,
        "cpu_percent": 100,
        "runtime_seconds": 3600,
        "scratch_bytes": MIB,
        "reply_seconds": 30.0,
        "line_bytes": MIB,
        "output_bytes": 64 * MIB,
        "start_seconds": 60.0,
        "stop_seconds": 5.0,
    },
}


@contextmanager
def invented(script):
    """Arena's fake teacher, in this process."""
    from _miai_teacher_log_fixtures import FakeLogTeacher

    class Bot(FakeLogTeacher):
        def finish(self) -> None:
            if next(self._steps, None) is not None:
                raise AssertionError("not every line was sent")

    yield Bot(script)


def _game(n: int) -> tuple[str, bytes]:
    from _miai_teacher_log_fixtures import kan_round, play

    gid = deals.game_id(n)
    events = play(n)
    ends = [i for i, e in enumerate(events) if e["type"] == "end_kyoku"]
    events = events[: ends[ROUNDS - 1] + 1]
    # One more round with a riichi whose waits are used up, for all of its declaration
    # tiles or for one of two. The fake teacher does not list those, like the real one.
    drawn = "N" if n % 2 else "6p"
    events += [*kan_round(drawn, (drawn, True, False)), {"type": "end_game"}]
    events[0] = {"type": "start_game", "game_uuid": gid, "names": list("ABCD")}
    return gid, deals.encode(events)


def _target(gid: str, raw: bytes) -> list:
    """What names the turn of seat 0 whose riichi is left out as a whole."""
    events = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    kan = max(i for i, e in enumerate(events) if e["type"] == "ankan")
    turn = next(i for i in range(kan, len(events)) if events[i]["type"] == "tsumo")
    return ["fixture", gid, 0, 0, turn, 0, True] if events[turn]["pai"] == "N" else []


def _recorded(job) -> tuple[dict, bytes]:
    source, table, train = job
    with t0.Raws(source / "raw/games", [table]) as raws:
        counts = t0.measure(table, "a", raws, materialize_game)["s2"]
        line = b""
        if train:
            found = t0.measure(table, "b", raws, materialize_game)
            line = json.dumps(found).encode() + b"\n"
    split = s2_data.TRAIN if train else s2_data.SELECT
    entry = {"game_id": table.game.game_id, "split": split}
    return entry | {"supported": True, "reason": None, **counts}, line


def build(root: Path) -> None:
    """Games, S2's counts and T0's records of them, and the config, under a new root."""
    root.mkdir()
    source = root / "source"
    folder = source / "raw/games"
    folder.mkdir(parents=True)
    data = replace(s2_data.DataPlan(), **SMALL_DATA)
    context = multiprocessing.get_context("spawn")
    with context.Pool(4) as pool:
        logs = dict(pool.imap(_game, range(data.games)))
        for gid, raw in logs.items():
            (folder / f"{gid}.jsonl.gz").write_bytes(raw)
        seats = random.Random("t1b-fixture-seats")
        data = deals.pin(source, deals.parent_manifest(logs, data, seats), data)
        parent = (source / "manifest.json").read_bytes()
        jobs = [
            (source, table, split == s2_data.TRAIN)
            for split in (s2_data.TRAIN, s2_data.SELECT)
            for table in t0.tables(parent, data, split)
        ]
        found = list(pool.imap(_recorded, jobs))
    (root / "s2.json").write_text(json.dumps({"games": [g for g, _ in found]}))
    (root / "t0.jsonl").write_bytes(b"".join(line for _, line in found))
    (root / "bot.json").write_text(json.dumps(BOT))
    train = [t.game.game_id for t in t0.tables(parent, data, s2_data.TRAIN)]
    named = [_target(gid, logs[gid]) for gid in train]
    (root / "target.json").write_text(json.dumps([next(filter(None, named))]))
    plan = replace(tp.Plan(), **SMALL_PLAN)
    digests = {
        "s2_result": _file_digest(root / "s2.json"),
        "t0_records": _file_digest(root / "t0.jsonl"),
    }
    saved = {"data": asdict(data), "plan": asdict(plan), **digests}
    (root / "config.json").write_text(json.dumps(saved))


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, list) else value


def run_of(
    root: Path,
    *,
    confined: bool = False,
    worker: Path | None = None,
    frozen: str | None = None,
    out: str = "out",
) -> tr.Run:
    saved = {k: v for k, v in td.load_json(root / "config.json").items()}
    config = td.Config(
        plan=tp.Plan(**{k: _tuples(v) for k, v in saved.pop("plan").items()}),
        data=s2_data.DataPlan(**{k: _tuples(v) for k, v in saved.pop("data").items()}),
        **saved,
    )
    worker = worker or ROOT / "target/release/lisjong-learning"
    run = tr.Run(
        root / "source",
        root / "s2.json",
        root / "t0.jsonl",
        root / "bot.json",
        worker,
        root / out,
        tr.Pins("", "", "", "", ""),
        frozen,
        config,
        invented,
        confined,
        root / "target.json",
        _file_digest(root / "target.json"),
    )
    arena = Path(lisjong_arena.__file__).resolve().parents[2]
    pins = tr.Pins(
        learning=_git(ROOT, "rev-parse", "HEAD"),
        arena=_git(arena, "rev-parse", "HEAD"),
        lisjong=_lisjong_native.SOURCE_REVISION,
        bot=_json_digest(run.teacher().to_document()),
        worker=_file_digest(worker),
    )
    return replace(run, pins=pins)


# -- times on data of the real size ----------------------------------------------------


def _clock() -> float:
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def _pass(job) -> float:
    """One epoch on 7 in 8 of the decisions and a look at the rest, as in a real fit."""
    folder, name, width = job
    head = fit.Head(folder / name, inputs.SHARED, inputs.COLUMNS[name])
    n = len(head.count)
    started = _clock()
    fit.train(head, torch.arange(n // 8, n), width, 0, 1, torch.arange(n // 8))
    return _clock() - started


def _linear(job) -> float:
    folder, name = job
    head = fit.Head(folder / name, inputs.SHARED, inputs.COLUMNS[name])
    started = _clock()
    fit.train_linear(head, torch.arange(len(head.count)))
    return _clock() - started


def _table(job) -> dict:
    """The steps of one table one by one, with networks of the real widths."""
    run, table, identity, scope = job
    policy = create_placement_aware_speed_call()
    with run.raws([table]) as raws:
        started = _clock()
        found, _ = td.taught(table, raws, run.answers, identity)
        restored = _clock()
    pairs = list(td.encoded(found, scope))
    encoded = _clock()
    for item, made in pairs:
        td.judged(item, made, policy)
    judged = _clock()
    for name in scope.heads:
        asked = [
            fit.Scored(e.ids, e.shared, e.rows) for _, e in pairs if e.head == name
        ]
        for width in tp.WIDTHS:
            weights = fit.parameters(inputs.SHARED, inputs.COLUMNS[name], width, 0)
            model = fit.to_bytes(weights)
            # Six networks of each width are scored; two are enough to time.
            for _ in range(2):
                scores = fit.score(fit.from_bytes(model), asked)
                fit.same_in_rust(run.worker, model, asked, scores)
    return {
        "n": len(pairs),
        "restore": restored - started,
        "encode": encoded - restored,
        "parent": judged - encoded,
        "rust": 3 * (_clock() - judged),
    }


def measure(root: Path) -> dict:
    """The numbers of `t1b_plan.Costs`. Needs `select` of this fixture to be done.

    Its training files are repeated up to the size of the real ones, and four processes
    work at once, so that memory and caches are as crowded as in the run.
    """
    run = run_of(root)
    frozen = td.load_json(run.out / tr.FROZEN)
    scope = tr.ts.Scope(tuple(frozen["kept"]), ())
    tables = [*run.tables(), run.tables()[0]]
    jobs = [(run, t, frozen["teacher"], scope) for t in tables]
    found = list(tr.pool(run, _table, jobs))
    n, workers = sum(f["n"] for f in found), run.config.limits.workers

    def each(key, by):
        return sum(f[key] for f in found) / by / workers

    out = {
        "decisions": n,
        "restore_decision": each("restore", n),
        "encode_decision": each("encode", n),
        "parent_decision": each("parent", n),
        "rust_decision": each("rust", n),
    }
    folder = root / "measure"
    folder.mkdir()
    counts = {h: r["decisions"] for h, r in frozen["heads"].items()}
    repeat = -(-FULL_DECISIONS // sum(counts.values()))
    for name in scope.heads:
        (folder / name).mkdir()
        for file in map(fit.file_name, fit.FILES):
            data = (run.out / "train" / name / file).read_bytes()
            with open(folder / name / file, "xb") as handle:
                handle.writelines(data for _ in range(repeat))
    out["repeated"] = {name: repeat * count for name, count in counts.items()}
    out["epoch"], out["linear"] = {}, {}
    for name in scope.heads:
        out["epoch"][name] = {}
        for width in tp.WIDTHS:
            spent = max(tr.pool(run, _pass, [(folder, name, width)] * workers))
            out["epoch"][name][width] = spent / workers / (repeat * counts[name])
        spent = next(tr.pool(run, _linear, [(folder, name)]))
        out["linear"][name] = spent / (repeat * counts[name])
    shutil.rmtree(folder)
    out["verify"] = _verdicts(run, frozen)
    return out


def _verdicts(run: tr.Run, frozen: dict) -> float:
    """The verdicts over as many decisions, tables and resamples as the real ones."""
    with gzip.open(run.out / "scores.jsonl.gz") as handle:
        rows = [json.loads(line) for line in handle]
    plan = replace(run.config.plan, bootstrap_reps=tp.Plan().bootstrap_reps)
    tables = [f"t{n:02}" for n in range(tp.Plan().select_tables)]
    count = FULL_DECISIONS * len(tables) // tp.Plan().tables
    some = [
        rows[i % len(rows)] | {"table": tables[i % len(tables)]} for i in range(count)
    ]
    widths = {name: record["width"] for name, record in frozen["heads"].items()}
    started = _clock()
    stats.result(some, tables, widths, plan)
    return _clock() - started


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("root", type=Path)
    p = commands.add_parser("step")
    p.add_argument("step", choices=(*tr.STEPS, tr.SEAT))
    p.add_argument("root", type=Path)
    p.add_argument("--confined", action="store_true")
    p.add_argument("--frozen-pin")
    commands.add_parser("measure").add_argument("root", type=Path)
    args = parser.parse_args(argv)
    root = args.root.absolute()
    if args.command == "build":
        build(root)
        return 0
    tr.forbid_network()
    fit.one_thread()
    if args.command == "measure":
        print(json.dumps(measure(root), indent=1))
        return 0
    out = "out-seat" if args.step == tr.SEAT else "out"
    run = run_of(root, confined=args.confined, frozen=args.frozen_pin, out=out)
    print(json.dumps(tr.step(run, args.step)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
