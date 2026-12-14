"""Synthetic inputs of the S2 comparison (Issue #25), for tests and a service rehearsal.

Random deals played by a noisy shanten rule; no third-party byte. The directory layout,
the replay path and the code are those of the real run. Only the identities, counts and
(for small fixtures) the floors of the config differ, so nothing here can be mistaken
for the real games: `compare_s2.run` refuses them under the fixed config.

    python -m scripts.s2_fixture build ROOT WORKER [--full]
    python -m scripts.s2_fixture rehearse ROOT OUT WORKER
    python -m scripts.s2_fixture verify ROOT OUT WORKER
"""

import argparse
import gzip
import importlib
import json
import platform
import random
import sys
import uuid
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import _lisjong_native
import lisjong
from lisjong.hand_evaluation import calculate_shanten
from lisjong_arena.riichilab_source_pilot import materialization

from adapters import run as learning
from adapters.discard_policy import C2
from adapters.games import split_order
from adapters.monzen_gate import evaluate
from adapters.semantic_features import training_row_v3
from adapters.synthetic import tile
from adapters.worker import fit_model
from scripts import compare_s2 as s2
from scripts import s2_data as data
from scripts import s2_stats as stats
from scripts.diagnose_ukeire import _git
from scripts.initial10 import events_for

HONORS = "ESWNPFC"
# Deals for which all 13 fits of the small fixture converge without the polish, so that the
# two solver modes can be compared on it (docs/s2-teacher-volume.md).
SEED = 3
ENDED = "2026-12-13 01:02:03"
ACQUIRED = "2026-12-13T21:00:00.000001+00:00"


def mjai(kind: int, red: bool = False) -> str:
    if kind >= 27:
        return HONORS[kind - 27]
    return f"{kind % 9 + 1}{'mps'[kind // 9]}{'r' * red}"


def _choose(hand: list, drawn: tuple, rng) -> tuple:
    """A noisy shanten rule; 1 in 8 discards is random."""
    if rng.random() < 0.125:
        return rng.choice(hand)
    best, choice = None, drawn
    for t in sorted(set(hand)):
        rest = list(hand)
        rest.remove(t)
        score = calculate_shanten([tile(*x) for x in rest]) + 0.9 * rng.random()
        score -= 0.3 * (t[0] >= 27 or t[0] % 9 in (0, 8))
        if best is None or score < best:
            best, choice = score, t
    return choice


def game_log(game_id: str, seed: str, rounds: int, turns: int = 40) -> bytes:
    """One game: deals without calls, riichi or wins, each ended as a draw."""
    rng = random.Random(seed)
    events = [{"type": "start_game", "game_uuid": game_id, "names": list("ABCD")}]
    wall = [(k, n == 0 and k in (4, 13, 22)) for k in range(34) for n in range(4)]
    for r in range(rounds):
        rng.shuffle(wall)
        hands = [list(wall[13 * s : 13 * s + 13]) for s in range(4)]
        oya = r % 4
        events.append(
            {
                "type": "start_kyoku",
                "bakaze": "ES"[r // 4 % 2],
                "dora_marker": mjai(*wall[135]),
                "honba": 0,
                "kyoku": oya + 1,
                "kyotaku": 0,
                "oya": oya,
                "scores": [25000] * 4,
                "tehais": [[mjai(*t) for t in h] for h in hands],
            }
        )
        for n in range(turns):
            seat, drawn = (oya + n) % 4, wall[52 + n]
            hand = hands[seat]
            hand.append(drawn)
            out = _choose(hand, drawn, rng)
            hand.remove(out)
            events.append({"type": "tsumo", "actor": seat, "pai": mjai(*drawn)})
            events.append(
                {
                    "type": "dahai",
                    "actor": seat,
                    "pai": mjai(*out),
                    "tsumogiri": out == drawn,
                }
            )
        events.append(
            {"type": "ryukyoku", "reason": "exhaustive_draw", "deltas": [0] * 4}
        )
        events.append({"type": "end_kyoku"})
    events.append({"type": "end_game"})
    return encode(events)


def encode(events: list) -> bytes:
    return gzip.compress(b"\n".join(json.dumps(e).encode() for e in events), mtime=0)


def game_id(n: int, seed: int = SEED) -> str:
    name = f"lisjong-learning-s2-fixture-{seed}-{n}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def parent_manifest(logs: dict[str, bytes], plan: data.DataPlan, rng) -> dict:
    """The #399 manifest's shape. Every game has a teacher; the rest are spread."""
    bots = [b for b, _ in plan.teachers for _ in range(plan.seats_per_teacher)]
    rng.shuffle(bots)
    tables = {gid: [] for gid in logs}
    ids = list(logs)
    for n, bot in enumerate(bots):
        tables[ids[n % len(ids)]].append(bot)
    operators = dict(plan.teachers)
    games = []
    for gid, raw in logs.items():
        chosen = tables[gid]
        seats = rng.sample(range(4), len(chosen))
        at = dict(zip(seats, chosen, strict=True))
        games.append(
            {
                "game_id": gid,
                "played_at_utc_end": ENDED,
                "log": {
                    "path": f"raw/games/{gid}.jsonl.gz",
                    "url": f"https://logs.riichi.dev/mjai-logs/2026/12/13/{gid}.jsonl.gz",
                    "retrieved_at": ACQUIRED,
                    "bytes": len(raw),
                    "sha256": sha256(raw).hexdigest(),
                },
                "seats": [
                    {
                        "seat": s,
                        "bot_id": at.get(s, 900 + s),
                        "owner_name": operators.get(at.get(s), "fixture"),
                        "is_disconnected": False,
                        "is_penalized": False,
                    }
                    for s in range(4)
                ],
                "selected_for": [{"bot_id": at[s], "seat": s} for s in seats],
                "validation": {"lifecycle_valid": True},
                "problems": [],
            }
        )
    return {
        "schema": data.PARENT_SCHEMA,
        "license": data.PARENT_LICENSE,
        "license_url": learning.RIICHILAB_SOURCE["license_url"],
        "attribution": "synthetic fixture in the form of https://riichi.dev/",
        "games": games,
    }


def _old_run(root: Path, worker, rounds: int) -> tuple[bytes, list, tuple]:
    """The #1 run and #19's C2 rows of it, built by their own earlier functions."""
    raw = root / "initial/source/raw"
    raw.mkdir(parents=True)
    ids = [f"old-fixture-{n}" for n in range(10)]
    logs = {i: game_log(i, i, rounds) for i in ids}
    for i, log in logs.items():
        (raw / f"{i}.jsonl.gz").write_bytes(log)
    manifest = {
        "schema": learning.MANIFEST_SCHEMA,
        "data_kind": "riichilab",
        "source": {
            **learning.RIICHILAB_SOURCE,
            "attribution": "fixture",
            "changes": "fixture",
        },
        "replay": {
            "riichienv": "0.4.12",
            "arena_revision": "a" * 40,
            "lisjong_revision": "b" * 40,
        },
        "games": [
            {
                "game_id": i,
                "content_sha256": sha256(logs[i]).hexdigest(),
                "ended_at": learning.NEW_LICENSE_CUTOFF,
                "acquired_at": learning.NEW_LICENSE_CUTOFF,
                "source_ref": "fixture",
                "game_mode": learning.PLAN.game_mode,
                "teachers": [[s, 900 + s] for s in range(4)],
            }
            for i in ids
        ],
    }
    seen = {i: [] for i in ids}

    def replay(game, observe):
        def keep(obs):
            observe(obs)
            seen[game.game_id].append((obs.decision, obs.teacher_action))

        return materialization.materialize_game(
            events_for(game.game_id, logs[game.game_id]),
            game_id=game.game_id,
            target_seats=dict(game.teachers),
            game_mode=learning.PLAN.game_mode,
            decision_observer=keep,
        )

    class _Id:
        def __init__(self, i):
            self.game_id = i

    order = [g.game_id for g in split_order([_Id(i) for i in ids])]
    encoded = json.dumps(manifest).encode()
    (root / "initial/run").mkdir()
    part = learning.prepare_games(
        learning.load_manifest(encoded)[1], learning.PLAN.validation_games, replay
    )
    (root / "initial/run/manifest.json").write_bytes(encoded)
    train_rows = b"".join(e.row for e in part.train)
    (root / "initial/run/train.rows").write_bytes(train_rows)
    for i in order[: learning.PLAN.validation_games]:
        (raw / f"{i}.jsonl.gz").unlink()  # VALIDATION is never needed
    per_game = [
        [training_row_v3(d, a) for d, a in seen[i] if evaluate(d).in_g]
        for i in order[learning.PLAN.validation_games :]
    ]
    rows = [r for game in per_game for r in game]
    model = fit_model(worker, rows, root / "m0.txt", timeout=60, version=C2)
    return model, rows, tuple(map(len, per_game))


def expected_here(model: bytes, rows, per_game, root: Path, worker) -> s2.Expected:
    arena = Path(materialization.__file__).resolve().parent
    extension = importlib.import_module("_lisjong_native._lisjong_native").__file__
    digest = learning._file_digest
    return replace(
        s2.Expected(),
        arena_revision=_git(arena, "rev-parse", "HEAD"),
        python=platform.python_version(),
        riichienv=version("riichienv"),
        lisjong_revision=_lisjong_native.SOURCE_REVISION,
        native_extension=digest(extension),
        lisjong_tree=learning._tree_digest(lisjong),
        old_worker=digest(worker[0]),
        m0_model=sha256(model).hexdigest(),
        old_g_rows_sha256=sha256(b"".join(rows)).hexdigest(),
        old_g_rows_by_game=per_game,
        old_manifest=digest(root / "initial/run/manifest.json"),
        old_train_rows=digest(root / "initial/run/train.rows"),
    )


SMALL = {
    "games": 20,
    "seats_per_teacher": 6,
    "train_games": 14,
    "m1_rows": 150,
    "half_games": 10,
    "max_unsupported": 2,
    "max_lost_seats_per_teacher": 1,
    "min_train_rows": 100,
    "min_select_rows": 40,
    "min_train_teacher_rows": 5,
    "min_select_teacher_rows": 1,
}


def pin(source: Path, manifest: dict, plan: data.DataPlan) -> data.DataPlan:
    """Write the parent manifest and fix its digest, split digests and seat counts."""
    encoded = json.dumps(manifest).encode()
    (source / "manifest.json").write_bytes(encoded)
    seats = {g["game_id"]: len(g["selected_for"]) for g in manifest["games"]}
    train, select = data.split_ids(seats, plan)
    return replace(
        plan,
        parent_manifest=sha256(encoded).hexdigest(),
        train_digest=data.id_digest(train),
        select_digest=data.id_digest(select),
        train_seats=sum(seats[g] for g in train),
        select_seats=sum(seats[g] for g in select),
    )


def build(root: Path, worker, *, full: bool = False, seed: int = SEED) -> s2.Config:
    """Write `source/`, `initial/`, `m0.txt` and `config.json` under a new root."""
    root.mkdir()
    plan = data.DataPlan() if full else replace(data.DataPlan(), **SMALL)
    rounds = 10 if full else 4
    source = root / "source"
    (source / "raw/games").mkdir(parents=True)
    logs = {}
    for n in range(plan.games):
        gid = game_id(n, seed)
        logs[gid] = game_log(gid, gid, rounds)
        (source / "raw/games" / f"{gid}.jsonl.gz").write_bytes(logs[gid])
    manifest = parent_manifest(logs, plan, random.Random("s2-fixture-seats"))
    plan = pin(source, manifest, plan)
    model, rows, per_game = _old_run(root, worker, 10 if full else 1)
    config = s2.Config(
        expected=expected_here(model, rows, per_game, root, worker),
        data=plan,
        rule=stats.Rule() if full else replace(stats.Rule(), bootstrap_reps=400),
    )
    (root / "config.json").write_text(json.dumps(asdict(config)), encoding="utf-8")
    return config


def load_config(root: Path) -> s2.Config:
    def tuples(value):
        return tuple(map(tuples, value)) if type(value) is list else value

    saved = json.loads((root / "config.json").read_text(encoding="utf-8"))
    parts = {
        "expected": s2.Expected,
        "data": data.DataPlan,
        "limits": s2.Limits,
        "solver": s2.Solver,
        "rule": stats.Rule,
    }
    return s2.Config(
        **{
            name: kind(**{k: tuples(v) for k, v in saved[name].items()})
            for name, kind in parts.items()
        }
    )


def rehearse(root: Path, out: Path, worker, config: s2.Config, **kw) -> dict:
    return s2.run(
        root / "source",
        root / "initial",
        root / "m0.txt",
        out,
        worker,
        worker,
        worker_sha256=kw.pop("worker_sha256", learning._file_digest(worker[0])),
        learning_revision="fixture",
        config=config,
        **kw,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build", "rehearse", "verify"))
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    *paths, worker = args.paths
    if args.command == "build":
        build(Path(paths[0]).resolve(), (worker,), full=args.full)
        return 0
    root, out = (Path(p).resolve() for p in paths)
    config = load_config(root)
    if args.command == "verify":
        print(json.dumps(s2.verify(out, (worker,), config)))
        return 0
    result = rehearse(root, out, (worker,), config, check_cgroup=True)
    print(json.dumps({"status": result["status"], "polished": result["polished_fits"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
