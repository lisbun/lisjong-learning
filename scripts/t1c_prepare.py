"""T1 stage C: make the config of a part from what was fixed before. Runs no segment.

    python -B -m scripts.t1c_prepare asking LOCAL OUT --artifact STAGE_B
    python -B -m scripts.t1c_prepare stable LOCAL OUT --before ASKING_CONFIG
    python -B -m scripts.t1c_prepare main LOCAL OUT --before STABLE_CONFIG

LOCAL is a config without its plans: paths, pins, allocations and the time of a judgement.
Nobody types a seed, a digest or K: seeds come from the ledger by their allocation, the
model and the data of stage B from its frozen record, the rest from confirmed segments.
"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from lisjong_arena import seed_registry as registry
from lisjong_arena.heuristic_candidate_engine_aabb.development import (
    catalog_participant,
)
from lisjong_arena.heuristic_candidate_engine_aabb.kyoku_record import canonical_line
from lisjong_arena.miai_teacher import block
from lisjong_arena.miai_teacher.log_answers import analyzing

from scripts import t1b_run as tr
from scripts import t1c_config as tc
from scripts import t1c_plan as plan
from scripts import t1c_policy as tp
from scripts import t1c_rounds as rounds
from scripts import t1c_seeds as seeds
from scripts import t1c_stable as stable
from scripts import t1c_step as ts
from scripts import t1c_store as store
from scripts import t1c_teach as tt

# What stage B left, as its reviewed result names it.
SUMS = "06686d1767552d463c0df7a68f0c1e0bdd89a95222a4399e17d5ad3cd1dc9774"
FROZEN = "b6ebcee4b8cf29248e765315b4a517384a9a89af6f479cc96311335ec4f3cfb1"
SCOPE = "7393a3a812cb5398583b297f8be583c0775e917520320178fc27b53dcdd27b08"
OUT = "out/t1b"
STABLE = "placement-aware-speed-call"


class PrepareStop(RuntimeError):
    """Something is not what was fixed. No config is written."""


def _fixed(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if store.digest(data) != digest:
        raise PrepareStop(f"{path.name} is not the fixed file")
    return data


def stage_b(artifact: Path, teacher) -> tuple[dict[str, str], dict[str, str]]:
    """(M0, data): digests by head and by file. Of its records only these are opened.

    `teacher` is the bot as stage B asked it: with the arguments of `analyzing`.
    """
    listed = _fixed(artifact / "SHA256SUMS", SUMS).decode().splitlines()
    sums = {line[66:]: line[:64] for line in listed}
    frozen = json.loads(_fixed(artifact / OUT / "frozen.json", FROZEN))
    kept = json.loads(_fixed(artifact / OUT / "scope.json", SCOPE))["kept"]
    if tuple(kept) != tt.SCOPE.kept or tuple(frozen["kept"]) != tt.SCOPE.kept:
        raise PrepareStop("stage B kept other actions")
    if frozen["teacher"] != tr._json_digest(teacher.to_document()):
        raise PrepareStop("stage B had another teacher")
    m0 = {}
    for head in tp.HEADS:
        found, width = frozen["heads"][head], tt.WIDTHS[head]
        # Stage B chose the epochs of every size and width: {"140-1024": 6, ...}.
        epochs = found["epochs"].get(f"140-{width}")
        expected = width, plan.EPOCHS[head], plan.BASE[head]
        if (found["width"], epochs, found["decisions"]) != expected:
            raise PrepareStop(f"stage B froze another {head} network")
        name = f"nn-140-{width}-init-0"
        m0[head] = found["models"][name]
        if sums[f"{OUT}/models/{head}/{name}"] != m0[head]:
            raise PrepareStop("the two records of stage B differ")
    names = [f"{head}/{name}" for head, name in tt._files()]
    return m0, {name: sums[f"{OUT}/train/{name}"] for name in names}


def copy(artifact: Path, paths, m0, data) -> None:
    """Only M0 and the lessons: the run never learns where the rest of stage B is."""
    jobs = [
        (f"models/{h}/nn-140-{tt.WIDTHS[h]}-init-0", paths["m0"] / f"{h}.bin", own)
        for h, own in m0.items()
    ]
    jobs += [(f"train/{n}", paths["stage_b"] / n, own) for n, own in data.items()]
    for name, to, own in jobs:
        to.parent.mkdir(parents=True, exist_ok=True)
        if to.exists():
            raise PrepareStop(f"{to.name} is there already")
        shutil.copyfile(artifact / OUT / name, to)
        _fixed(to, own)


def _reserved(ledger: Path, allocation: str) -> list[int]:
    record = registry.find_allocation(registry.load_ledger(ledger), allocation)
    return list(registry.seeds_from_membership(record["seed_membership"]))


def _plain(sealed) -> dict:
    found = asdict(sealed)
    found.pop("sizes", None)
    return found


def _common(paths, pins) -> dict:
    return {
        "measured": tuple(seeds.DEVELOPMENT_SEEDS),
        "stable": catalog_participant(STABLE, pins["lisjong"]).to_document(),
        "arena_revision": pins["arena"],
        "environment": canonical_line(block.measure_environment(str(paths["wheel"]))),
    }


def asking(local: dict, artifact: Path) -> dict:
    paths = {name: Path(path) for name, path in local["paths"].items()}
    teacher = analyzing(tr.read_bot(str(paths["bot"])))
    m0, data = stage_b(artifact, teacher)
    sealed = rounds.Plan(
        rounds=tuple(
            tuple(_reserved(paths["ledger"], local["allocations"][split]))
            for split in seeds.ROUNDS
        ),
        m0=m0,
        stage_b=data,
        teacher=rounds._digest(teacher.to_document()),
        **_common(paths, local["pins"]),
    )
    copy(artifact, paths, m0, data)
    return {"part": "asking", "asking": _plain(sealed), "stable": None, "main": None}


def against_stable(local: dict, before: tc.Config) -> dict:
    """After the rounds are over: their last model, whatever the results were."""
    paths = {name: Path(path) for name, path in local["paths"].items()}
    run = ts.asking(before)
    at = rounds.state(run)
    if at.next is not None:
        raise PrepareStop("the rounds are not over")
    sealed = stable.StablePlan(
        asking=run.plan.digest,
        asked=at.after,
        model=dict(at.models[-1]),
        screening=tuple(
            _reserved(paths["ledger"], local["allocations"][seeds.SCREENING])
        ),
        **_common(paths, local["pins"]),
    )
    plans = {"asking": before.asking, "stable": _plain(sealed), "main": None}
    return {"part": "stable", **plans}


def main_comparison(local: dict, before: tc.Config) -> dict:
    """After the screening: as many seeds as it said."""
    reserved = _reserved(before.paths["ledger"], local["allocations"][seeds.MAIN])
    sealed = stable.seal_main(ts.comparison(before), tuple(reserved))
    plans = {"asking": before.asking, "stable": before.stable, "main": _plain(sealed)}
    return {"part": "stable", **plans}


def write(local: dict, plans: dict, out: Path) -> tc.Config:
    """And read it again as the launcher will, on this computer."""
    if set(local) != {"paths", "pins", "allocations", "judgement"}:
        raise PrepareStop("other fields than those of a computer")
    with open(out, "x") as handle:
        json.dump({"schema": tc.SCHEMA, **local, **plans}, handle, sort_keys=True)
    config = tc.load(out)
    _, run = ts.run_of(config)
    ts.identities(config, run)
    return config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("asking", "stable", "main"))
    parser.add_argument("local", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args(argv)
    local = json.loads(args.local.read_bytes())
    if args.command == "asking":
        plans = asking(local, args.artifact)
    else:
        make = against_stable if args.command == "stable" else main_comparison
        plans = make(local, tc.load(args.before))
    config = write(local, plans, args.out)
    _, run = ts.run_of(config)
    said = {"config": config.digest, "plan": run.plan.digest}
    if config.main is not None:
        said |= {"main_plan": run.main.digest, "blocks": len(run.main.seeds)}
    print(json.dumps(said, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
