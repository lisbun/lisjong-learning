"""lisjong-project #155 T0 stage 1: count what is already recorded. Reads, never writes.

    python3 -I scripts/t0_inventory.py MANIFEST S2_RESULT

Two files are opened, both checked by SHA-256: the manifest of the #399 pilot and
`result.json` of S2. No raw log is opened. The output holds totals only: no game ID, no
score or rank, nothing of a SELECT game's decisions, no model and no agreement rate.
Standard library only, so that it runs without any checkout or environment.
"""

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

MANIFEST = "155457e81de05a1fa936bd3adf7b1fa6b2e57156847e4fbe272ecc7d6ea675ac"
S2_RESULT = "35dbf87b4dbe2cf17cefe7596ff63e541edeecebff09fdbb49cbdb380c62ca4d"
TRAIN_IDS = "1044fe4048faa25d5e433ac80dc625427a872b8b3471a51086d210294480bdc1"
TEACHERS = {245: "nanomena", 357: "KoutaChan", 358: "KoutaChan", 552: "nanomena"}
COUNTS = ("decisions", "forced", "ordinary_discards")
STAGE = ("wall_seconds", "host_cpu_seconds", "child_cpu_seconds")
WINDOWS = (
    "$c=Get-CimInstance Win32_ComputerSystem;"
    "$p=Get-CimInstance Win32_Processor;"
    "$g=(Get-CimInstance Win32_VideoController).Name;"
    "@{memory_bytes=$c.TotalPhysicalMemory;cpu=$p.Name;cores=$p.NumberOfCores;"
    "gpus=@($g)}|ConvertTo-Json -Compress"
)


def load(path: Path, digest: str) -> dict:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        sys.exit(f"STOP: {path.name} is not the fixed file. Nothing was counted.")
    return json.loads(raw)


def seats(manifest: dict, train: set) -> dict:
    """Seats by category. The operator of a bot is known, its model version is not."""
    out = {name: Counter() for name in ("train", "select")}
    teachers = {name: Counter() for name in out}
    others, operators = set(), Counter()
    for game in manifest["games"]:
        side = "train" if game["game_id"] in train else "select"
        chosen = {(s["seat"], s["bot_id"]) for s in game["selected_for"]}
        for s in game["seats"]:
            bot = s["bot_id"]
            if (s["seat"], bot) in chosen:
                out[side]["selected_for"] += 1
                teachers[side][str(bot)] += 1
            elif bot in TEACHERS:
                out[side]["other_seat_of_a_teacher"] += 1
            else:
                out[side]["other_bot"] += 1
                others.add(bot)
                known = s["owner_name"] in TEACHERS.values()
                operators["operator_of_a_teacher" if known else "other_operator"] += 1
    return {
        "games": len(manifest["games"]),
        "seats": sum(len(g["seats"]) for g in manifest["games"]),
        "by_category": {k: dict(sorted(v.items())) for k, v in out.items()},
        "selected_by_teacher": {
            k: dict(sorted(v.items())) for k, v in teachers.items()
        },
        "other_bots": {"distinct": len(others), "seats_by_operator": dict(operators)},
    }


def s2(result: dict) -> tuple[set, dict]:
    train = [g for g in result["games"] if g["split"] == "train"]
    ids = [g["game_id"] for g in train]
    if sha256("\n".join(ids).encode()).hexdigest() != TRAIN_IDS:
        sys.exit("STOP: the TRAIN games are not the fixed ones. Nothing was counted.")
    unresolved = Counter()
    for g in train:
        unresolved.update(dict(g["unresolved"]))
    resources = result["resources"]
    return set(ids), {
        "train_games": len(train),
        "train_seats": sum(len(g["teachers"]) for g in train),
        "train_counts": {k: sum(g[k] for g in train) for k in COUNTS},
        "train_unresolved": dict(unresolved),
        # One stage covers all 176 games; it cannot be divided into TRAIN and SELECT.
        "stages_of_all_games": {
            name: {k: round(stage[k], 3) for k in STAGE}
            for name, stage in resources["stages"].items()
        },
        "cgroup_peak_bytes": resources["cgroup_peak"],
    }


def windows() -> dict | None:
    """The Windows side of a WSL2 machine, or None."""
    program = shutil.which("powershell.exe")
    if program is None:
        return None
    command = [program, "-NoProfile", "-NonInteractive", "-Command", WINDOWS]
    try:
        done = subprocess.run(command, capture_output=True, timeout=30, check=False)
        return json.loads(done.stdout.decode(errors="replace"))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def machine() -> dict:
    lines = Path("/proc/meminfo").read_text().splitlines()
    memory = {k: int(v.split()[0]) << 10 for k, v in (x.split(":") for x in lines)}
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    return {
        "linux": {
            "cpu": next(
                (x.split(":")[1].strip() for x in cpu if "model name" in x), None
            ),
            "cores_visible": len(os.sched_getaffinity(0)),
            "memory_bytes": memory["MemTotal"],
            "memory_available_bytes": memory["MemAvailable"],
            "swap_bytes": memory["SwapTotal"],
            "home_free_bytes": shutil.disk_usage(Path.home()).free,
            "gpu_interface": Path("/dev/dxg").exists() or Path("/dev/dri").exists(),
        },
        "windows": windows(),
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        sys.exit(__doc__)
    manifest, result = load(Path(argv[0]), MANIFEST), load(Path(argv[1]), S2_RESULT)
    train, recorded = s2(result)
    print(
        json.dumps(
            {
                "schema": "lisjong-learning-t0-inventory-v1",
                "pilot": seats(manifest, train),
                "s2": recorded,
                "machine": machine(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
