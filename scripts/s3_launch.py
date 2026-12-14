"""Issue #29 S3: start the one Arena run and its verification, and watch both from outside.

    python -B -m scripts.s3_launch rehearse HOME <pins> --label L --starts N --models DIR
    python -B -m scripts.s3_launch check HOME <pins> <inputs>      (plans, plays nothing)
    python -B -m scripts.s3_launch run HOME <pins> <inputs> --plan-digest SHA256

Arena (`lisjong_arena.learning_one_player_v2`) plays, judges and binds every input; this
file only holds the limits from outside, with the watch and the units of `s2_launch`. One
real-time budget covers everything: the deadlines below are absolute seconds on
CLOCK_MONOTONIC_RAW since one origin taken before the preflight. The run must end by
RUN_DEADLINE, the verification by VERIFY_DEADLINE, and the copy by TOTAL.

`run` starts once: its evidence directory is the latch, and the plan Arena derives from the
live inputs must have the approved digest before anything is played. A rehearsal uses
synthetic walls and models only and may be given a shorter run deadline. Any failed
condition is a STOP; nothing is retried and a partial output is never copied as a result.
"""

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from scripts.s2_launch import (
    MEMORY,
    PYTHON,
    SIGNALS,
    LaunchStop,
    Unit,
    before,
    clocks,
    digest,
    git,
    on_mains,
    peak,
    read,
    run_unit,
    save,
    spent,
)

MODULE = "lisjong_arena.learning_one_player_v2"
WORKERS = 4
MAX_OUTPUT_BYTES = 256 << 20
MIN_FREE_BYTES = 1 << 30


@dataclass(frozen=True)
class Budget:
    """RAW seconds since the launch; collection has what is left after `verify`."""

    run: float
    verify: float
    total: float


PRODUCTION = Budget(run=12_600.0, verify=14_100.0, total=14_400.0)
REHEARSAL = Budget(run=3_000.0, verify=3_300.0, total=3_600.0)


def identities(args) -> dict:
    """Checked before the first unit and again at the end."""
    version = subprocess.run(
        [args.home / "venv/bin/python", "-V"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    return {
        "this launcher": digest(__file__) == args.launcher_sha256,
        "Python": version == f"Python {PYTHON}",
        "worker": digest(args.worker) == args.worker_sha256,
        "wheel": digest(args.wheel) == args.wheel_sha256,
        **{
            f"{name} {what}": good
            for name, revision in (
                ("lisjong-arena", args.arena_revision),
                ("lisjong-learning", args.learning_revision),
            )
            for root in (args.home / "src" / name,)
            for what, good in (
                ("revision", git(root, "rev-parse", "HEAD") == revision),
                ("tree is clean", git(root, "status", "--porcelain") == ""),
            )
        },
    }


def arena(args, command: str, *extra) -> list:
    """The exact Arena command line; `plan` and `run` take the same inputs."""
    words = [args.home / "venv/bin/python", "-B", "-m", MODULE, command]
    if command == "verify":
        return [*words, *extra]
    words += ["--learning-root", args.home / "src/lisjong-learning"]
    words += ["--worker", args.worker, "--wheel", args.wheel, "--workers", WORKERS]
    if command == "rehearse":
        words += ["--models", args.models, "--starts", args.starts]
        words += ["--label", args.label]
    else:
        words += ["--m2-model", args.m2_model, "--m2-result", args.m2_result]
        words += ["--m0-model", args.m0_model, "--m0-result", args.m0_result]
        words += ["--allocation-identity", args.allocation_identity]
        words += ["--ledger", args.ledger]
    return [*words, *extra]


def planned_digest(args) -> str | None:
    """What Arena plans from the live inputs, without playing."""
    done = subprocess.run(
        list(map(str, arena(args, "plan"))),
        capture_output=True,
        text=True,
        timeout=300,
        cwd=args.home / "src/lisjong-arena",
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    if done.returncode != 0:
        print(done.stderr.strip()[-2000:], file=sys.stderr)
        return None
    return json.loads(done.stdout)["plan_digest"]


def preflight(args, out: Path) -> dict:
    checks = {
        **identities(args),
        "Linux": platform.system() == "Linux",
        "on mains power": on_mains(),
        "output is new": not out.exists(),
        "collection is new": not args.collect.exists() and args.collect.parent.is_dir(),
        "enough free space": min(
            shutil.disk_usage(p).free for p in (args.home, args.collect.parent)
        )
        >= MIN_FREE_BYTES,
    }
    if args.command == "run":
        checks["the approved plan"] = planned_digest(args) == args.plan_digest
    return checks


def document(path: Path) -> dict:
    try:
        value = json.loads(read(path) or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def files(out: Path) -> dict:
    return {
        p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
        for p in sorted(out.iterdir())
    }


def run_accepted(args, out: Path) -> dict:
    """What the run itself must have left behind, before anything verifies it."""
    if not out.is_dir():
        return {"the run published an output": False}
    result = document(out / "result.json")
    size = sum(entry["bytes"] for entry in files(out).values())
    checks = {
        "the run published a result": result.get("mode")
        == ("production" if args.command == "run" else "rehearsal")
        and not (out / "stopped.json").exists(),
        "output within the limit": 0 < size <= MAX_OUTPUT_BYTES,
    }
    if args.command == "run":
        checks["result of the approved plan"] = (
            result.get("plan_digest") == args.plan_digest
        )
    return checks


def verify_accepted(out: Path, log: Path) -> dict:
    said, result = document(log), document(out / "result.json")
    return {
        "verified this result": bool(said)
        and said == (result.get("metrics") or {}).get("judgement")
    }


def collect(out: Path, target: Path) -> tuple[dict, dict]:
    """Copy the verified output and prove the copy; the original stays."""
    original = files(out)
    shutil.copytree(out, target)
    copied = files(target)
    with open(target.parent / f"{target.name}.SHA256SUMS", "x") as handle:
        for name, entry in original.items():
            handle.write(f"{entry['sha256']}  {target.name}/{name}\n")
    return {"the copy is identical": copied == original}, {"files": original}


def launch(args, run: Unit, verify: Unit, out: Path, logs: Path, total: float) -> dict:
    """Preflight, run, verify, identities again, copy; stops at the first failure.

    `logs` must be new: it is the latch that makes this the only start. The total time is
    judged after the copy and once more after the record was written.
    """
    logs.mkdir(parents=True)
    origin = clocks()
    record = {"status": "STOP", "stage": "preflight", "origin": origin, "stages": {}}

    def stage(name, checks, evidence=None):
        record["stage"] = name
        record["stages"][name] = {"checks": checks, "evidence": evidence}
        if not checks or not all(v is True for v in checks.values()):
            raise LaunchStop(name)

    def unit_stage(unit, accepted):
        checks, evidence, caught = run_unit(unit, logs, origin)
        try:
            stage(unit.name, checks, evidence)
        except LaunchStop:
            if caught is not None:
                raise caught from None
            raise
        stage(f"{unit.name} result", accepted())

    try:
        stage("preflight", preflight(args, out))
        out.parent.mkdir(exist_ok=True)
        unit_stage(run, lambda: run_accepted(args, out))
        unit_stage(verify, lambda: verify_accepted(out, logs / f"{verify.name}.out"))
        stage("after", identities(args))
        stage("collect", *collect(out, args.collect))
        end = spent(origin)
        stage(
            "budget",
            {"everything ended within the budget": before(total, end)},
            {"raw_seconds": end},
        )
        record["status"] = "PASS"
    except BaseException as error:
        record["error"] = repr(error)
        raise
    finally:
        record["raw_seconds"] = spent(origin)
        save(logs / "launch.json", record)
    end = spent(origin)
    if not before(total, end):  # writing the record itself took too long
        record |= {"status": "STOP", "stage": "record", "raw_seconds": end}
        save(logs / "launch.json", record, "w")
        raise LaunchStop("record")
    return record


def units(args, budget: Budget) -> tuple[Unit, Unit, Path, Path]:
    """The exact two commands of a launch, its output and its evidence directory."""
    name = "run" if args.command == "run" else f"rehearse-{args.label}"
    out = args.home / "out" / name
    inputs = [args.worker, args.wheel]
    if args.command == "run":
        inputs += [args.m2_model, args.m2_result, args.m0_model, args.m0_result]
        inputs.append(args.ledger)
    else:
        inputs.append(args.models)
    common = {
        "directory": args.home / "src/lisjong-arena",
        "environment": {"PYTHONDONTWRITEBYTECODE": "1"},
    }
    fixed = [args.home / "src", args.home / "venv", *inputs]
    command = "run" if args.command == "run" else "rehearse"
    return (
        Unit(
            f"ll29-{name}",
            arena(args, command, "--output", out),
            budget.run,
            int(budget.run) + 30,
            fixed,
            **common,
        ),
        Unit(
            f"ll29-{name}-verify",
            arena(args, "verify", "--output", out),
            budget.verify,
            int(budget.verify),
            [*fixed, out],
            **common,
        ),
        out,
        args.home / "evidence" / name,
    )


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    paths = ["home", "worker", "wheel", "collect"]
    for name in ("check", "run", "rehearse"):
        p = commands.add_parser(name)
        p.add_argument("home")
        for flag in ("--worker", "--wheel", "--collect"):
            p.add_argument(flag, required=True)
        for flag in ("--arena-revision", "--learning-revision", "--launcher-sha256"):
            p.add_argument(flag, required=True)
        for flag in ("--worker-sha256", "--wheel-sha256"):
            p.add_argument(flag, required=True)
        if name == "rehearse":
            p.add_argument("--models", required=True)
            p.add_argument("--label", required=True)
            p.add_argument("--starts", type=int, required=True)
            p.add_argument("--run-deadline", type=float, default=REHEARSAL.run)
            continue
        for flag in ("--m2-model", "--m2-result", "--m0-model", "--m0-result"):
            p.add_argument(flag, required=True)
        p.add_argument("--ledger", required=True)
        p.add_argument("--allocation-identity", required=True)
        if name == "run":
            p.add_argument("--plan-digest", required=True)
    args = parser.parse_args(argv)
    paths += (
        ["models"]
        if args.command == "rehearse"
        else ["m2_model", "m2_result", "m0_model", "m0_result", "ledger"]
    )
    for name in paths:
        setattr(args, name, Path(getattr(args, name)).resolve())
    if args.command == "rehearse":
        if not args.label.replace("-", "").isalnum():
            parser.error("the label is used as a unit name: letters, digits and -")
        if not 0 < args.run_deadline <= REHEARSAL.run:
            parser.error("a rehearsal may only shorten the run deadline")
    return args


def main(argv=None) -> int:
    args = parse(argv)
    if args.command == "check":
        checks = preflight(args, args.home / "out/run")
        checks["not started before"] = not (args.home / "evidence/run").exists()
        found = planned_digest(args)
        print(json.dumps({"checks": checks, "plan_digest": found}, indent=2))
        good = found is not None and all(v is True for v in checks.values())
        return 0 if good else 1
    budget = PRODUCTION
    if args.command == "rehearse":
        budget = Budget(args.run_deadline, REHEARSAL.verify, REHEARSAL.total)

    def interrupted(number, _frame):
        raise SystemExit(f"launcher received signal {number}")

    for number in SIGNALS:
        signal.signal(number, interrupted)
    run, verify, out, logs = units(args, budget)
    try:
        done = launch(args, run, verify, out, logs, budget.total)
    except LaunchStop as error:
        print(f"STOP at {error}; see {logs}/launch.json. No retry.", file=sys.stderr)
        return 1
    peaks = {
        name: peak(stage["evidence"]["slice"]["after"])
        for name, stage in done["stages"].items()
        if name in (run.name, verify.name)
    }
    print(
        json.dumps(
            {"status": "PASS", "raw_seconds": done["raw_seconds"], "peaks": peaks}
            | {"memory_limit": MEMORY}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
