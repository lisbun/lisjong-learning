"""Issue #29 S3: start the one Arena run and its verification, and watch both from outside.

    python -B -m scripts.s3_launch rehearse HOME <pins> --label L --starts N --models DIR
    python -B -m scripts.s3_launch check HOME <pins> <inputs>      (plans, plays nothing)
    python -B -m scripts.s3_launch run HOME <pins> <inputs> --plan-digest SHA256

Arena (`lisjong_arena.learning_one_player_v2`) plays, judges and binds every input; this
file only holds the limits from outside, with the watch and the units of `s2_launch`. One
real-time budget covers everything: the deadlines below are absolute seconds on
CLOCK_MONOTONIC_RAW since one origin taken before the preflight. The launcher's own file
work (preflight, acceptance, copy, publication) runs in separate processes under the same
watch, so that a stalled disk cannot outlive the budget either.

`run` starts once: its evidence directory is the latch. The approved plan digest is checked
in the preflight, by Arena itself on the plan it is about to play, and on the result.

The verifier names every file it checked by SHA-256. The files after the run, after the
verification, before and after the copy must all be those. The copy is built under another
name and appears at `--collect` by one rename. It is a result only together with the
record `launch.json` saying PASS, which is written last; any STOP after the rename moves it
to `<name>.STOP`. The original output and the evidence are never removed. A rehearsal uses
synthetic walls and models only and may be given a shorter run deadline. Any failed
condition is a STOP and nothing is retried.
"""

import argparse
import json
import multiprocessing
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from scripts.s2_launch import (
    MEMORY,
    PYTHON,
    SIGNALS,
    LaunchStop,
    RawWatch,
    Unit,
    before,
    clocks,
    digest,
    git,
    in_time,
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
    """RAW seconds since the launch, all from the one origin."""

    preflight: float  # nothing starts later than this, so the run keeps its time
    run: float
    verify: float
    collect: float  # identities, copy and publication
    total: float  # what is left after `collect` is for a stop and the record


PRODUCTION = Budget(300.0, 12_600.0, 14_100.0, 14_340.0, 14_400.0)
REHEARSAL = Budget(300.0, 3_000.0, 3_300.0, 3_540.0, 3_600.0)
GIVE_UP = 60.0  # seconds to end a stage's processes before leaving them behind


def bounded(function, deadline: float, origin: dict):
    """`function()` -> (checks, evidence) in its own process group, under the watch.

    Returns (checks, evidence, caught). Whatever the function says, a late, undisturbed or
    unanswered stage fails; at the deadline the whole group is stopped, then killed.
    """
    context = multiprocessing.get_context("fork")
    receive, send = context.Pipe(duplex=False)

    def child():
        os.setpgid(0, 0)
        for number in SIGNALS:
            signal.signal(number, signal.SIG_DFL)
        receive.close()
        try:
            answer = function()
        except Exception as error:
            answer = {"finished": False}, {"error": repr(error)}
        send.send(answer)

    process = context.Process(target=child)
    process.start()
    send.close()
    try:
        os.setpgid(process.pid, process.pid)  # whichever side is first
    except OSError:
        pass  # the child did it, or has already ended

    def group(number):
        os.killpg(process.pid, number)
        return 0

    def gone():
        if process.is_alive():
            return False
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return True
        return False

    watch = RawWatch(
        deadline,
        lambda: group(signal.SIGTERM),
        lambda: group(signal.SIGKILL),
        gone,
        origin=origin,
    )
    answer, caught, limit = None, None, None
    try:
        while answer is None or process.is_alive():
            watch.check()
            if watch.reason is not None:
                limit = limit or time.monotonic() + GIVE_UP
                if not process.is_alive() or time.monotonic() > limit:
                    break
            if answer is None and receive.poll(0.05):
                try:
                    answer = receive.recv()
                except EOFError:  # it ended without an answer
                    answer = {"finished": False}, None
            elif answer is not None:
                process.join(0.05)
    except BaseException as error:
        for number in SIGNALS:
            signal.signal(number, signal.SIG_IGN)  # nothing may cut the recovery short
        caught = error
        watch.latch("launcher error")
        watch.recover()
    record = watch.finish()
    receive.close()
    checks, evidence = answer or ({"finished": False}, None)
    good = caught is None and in_time(record, deadline)
    checks = {**checks, "stage healthy and in time": good}
    return checks, {"detail": evidence, "watch": record}, caught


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
        # The revision and the clean tree below then bind `s2_launch` as well.
        "launched from the bound checkout": Path(__file__).resolve().parents[1]
        == args.home / "src/lisjong-learning",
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
    if command == "run":  # Arena compares it with the plan it is about to play
        words += ["--plan-digest", args.plan_digest]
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
        "collection is new": args.collect.parent.is_dir()
        and not any(p.exists() for p in copies(args.collect)),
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


def copies(target: Path) -> tuple[Path, Path, Path]:
    """The published copy, the one being built and one withdrawn by a STOP."""
    return (
        target,
        target.with_name(f"{target.name}.partial"),
        target.with_name(f"{target.name}.STOP"),
    )


def run_accepted(args, out: Path) -> tuple[dict, dict]:
    """What the run itself must have left behind, before anything verifies it."""
    if not out.is_dir():
        return {"the run published an output": False}, {}
    result, found = document(out / "result.json"), files(out)
    size = sum(entry["bytes"] for entry in found.values())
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
    return checks, {"files": found}


def verify_accepted(out: Path, log: Path, found: dict) -> tuple[dict, dict]:
    """The verifier checked exactly the files that the run left (`found`)."""
    said, result = document(log), document(out / "result.json")
    return {
        "verified these files": bool(found) and said.get("files") == found,
        "verified this result": all(
            type(said.get(name)) is str and said[name] == result.get(name)
            for name in ("plan_digest", "result_digest")
        )
        and said.get("judgement") == (result.get("metrics") or {}).get("judgement"),
        "unchanged since the run": files(out) == found,
    }, {}


def collect(out: Path, target: Path, found: dict) -> tuple[dict, dict]:
    """Copy the verified files under another name and prove the copy."""
    partial = copies(target)[1]
    partial.mkdir()
    shutil.copytree(out, partial / "output")
    with open(partial / "SHA256SUMS", "x") as handle:
        for name, entry in found.items():
            handle.write(f"{entry['sha256']}  output/{name}\n")
    return {
        "the copy is what was verified": files(partial / "output") == found,
        "the original is what was verified": files(out) == found,
    }, {}


def publish(target: Path, found: dict) -> tuple[dict, dict]:
    """One rename makes the finished copy appear at its final name."""
    os.rename(copies(target)[1], target)
    return {"the published copy is identical": files(target / "output") == found}, {}


def withdraw(target: Path) -> str | None:
    """After a STOP nothing stays at the final name. Nothing is deleted."""
    if not target.exists():
        return None
    try:
        os.rename(target, copies(target)[2])
    except OSError as error:
        return f"NOT withdrawn, without a PASS record it is no result: {error!r}"
    return "withdrawn"


def launch(args, run: Unit, verify: Unit, out: Path, logs: Path, budget: Budget):
    """Preflight, run, verify, identities again, copy; stops at the first failure.

    `logs` must be new: it is the latch that makes this the only start. PASS is written
    after the copy was published and the clock was read; if that write was late, the copy
    is withdrawn and the record becomes STOP.
    """
    logs.mkdir(parents=True)
    origin = clocks()
    record = {"status": "STOP", "stage": "preflight", "origin": origin, "stages": {}}
    publishing = False

    def stage(name, checks, evidence=None, caught=None):
        record["stage"] = name
        record["stages"][name] = {"checks": checks, "evidence": evidence}
        if caught is not None:
            raise caught
        if not checks or not all(v is True for v in checks.values()):
            raise LaunchStop(name)
        return evidence

    def own(name, deadline, function):
        return stage(name, *bounded(function, deadline, origin))["detail"]

    try:
        own("preflight", budget.preflight, lambda: (preflight(args, out), {}))
        out.parent.mkdir(exist_ok=True)
        stage(run.name, *run_unit(run, logs, origin))
        found = own(
            f"{run.name} result", budget.verify, lambda: run_accepted(args, out)
        )["files"]
        stage(verify.name, *run_unit(verify, logs, origin))
        log = logs / f"{verify.name}.out"
        own(
            f"{verify.name} result",
            budget.collect,
            lambda: verify_accepted(out, log, found),
        )
        own("after", budget.collect, lambda: (identities(args), {}))
        own("collect", budget.collect, lambda: collect(out, args.collect, found))
        publishing = True
        own("publish", budget.collect, lambda: publish(args.collect, found))
        end = spent(origin)
        stage(
            "budget",
            {"everything ended within the budget": before(budget.total, end)},
            {"raw_seconds": end},
        )
        record["status"] = "PASS"
    except BaseException as error:
        record["error"] = repr(error)
        if publishing:
            record["copy"] = withdraw(args.collect)
        raise
    finally:
        record["raw_seconds"] = spent(origin)
        save(logs / "launch.json", record)
    end = spent(origin)
    if not before(budget.total, end):  # writing the record itself took too long
        record |= {"status": "STOP", "stage": "record", "raw_seconds": end}
        record["copy"] = withdraw(args.collect)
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
        budget = replace(REHEARSAL, run=args.run_deadline)

    def interrupted(number, _frame):
        raise SystemExit(f"launcher received signal {number}")

    for number in SIGNALS:
        signal.signal(number, interrupted)
    run, verify, out, logs = units(args, budget)
    try:
        done = launch(args, run, verify, out, logs, budget)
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
