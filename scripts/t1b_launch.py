"""T1 stage B: start the steps of `t1b_run` in order, and watch them from outside.

    python -B -m scripts.t1b_launch check HOME <inputs> <pins>       (starts nothing)
    python -B -m scripts.t1b_launch run HOME <inputs> <pins>
    python -B -m scripts.t1b_launch rehearse HOME --fixture ROOT     (synthetic games)

HOME holds the checkouts `learning` and `arena`, a `venv`, and gets `out` and `evidence`.
Every step is one systemd scope of the user: 8 GiB without swap for Python and Rust, and
at most four teachers of 1 GiB each in their own services, bound to that scope. So
everything together stays inside 12 GiB. Eight real hours from the first look at the
clock cover everything; `ask-rest`, `learn` and `select` start only if 1.2 times the rest
still fits. The evidence directory is the latch: a launch happens once, the first failure
is a STOP, and nothing is retried. Linux with a systemd user manager.
"""

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from lisjong_arena.miai_teacher.sandbox import teacher_units

from scripts import s2_launch as sl
from scripts import t1b_plan as tp

STEPS = ("check", "restore", "ask-first", "ask-rest", "learn", "select", "verify")
GATED = ("ask-rest", "learn", "select")
PINS = ("learning", "arena", "lisjong", "bot", "worker")
INPUTS = ("source", "s2_result", "t0_records", "bot")
LIMITS = tp.Limits()
TEACHER_BYTES = 1 << 30
SCOPE_BYTES = LIMITS.memory_bytes - LIMITS.workers * TEACHER_BYTES
STOP_MARGIN = 60.0  # of the eight hours, for a stop and the last record
DEADLINE = LIMITS.seconds - STOP_MARGIN


class LaunchStop(RuntimeError):
    """The launch is over. Nothing is retried."""


def scope_command(unit: str, seconds: float, command: list) -> list[str]:
    settings = {
        "MemoryMax": SCOPE_BYTES,
        "MemorySwapMax": 0,
        "OOMPolicy": "kill",
        # A second line only: systemd's clock can lag behind real time under WSL2.
        "RuntimeMaxSec": int(seconds) + 30,
    }
    argv = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}"]
    argv += [x for k, v in settings.items() for x in ("-p", f"{k}={v}")]
    return [*argv, "--", *map(str, command)]


def run_scope(unit: str, command: list, directory, logs: Path, name, origin, deadline):
    """One step in its own scope: (exit code, record of the watch)."""
    scope, client = f"{unit}.scope", {"process": None}

    def running() -> bool:
        return client["process"] is not None and client["process"].poll() is None

    def gone() -> bool:
        shown = sl.ctl("is-active", scope, timeout=5)
        return not running() and shown.stdout.strip() in ("inactive", "failed")

    def stop() -> int:
        return sl.ctl("stop", scope, timeout=sl.STOP_TIMEOUT).returncode

    def kill() -> int:
        done = sl.ctl("kill", "--signal=SIGKILL", scope, timeout=5)
        if running():
            client["process"].kill()
        return done.returncode

    watch = sl.RawWatch(deadline, stop, kill, gone, origin=origin)
    left = deadline - (sl.spent(origin) or 0)
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": ""}
    try:
        with (
            open(logs / f"{name}.out", "xb") as out,
            open(logs / f"{name}.err", "xb") as err,
        ):
            if watch.reason is None:
                client["process"] = subprocess.Popen(
                    scope_command(unit, left, command),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    cwd=directory,
                    env=environment,
                    start_new_session=True,
                )
            while running():
                watch.check()
                time.sleep(0.2)
    except BaseException:
        for number in sl.SIGNALS:
            signal.signal(number, signal.SIG_IGN)  # nothing cuts the recovery short
        watch.latch("launcher error")
        watch.recover()
        watch.finish()
        raise
    record = watch.finish()
    code = None if client["process"] is None else client["process"].returncode
    return code, record


def left_behind(seconds: float = 30.0) -> list[str]:
    """The teachers' services; systemd stops them together with their scope."""
    limit = time.monotonic() + seconds
    while (units := teacher_units()) and time.monotonic() < limit:
        time.sleep(0.5)
    return units


def estimate(step: str, records: dict, plan: tp.Plan) -> float:
    """The seconds that are left before `step`, itself included."""
    restored = records["restore"]
    decisions = {
        "turn": restored["turns"],
        "response": restored["choices"] - restored["turns"],
    }
    if step == "select":
        decisions = records["learn"]["decisions"]
    asked = [records[s] for s in ("ask-first", "ask-rest") if s in records]
    teacher = sum(r["seconds"] for r in asked), sum(r["asked"] for r in asked)
    return tp.remaining(step, tp.COSTS, decisions, teacher, plan)


def commands(args) -> dict[str, list]:
    python = [args.home / "venv/bin/python", "-B", "-m"]
    if args.command == "rehearse":
        module = [*python, "scripts.t1b_fixture", "step"]
        return {s: [*module, s, args.fixture, "--confined"] for s in STEPS}
    given = [getattr(args, name) for name in INPUTS]
    given += [args.home / "learning/target/release/lisjong-learning", args.out]
    pins = [x for n in PINS for x in (f"--{n}-pin", getattr(args, f"{n}_pin"))]
    module = [*python, "scripts.t1b_run"]
    return {s: [*module, s, *given, *pins] for s in STEPS}


def preflight(args) -> dict[str, bool]:
    """Opens no log. The first step checks every identity before it reads anything."""
    checks = {
        "Linux": platform.system() == "Linux",
        "launched from the checkout": Path(__file__).resolve().parents[1]
        == args.home / "learning",
        "on mains power": sl.on_mains(),
        "enough free space": shutil.disk_usage(args.home).free
        >= 2 * LIMITS.output_bytes,
        "enough memory": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        > LIMITS.memory_bytes,
        "no teacher is running": not teacher_units(),
        "output is new": not args.out.exists(),
        "output is outside Git": not any(
            (p / ".git").exists() for p in (args.out, *args.out.parents)
        ),
    }
    if args.command != "rehearse":
        for name in ("learning", "arena"):
            root, pin = args.home / name, getattr(args, f"{name}_pin")
            checks[f"{name} revision"] = sl.git(root, "rev-parse", "HEAD") == pin
            checks[f"{name} is clean"] = sl.git(root, "status", "--porcelain") == ""
    return checks


def plan_of(args) -> tp.Plan:
    if args.command != "rehearse":
        return tp.Plan()
    saved = json.loads((args.fixture / "config.json").read_bytes())["plan"]
    # Its networks are tiny; the plan of the time takes the costs of the real widths.
    saved |= {"widths": tp.WIDTHS, "max_unresolved": tuple(saved["max_unresolved"])}
    return tp.Plan(**saved)


def launch(args, logs: Path) -> dict:
    logs.mkdir(parents=True)
    origin, plan = sl.clocks(), plan_of(args)
    document = {"status": "STOP", "stage": "preflight", "steps": {}}
    records: dict[str, dict] = {}
    try:
        document["preflight"] = preflight(args)
        if not all(document["preflight"].values()):
            raise LaunchStop("preflight")
        for step, command in commands(args).items():
            document["stage"] = step
            entry = document["steps"][step] = {"used": sl.spent(origin)}
            if step in GATED:
                entry["estimate"] = estimate(step, records, plan)
                if not tp.may_start(entry["used"], entry["estimate"], LIMITS):
                    raise LaunchStop(f"no time for {step}")
            if not sl.on_mains():
                raise LaunchStop("not on mains power")
            unit = f"lisjong-t1b-{os.getpid()}-{step}"
            directory = args.home / "learning"
            code, watch = run_scope(
                unit, command, directory, logs, step, origin, DEADLINE
            )
            entry |= {"exit": code, "watch": watch, "teachers_left": left_behind()}
            path = args.out / f"step-{step}.json"
            if (
                code != 0
                or entry["teachers_left"]
                or not sl.in_time(watch, DEADLINE)
                or not path.is_file()
            ):
                raise LaunchStop(step)
            records[step] = entry["record"] = json.loads(path.read_bytes())
        document |= {"status": "PASS", "stage": "done"}
    except BaseException as error:
        document["error"] = repr(error)
        raise
    finally:
        document["raw_seconds"] = sl.spent(origin)
        sl.save(logs / "launch.json", document)
    return document


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run", "rehearse"):
        p = subs.add_parser(name)
        p.add_argument("home", type=Path)
        if name == "rehearse":
            p.add_argument("--fixture", type=Path, required=True)
            continue
        for given in INPUTS:
            p.add_argument(f"--{given.replace('_', '-')}", type=Path, required=True)
        for pin in PINS:
            p.add_argument(f"--{pin}-pin", required=True)
    args = parser.parse_args(argv)
    args.home = args.home.resolve()
    if args.command == "rehearse":
        args.fixture = args.fixture.absolute()
        args.out = args.fixture / "out"
    else:
        args.out = args.home / "out/t1b"
        for given in INPUTS:  # links stay visible, to be refused
            setattr(args, given, getattr(args, given).absolute())
    return args


def main(argv=None) -> int:
    args = parse(argv)

    def interrupted(number, _frame):
        raise SystemExit(f"launcher received signal {number}")

    for number in sl.SIGNALS:
        signal.signal(number, interrupted)
    logs = args.home / "evidence" / f"t1b-{args.command}"
    if args.command == "check":
        checks = preflight(args)
        checks["not started before"] = not (args.home / "evidence/t1b-run").exists()
        print(json.dumps(checks, indent=2))
        return 0 if all(checks.values()) else 1
    args.out.parent.mkdir(exist_ok=True)
    try:
        done = launch(args, logs)
    except LaunchStop as error:
        print(f"STOP at {error}; see {logs}/launch.json. No retry.", file=sys.stderr)
        return 1
    print(json.dumps({"status": done["status"], "raw_seconds": done["raw_seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
