"""lisjong-project #155 T0: start the one measurement and its verification, from outside.

    python -B -m scripts.t0_launch rehearse HOME <pins>
    python -B -m scripts.t0_launch check HOME <pins> --source DIR --s2-result FILE
    python -B -m scripts.t0_launch run HOME <pins> --source DIR --s2-result FILE

HOME holds clean checkouts `learning`, `arena`, `lisjong` and a `venv`. The watch, the
slices and the memory limit are those of `s2_launch`: 30 real minutes for everything,
2 GiB without swap for all processes together, no network, read-only inputs. T0 adds one
core and 16 MiB for the output and the logs together. `run` starts once: its evidence
directory is the latch. Any failed condition is a STOP and nothing is retried.
"""

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from scripts import s2_launch as sl

RUN_DEADLINE = 1500.0
VERIFY_DEADLINE = 1700.0  # what is left of `s2_launch.TOTAL` is for a stop and records
MAX_BYTES = 16 << 20  # output and logs, the last record included
RECORD_BYTES = 1 << 20  # kept free for that record, `launch.json`
MIN_FREE_BYTES = 1 << 30


def identities(args) -> dict:
    """Checked before the first unit and again at the end."""
    version = subprocess.run(
        [args.home / "venv/bin/python", "-V"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    ).stdout.strip()
    pins = {
        "learning": args.learning_revision,
        "arena": args.arena_revision,
        "lisjong": args.lisjong_revision,
    }
    return {
        "launched from the bound checkout": Path(__file__).resolve().parents[1]
        == args.home / "learning",
        "Python": version == f"Python {args.python}",
        **{
            f"{name} {what}": good
            for name, revision in pins.items()
            for what, good in (
                ("revision", sl.git(args.home / name, "rev-parse", "HEAD") == revision),
                (
                    "tree is clean",
                    sl.git(args.home / name, "status", "--porcelain") == "",
                ),
            )
        },
    }


def units(args) -> tuple[sl.Unit, sl.Unit, Path]:
    """The exact two commands of a launch and their output."""
    home = args.home
    python = [home / "venv/bin/python", "-B", "-m"]
    pin = ["--learning-revision", args.learning_revision]
    if args.command == "rehearse":
        out, fixture = home / "rehearsal/out", home / "rehearsal/fixture"
        first = [*python, "scripts.t0_fixture", "run", fixture, out]
        second = [*python, "scripts.t0_fixture", "verify", fixture, out]
        inputs = [fixture]
    else:
        out, given = home / "out/t0", [args.source, args.s2_result]
        first = [*python, "scripts.t0_restore", "run", *given, out, *pin]
        second = [*python, "scripts.t0_restore", "verify", *given, out]
        inputs = given
    paths = ("learning", "lisjong/src", "arena/src")
    common = {
        "directory": home / "learning",
        "environment": {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": ":".join(str(home / p) for p in paths),
        },
    }
    fixed = [home / name for name in ("learning", "arena", "lisjong")]
    fixed += [(home / "venv").resolve(), *inputs]
    name = f"t0-{args.command}"
    return (
        sl.Unit(name, first, RUN_DEADLINE, int(RUN_DEADLINE) + 30, fixed, **common),
        sl.Unit(
            f"{name}-verify",
            second,
            VERIFY_DEADLINE,
            int(VERIFY_DEADLINE),
            [*fixed, out],
            **common,
        ),
        out,
    )


def preflight(args, run: sl.Unit) -> dict:
    checks = {
        **identities(args),
        "Linux": platform.system() == "Linux",
        "on mains power": sl.on_mains(),
        "enough free space": shutil.disk_usage(args.home).free >= MIN_FREE_BYTES,
    }
    if args.command != "rehearse":
        # The run's own identity checks, with its exact inputs.
        words = [*map(str, run.command)]
        at = words.index("run")
        command = [*words[:at], "check", *words[at + 1 : at + 3], *words[at + 4 :]]
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            cwd=run.directory,
            env={**os.environ, **run.environment},
        )
        checks["inputs, config and environment"] = done.returncode == 0
        if done.returncode != 0:
            print(done.stderr.strip()[-2000:], file=sys.stderr)
    return checks


def used(out: Path, logs: Path) -> int:
    return sl.output_bytes(out) + sl.output_bytes(logs)


def after(args, out: Path, logs: Path) -> dict:
    """The last checks before `launch.json` is written, with room left for it."""
    return {
        **identities(args),
        "nothing stopped": not (out / "stopped.json").exists(),
        "output, logs and the last record fit": sl.output_bytes(out) > 0
        and used(out, logs) + RECORD_BYTES <= MAX_BYTES,
    }


def launch(args, run: sl.Unit, verify: sl.Unit, out: Path, logs: Path) -> dict:
    """The launch of `s2_launch`, and the size once more with its record on the disk."""
    done = sl.launch(
        run,
        verify,
        out,
        logs,
        lambda: preflight(args, run),
        lambda: after(args, out, logs),
    )
    size = used(out, logs)
    if size > MAX_BYTES:  # the record outgrew its room: this is no PASS
        done |= {"status": "STOP", "stage": "final size", "bytes": size}
        sl.save(logs / "launch.json", done, "w")
        raise sl.LaunchStop("final size")
    return done


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run", "rehearse"):
        p = commands.add_parser(name)
        p.add_argument("home", type=Path)
        for pin in ("learning", "arena", "lisjong"):
            p.add_argument(f"--{pin}-revision", required=True)
        p.add_argument("--python", default=sl.PYTHON)
        if name != "rehearse":
            p.add_argument("--source", type=Path, required=True)
            p.add_argument("--s2-result", type=Path, required=True)
    args = parser.parse_args(argv)
    args.home = args.home.resolve()
    if args.command != "rehearse":
        args.source = args.source.absolute()  # links stay visible, to be refused
        args.s2_result = args.s2_result.resolve()
        if args.python != sl.PYTHON:
            parser.error("the measurement needs the pinned Python")
    return args


def main(argv=None) -> int:
    args = parse(argv)

    def interrupted(number, _frame):
        raise SystemExit(f"launcher received signal {number}")

    for number in sl.SIGNALS:
        signal.signal(number, interrupted)
    run, verify, out = units(args)
    logs = args.home / "evidence" / f"t0-{args.command}"
    if args.command == "check":
        checks = preflight(args, run)
        checks["not started before"] = not (
            out.exists() or (args.home / "evidence/t0-run").exists()
        )
        print(json.dumps(checks, indent=2))
        return 0 if all(v is True for v in checks.values()) else 1
    try:
        done = launch(args, run, verify, out, logs)
    except sl.LaunchStop as error:
        print(f"STOP at {error}; see {logs}/launch.json. No retry.", file=sys.stderr)
        return 1
    peaks = {
        name: sl.peak(stage["evidence"]["slice"]["after"])
        for name, stage in done["stages"].items()
        if name in (run.name, verify.name)
    }
    print(json.dumps({"status": "PASS", "raw_seconds": done["raw_seconds"], **peaks}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
