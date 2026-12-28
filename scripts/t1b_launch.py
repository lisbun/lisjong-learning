"""T1 stage B: start the steps of `t1b_run` in order, and watch them from outside.

    python -B -m scripts.t1b_launch check HOME <inputs> <pins>       (starts nothing)
    python -B -m scripts.t1b_launch seat HOME <inputs> <pins> --target FILE
    python -B -m scripts.t1b_launch run HOME <inputs> <pins>
    python -B -m scripts.t1b_launch rehearse HOME --fixture ROOT [--seat]  (synthetic)

HOME holds the checkouts `learning` and `arena`, a `venv`, and gets `out` and `evidence`.
Everything together stays inside 12 GiB without swap: this launcher moves itself into a
scope of 256 MiB, every step is one scope of 7,936 MiB for Python and Rust, bound to the
launcher's, and at most four teachers of 1 GiB each run in their own services, bound to
the scope of their step. The output and the evidence share 20 GB, watched while a step
runs. Eight real hours from the first look at the clock cover everything; `ask-rest`,
`learn` and `select` start only if 1.2 times the rest still fits. Time and size are
judged again after the last collection and once more after the last record.

`launch.json` alone says how it ended. It says UNCONFIRMED until the last look at the
size and then at the clock is over; PASS replaces it in one rename, the last thing done.

`seat` asks one seat with a launch, an output and limits of its own; `run` starts only if
that launch passed with the same pins.

What `learn` froze is remembered here, outside the output, and given to `select` and
`verify`. The evidence directory is the latch: a launch happens once, the first failure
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

from lisjong_arena.miai_teacher.sandbox import own_scope, teacher_units

from scripts import s2_launch as sl
from scripts import t1b_plan as tp

SEAT = "seat"
STEPS = ("check", "restore", "ask-first", "ask-rest", "learn", "select", "verify")
GATED = ("ask-rest", "learn", "select")
AFTER_LEARN = ("select", "verify")
PINS = ("learning", "arena", "lisjong", "bot", "worker")
INPUTS = ("source", "s2_result", "t0_records", "bot")
LIMITS = tp.Limits()
TEACHER_BYTES = 1 << 30
SCOPE_BYTES = LIMITS.step_bytes(TEACHER_BYTES)
INSIDE = "LISJONG_T1B_LAUNCHER"  # set once the launcher has moved into its scope
SIZE_TICK = 2.0  # seconds between two looks at the size of the output
STOP_MARGIN = 60.0  # of the eight hours, for a stop and the last record
DEADLINE = LIMITS.seconds - STOP_MARGIN
# The rename that publishes PASS cannot be timed by the record it publishes. It has these
# last seconds of the eight hours for itself.
CONFIRM_DEADLINE = LIMITS.seconds - 10.0


class LaunchStop(RuntimeError):
    """The launch is over. Nothing is retried."""


def own_limits() -> dict[str, str | None]:
    """The limits of the group that this process is in."""
    group = (sl.read("/proc/self/cgroup") or "").removeprefix("0::")
    names = ("memory.max", "memory.swap.max", "memory.peak")
    return {n: sl.read(f"{sl.CGROUPS}{group}/{n}") for n in names}


def confined() -> bool:
    found = own_limits()
    limits = str(LIMITS.launcher_bytes), "0"
    return (found["memory.max"], found["memory.swap.max"]) == limits


def move_inside(argv: list[str]) -> None:
    """Start again as the only process of a limited scope. Does not return."""
    command = ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
    command += [f"--unit=lisjong-t1b-{os.getpid()}-launcher"]
    command += ["-p", f"MemoryMax={LIMITS.launcher_bytes}", "-p", "MemorySwapMax=0"]
    command += ["--", sys.executable, "-B", "-m", "scripts.t1b_launch", *argv]
    os.execvpe(command[0], command, {**os.environ, INSIDE: "1"})


def stored(out: Path, logs: Path) -> int | None:
    """The bytes of the output and the evidence, or None when they cannot be read."""
    try:
        return sl.output_bytes(out) + sl.output_bytes(logs)
    except OSError:
        return None


def fits(size: int | None, spare: int = 0) -> bool:
    return size is not None and size + spare <= LIMITS.output_bytes


def scope_command(
    unit: str, seconds: float, command: list, owner: str | None = None
) -> list[str]:
    """`owner` is the scope of the launcher: without it the step must not go on."""
    settings = {
        "MemoryMax": SCOPE_BYTES,
        "MemorySwapMax": 0,
        "OOMPolicy": "kill",
        **({} if owner is None else {"BindsTo": owner, "After": owner}),
        # A second line only: systemd's clock can lag behind real time under WSL2.
        "RuntimeMaxSec": int(seconds) + 30,
    }
    argv = [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        f"--unit={unit}",
    ]
    argv += [x for k, v in settings.items() for x in ("-p", f"{k}={v}")]
    return [*argv, "--", *map(str, command)]


def run_scope(args, step: str, command: list, logs: Path, origin, owner=None):
    """One step in its own scope: (exit code, record of the watch)."""
    unit, deadline = f"lisjong-t1b-{os.getpid()}-{step}", DEADLINE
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
            open(logs / f"{step}.out", "xb") as out,
            open(logs / f"{step}.err", "xb") as err,
        ):
            if watch.reason is None:
                client["process"] = subprocess.Popen(
                    scope_command(unit, left, command, owner),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    cwd=args.home / "learning",
                    env=environment,
                    start_new_session=True,
                )
            looked = time.monotonic()
            while running():
                watch.check()
                if time.monotonic() - looked >= SIZE_TICK:
                    if not fits(stored(args.out, logs), LIMITS.record_bytes):
                        watch.latch("too much output")
                    looked = time.monotonic()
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
        steps = (SEAT,) if args.seat else STEPS
        return {s: [*module, s, args.fixture, "--confined"] for s in steps}
    given = [getattr(args, name) for name in INPUTS]
    given += [args.home / "learning/target/release/lisjong-learning", args.out]
    pins = [x for n in PINS for x in (f"--{n}-pin", getattr(args, f"{n}_pin"))]
    module = [*python, "scripts.t1b_run"]
    if args.command == SEAT:
        return {SEAT: [*module, SEAT, *given, *pins, "--target", args.target]}
    return {s: [*module, s, *given, *pins] for s in STEPS}


def seat_passed(args) -> bool:
    """The seat was asked before, by the same code and teacher, and came out as fixed."""
    try:
        found = json.loads((args.home / "evidence/t1b-seat/launch.json").read_bytes())
        record = found["steps"][SEAT]["record"]
        same = all(record["identities"][n] == getattr(args, f"{n}_pin") for n in PINS)
        return (
            (found["status"], found["stage"]) == ("PASS", "done")
            and same
            and (record["target"], record["left_out"]) == (tp.SEAT_TARGET, 1)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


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
        "the launcher is limited": confined() or args.command == "check",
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
    if args.command in ("check", "run"):
        checks["the seat was asked and passed"] = seat_passed(args)
    return checks


def plan_of(args) -> tp.Plan:
    if args.command != "rehearse":
        return tp.Plan()
    saved = json.loads((args.fixture / "config.json").read_bytes())["plan"]
    # Its networks are tiny; the plan of the time takes the costs of the real widths.
    saved |= {"widths": tp.WIDTHS, "max_unresolved": tuple(saved["max_unresolved"])}
    return tp.Plan(**saved)


def publish(path: Path, document: dict, last_look=lambda _encoded: None) -> None:
    """Replace the record in one step, once its bytes are on the disk.

    `last_look` runs just before the rename and may raise. The rename is the end: if a
    crash of the machine loses it, the older record is back, which is never a PASS.
    """
    encoded = json.dumps(document, indent=2, sort_keys=True).encode() + b"\n"
    waiting = path.with_name(path.name + ".unconfirmed")
    last_look(encoded)
    with open(waiting, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    last_look(b"")  # these bytes are now part of what is stored
    os.replace(waiting, path)


def confirm(args, logs: Path, origin: dict, document: dict) -> dict:
    """The last look at size and time, and PASS only if nothing is left to doubt."""
    path = logs / "launch.json"
    publish(path, {**document, "status": "UNCONFIRMED"})
    done = {**document, "status": "PASS", "stage": "done"}

    def last_look(encoded: bytes) -> None:
        # The clock comes after the size: looking at the files takes time as well.
        size, end = stored(args.out, logs), sl.spent(origin)
        document.update(stored=size, raw_seconds=end)
        if not fits(size, len(encoded)):
            raise LaunchStop("record: too much output")
        if not sl.before(CONFIRM_DEADLINE, end):
            raise LaunchStop("record: the time is over")

    last_look(b"")
    done |= {k: document[k] for k in ("stored", "raw_seconds")}
    publish(path, done, last_look)
    return done


def launch(args, logs: Path, owner: str | None = None) -> dict:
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
            if not sl.before(DEADLINE, entry["used"]):
                raise LaunchStop(f"no time for {step}")
            if step in GATED:
                entry["estimate"] = estimate(step, records, plan)
                if not tp.may_start(entry["used"], entry["estimate"], LIMITS):
                    raise LaunchStop(f"no time for {step}")
            if not sl.on_mains():
                raise LaunchStop("not on mains power")
            if step in AFTER_LEARN:
                command = [*command, "--frozen-pin", records["learn"]["frozen"]]
            code, watch = run_scope(args, step, command, logs, origin, owner)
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
            # Everything of the step is collected: only now is its time and size known.
            entry["stored"] = stored(args.out, logs)
            entry["ended"] = sl.spent(origin)  # after the size, which takes time too
            if not sl.before(DEADLINE, entry["ended"]):
                raise LaunchStop(f"the time is over after {step}")
            if not fits(entry["stored"], LIMITS.record_bytes):
                raise LaunchStop(f"too much output after {step}")
        document |= {"stage": "record", "launcher": own_limits()}
        return confirm(args, logs, origin, document)
    except BaseException as error:
        document |= {"status": "STOP", "error": repr(error), "launcher": own_limits()}
        document["raw_seconds"] = sl.spent(origin)
        publish(logs / "launch.json", document)
        raise


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("check", SEAT, "run", "rehearse"):
        p = subs.add_parser(name)
        p.add_argument("home", type=Path)
        if name == "rehearse":
            p.add_argument("--fixture", type=Path, required=True)
            p.add_argument("--seat", action="store_true")
            continue
        for given in INPUTS:
            p.add_argument(f"--{given.replace('_', '-')}", type=Path, required=True)
        for pin in PINS:
            p.add_argument(f"--{pin}-pin", required=True)
        if name == SEAT:
            p.add_argument("--target", type=Path, required=True)
    args = parser.parse_args(argv)
    args.home = args.home.resolve()
    if args.command == "rehearse":
        args.fixture = args.fixture.absolute()
        args.out = args.fixture / ("out-seat" if args.seat else "out")
    else:
        args.out = args.home / ("out/t1b-seat" if args.command == SEAT else "out/t1b")
        if args.command == SEAT:
            args.target = args.target.absolute()
        for given in INPUTS:  # links stay visible, to be refused
            setattr(args, given, getattr(args, given).absolute())
    return args


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parse(argv)
    if args.command != "check" and not confined() and INSIDE not in os.environ:
        move_inside(argv)

    def interrupted(number, _frame):
        raise SystemExit(f"launcher received signal {number}")

    for number in sl.SIGNALS:
        signal.signal(number, interrupted)
    kind = "rehearse-seat" if getattr(args, "seat", False) else args.command
    logs = args.home / "evidence" / f"t1b-{kind}"
    if args.command == "check":
        checks = preflight(args)
        checks["not started before"] = not (args.home / "evidence/t1b-run").exists()
        print(json.dumps(checks, indent=2))
        return 0 if all(checks.values()) else 1
    args.out.parent.mkdir(exist_ok=True)
    try:
        done = launch(args, logs, own_scope())
    except LaunchStop as error:
        print(f"STOP at {error}; see {logs}/launch.json. No retry.", file=sys.stderr)
        return 1
    print(json.dumps({"status": done["status"], "raw_seconds": done["raw_seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
