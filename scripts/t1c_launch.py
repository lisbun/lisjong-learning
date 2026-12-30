"""T1 stage C: start the segments one after the other, and watch each from outside.

    python -B -m scripts.t1c_launch check CONFIG            (starts and records nothing)
    python -B -m scripts.t1c_launch run CONFIG --first      (the root does not exist yet)
    python -B -m scripts.t1c_launch run CONFIG
    python -B -m scripts.t1c_launch run CONFIG --retry      (after a judged stop)

Ticket v3, sections 7 to 9. For every segment: ask `t1c_step next` what comes, and the
limits whether it may start; record the attempt; see that the watcher on Windows sees it;
only then start the segment in a scope of its own. Every ten seconds a tick is synced and
told to the watcher, and the space, the time and the watcher are looked at. The last word
is `t1c_limits.End`: without a reason only if the segment was confirmed inside every
limit. After any stop nothing starts again before the stop was judged, by another script.

Memory as in stage B: 256 MiB for the launcher, 7,936 MiB for a step and 1 GiB for each
of four teachers, no swap: 12 GiB together. Linux with a systemd user manager.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from lisjong_arena.miai_teacher.sandbox import own_scope, teacher_units

from scripts import s2_launch as sl
from scripts import t1b_launch as tb
from scripts import t1c_config as tc
from scripts import t1c_limits as limits
from scripts import t1c_plan as plan
from scripts import t1c_retry as retry
from scripts import t1c_store as store

LOOK = 0.5  # seconds between two looks at the clocks and the process
TICK = 10.0
SEEN_WITHIN = 20.0  # for the watcher to see a new attempt; `retry` allows 30 in all
CLOSING = 90.0  # of the time of a segment, for the end and the last record
SPARE_BYTES = 1 << 20  # of the space, for the last records
PREPARING = 1800.0  # for `next`, which reads everything that was confirmed
UPGRADE_WITHIN = 9 * 3600  # no automatic upgrade may start in this time
INSIDE = "LISJONG_T1C_LAUNCHER"
NO_SPACE = "no space is left"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


class LaunchStop(RuntimeError):
    """Nothing more is started. What was recorded stays as it is."""


def _wall() -> float:
    """Every moment of a record. The tests let it jump."""
    return time.time()


# -- before a segment ------------------------------------------------------------------


def no_upgrade_soon(now: float) -> bool:
    """Ubuntu's daily upgrade replaced libraries of the teacher before."""

    def ask(*argv) -> str:
        done = subprocess.run(
            ["systemctl", *argv], capture_output=True, text=True, timeout=30
        )
        return done.stdout if done.returncode == 0 else ""

    unit = "apt-daily-upgrade"
    state = ask("show", f"{unit}.service", "-p", "ActiveState", "--value").strip()
    try:
        [timer] = json.loads(
            ask("list-timers", "--all", "--output=json", f"{unit}.timer")
        )
        return state == "inactive" and timer["next"] / 1e6 >= now + UPGRADE_WITHIN
    except ValueError, KeyError, TypeError:
        return False


def stored(config: tc.Config) -> int:
    """The bytes of the stage. A folder that cannot be read raises."""
    return sum(sl.output_bytes(path) for path in config.stored if path.exists())


def _watcher(config: tc.Config, attempt: int, now: float):
    """The last look of the watcher, if it is a fresh one."""
    try:
        seen = tc.last_seen(config.paths["watch"], attempt)
    except OSError, ValueError, TypeError, tc.ConfigStop:
        return None
    fresh = seen is not None and abs(now - seen.time) <= retry.TOGETHER
    return seen if fresh else None


def preflight(config: tc.Config) -> dict[str, bool]:
    now = _wall()
    done = len(store.journal(config.paths["root"])) if _begun(config) else 0
    looks = [_watcher(config, number, now) for number in {0, done}]
    return {
        "on mains power": sl.on_mains(),
        "no automatic upgrade soon": no_upgrade_soon(now),
        "enough memory": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        > tb.LIMITS.memory_bytes,
        "no teacher is running": not teacher_units(),
        "the watcher on Windows is awake": any(looks),
    }


def _begun(config: tc.Config) -> bool:
    return (config.paths["root"] / "journal").is_dir()


# -- one process in its own scope ------------------------------------------------------


@dataclass
class Step:
    """`t1c_step` with one command. Bound to the launcher: it never outlives it."""

    config_path: Path
    command: str
    name: str  # of its unit and its logs
    logs: Path
    seconds: float
    owner: str | None
    process: subprocess.Popen | None = None
    cut: bool = False  # it was still running when `end` came
    _files: list = field(default_factory=list)

    @property
    def scope(self) -> str:
        return f"lisjong-t1c-{os.getpid()}-{self.name}.scope"

    def argv(self) -> list[str]:
        module = [sys.executable, "-B", "-m", "scripts.t1c_step"]
        return [*module, self.command, str(self.config_path)]

    def start(self) -> None:
        self._files = [open(self.logs / f"{self.name}.{n}", "xb") for n in ("o", "e")]
        unit = self.scope.removesuffix(".scope")
        self.process = subprocess.Popen(
            tb.scope_command(unit, self.seconds, self.argv(), self.owner),
            stdin=subprocess.DEVNULL,
            stdout=self._files[0],
            stderr=self._files[1],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": ""},
            start_new_session=True,
        )

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def gone(self) -> bool:
        """Proven, not assumed: systemd says so and the client ended."""
        try:
            shown = sl.ctl("is-active", self.scope, timeout=5).stdout.strip()
        except OSError, subprocess.SubprocessError:
            return False
        return not self.running() and shown in ("inactive", "failed")

    def end(self) -> bool:
        """Stop what still runs. True if nothing of it is left."""
        self.cut = self.running()
        for argv in (("stop", self.scope), ("kill", "--signal=SIGKILL", self.scope)):
            if self.gone():
                break
            try:
                sl.ctl(*argv, timeout=10)
            except OSError, subprocess.SubprocessError:
                pass
            if argv[0] == "kill" and self.running():
                self.process.kill()
            limit = time.monotonic() + 3
            while not self.gone() and time.monotonic() < limit:
                time.sleep(0.05)
        for handle in self._files:
            handle.close()
        return self.gone()


def ask_next(config: tc.Config, path: Path, owner: str | None) -> dict:
    """In a scope of its own: PyTorch and all the records do not fit in 256 MiB."""
    name = f"next-{time.time_ns()}"
    step = Step(path, "next", name, config.paths["logs"], PREPARING, owner)
    limit = time.monotonic() + PREPARING
    try:
        step.start()
        while step.running() and time.monotonic() < limit:
            time.sleep(0.1)
        code = step.process.poll()
    finally:
        gone = step.end()
    if code != 0 or not gone:
        raise LaunchStop(f"nothing comes next; see {name}.e")
    return json.loads((config.paths["logs"] / f"{name}.o").read_bytes())


# -- the watch of a segment ------------------------------------------------------------


def _wall_and_boot() -> tuple[float, float]:
    return _wall(), time.clock_gettime(time.CLOCK_BOOTTIME)


def _since(wall: float, boot: float) -> float:
    """The larger one counts: under WSL each of the clocks was seen to lose seconds."""
    now, now_boot = _wall_and_boot()
    return max(now - wall, now_boot - boot)


class Watch:
    """The looks at one attempt. The first reason to stop is the only one."""

    def __init__(self, config, one: store.Attempt, seconds: float, boot: float) -> None:
        self.config, self.one, self.seconds = config, one, seconds
        self.folder = one.folder(config.paths["root"])
        self.ticks = store.Ticks(self.folder)
        self.began_boot = _wall_and_boot()[1] - (_wall() - one.started)
        self.last = _wall()
        self.reason: str | None = None
        self.jump: tuple[float, float] | None = None
        self.ticked = float("-inf")
        self.told: list[store.Tick] = []
        self.known = False  # to the watcher; it may need a look or two
        self.seen = retry.no_look(one.number, boot, one.started)

    def elapsed(self) -> float:
        return _since(self.one.started, self.began_boot)

    def look(self) -> None:
        """At the clock. A sleep of the computer shows here first."""
        now = _wall()
        if now - self.last > retry.TOGETHER:
            self.reason, self.jump = retry.CLOCK_JUMP, (self.last, now)
        elif now < self.last - retry.CLOCKS:  # less is Ubuntu setting it right
            self.reason = "the clock went backwards"
        elif self.elapsed() >= self.seconds:
            self.reason = "the time is over"
        self.last = now

    def answered(self, now: float) -> bool:
        """The watcher goes on, and it read what was told in this attempt.

        The same rule as for a retry, so that no attempt goes on that could not have one.
        """
        seen = _watcher(self.config, self.one.number, now)
        if seen is None or not seen.sequence:
            return False
        try:
            retry.follows(self.seen, seen, self.told)
        except retry.NoRetry:
            return False
        self.seen = seen
        return True

    def _counted(self) -> tuple[int, str | None]:
        """How many results have a receipt, and the digest of the newest."""
        with os.scandir(self.folder / "receipts") as entries:
            found = [e for e in entries if not e.name.endswith(store.WAITING)]
            stamps = [(e.stat().st_mtime_ns, e.name) for e in found]
        if not stamps:
            return 0, None
        receipt, _ = store._load(self.folder / "receipts" / max(stamps)[1])
        return len(stamps), receipt["canonical"]

    def tick(self) -> None:
        """All is well: a record on the disk, and a word to the watcher."""
        now = _wall()
        if stored(self.config) > limits.STORED_BYTES - SPARE_BYTES:
            self.reason = NO_SPACE
            return
        if self.known and not self.answered(now):
            self.reason = "the watcher on Windows is silent"
            return
        counted, last = self._counted()
        now = _wall()
        if now - self.last > retry.TOGETHER:  # it slept in between: `look` says so
            return
        tick = self.ticks.add(
            time=now,
            elapsed=max(now - self.one.started, 0.0),
            counted=counted,
            last=last,
            healthy=True,
        )
        self.told.append(tick)
        self.ticked = time.monotonic()
        beat = {"attempt": self.one.number, "sequence": tick.sequence, "time": now}
        tc.add_line(tc.beats(self.config.paths["watch"], self.one.number), beat)

    def check(self) -> bool:
        """One look, and a tick when it is time. False: stop."""
        try:
            self.look()
            if self.reason is None and time.monotonic() - self.ticked >= TICK:
                self.tick()
        except Exception as error:
            self.reason = self.reason or f"the watch failed: {error!r}"
        return self.reason is None

    def wait_for_the_watcher(self) -> None:
        """It has to know the attempt before any process of it runs."""
        limit = time.monotonic() + SEEN_WITHIN
        while self.check():
            if self.answered(_wall()):
                self.known = True
                return
            if time.monotonic() > limit:
                self.reason = "the watcher on Windows does not see the attempt"
                return
            time.sleep(0.2)


def _windows_boot(config: tc.Config, number: int) -> float:
    """What the watcher said last, whichever attempt it had in view."""
    now = _wall()
    for attempt in (0, number - 1):
        if (seen := _watcher(config, attempt, now)) is not None:
            return seen.windows_boot
    raise LaunchStop("the watcher on Windows is not awake")


def _reason_after(config: tc.Config, one: store.Attempt, step: Step) -> str | None:
    """A segment that ended by itself: is it really over?

    Also asked after another reason to stop: a failure must not hide behind a sleep. Only
    an end by the signal that the launcher itself has just sent says nothing.
    """
    code = None if step.process is None else step.process.poll()
    if code is None or (step.cut and code in (-signal.SIGTERM, -signal.SIGKILL)):
        return None
    if code != 0:
        return f"the segment failed with exit code {code}"
    try:
        if limits._confirmed_by(config.paths["root"], one.segment) == one:
            return None
    except store.Broken:
        pass
    return "the segment ended without a confirmation"


def attempt(config: tc.Config, path: Path, found: dict, owner, *, prepared) -> None:
    """One segment, from its record to the last word. Raises after any stop."""
    root, segment = config.paths["root"], found["segment"]
    size, number = stored(config), len(store.journal(root)) + 1
    boot = _windows_boot(config, number)
    # Here the checks end and the attempt begins: every second counts once.
    before, started = prepared(), _wall()
    allowed = limits.may_start(
        root,
        segment,
        judgement=config.judgement,
        prepared=before,
        now=started,
        stored=size,
    )
    seconds = allowed - CLOSING
    if seconds <= 0:
        raise LaunchStop("the time is over")
    one = store.begin(
        root,
        segment,
        inputs=found["inputs"],
        plan=found["plan"],
        used_seconds=limits.within(root).total,
        stored_bytes=size,
        started=started,
        boot=BOOT_ID.read_text().strip(),
    )
    limits.start(
        root,
        limits.Start(
            one.number,
            one.digest,
            before,
            allowed,
            boot,
            config.digest,
            found["bindings"],
        ),
    )
    name = f"{one.number:06d}-{segment}"
    step = Step(path, "perform", name, config.paths["logs"], allowed, owner)
    reasons, before_a_step, watch = [], True, None
    try:
        if not sl.on_mains():
            reasons.append(retry.NO_MAINS)
        else:
            watch = Watch(config, one, seconds, boot)
            watch.wait_for_the_watcher()
            if watch.reason is None:
                before_a_step = False
                step.start()
                while step.running() and watch.check():
                    time.sleep(LOOK)
                if watch.reason is None:
                    watch.look()
            if watch.reason is not None:
                reasons.append(watch.reason)
    except BaseException as error:
        for number in sl.SIGNALS:
            signal.signal(number, signal.SIG_IGN)  # nothing cuts the recovery short
        reasons.append(f"the launcher failed: {type(error).__name__}")
        raise
    finally:
        _close(config, one, step, watch, reasons, before_a_step)
    if reasons:
        raise LaunchStop(f"{segment}: {reasons[0]}")


def _close(config, one, step, watch, reasons, before_a_step) -> None:
    """Stop everything, look for the last time, and write the last word."""
    gone = step.end()
    if reason := _reason_after(config, one, step):
        reasons.append(reason)
    if not gone or tb.left_behind(10.0):
        reasons.append("a process may still be running")
    if watch is not None:
        watch.ticks.close()
    size = stored(config)
    if size > limits.STORED_BYTES - SPARE_BYTES and NO_SPACE not in reasons:
        reasons.append(NO_SPACE)
    now = _wall()
    elapsed = now - one.started if watch is None else watch.elapsed()
    if not reasons and elapsed >= watch.seconds + CLOSING:
        reasons.append("the time is over")
    limits.end(
        config.paths["root"],
        limits.End(
            one.number,
            one.digest,
            now,
            max(elapsed, 0.0),
            size,
            tuple(reasons),
            before_a_step,
            watch.jump if watch else None,
        ),
    )


def launch(config: tc.Config, path: Path, owner, *, again: bool) -> dict:
    """Segment after segment, until the part is over or a plan has to be sealed."""
    root = config.paths["root"]
    while True:
        prepared = partial(_since, *_wall_and_boot())
        checks = preflight(config)
        if not all(checks.values()):
            raise LaunchStop(", ".join(n for n, ok in checks.items() if not ok))
        limits.within(root)  # before anything is read for long
        found = ask_next(config, path, owner)
        if found["segment"] is None:
            return outcome(config, found["seal"], prepared())
        attempts = store.journal(root)
        if any(a.segment == found["segment"] for a in attempts):
            if not again or store.retries(attempts) >= retry.RETRIES:
                raise LaunchStop("a retry was not asked for, or none is left")

        attempt(config, path, found, owner, prepared=prepared)
        done = limits.within(root)
        print(json.dumps({"segment": found["segment"], "used": done.total}), flush=True)


def outcome(config: tc.Config, seal: int | None, prepared: float) -> dict:
    """The end of a part. K is shown only with the answer whether it can be played."""
    used = limits.within(config.paths["root"])
    said = {"part": config.part, "used_seconds": dict(used.seconds), "seal": seal}
    if seal is None:
        return {**said, "status": "the part is over"}
    fits = True
    try:
        limits.may_start(
            config.paths["root"],
            "main-1",
            judgement=config.judgement,
            prepared=prepared,
            now=_wall(),
            stored=stored(config),
        )
    except limits.LimitStop:
        fits = False
    return {**said, "status": "the main comparison has to be sealed", "fits": fits}


# -- the command -----------------------------------------------------------------------


def move_inside(argv: list[str]) -> None:
    """Start again as the only process of a limited scope. Does not return."""
    command = ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
    command += [f"--unit=lisjong-t1c-{os.getpid()}-launcher"]
    command += ["-p", f"MemoryMax={tb.LIMITS.launcher_bytes}", "-p", "MemorySwapMax=0"]
    command += ["--", sys.executable, "-B", "-m", "scripts.t1c_launch", *argv]
    os.execvpe(command[0], command, {**os.environ, INSIDE: "1"})


def _folders(config: tc.Config, first: bool) -> None:
    """Only the first launch makes the root: a lost one is never made again."""
    root = config.paths["root"]
    if first is _begun(config) or (first and root.exists()):
        raise LaunchStop("--first is for a root that does not exist, and only then")
    if not config.paths["watch"].is_dir():
        raise LaunchStop("the watcher has no folder")
    if first:
        (root / "journal").mkdir(parents=True)
        store._sync_folder(root)
    for name in ("work", "logs"):
        config.paths[name].mkdir(parents=True, exist_ok=True)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("config", type=Path)
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args(argv)
    path = args.config.resolve()
    config = tc.load(path)
    if args.command == "check":
        checks = preflight(config)
        print(json.dumps(checks, indent=2))
        return 0 if all(checks.values()) else 1
    if not tb.confined():
        if INSIDE in os.environ:
            raise LaunchStop("the limits of the launcher are not in place")
        move_inside(argv)

    def interrupted(number, _frame):
        raise SystemExit(f"launcher received signal {number}")

    for number in sl.SIGNALS:
        signal.signal(number, interrupted)
    known = (LaunchStop, limits.LimitStop, limits.NotSettled, store.Broken)
    try:
        _folders(config, args.first)
        said = launch(config, path, own_scope(), again=args.retry)
    except (*known, plan.PlanStop) as error:
        print(f"STOP: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(said))
    return 0


if __name__ == "__main__":
    sys.exit(main())
