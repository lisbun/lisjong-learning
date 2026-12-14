"""Issue #25 S2: start the one run and its verification, and watch both from outside.

    python -B -m scripts.s2_launch run HOME --source DIR --old DIR <identities>
    python -B -m scripts.s2_launch rehearse HOME <identities>      (synthetic games)
    python -B -m scripts.s2_launch check HOME <as for run>         (starts nothing)

Both stages share one real-time budget, measured on CLOCK_MONOTONIC_RAW from before the
first unit starts: the run must end by RUN_DEADLINE, the verification by VERIFY_DEADLINE,
and everything is collected within TOTAL. CLOCK_MONOTONIC and systemd's own limit can lag
behind real time under WSL2 (Arena #637), so they are only a second line.

Verification starts only after a run that met every condition. Any other end is a STOP:
the evidence directory is used once, so nothing here can be started a second time. The
watch is the one of the Arena #637 run, reduced to what two sequential units need.
`check` repeats the preflight of `run` without using the one start: it reads manifests
and digests, opens no raw log and creates nothing. Stdlib only, Linux with a systemd user
manager, outside the units it starts.
"""

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

CGROUPS = Path("/sys/fs/cgroup")
POWER = Path("/sys/class/power_supply")
PYTHON = "3.14.7"

# Seconds on CLOCK_MONOTONIC_RAW since the launch.
RUN_DEADLINE = 1500.0
VERIFY_DEADLINE = 1770.0
TOTAL = 1800.0
MEMORY = 2 << 30
MAX_OUTPUT_BYTES = 128 << 20  # the whole output directory, result.json included

TICK = 0.5
MAX_GAP = 5.0  # a longer silence of the watch (or of the VM) is a STOP
MAX_UTC_STEP = 30.0  # |UTC - RAW| change within one tick (sleep or clock step)
MAX_UTC_DRIFT = (30.0, 0.05)  # |UTC - RAW| since the launch: seconds + share of RAW
MAX_SUSPEND = 1.0  # BOOTTIME - MONOTONIC since the launch
STOP_TIMEOUT = 15.0  # TimeoutStopSec=10 plus a margin
RECOVER_SILENCE = 30.0  # a latched watch busy for longer than this is taken over
SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
EVENTS = ("max", "oom", "oom_kill")


class LaunchStop(RuntimeError):
    """The launch is over. Nothing is retried."""


def read(path) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def digest(path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def clocks() -> dict:
    return {
        "monotonic": time.monotonic(),
        "raw": time.clock_gettime(time.CLOCK_MONOTONIC_RAW),
        "epoch": time.time(),
        "boottime": time.clock_gettime(time.CLOCK_BOOTTIME),
    }


def spent(origin: dict) -> float | None:
    """RAW seconds since the launch, or None when the clock cannot be read."""
    try:
        return clocks()["raw"] - origin["raw"]
    except OSError:
        return None


def before(deadline: float, elapsed: float | None) -> bool:
    """Strictly inside the time; an unreadable or backward clock is not."""
    return elapsed is not None and 0 <= elapsed < deadline


def ctl(*argv, timeout=30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["systemctl", "--user", *argv], capture_output=True, text=True, timeout=timeout
    )


def properties(unit: str, names: str) -> dict:
    text = ctl("show", unit, "-p", names).stdout
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


class RawWatch:
    """Stops the unit when RAW time reaches the deadline; any doubt latches a STOP.

    The watch runs in its own thread. The first reason is latched for good: the launch is
    over even if a result appears later. While latched the thread keeps recovering, and
    the main loop takes over if the thread is dead or stuck. A clock that cannot be read
    latches a STOP and never skips the recovery. `origin` is the launch's first sample.
    """

    def __init__(
        self, deadline, stop, kill, gone, *, origin, now=clocks, tick=TICK, settle=5.0
    ):
        self.deadline, self.stop, self.kill, self.gone = deadline, stop, kill, gone
        self.now, self.tick, self.settle = now, tick, settle
        self.lock, self.done = threading.Lock(), threading.Event()
        self.reason = self.error = self.latched_at = None
        self.ticks, self.max_gap, self.actions = 0, 0.0, []
        self.max_utc_step = self.max_utc_drift = 0.0
        self.origin = origin
        self.last = now()
        self.began = self.elapsed(self.last)
        self.beat = time.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def elapsed(self, sample, clock="raw"):
        return sample[clock] - self.origin[clock]

    def sample(self):
        """The clocks, or None when they cannot be read."""
        try:
            return self.now()
        except Exception as error:
            self.error = self.error or repr(error)
            return None

    def latch(self, reason):
        with self.lock:
            if self.reason is not None:
                return
            self.reason = reason
        sample = self.sample()
        self.latched_at = None if sample is None else self.elapsed(sample)

    def observe(self, sample):
        """Judge one clock sample: the deadline and every discontinuity."""
        gap = sample["raw"] - self.last["raw"]
        self.max_gap = max(self.max_gap, gap)
        step = abs(sample["epoch"] - self.last["epoch"] - gap)
        self.last, self.ticks = sample, self.ticks + 1
        raw = self.elapsed(sample)
        drift = abs(self.elapsed(sample, "epoch") - raw)
        self.max_utc_step = max(self.max_utc_step, step)
        self.max_utc_drift = max(self.max_utc_drift, drift)
        suspended = self.elapsed(sample, "boottime") - self.elapsed(sample, "monotonic")
        if raw >= self.deadline:
            self.latch("raw deadline")
        elif not 0 <= gap <= MAX_GAP:
            self.latch(f"watch gap {gap:.3f} s")
        elif step > MAX_UTC_STEP or drift > MAX_UTC_DRIFT[0] + MAX_UTC_DRIFT[1] * raw:
            self.latch("clock discontinuity between UTC and RAW")
        elif suspended > MAX_SUSPEND:
            self.latch("host or VM suspend")

    def _tick(self):
        self.observe(self.now())

    def _run(self):
        while not self.done.wait(self.tick):
            try:
                if self.reason is None:
                    self._tick()
            except Exception as error:
                self.error = self.error or repr(error)
                self.latch("watch error")
            if self.reason is not None:
                self.recover()
            self.beat = time.monotonic()

    def ended(self) -> bool:
        """True only when the unit is proven gone; an unreadable state is no proof."""
        try:
            return self.gone() is True
        except Exception:
            return False

    def _attempt(self, name, action) -> bool:
        entry = {"action": name}
        try:
            entry["outcome"] = action()
        except Exception as error:  # a stalled (timeout) or broken command
            entry["outcome"], entry["error"] = None, repr(error)
        limit = time.monotonic() + self.settle
        while not (gone := self.ended()) and time.monotonic() < limit:
            if entry["outcome"] != 0 and name == "stop":
                break  # a failed stop goes to the kill at once
            time.sleep(0.05)
        sample = self.sample()
        entry["gone"] = gone
        entry["raw_end"] = None if sample is None else self.elapsed(sample)
        if len(self.actions) < 50:
            self.actions.append(entry)
        return gone

    def recover(self):
        """Stop the unit; if that fails, stalls or leaves anything, kill all of it."""
        if not self.ended() and not self._attempt("stop", self.stop):
            self._attempt("kill", self.kill)

    def check(self):
        """Called by the main loop: a dead, silent or stuck watch is taken over."""
        alive = self.thread.is_alive() and not self.done.is_set()
        fresh = False
        if self.reason is None:
            sample = self.sample()
            silent = sample is None or sample["raw"] - self.last["raw"] > MAX_GAP
            if not alive or silent:
                self.latch("watch not running")
                fresh = True
        stuck = time.monotonic() - self.beat > RECOVER_SILENCE
        if self.reason is not None and (fresh or not alive or stuck):
            self.recover()

    def finish(self) -> dict:
        """After the unit ended: a late end or a last clock doubt is a STOP too."""
        end = self.sample()
        if end is None:
            self.latch("clock error at the end")
        elif self.elapsed(end) >= self.deadline:
            self.latch("raw deadline (ended late)")
        self.check()
        self.done.set()
        self.thread.join(RECOVER_SILENCE)
        if self.thread.is_alive():
            self.latch("watch did not finish")
        if self.reason is None:
            try:
                self.observe(self.now())
            except Exception as error:
                self.error = self.error or repr(error)
                self.latch("clock error at the end")
        # systemd may need a moment to remove the cgroup after a normal end.
        limit = time.monotonic() + self.settle
        while not self.ended() and time.monotonic() < limit:
            time.sleep(0.05)
        if not self.ended():
            self.latch("unit still present after the end")
        if self.reason is not None:
            # A unit whose start was still queued can appear late: prove it gone for 2 s.
            limit, quiet = time.monotonic() + 60, time.monotonic()
            while time.monotonic() - quiet < 2 and time.monotonic() < limit:
                if not self.ended():
                    self.recover()
                    quiet = time.monotonic()
                time.sleep(0.1)
        return {
            "deadline": self.deadline,
            "stop_reason": self.reason,
            "error": self.error,
            "gone": self.ended(),
            "began": self.began,
            "latched_raw": self.latched_at,
            "actions": self.actions,
            "ticks": self.ticks,
            "tick": self.tick,
            "max_gap": self.max_gap,
            "max_utc_step": self.max_utc_step,
            "max_utc_drift": self.max_utc_drift,
            "elapsed": None
            if end is None
            else {c: self.elapsed(end, c) for c in self.origin},
        }


def in_time(record, deadline: float) -> bool:
    """The only way a unit stays acceptable; a missing record or any latch is a STOP."""
    try:
        raw, began = record["elapsed"]["raw"], record["began"]
        return (
            record["deadline"] == deadline
            and record["stop_reason"] is None
            and record["error"] is None
            and record["gone"] is True
            and record["actions"] == []
            and 0 <= began <= raw < deadline
            and record["ticks"] >= max(1, (raw - began) / MAX_GAP)
            and 0 <= record["max_gap"] <= MAX_GAP
        )
    except (KeyError, TypeError):
        return False


def unit_watch(service, cgroup, deadline, client, origin, fault=None) -> RawWatch:
    """The watch of one unit; `client` holds the systemd-run process once it started.

    `fault` (tests only) injects a failing stop.
    """

    def client_running():
        return client["process"] is not None and client["process"].poll() is None

    def idle():
        """systemd itself reports no active unit and no queued job."""
        shown = ctl("show", service, "-p", "ActiveState,Job", timeout=5)
        state = dict(line.split("=", 1) for line in shown.stdout.splitlines())
        return (
            shown.returncode == 0
            and state["ActiveState"] in ("inactive", "failed")
            and state.get("Job", "0") in ("", "0")
        )

    def gone():
        # A missing cgroup alone is no proof: the unit may still be starting.
        return not client_running() and not cgroup.exists() and idle()

    def stop():
        if fault == "stop":
            return 1
        return ctl("stop", service, timeout=STOP_TIMEOUT).returncode

    def kill():
        """Both kill paths; only `gone`, checked by the caller, is success."""
        detail = {}
        try:
            done = ctl(
                "kill", "--kill-whom=all", "--signal=SIGKILL", service, timeout=5
            )
            detail["systemctl"] = done.returncode
        except Exception as error:
            detail["systemctl"] = repr(error)
        try:
            (cgroup / "cgroup.kill").write_text("1")
            detail["cgroup.kill"] = "written"
        except OSError as error:
            detail["cgroup.kill"] = repr(error)
        limit = time.monotonic() + 3
        while client_running() and time.monotonic() < limit:
            time.sleep(0.05)
        if client_running() and not cgroup.exists() and idle():
            client["process"].kill()  # the start request never became a unit
            client["process"].wait()
            detail["client"] = "killed"
        return detail

    return RawWatch(deadline, stop, kill, gone, origin=origin)


# -- one unit in its own slice, so that its counters outlive it -------------------------


def counters(path: Path) -> dict:
    names = ("memory.peak", "memory.events", "memory.max", "cgroup.events")
    return {n: read(path / n) for n in names}


def events(raw: dict) -> dict:
    try:
        lines = raw["memory.events"].splitlines()
        return {k: int(v) for k, v in (line.split() for line in lines)}
    except (AttributeError, ValueError):
        return {}


def peak(raw: dict) -> int | None:
    value = raw["memory.peak"]
    return int(value) if value is not None and value.isdigit() else None


def _open_slice(name: str) -> tuple[Path, dict]:
    unit = f"{name}.slice"
    e = {"name": unit, "state_before": ctl("is-active", unit).stdout.strip()}
    ctl("start", unit)
    ctl("set-property", "--runtime", unit, "MemoryAccounting=yes")
    e["show"] = properties(unit, "ControlGroup,ActiveState")
    path = CGROUPS / (e["show"].get("ControlGroup") or "/missing").lstrip("/")
    e["before"] = counters(path)
    return path, e


def _close_slice(path: Path, service: Path, e: dict) -> dict:
    """Wait for the service cgroup to vanish, save the counters, then stop the slice."""
    limit = time.monotonic() + 15
    while time.monotonic() < limit and (
        service.exists() or "populated 0" not in (read(path / "cgroup.events") or "")
    ):
        time.sleep(0.05)
    e["service_gone"] = not service.exists()
    e["after"] = counters(path)
    e["stop"] = ctl("stop", e["name"]).returncode
    before, after = events(e["before"]), events(e["after"])
    return {
        "slice was new": e["state_before"] == "inactive"
        and e["show"].get("ActiveState") == "active",
        "slice began empty": peak(e["before"]) is not None
        and "populated 0" in (e["before"]["cgroup.events"] or "")
        and all(before.get(k) == 0 for k in EVENTS),
        "every process is gone": e["service_gone"]
        and "populated 0" in (e["after"]["cgroup.events"] or ""),
        "memory.peak was read and is within the limit": 0
        < (peak(e["after"]) or 0)
        <= MEMORY,
        "memory.events max/oom/oom_kill are 0": all(after.get(k) == 0 for k in EVENTS),
        "slice removed": e["stop"] == 0 and not path.exists(),
    }


@dataclass(frozen=True)
class Unit:
    name: str
    command: list
    deadline: float  # RAW seconds since the launch
    runtime: int  # systemd's own limit, a second line
    read_only: list = field(default_factory=list)
    memory: int = MEMORY
    environment: dict = field(default_factory=dict)
    directory: Path = Path("/")


def run_unit(unit: Unit, logs: Path, origin: dict, *, fault=None, sampled=None):
    """One transient service: (checks, evidence). Never returns while it may be alive."""
    service = f"{unit.name}.service"
    slice_path, s = _open_slice(unit.name.replace("-", ""))
    argv = ["systemd-run", "--user", "--wait", f"--slice={slice_path.name}"]
    argv += [f"--unit={unit.name}"]
    settings = {
        "MemoryMax": unit.memory,
        "MemorySwapMax": 0,
        "OOMPolicy": "kill",
        "KillMode": "control-group",
        "TimeoutStopSec": 10,
        "RuntimeMaxSec": unit.runtime,
        "TasksMax": 32,
        "PrivateNetwork": "yes",
        "WorkingDirectory": unit.directory,
        "StandardOutput": f"file:{logs}/{unit.name}.out",
        "StandardError": f"file:{logs}/{unit.name}.err",
    }
    argv += [x for k, v in settings.items() for x in ("-p", f"{k}={v}")]
    argv += [x for p in unit.read_only for x in ("-p", f"ReadOnlyPaths={p}")]
    argv += [x for k, v in unit.environment.items() for x in ("-E", f"{k}={v}")]
    argv += map(str, unit.command)
    e = {"argv": argv}
    cgroup = slice_path / service
    client, caught, live = {"process": None}, None, {}
    limits = {
        "memory.max": str(unit.memory),
        "memory.swap.max": "0",
        "memory.oom.group": "1",
    }
    watch = unit_watch(service, cgroup, unit.deadline, client, origin, fault)
    try:
        # The last look at the clock before the start: a stage out of time never begins.
        e["raw_before_start"] = spent(origin)
        if not before(unit.deadline, e["raw_before_start"]):
            watch.latch("no time left before the start")
        if watch.reason is None:
            client["process"] = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
        process = client["process"]
        while process is not None and process.poll() is None:
            watch.check()
            if sampled is not None:
                sampled(cgroup)
            # The cgroup exists a moment before systemd has written its limits.
            if live != limits and cgroup.exists():
                live = {n: read(cgroup / n) for n in limits}
            time.sleep(0.1)
    except BaseException as error:
        for number in SIGNALS:
            signal.signal(number, signal.SIG_IGN)  # nothing may cut the recovery short
        caught, e["launcher_error"] = error, repr(error)
        watch.latch("launcher error")
        watch.recover()
    process = client["process"]
    if process is not None:
        limit = time.monotonic() + 90
        while process.poll() is None and time.monotonic() < limit:
            watch.check()
            time.sleep(0.1)
        if process.poll() is None:
            watch.latch("systemd-run did not return")
            process.kill()
        process.wait()
        with process.stdout:
            output = process.stdout.read()
        e["systemd_run"] = {"exit": process.returncode, "output": output}
    e["watch"] = watch.finish()
    e["live"] = live
    e["slice"] = s
    checks = _close_slice(slice_path, cgroup, s)
    ctl("reset-failed", service)
    started = e.get("systemd_run", {"exit": None, "output": ""})
    checks |= {
        "service limits were live": live == limits,
        "service exited 0": started["exit"] == 0
        and "Finished with result: success" in started["output"],
        "watch healthy and in time": in_time(e["watch"], unit.deadline),
        "launcher undisturbed": caught is None,
    }
    return checks, e, caught


# -- the launch ------------------------------------------------------------------------


def output_bytes(out: Path) -> int:
    return sum(p.stat().st_size for p in out.rglob("*") if p.is_file())


def run_accepted(out: Path) -> dict:
    """What the run itself must have left behind, before anything verifies it."""
    result = json.loads(read(out / "result.json") or "{}")
    inside = (result.get("resources") or {}).get("cgroup_peak")
    size = output_bytes(out) if out.is_dir() else None
    return {
        "result.json says completed": result.get("status") == "completed",
        "the run read its own cgroup peak": type(inside) is int
        and 0 < inside <= MEMORY,
        "output within the limit": size is not None and 0 < size <= MAX_OUTPUT_BYTES,
    }


def verify_accepted(out: Path, log: Path) -> dict:
    try:
        said = json.loads(read(log) or "{}")
    except ValueError:
        said = {}
    return {
        "verified this result": said.get("verified") is True
        and said.get("result_sha256") == digest(out / "result.json"),
    }


def save(path: Path, document, mode="x") -> None:
    with open(path, mode) as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.write("\n")


def launch(run: Unit, verify: Unit, out: Path, logs: Path, first, after) -> dict:
    """Preflight (`first`), run, verify, `after`; stops at the first condition that fails.

    `logs` must be new: it is the latch that makes this the only start. The total time is
    judged after the last check and once more after the record was written.
    """
    logs.mkdir(parents=True)
    origin = clocks()
    document = {"status": "STOP", "stage": "preflight", "origin": origin, "stages": {}}
    caught = None

    def stage(name, checks, evidence=None) -> bool:
        document["stage"] = name
        document["stages"][name] = {"checks": checks, "evidence": evidence}
        return bool(checks) and all(v is True for v in checks.values())

    try:
        if not stage("preflight", {**first(), "output is new": not out.exists()}):
            raise LaunchStop("preflight")
        out.parent.mkdir(exist_ok=True)
        for unit, accepted in (
            (run, lambda: run_accepted(out)),
            (verify, lambda: verify_accepted(out, logs / f"{verify.name}.out")),
        ):
            checks, evidence, caught = run_unit(unit, logs, origin)
            good = stage(unit.name, checks, evidence)
            if caught is not None:
                raise caught
            if not good or not stage(f"{unit.name} result", accepted()):
                raise LaunchStop(document["stage"])
        files = {
            p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
            for p in sorted(out.iterdir())
        }
        if not stage("after", after(), {"files": files}):
            raise LaunchStop("after")
        end = spent(origin)
        checks = {"everything ended within the budget": before(TOTAL, end)}
        if not stage("budget", checks, {"raw_seconds": end}):
            raise LaunchStop("budget")
        document["status"] = "PASS"
    except BaseException as error:
        document["error"] = repr(error)
        raise
    finally:
        document["raw_seconds"] = spent(origin)
        save(logs / "launch.json", document)
    end = spent(origin)
    if not before(TOTAL, end):  # writing the record itself took too long
        document |= {"status": "STOP", "stage": "record", "raw_seconds": end}
        save(logs / "launch.json", document, "w")
        raise LaunchStop("record")
    return document


def on_mains() -> bool:
    """At least one mains supply is online; a machine that does not say is refused."""
    mains = [p for p in POWER.glob("*") if read(p / "type") == "Mains"]
    return any(read(p / "online") == "1" for p in mains)


def git(root: Path, *argv) -> str | None:
    done = subprocess.run(
        ["git", "-C", str(root), *argv], capture_output=True, text=True, timeout=60
    )
    return done.stdout.strip() if done.returncode == 0 else None


def identities(home: Path, args) -> dict:
    """Checked before the first unit and again at the end."""
    version = subprocess.run(
        [home / "venv/bin/python", "-V"], capture_output=True, text=True, timeout=30
    ).stdout.strip()
    return {
        "this launcher": digest(__file__) == args.launcher_sha256,
        "Python": version == f"Python {PYTHON}",
        "worker": digest(home / "learning/target/release/lisjong-learning")
        == args.worker_sha256,
        "Learning revision": git(home / "learning", "rev-parse", "HEAD")
        == args.learning_revision,
        **{
            f"{name} tree is clean": git(home / name, "status", "--porcelain") == ""
            for name in ("learning", "arena", "lisjong")
        },
    }


def units(args) -> tuple[Unit, Unit, Path]:
    """The exact two commands of a launch."""
    home = args.home
    python = [home / "venv/bin/python", "-B", "-m"]
    worker = home / "learning/target/release/lisjong-learning"
    common = {
        "directory": home / "learning",
        "environment": {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": ":".join(
                str(home / p) for p in ("learning", "lisjong/src", "arena/src")
            ),
        },
    }
    trees = [home / name for name in ("learning", "arena", "lisjong", "venv")]
    if args.command != "rehearse":
        out = home / "out/s2"
        pins = ["--learning-revision", args.learning_revision]
        pins += ["--config-sha256", args.config_sha256]
        first = [*python, "scripts.compare_s2", "run", args.source, args.old]
        first += [args.old / "semantic-bc-19/model.c2.txt", out, "--worker", worker]
        first += ["--worker-sha256", args.worker_sha256, *pins]
        first += ["--old-worker", home / "old-worker/lisjong-learning"]
        second = [*python, "scripts.compare_s2", "verify", out, "--worker", worker]
        second += pins
        inputs = [args.source, args.old, home / "old-worker"]
    else:
        out = home / "rehearsal/out"
        fixture = home / "rehearsal/fixture"
        first = [*python, "scripts.s2_fixture", "rehearse", fixture, out, worker]
        second = [*python, "scripts.s2_fixture", "verify", fixture, out, worker]
        inputs = [fixture]
    name = f"ll25-s2-{args.command}"
    return (
        Unit(
            name,
            first,
            RUN_DEADLINE,
            int(RUN_DEADLINE) + 30,
            [*trees, *inputs],
            **common,
        ),
        Unit(
            f"{name}-verify",
            second,
            VERIFY_DEADLINE,
            int(VERIFY_DEADLINE),
            [*trees, *inputs, out],
            **common,
        ),
        out,
    )


def preflight(args, run: Unit) -> dict:
    checks = {
        **identities(args.home, args),
        "on mains power": on_mains(),
        "Linux": platform.system() == "Linux",
    }
    if args.command != "rehearse":
        # The run's own identity checks, with its exact arguments except the output.
        words = list(map(str, run.command))
        at = words.index("run")
        command = [*words[:at], "check", *words[at + 1 : at + 4], *words[at + 5 :]]
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=run.directory,
            env={**os.environ, **run.environment},
        )
        checks["inputs, config and environment"] = done.returncode == 0
        if done.returncode != 0:
            print(done.stderr.strip()[-2000:], file=sys.stderr)
    return checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run", "rehearse"):
        p = commands.add_parser(name)
        p.add_argument("home", type=Path)
        p.add_argument("--learning-revision", required=True)
        p.add_argument("--worker-sha256", required=True)
        p.add_argument("--launcher-sha256", required=True)
        if name != "rehearse":
            p.add_argument("--config-sha256", required=True)
            p.add_argument("--source", type=Path, required=True)
            p.add_argument("--old", type=Path, required=True)
    args = parser.parse_args(argv)
    args.home = args.home.resolve()
    if args.command != "rehearse":
        args.source, args.old = args.source.resolve(), args.old.resolve()

    def interrupted(number, _frame):
        raise SystemExit(f"launcher received signal {number}")

    for number in SIGNALS:
        signal.signal(number, interrupted)
    run, verify, out = units(args)
    if args.command == "check":
        checks = preflight(args, run)
        checks["not started before"] = not (
            out.exists() or (args.home / "evidence/run").exists()
        )
        print(json.dumps(checks, indent=2))
        return 0 if all(v is True for v in checks.values()) else 1
    logs = args.home / "evidence" / args.command
    try:
        done = launch(
            run,
            verify,
            out,
            logs,
            lambda: preflight(args, run),
            lambda: identities(args.home, args),
        )
    except LaunchStop as error:
        print(f"STOP at {error}; see {logs}/launch.json. No retry.", file=sys.stderr)
        return 1
    peaks = {
        name: peak(stage["evidence"]["slice"]["after"])
        for name, stage in done["stages"].items()
        if name in (run.name, verify.name)
    }
    print(json.dumps({"status": "PASS", "raw_seconds": done["raw_seconds"], **peaks}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
