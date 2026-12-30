"""T1 stage C: did the last stop come from outside? Writes the record if it did.

    python -B -m scripts.t1c_judge CONFIG

Under WSL, after `t1c_watch events` wrote what Windows logged. The rules are those of
`t1c_retry`; this only collects the facts. Without the record nothing starts again.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from scripts import s2_launch as sl
from scripts import t1c_config as tc
from scripts import t1c_limits as limits
from scripts import t1c_plan as plan
from scripts import t1c_retry as retry
from scripts import t1c_store as store

_FAILED = (OSError, subprocess.SubprocessError)
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def left_running() -> int | None:
    """Scopes of the stage and services of the teachers. None: systemd did not say."""
    options = ("--all", "--plain", "--no-legend")
    try:
        done = sl.ctl("list-units", *options, "lisjong-t1c-*", "lisjong-teacher-*")
    except _FAILED:
        return None
    return len(done.stdout.split("\n")) - 1 if done.returncode == 0 else None


def evidence(config: tc.Config, one: store.Attempt) -> retry.Evidence:
    root, watch = config.paths["root"], config.paths["watch"]
    ended, started = limits.read_end(root, one), limits.read_start(root, one)
    log = json.loads((watch / "events.json").read_text("utf-8"))
    if log["since"] > one.started or (ended and log["until"] < ended.time):
        raise retry.NoRetry("the events do not cover the attempt; write them again")
    path = tc.seen_path(watch, one.number)
    lines = path.read_bytes().split(b"\n")[:-1] if path.exists() else []
    return retry.Evidence(
        attempt=one.number,
        started=one.started,
        ubuntu_boot=(one.boot, BOOT_ID.read_text().strip()),
        windows_boot=started.windows_boot,
        stop=ended
        and retry.Stop(ended.time, ended.reasons, ended.before_a_step, ended.jump),
        ticks=store.ticks(one.folder(root)),
        seen=[retry.Seen(**json.loads(line)) for line in lines],
        events=[
            retry.WindowsEvent(**{**e, "kind": tuple(e["kind"])}) for e in log["events"]
        ],
        left_running=left_running(),
    )


def judge(config: tc.Config) -> limits.Judged:
    root = config.paths["root"]
    *before, one = store.journal(root)
    prepared = limits.read_start(root, one).prepared_seconds
    mine = limits.part(one.segment)
    used = sum(limits.spent(root, a) for a in before if limits.part(a.segment) == mine)
    last_day = limits._last_day((*before, one))
    # A confirmed segment does not run again: its stop costs no retry.
    confirmed = limits._confirmed_by(root, one.segment) == one
    found = evidence(config, one)
    cause, _ = retry.may_retry(
        found,
        retry.Budget(
            total_seconds=limits.LIMITS[mine],
            segment_seconds=plan.SEGMENT_SECONDS - prepared,
            stored_bytes=limits.STORED_BYTES,
            deadline=float("inf") if last_day is None else last_day,
        ),
        retried=0 if confirmed else store.retries((*before, one)),
        used_before=used + prepared,
        stored=sum(sl.output_bytes(p) for p in config.stored if p.exists()),
        now=time.time(),
    )
    seconds = retry.used_seconds(found)
    if ended := limits.read_end(root, one):
        seconds = max(seconds, limits._took(one, ended))  # by its other clock
    record = limits.Judged(one.number, one.digest, cause.value, seconds)
    limits.judge(root, record)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    config = tc.load(parser.parse_args(argv).config)
    try:
        record = judge(config)
    except (retry.NoRetry, store.Broken, OSError) as error:
        print(f"STOP: no retry: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"cause": record.cause, "used_seconds": record.used_seconds}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
