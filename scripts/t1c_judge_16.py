"""T1 stage C: the one exception for attempt 16, whose sleep the judge could not see.

    (Windows)  t1c_judge_16.py events WATCH     writes WATCH/wake-16.json
    (WSL)      t1c_judge_16.py check CONFIG     what would be recorded; writes nothing
    (WSL)      t1c_judge_16.py record CONFIG    only after the review and its own approval

Run with the scripts of the pinned revision on the path; they stay as they are. Windows
wrote its event 107, the end of the sleep, before it had set its clock right: 66 minutes
looked like four seconds. Two other events name the real moment. If both fit, only the
time of that one 107 is replaced, and `t1c_judge` decides with all of its rules.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from unittest import mock

from scripts import t1c_config as tc
from scripts import t1c_limits as limits
from scripts import t1c_retry as retry
from scripts import t1c_store as store

NUMBER = 16
DIGEST = "a1333cb743131bd77132e3bea2da44fa0a1ef36307c206224a593cefb59f634c"
ASLEEP, AWAKE = ("Microsoft-Windows-Kernel-Power", 42), retry.SLEEPS[retry._POWER, 42]
SLEPT = "Microsoft-Windows-Power-Troubleshooter"  # 1: SleepTime and WakeTime
CLOCK = "Microsoft-Windows-Kernel-General"  # 1: OldTime, NewTime and Reason
BY_HARDWARE = "2"  # "System time synchronized with the hardware clock"
NEAR = 2.0  # seconds between what two events say about the same moment
FILE = "wake-16.json"


@dataclass(frozen=True)
class Wake:
    """What Windows wrote about the sleep, beside the numbers that the judge knows."""

    sleeps: Sequence[tuple[float, float]]  # when it began and ended, as named
    clocks: Sequence[tuple[float, float]]  # set by the hardware clock: from, to


def _moment(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def write_events(watch: Path, days: int = 3) -> None:
    from scripts import t1c_watch as tw  # of Windows

    def ask(provider: str, *names: str) -> list[dict[str, str]]:
        since = f"StartTime=(Get-Date).AddDays(-{days})"
        found = tw._ask(f"LogName='System'; ProviderName='{provider}'; Id=1; {since}")
        rows = []
        for one in found:
            data = {d.get("Name"): d.text for d in one.iter(f"{tw._NAMESPACE}Data")}
            rows.append({name: data[name] for name in names})
        return rows

    value = {
        "sleeps": ask(SLEPT, "SleepTime", "WakeTime"),
        "clocks": ask(CLOCK, "OldTime", "NewTime", "Reason"),
    }
    with open(watch / FILE, "x", encoding="utf-8") as handle:
        json.dump(value, handle)


def read_events(watch: Path) -> Wake:
    value = json.loads((watch / FILE).read_text("utf-8"))
    return Wake(
        [(_moment(s["SleepTime"]), _moment(s["WakeTime"])) for s in value["sleeps"]],
        [
            (_moment(c["OldTime"]), _moment(c["NewTime"]))
            for c in value["clocks"]
            if c["Reason"] == BY_HARDWARE
        ],
    )


def corrected(found: retry.Evidence, wake: Wake) -> retry.Evidence:
    """The same evidence, but for the time of the 107 that ended this one sleep."""
    if found.stop is None or found.stop.jump is None:
        raise retry.NoRetry("not a jump of the clock")
    before, after = found.stop.jump
    near = [
        (enter, leave)
        for enter, leave in wake.sleeps
        if abs(enter - before) <= NEAR and abs(leave - after) <= NEAR
    ]
    if len(near) != 1:
        raise retry.NoRetry("Windows does not name one sleep for the jump")
    [(enter, leave)] = near
    began = [
        e for e in found.events if e.kind == ASLEEP and abs(e.time - enter) <= NEAR
    ]
    # Before the clock was right: soon after 42, and long before the real end.
    early = [
        e for e in found.events if e.kind == AWAKE and enter <= e.time < leave - NEAR
    ]
    if len(began) != 1 or len(early) != 1 or early[0].time < began[0].time:
        raise retry.NoRetry("not one event 42 and one 107 with a clock not yet right")
    set_right = [
        (old, new)
        for old, new in wake.clocks
        if abs(old - early[0].time) <= NEAR and abs(new - leave) <= NEAR
    ]
    if len(set_right) != 1:
        raise retry.NoRetry("the clock was not set right from that 107 to the end")
    events = [replace(e, time=leave) if e is early[0] else e for e in found.events]
    return replace(found, events=events)


def judge(config: tc.Config, *, record: bool) -> limits.Judged:
    from scripts import t1c_judge as tj  # not for Windows

    one = store.journal(config.paths["root"])[-1]
    if (one.number, one.digest) != (NUMBER, DIGEST):
        raise retry.NoRetry("this exception is for attempt 16 alone")
    wake, plain = read_events(config.paths["watch"]), tj.evidence
    written = limits.judge if record else (lambda _root, _record: None)
    with (
        mock.patch.object(tj, "evidence", lambda *a: corrected(plain(*a), wake)),
        mock.patch.object(limits, "judge", written),
    ):
        return tj.judge(config)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("events", "check", "record"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    if args.command == "events":
        write_events(args.path)
        return 0
    try:
        found = judge(tc.load(args.path), record=args.command == "record")
    except (retry.NoRetry, store.Broken, OSError) as error:
        print(f"STOP: no retry: {error}", file=sys.stderr)
        return 1
    said = {"cause": found.cause, "used_seconds": found.used_seconds}
    print(json.dumps({**said, "recorded": args.command == "record"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
