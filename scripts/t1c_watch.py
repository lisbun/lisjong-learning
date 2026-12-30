"""T1 stage C: the watcher on Windows, and what the Windows log says about a stop.

    python -B -m scripts.t1c_watch watch WATCH            until Ctrl+C
    python -B -m scripts.t1c_watch events WATCH [--days N]    writes WATCH/events.json

Python of Windows, standard library only. `watch` reads the ticks that the launcher tells
and writes a line every ten seconds, news or not. While it runs it asks Windows not to
fall asleep by itself; the settings stay as they are. `events` is for `t1c_judge`.
"""

import argparse
import ctypes
import json
import struct
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

from scripts import t1c_config as tc
from scripts import t1c_retry as retry

EVERY = 10.0
_NAMESPACE = "{http://schemas.microsoft.com/win/2004/08/events/event}"
_STAY_AWAKE = 0x80000000 | 0x00000001  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
_ASK = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()
'<Events>'
Get-WinEvent -FilterHashtable @{%s} %s | ForEach-Object { $_.ToXml() }
'</Events>'
"""


def _ask(which: str, more: str = "") -> ElementTree.Element:
    done = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", _ASK % (which, more)],
        capture_output=True,
        check=True,
        timeout=300,
    )
    return ElementTree.fromstring(done.stdout.decode("utf-8"))


def _named_moment(binary: str) -> float:
    """6008 names it twice as a SYSTEMTIME: local, and then in UTC."""
    year, month, _, day, hour, minute, second, milli = struct.unpack_from(
        "<8H", bytes.fromhex(binary), 16
    )
    moment = datetime(year, month, day, hour, minute, second, milli * 1000, UTC)
    return moment.timestamp()


def event(element: ElementTree.Element) -> retry.WindowsEvent:
    system = element.find(f"{_NAMESPACE}System")
    kind = (
        system.find(f"{_NAMESPACE}Provider").get("Name"),
        int(system.find(f"{_NAMESPACE}EventID").text),
    )
    written = system.find(f"{_NAMESPACE}TimeCreated").get("SystemTime")
    more = {}
    if kind == retry.POWER_SOURCE:
        [value] = [
            data.text
            for data in element.iter(f"{_NAMESPACE}Data")
            if data.get("Name") == "AcOnline"
        ]
        more["on_mains"] = {"true": True, "false": False}[value]
    if kind == retry.UNEXPECTED:
        more["went_down"] = _named_moment(element.find(f".//{_NAMESPACE}Binary").text)
    return retry.WindowsEvent(kind, datetime.fromisoformat(written).timestamp(), **more)


def last_boot() -> float:
    provider, number = retry.BOOT
    which = f"LogName='System'; ProviderName='{provider}'; Id={number}"
    [found] = _ask(which, "-MaxEvents 1")
    return event(found).time


def write_events(watch: Path, days: float) -> int:
    until = datetime.now(UTC)
    since = until - timedelta(days=days)
    start = f"[datetime]::Parse('{since:%Y-%m-%dT%H:%M:%SZ}')"
    found = [event(e) for e in _ask(f"LogName='System'; StartTime={start}")]
    value = {
        "since": since.timestamp() + 1,
        "until": until.timestamp(),
        "events": [asdict(e) for e in found],
    }
    (watch / "events.json").write_text(json.dumps(value), "utf-8")
    return len(found)


def look(watch: Path, boot: float, before: retry.Seen | None) -> retry.Seen:
    """One line about the newest attempt: the last tick of it that can be read."""
    numbers = [int(path.stem[6:]) for path in watch.glob("beats-*.jsonl")]
    attempt = max(numbers, default=0)
    known = before.sequence if before and before.attempt == attempt else 0
    with suppress(OSError, ValueError):  # being written; the next look will see it
        beat = tc.last_line(tc.beats(watch, attempt)) or {"sequence": 0}
        known = max(known, beat["sequence"])
    seen = retry.Seen(attempt, boot, time.time(), known)
    tc.add_line(tc.seen_path(watch, attempt), asdict(seen))
    return seen


def run(watch: Path) -> None:
    boot, seen = last_boot(), None
    ctypes.windll.kernel32.SetThreadExecutionState(_STAY_AWAKE)
    while True:
        seen = look(watch, boot, seen)
        print(f"\rattempt {seen.attempt}, tick {seen.sequence}  ", end="", flush=True)
        time.sleep(EVERY - time.time() % EVERY)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("watch", "events"))
    parser.add_argument("watch", type=Path)
    parser.add_argument("--days", type=float, default=2.0)
    args = parser.parse_args(argv)
    if args.command == "events":
        print(write_events(args.watch, args.days), "events")
        return 0
    args.watch.mkdir(parents=True, exist_ok=True)
    try:
        run(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
