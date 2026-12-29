"""T1 stage C: what counts as done, also after the power went (ticket v3, section 8).

    ROOT/journal/000001.json         one record for every attempt, chained
    ROOT/SEGMENT/confirmed.json      the segment is over
    ROOT/SEGMENT/attempt-000001/     results/KEY   receipts/KEY   ticks

Every record is written under a waiting name, synced, given its real name without
replacing anything, and the folder is synced. A result counts when its receipt is there;
a segment when `confirmed.json` is. What a crash left is read by `inspect`: either it is
clear what was finished, or `Broken` ends the stage. Nothing is repaired or deleted.
"""

import json
import os
import re
import secrets
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

WAITING = ".waiting"
_KEY = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_NUMBER = re.compile(r"(\d{6})\.json")
Canonical = Callable[[bytes], bytes]
"""The part of a result that has to come out the same again: no run number, time or size
of the memory. It raises ValueError when the bytes are not a whole result."""


class Broken(RuntimeError):
    """It cannot be told what was finished, or two attempts disagree. No retry."""


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _sync_folder(folder: Path) -> None:
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _reached(_point: str) -> None:
    """The tests stop the process here."""


def commit(path: Path, data: bytes) -> None:
    """`data` is on the disk under its real name when this returns."""
    # What a crash left keeps its own name and is never in the way.
    waiting = path.with_name(f"{path.name}.{secrets.token_hex(8)}{WAITING}")
    with open(waiting, "xb") as handle:
        _reached("opened")
        handle.write(data)
        handle.flush()
        _reached("written")
        os.fsync(handle.fileno())
    _reached("synced")
    os.link(waiting, path)  # unlike a rename, this refuses a name that is taken
    _reached("named")
    os.unlink(waiting)
    _sync_folder(path.parent)
    _reached("kept")


def _folder(path: Path) -> None:
    path.mkdir()
    _sync_folder(path.parent)


def _strict(pairs):
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a name twice")
    return found


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def _load(path: Path) -> tuple[dict, str]:
    try:
        data = path.read_bytes()
        value = json.loads(data, object_pairs_hook=_strict)
    except (OSError, ValueError) as error:
        raise Broken(f"{path.name}: {type(error).__name__}") from None
    if type(value) is not dict:
        raise Broken(f"{path.name}: not a record")
    return value, digest(data)


def _whole_number(value, least: int) -> bool:
    return type(value) is int and value >= least  # not True, not 1.0


def _amount(value) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _text(value) -> bool:
    return type(value) is str and bool(value)


def _names(folder: Path) -> list[str]:
    """The real names. What still waits for its name was never finished."""
    try:
        found = sorted(entry.name for entry in os.scandir(folder))
    except OSError as error:
        raise Broken(f"{folder.name}: {type(error).__name__}") from None
    return [name for name in found if not name.endswith(WAITING)]


# -- attempts --------------------------------------------------------------------------

_ATTEMPT = {"number", "previous", "segment", "first", "inputs", "plan"}
_ATTEMPT |= {"used_seconds", "stored_bytes", "started", "boot"}


@dataclass(frozen=True)
class Attempt:
    number: int
    previous: str | None  # digest of the record before this one
    segment: str
    first: bool  # false for a retry
    inputs: str  # digest of inputs, versions and models
    plan: str  # digest of the seeds and who sits where
    used_seconds: float  # before this attempt
    stored_bytes: int
    started: float
    boot: str
    digest: str = ""

    def folder(self, root: Path) -> Path:
        return root / self.segment / f"attempt-{self.number:06d}"


def _attempt(value: dict, own: str = "") -> Attempt:
    """The one place where a record becomes an attempt. JSON's 1 is not true here."""
    if value.keys() != _ATTEMPT:
        raise Broken("an attempt with other fields")
    one = Attempt(**value, digest=own)
    if not (
        _whole_number(one.number, 1)
        and (one.previous is None or _text(one.previous))
        and _text(one.segment)
        and _KEY.fullmatch(one.segment)
        and type(one.first) is bool
        and all(map(_text, (one.inputs, one.plan, one.boot)))
        and _amount(one.used_seconds)
        and _whole_number(one.stored_bytes, 0)
        and _amount(one.started)
    ):
        raise Broken("an attempt with a value of another kind")
    return one


def journal(root: Path) -> tuple[Attempt, ...]:
    """Every attempt so far, in order and without a gap."""
    found: list[Attempt] = []
    for name in _names(root / "journal"):
        if not (match := _NUMBER.fullmatch(name)):
            raise Broken("an unknown file in the journal")
        value, own = _load(root / "journal" / name)
        one = _attempt(value, own)
        before = found[-1] if found else None
        if one.number != int(match[1]) or one.number != len(found) + 1:
            raise Broken("the attempts are not numbered one after the other")
        if one.previous != (before and before.digest):
            raise Broken("an attempt does not follow the one before it")
        same = [a for a in found if a.segment == one.segment]
        if one.first is not (not same):
            raise Broken("a retry without a first attempt, or a second first one")
        if same and (one.inputs, one.plan) != (same[0].inputs, same[0].plan):
            raise Broken("a retry with other inputs")
        if before and (
            one.used_seconds < before.used_seconds
            or one.stored_bytes < before.stored_bytes
        ):
            raise Broken("used time or space was given back")
        found.append(one)
    return tuple(found)


def retries(attempts: Iterable[Attempt]) -> int:
    """Counted from the segments, not from what the records say about themselves."""
    segments = [one.segment for one in attempts]
    return len(segments) - len(set(segments))


def begin(root: Path, segment: str, **given) -> Attempt:
    """Record a new attempt. Only after this returns may a process of it start.

    It costs a retry from this moment, whatever happens next.
    """
    if not _KEY.fullmatch(segment) or segment == "journal":
        raise ValueError("a segment needs a plain name")
    if (root / segment / "confirmed.json").exists():
        raise Broken("a confirmed segment is never run again")
    before = journal(root)
    one = Attempt(
        number=len(before) + 1,
        previous=before[-1].digest if before else None,
        segment=segment,
        first=all(a.segment != segment for a in before),
        **given,
    )
    value = {name: getattr(one, name) for name in _ATTEMPT}
    _attempt(value)  # refuse it before it is part of the journal
    commit(root / "journal" / f"{one.number:06d}.json", _encode(value))
    again = journal(root)
    if again[:-1] != before or {n: getattr(again[-1], n) for n in _ATTEMPT} != value:
        raise Broken("the attempt did not come back as it was written")
    folder = again[-1].folder(root)
    if not folder.parent.exists():  # a first attempt may have stopped before this
        _folder(folder.parent)
    _folder(folder)
    _folder(folder / "results")
    _folder(folder / "receipts")
    return again[-1]


# -- results ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Found:
    """What one attempt left behind: key -> digest of the canonical form."""

    counted: Mapping[str, str]
    unreceipted: Mapping[str, str]
    """Named but without a receipt. Used to compare, never as a result."""

    def every(self) -> dict[str, str]:
        return {**self.counted, **self.unreceipted}


def save(folder: Path, key: str, data: bytes, canonical: Canonical) -> str:
    if not _KEY.fullmatch(key):
        raise ValueError("a key needs a plain name")
    own = digest(canonical(data))
    commit(folder / "results" / key, data)
    receipt = {"key": key, "size": len(data), "raw": digest(data), "canonical": own}
    commit(folder / "receipts" / key, _encode(receipt))
    return own


def inspect(folder: Path, canonical: Canonical, expected: Collection[str]) -> Found:
    """What is there, and at least as much as the last tick had counted."""
    counted = max((tick.counted for tick in ticks(folder)), default=0)
    if not folder.exists():  # stopped right after its record was written
        return Found({}, {})
    present = set(_names(folder))
    if not present <= {"results", "receipts", "ticks"}:
        raise Broken("an unknown file next to the results")
    results = set(_names(folder / "results")) if "results" in present else set()
    receipts = set(_names(folder / "receipts")) if "receipts" in present else set()
    if not results <= set(expected):
        raise Broken("a result that nobody asked for")
    if receipts - results:
        raise Broken("a receipt without its result")
    found: tuple[dict, dict] = ({}, {})
    for key in sorted(results):
        try:
            data = (folder / "results" / key).read_bytes()
            own = digest(canonical(data))
        except (OSError, ValueError) as error:
            raise Broken(f"a result cannot be read: {type(error).__name__}") from None
        if key in receipts:
            said = {"key": key, "size": len(data), "raw": digest(data)}
            receipt = _encode({**said, "canonical": own})
            if _load(folder / "receipts" / key)[1] != digest(receipt):
                raise Broken("a result differs from its receipt")
        found[key not in receipts][key] = own
    if len(found[0]) < counted:
        raise Broken("results were lost")
    return Found(*found)


def union(earlier: Iterable[Found]) -> dict[str, str]:
    """Everything that any earlier attempt of the segment finished."""
    known: dict[str, str] = {}
    for one in earlier:
        for key, own in one.every().items():
            if known.setdefault(key, own) != own:
                raise Broken("two attempts disagree")
    return known


def finished_before(
    root: Path, one: Attempt, canonical: Canonical, expected: Collection[str]
) -> dict[str, str]:
    """What `one` has to repeat. Read from every earlier attempt of its segment."""
    return union(
        inspect(a.folder(root), canonical, expected)
        for a in journal(root)
        if a.segment == one.segment and a.number < one.number
    )


def require_known(known: Mapping[str, str], key: str, own: str) -> None:
    """Right after `save` in a retry."""
    if known.get(key, own) != own:
        raise Broken("the retry differs from an earlier attempt")


# -- the segment -----------------------------------------------------------------------

_CONFIRMED = {"segment", "attempt", "attempt_digest", "results", "compared"}


def _whole(root: Path, one: Attempt, canonical: Canonical, expected) -> Found:
    found = inspect(one.folder(root), canonical, expected)
    if found.counted.keys() != set(expected):
        raise Broken("the segment is not complete")
    return found


def confirm(
    root: Path,
    one: Attempt,
    canonical: Canonical,
    expected: Collection[str],
) -> dict[str, str]:
    """Read everything again, and end the segment with one record."""
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("a segment needs its keys, each once")
    attempts = journal(root)
    if attempts[-1:] != (one,):
        raise Broken("not the last attempt")
    results = dict(_whole(root, one, canonical, expected).counted)
    known = finished_before(root, one, canonical, expected)
    for key, own in known.items():
        if results.get(key) != own:
            raise Broken("the retry differs from an earlier attempt")
    value = {
        "segment": one.segment,
        "attempt": one.number,
        "attempt_digest": one.digest,
        "results": results,
        "compared": len(known),
    }
    commit(root / one.segment / "confirmed.json", _encode(value))
    return results


def confirmed(
    root: Path, segment: str, canonical: Canonical, expected: Collection[str]
) -> dict[str, str] | None:
    """The results of a segment that is over, or None. The record alone is no proof."""
    path = root / segment / "confirmed.json"
    if not path.exists():
        return None
    value, _ = _load(path)
    mine = [a for a in journal(root) if a.segment == segment]
    if value.keys() != _CONFIRMED or value["segment"] != segment or not mine:
        raise Broken("a confirmation with other fields")
    if not _whole_number(value["attempt"], 1):
        raise Broken("a confirmation with a value of another kind")
    if (value["attempt"], value["attempt_digest"]) != (
        mine[-1].number,
        mine[-1].digest,
    ):
        raise Broken("the confirmation names another attempt")
    if value["results"] != _whole(root, mine[-1], canonical, expected).counted:
        raise Broken("the results differ from the confirmation")
    known = finished_before(root, mine[-1], canonical, expected)
    if not _whole_number(value["compared"], 0) or value["compared"] != len(known):
        raise Broken("the confirmation compared something else")
    if any(value["results"][key] != own for key, own in known.items()):
        raise Broken("the results differ from an earlier attempt")
    return value["results"]


# -- ticks -----------------------------------------------------------------------------

_TICK = {"sequence", "previous", "time", "elapsed", "counted", "last", "healthy"}


@dataclass(frozen=True)
class Tick:
    sequence: int
    time: float
    elapsed: float
    counted: int  # results with a receipt
    last: str | None  # canonical digest of the last one
    healthy: bool  # every process runs and every limit holds


def _tick(value: dict) -> Tick:
    one = Tick(**value)
    if not (
        _whole_number(one.sequence, 1)
        and _amount(one.time)
        and _amount(one.elapsed)
        and _whole_number(one.counted, 0)
        and (one.last is None or _text(one.last))
        and (one.last is None) is (one.counted == 0)
        and type(one.healthy) is bool
    ):
        raise Broken("a tick with a value of another kind")
    return one


class Ticks:
    """One synced line every ten seconds."""

    def __init__(self, folder: Path) -> None:
        self._handle = open(folder / "ticks", "xb")
        _sync_folder(folder)
        self._previous, self._sequence = None, 0

    def add(self, **given) -> Tick:
        self._sequence += 1
        one = _tick({"sequence": self._sequence, **given})
        line = _encode({**one.__dict__, "previous": self._previous})
        self._handle.write(line + b"\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._previous = digest(line)
        return one

    def close(self) -> None:
        self._handle.close()


def ticks(folder: Path) -> tuple[Tick, ...]:
    """Only an unfinished last line may be missing its end: it was never synced."""
    path = folder / "ticks"
    if not path.exists():
        return ()
    *lines, _unfinished = path.read_bytes().split(b"\n")
    found, previous = [], None
    for number, line in enumerate(lines, 1):
        try:
            value = json.loads(line, object_pairs_hook=_strict)
        except ValueError:
            raise Broken("a tick cannot be read") from None
        if type(value) is not dict or value.keys() != _TICK:
            raise Broken("a tick with other fields")
        if value.pop("previous") != previous or value["sequence"] != number:
            raise Broken("the ticks do not follow each other")
        one = _tick(value)
        if found and (
            one.elapsed < found[-1].elapsed or one.counted < found[-1].counted
        ):
            raise Broken("the ticks go backwards")
        found.append(one)
        previous = digest(line)
    return tuple(found)
