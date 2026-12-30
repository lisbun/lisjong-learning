"""T1 stage C: the one file that says what is run, and the files shared with Windows.

The launcher and the segments read the same file. Every field has to be there and no
other; the plans in it are checked where they are used. The sizes of the ticket are not
part of it: nobody can run other ones by editing this file.

    WATCH/beats-000001.jsonl   the launcher, once every tick is on its disk
    WATCH/seen-000001.jsonl    the watcher on Windows, every ten seconds
    WATCH/seen-000000.jsonl    the same while no attempt is running

WATCH is a folder of Windows used for this stage alone. Lines are only added.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from scripts import t1c_limits as limits
from scripts import t1c_store as store
from scripts.t1c_retry import Seen

SCHEMA = "lisjong-155-t1c-config-v1"
_FIELDS = {"schema", "part", "asking", "stable", "main", "allocations", "judgement"}
_FIELDS |= {"paths", "pins"}
PATHS = ("root", "work", "logs", "watch", "m0", "stage_b", "bot", "wheel", "ledger")
PATHS += ("learning", "arena")
PINS = ("learning", "arena", "lisjong", "python", "torch")


class ConfigStop(RuntimeError):
    """The file does not say one clear thing."""


@dataclass(frozen=True)
class Config:
    digest: str
    part: str  # asking or stable: a launch never goes from one to the other
    asking: Mapping
    stable: Mapping | None
    main: Mapping | None
    allocations: Mapping[str, str]
    judgement: float  # seconds for the verdict of 20 synthetic blocks
    paths: Mapping[str, Path]
    pins: Mapping[str, str]

    @property
    def stored(self) -> tuple[Path, ...]:
        """All that counts against the space of the stage."""
        return tuple(self.paths[name] for name in ("root", "work", "logs", "watch"))


def load(path: Path) -> Config:
    data = path.read_bytes()
    try:
        value = json.loads(data, object_pairs_hook=store._strict)
    except ValueError as error:
        raise ConfigStop(f"not a config: {error}") from None
    if type(value) is not dict or value.keys() != _FIELDS or value["schema"] != SCHEMA:
        raise ConfigStop("a config with other fields")
    part, main, stable = value["part"], value["main"], value["stable"]
    if part not in limits.LIMITS:
        raise ConfigStop("an unknown part")
    if (stable is None) is not (part == limits.ASKING) or (
        main is not None and stable is None
    ):
        raise ConfigStop("the plans are not those of the part")
    texts = {"paths": PATHS, "pins": PINS}
    for name, wanted in texts.items():
        if type(value[name]) is not dict or value[name].keys() != set(wanted):
            raise ConfigStop(f"other {name}")
        if not all(map(store._text, value[name].values())):
            raise ConfigStop(f"{name}: not a text")
    paths = {name: Path(text) for name, text in value["paths"].items()}
    if not all(p.is_absolute() for p in paths.values()):
        raise ConfigStop("a path is not absolute")
    own = [paths[name].resolve() for name in ("root", "work", "logs", "watch")]
    for one in own:  # nothing is counted twice, or written into another folder
        if any(one != other and one.is_relative_to(other) for other in own):
            raise ConfigStop("one folder is inside another")
    if len(set(own)) != len(own):
        raise ConfigStop("one folder has two uses")
    if not store._amount(value["judgement"]) or not value["judgement"]:
        raise ConfigStop("the time of a judgement was not measured")
    return Config(
        sha256(data).hexdigest(),
        part,
        value["asking"],
        stable,
        main,
        value["allocations"],
        float(value["judgement"]),
        paths,
        value["pins"],
    )


# -- the files of the watch folder -----------------------------------------------------


def beats(watch: Path, attempt: int) -> Path:
    return watch / f"beats-{attempt:06d}.jsonl"


def seen_path(watch: Path, attempt: int) -> Path:
    return watch / f"seen-{attempt:06d}.jsonl"


def add_line(path: Path, value: Mapping) -> None:
    """On the disk when it returns."""
    with open(path, "ab") as handle:
        handle.write(json.dumps(value, sort_keys=True).encode() + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def last_line(path: Path) -> dict | None:
    """The last whole line; the one that is being written does not count yet."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 4096))
            lines = handle.read().split(b"\n")[:-1]
    except FileNotFoundError:
        return None
    return json.loads(lines[-1]) if lines else None


def last_seen(watch: Path, attempt: int) -> Seen | None:
    value = last_line(seen_path(watch, attempt))
    if value is None:
        return None
    found = Seen(**value)
    if not (
        store._whole_number(found.attempt, 0)
        and store._whole_number(found.sequence, 0)
        and store._amount(found.time)
        and store._amount(found.windows_boot)
        and found.attempt == attempt
    ):
        raise ConfigStop("the watcher wrote something else")
    return found
