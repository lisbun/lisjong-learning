"""T1 stage C: ask the teacher about the saved seats, compare two models, learn again.

    record of a seat -> ask -> answers (bytes) -> read_answers
    record + log + answers -> joined: played = asked = what can be learned from
    joined -> compare (which model agrees more often)   joined -> lesson (bytes)
    data of stage B + the lessons of the rounds -> Data -> relearn -> two models

Every reader checks again what the writer had checked. No share, score or agreement is
printed here. Saving and the order of the steps are the caller's (`t1c_store`).
"""

import json
from array import array
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

import torch
from lisjong.action_vocabulary import decode_action, encode_action
from lisjong.policy_contract import DecisionContext
from lisjong_arena.miai_teacher.log_answers import SeatAnswers, SeatCheck, ask_seat
from lisjong_arena.miai_teacher.own_seat import OwnSeatRecord, teacher_script
from lisjong_arena.riichilab_source_pilot.materialization import action_family

from adapters import miai_inputs as inputs
from scripts import t1b_data as td
from scripts import t1b_fit as fit
from scripts import t1b_scope as ts
from scripts import t1c_policy as tp
from scripts.t1c_plan import EPOCHS, Key

SCOPE = ts.Scope(("discard", "chi", "pon", "reach"), ())  # what stage B kept
WIDTHS = {"turn": 1024, "response": 256}
INIT = 0
TWICE_SALT = "lisjong-155-t1c-asked-twice"
ANSWERS_SCHEMA = "lisjong-155-t1c-answers-v1"
LESSON_SCHEMA = "lisjong-155-t1c-lesson-v1"


class TeachStop(RuntimeError):
    """The games, the answers and the data do not fit together."""


def _encoded(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False).encode("ascii")


# -- the teacher -----------------------------------------------------------------------


def _answers(found: SeatAnswers, game: str, teacher: str) -> bytes:
    value = {
        "answers": found.to_document(game_id=game, teacher=teacher),
        "lines": [list(pair) for pair in found.transcript],
        "schema": ANSWERS_SCHEMA,
    }
    return _encoded(value)


def ask(
    record: OwnSeatRecord,
    bot,
    *,
    game: str,
    teacher: str,
    start_seconds: float,
    reply_seconds: float,
    check: Callable[[], None],
) -> bytes:
    """The whole seat, by a running teacher. It must also end as it should."""
    seconds = {"start_seconds": start_seconds, "reply_seconds": reply_seconds}
    found = ask_seat(teacher_script(record), bot, **seconds, check=check)
    bot.finish()
    data = _answers(found, game, teacher)
    read_answers(data, record, game=game, teacher=teacher)
    return data


def read_answers(
    data: bytes, record: OwnSeatRecord, *, game: str, teacher: str
) -> SeatAnswers:
    """Judge the raw replies again, beside the record. The saved answers must return."""
    script = teacher_script(record)
    try:
        lines = json.loads(data)["lines"]
        checked = SeatCheck(script.seat, supplies=script.supplies)
        for step, (text, raw) in zip(script.steps, lines, strict=True):
            if text != step.line.text:
                raise TeachStop("the teacher was asked about another line")
            checked.take(step, raw.encode("utf-8"))
        found = SeatAnswers(
            script.seat,
            tuple(checked.answers),
            tuple(sorted(checked.optional.items())),
            tuple((text, raw) for text, raw in lines),
        )
        again = _answers(found, game, teacher)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise TeachStop(f"not the answers of a seat: {type(error).__name__}") from error
    if again != data:
        raise TeachStop("the answers do not follow from the replies")
    return found


def asked_twice(seats: Iterable[tuple[int, int, int, int]], count: int) -> list:
    """The seats (round, seed, placement, seat) to ask again, known before any game.

    The second asking is saved like the first and has to be the same bytes. It is in
    none of the sets below.
    """
    seats = list(seats)
    if len(set(seats)) != len(seats) or not 0 < count <= len(seats):
        raise TeachStop("not that many different seats")
    order = [
        (sha256(json.dumps([TWICE_SALT, *s]).encode()).hexdigest(), s) for s in seats
    ]
    return [s for _, s in sorted(order)[:count]]


# -- played, asked, learnable ----------------------------------------------------------


@dataclass(frozen=True)
class Taught:
    """One decision of a network, with what the teacher said about it."""

    key: Key
    decision: DecisionContext
    read: tp.Read
    played: int  # by the network in the game
    teacher: int
    shares: Mapping[int, float]  # what the teacher gave to every id


def joined(
    where: tuple[int, int, int],
    record: OwnSeatRecord,
    log: tp.SavedLog,
    answers: SeatAnswers,
) -> tuple[list[Key], list[Key], list[Taught]]:
    """(played, asked, candidates) of one seat, each found in its own way.

    `where` is (round, seed, placement). What was played comes from the log, what was
    asked from the answers and the rule of stage B, and a candidate needs both and the
    same inputs again. `t1c_plan.front_half` compares the three.
    """
    if len(log.decisions) != len(record.decisions):
        raise TeachStop("the log and the record have different decisions")
    reader = tp.Reader(tp.Wall.LIVE)

    def key(own, head: str) -> Key:
        return Key(*where, record.seat, own.round_ordinal, own.line, head)

    by_line = {own.line: own for own in record.decisions}
    played = {
        own.line: (key(own, item["head"]), item)
        for own, item in zip(record.decisions, log.decisions, strict=True)
        if "head" in item
    }
    asked, candidates = [], []
    for answer in answers.answers:
        own = by_line[answer.line]
        shares = dict(answer.probabilities)
        if tuple(shares) != own.decision.legal_actions:
            raise TeachStop("an answer about other actions")
        head = SCOPE.head(map(action_family, shares))
        if head is None:
            continue
        asked.append(key(own, head))
        if answer.line not in played:
            continue  # counted: it is missing among what was played
        read = reader.read(own.decision)
        item = played[answer.line][1]
        if read is None or read.removed:
            raise TeachStop("a call without a discard, with the rules of stage A")
        if (read.sha256, list(read.inputs.ids)) != (item["input_sha256"], item["ids"]):
            raise TeachStop("other inputs than in the game")
        candidates.append(
            Taught(
                key(own, read.inputs.head),
                own.decision,
                read,
                item["chosen"],
                encode_action(answer.chosen),
                {encode_action(a): share for a, share in shares.items()},
            )
        )
    return [k for k, _ in played.values()], asked, candidates


# -- two models on the same decisions --------------------------------------------------


def _agrees(item: Taught, number: int) -> bool:
    one, other = _action(item, number), _action(item, item.teacher)
    return td.same_move(one) == td.same_move(other)


def _action(item: Taught, number: int):
    return decode_action(number, item.decision.input.self_seat)


def compared(
    items: Iterable[Taught], new: tp.Models, old: tp.Models
) -> list[tuple[Key, bool, bool, str]]:
    """(decision, the new model agrees, the old one does, family of the teacher's move).

    The new model is the one that played: it has to choose the same again.
    """
    out = []
    for item in items:
        chosen = new.choose(item.read.inputs)
        if chosen != item.played:
            raise TeachStop("the model that played chooses another action now")
        before = old.choose(item.read.inputs)
        family = action_family(_action(item, item.teacher))
        out.append((item.key, _agrees(item, chosen), _agrees(item, before), family))
    return out


def by_family(rows: Sequence[tuple[Key, bool, bool, str]]) -> dict[str, dict[str, int]]:
    """For the report only: agreements, and what became better or worse."""
    names = ("decisions", "new", "old", "better", "worse")
    out: dict[str, dict[str, int]] = {}
    for _, new, old, family in rows:
        counts = out.setdefault(family, dict.fromkeys(names, 0))
        found = (1, new, old, new and not old, old and not new)
        for name, value in zip(names, found, strict=True):
            counts[name] += value
    return dict(sorted(out.items()))


# -- lessons and data ------------------------------------------------------------------


def lesson(items: Sequence[Taught], number: int) -> bytes:
    """What one seat adds to the data: the keys, then the columns of stage B.

    `number` stands where the table of a log stood; training does not read it.
    """
    keys: dict[str, list] = {head: [] for head in tp.HEADS}
    for item in items:
        if item.read.inputs.head != item.key.head:
            raise TeachStop("a decision of another network")
        keys[item.key.head].append(list(item.key))
    columns = td.flat(((item, item.read.inputs) for item in items), number)
    parts = [columns.get(h, {}).get(f, b"") for h in tp.HEADS for f in fit.FILES]
    head = {
        "keys": keys,
        "schema": LESSON_SCHEMA,
        "sizes": list(map(len, parts)),
        "versions": [tp.INPUT_VERSION, tp.ACTION_VOCABULARY_VERSION],
    }
    return _encoded(head) + b"\n" + b"".join(parts)


@dataclass(frozen=True)
class Lesson:
    keys: Mapping[str, tuple[Key, ...]]
    columns: Mapping[str, Mapping[str, bytes]]


def read_lesson(data: bytes) -> Lesson:
    try:
        line, body = data.split(b"\n", 1)
        head = json.loads(line)
        if set(head) != {"keys", "schema", "sizes", "versions"}:
            raise ValueError("other fields")
        if (head["schema"], head["versions"]) != (
            LESSON_SCHEMA,
            [tp.INPUT_VERSION, tp.ACTION_VOCABULARY_VERSION],
        ):
            raise ValueError("another version")
        if _encoded(head) != line or sum(head["sizes"]) != len(body):
            raise ValueError("not whole")
        keys = {h: tuple(Key(*k) for k in head["keys"][h]) for h in tp.HEADS}
        columns: dict[str, dict[str, bytes]] = {h: {} for h in tp.HEADS}
        at = 0
        names = [(h, f) for h in tp.HEADS for f in fit.FILES]
        for (h, f), size in zip(names, head["sizes"], strict=True):
            columns[h][f] = body[at : at + size]
            at += size
        for h in tp.HEADS:
            _require_columns(columns[h], h, len(keys[h]))
            if any(k.head != h for k in keys[h]):
                raise ValueError("a decision of another network")
    except (KeyError, TypeError, ValueError) as error:
        raise TeachStop(f"not a lesson: {error}") from None
    return Lesson(keys, columns)


def _require_columns(columns: Mapping[str, bytes], head: str, decisions: int) -> None:
    counts = array("q", columns["count"])
    rows = sum(counts)
    expected = {
        "shared": 4 * decisions * inputs.SHARED,
        "rows": 4 * rows * inputs.COLUMNS[head],
        "target": 8 * rows,
        "count": 8 * decisions,
        "table": 8 * decisions,
    }
    if (
        any(n < 2 for n in counts)
        or {k: len(v) for k, v in columns.items()} != expected
    ):
        raise ValueError("the columns do not fit together")


@dataclass(frozen=True)
class Data:
    """All decisions that the models learn from, as the files that `fit.Head` maps."""

    folder: Path
    files: Mapping[str, str]  # name -> SHA-256
    keys: frozenset[Key]  # without those of stage B, which have none

    @property
    def digest(self) -> str:
        """The files and the keys. A folder name is no part of it."""
        value = [sorted(self.files.items()), sorted(map(list, self.keys))]
        return sha256(_encoded(value)).hexdigest()


def _files() -> list[tuple[str, str]]:
    return [(head, fit.file_name(name)) for head in tp.HEADS for name in fit.FILES]


def stage_b_data(folder: Path, expected: Mapping[str, str]) -> Data:
    """The data of stage B. `expected` are the digests fixed in the final ticket."""
    names = {f"{head}/{name}" for head, name in _files()}
    if set(expected) != names:
        raise TeachStop("not the files of both networks")
    data = Data(folder, dict(expected), frozenset())
    require_data(data)
    return data


def require_data(data: Data) -> None:
    for name, own in data.files.items():
        with open(data.folder / name, "rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != own:
                raise TeachStop(f"{name} is not the fixed file")


def with_lessons(before: Data, lessons: Iterable[bytes], folder: Path) -> Data:
    """`before` and then the lessons in the given order, in a new folder."""
    folder.mkdir()
    for head in tp.HEADS:
        (folder / head).mkdir()
    keys, sums, handles = set(before.keys), {}, {}
    try:
        for head, name in _files():
            path = f"{head}/{name}"
            handles[path] = open(folder / path, "xb")  # noqa: SIM115
            sums[path] = sha256()
            old = sha256()
            with open(before.folder / path, "rb") as source:
                while part := source.read(1 << 22):
                    old.update(part)
                    sums[path].update(part)
                    handles[path].write(part)
            if old.hexdigest() != before.files[path]:
                raise TeachStop(f"{path} is not the fixed file")
        for data in lessons:
            found = read_lesson(data)
            for head in tp.HEADS:
                for key in found.keys[head]:
                    if key in keys:
                        raise TeachStop("a decision is learned twice")
                    keys.add(key)
                for name, part in found.columns[head].items():
                    path = f"{head}/{fit.file_name(name)}"
                    sums[path].update(part)
                    handles[path].write(part)
    finally:
        for handle in handles.values():
            handle.close()
    data = Data(folder, {k: v.hexdigest() for k, v in sums.items()}, frozenset(keys))
    return data


# -- learning --------------------------------------------------------------------------


def relearn(
    data: Data,
    head: str,
    *,
    width: int | None = None,
    epochs: int | None = None,
) -> bytes:
    """From the same start as M0, over every decision, as `t1b_run._train` did.

    Only a synthetic test gives another width or number of epochs.
    """
    require_data(data)
    fit.one_thread()
    found = fit.Head(data.folder / head, inputs.SHARED, inputs.COLUMNS[head])
    every = torch.arange(len(found.count))
    weights, _ = fit.train(
        found, every, width or WIDTHS[head], INIT, epochs or EPOCHS[head]
    )
    return fit.to_bytes(weights)


def require_m0(
    data: Data, head: str, m0: str, learned: Callable[[Data, str], bytes] = relearn
) -> bytes:
    """Learning from the data of stage B alone gives M0 again, to the byte."""
    if data.keys:
        raise TeachStop("more than the data of stage B")
    model = learned(data, head)
    if sha256(model).hexdigest() != m0:
        raise TeachStop("the training of stage B does not come out the same")
    return model
