"""T1 stage B: logs, the teacher's answers, and what one table gives to the networks.

Arena restores the logs, asks the teacher and checks every answer
(`lisjong_arena.miai_teacher.log_answers`). Here the answers are saved, joined to the
restored decisions again, and turned into candidates, inputs and targets.
"""

import gzip
import json
import os
import threading
import time
from array import array
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from pathlib import Path

from lisjong.action_vocabulary import ACTION_VOCABULARY_VERSION, encode_action
from lisjong.policy_contract import (
    DecisionContext,
    DiscardAction,
    RiichiAction,
    RiichiState,
    Seat,
)
from lisjong_arena.miai_teacher import log_answers as teacher
from lisjong_arena.miai_teacher.errors import TeacherStop
from lisjong_arena.miai_teacher.riichi_waits import living_declarations
from lisjong_arena.miai_teacher.seat import require_same_replies
from lisjong_arena.riichienv.adapter.tile_conversion import tile_to_mjai
from lisjong_arena.riichilab_source_pilot.materialization import (
    action_family,
    materialize_game,
)

from adapters import miai_inputs as inputs
from adapters.run import PLAN as GAME_PLAN
from adapters.run import Stop, _file_digest, _json_digest, _strict
from scripts import s2_data
from scripts import t0_restore as t0
from scripts import t1b_plan as tp
from scripts.initial10 import events_for

TARGET_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Config:
    """The identities and sizes of the run. Only the fixture changes any of them."""

    plan: tp.Plan = field(default_factory=tp.Plan)
    limits: tp.Limits = field(default_factory=tp.Limits)
    data: s2_data.DataPlan = field(default_factory=s2_data.DataPlan)
    # S2's result, and arm B of T0: all 560 TRAIN seats.
    s2_result: str = "35dbf87b4dbe2cf17cefe7596ff63e541edeecebff09fdbb49cbdb380c62ca4d"
    t0_records: str = "5f39d228de212868821ed7e084d8f69d7aaadcea5e02eb8e83ed12a930d466be"

    def digest(self) -> str:
        return _json_digest(asdict(self))


CONFIG = Config()


def create(path: Path, data: bytes) -> None:
    """A new file that is on the disk, with its name, when this returns."""
    with open(path, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def create_json(path: Path, value) -> None:
    create(path, json.dumps(value, sort_keys=True).encode())


def load_json(path: Path):
    return json.loads(path.read_bytes(), object_pairs_hook=_strict)


# -- TRAIN against T0 ------------------------------------------------------------------

_TIMES = frozenset({"load", "materialize"})


def same_as_t0(table: t0.Table, raws: t0.Raws, saved: dict) -> dict:
    """Restore a TRAIN table: the counts of its four seats and the digests of T0."""
    found = json.loads(json.dumps(t0.measure(table, "b", raws, materialize_game)))
    if found["supported"] is not True:
        raise Stop("a TRAIN game is not restored")
    for name in found.keys() | saved.keys():
        if name not in _TIMES and found.get(name) != saved.get(name):
            raise Stop(f"a TRAIN game differs from T0 in {name}")
    return {
        "choices": sum(s["choices"] for s in found["seats"]),
        "turns": sum(s["support"].get("discard", (0,))[0] for s in found["seats"]),
        "unresolved": sum(n for _, n in found["unresolved"]),
    }


def same_as_s2(table: t0.Table, raws: t0.Raws, saved: dict) -> dict:
    """Restore a SELECT table: S2's counts of its own seats, then all four seats.

    Nothing vouches for the seats that S2 did not have, so they are counted apart.
    """
    of_s2 = t0.measure(table, "a", raws, materialize_game)
    t0.same_as_s2(of_s2, saved)
    every = t0.measure(table, "b", raws, materialize_game)
    if every["supported"] is not True:
        raise Stop("a SELECT game is not restored")
    t0.same_as_a(every, of_s2)

    def counted(record):
        return (
            sum(s["choices"] for s in record["seats"]),
            sum(n for _, n in record["unresolved"]),
        )

    (choices, unresolved), known = counted(every), counted(of_s2)
    return {
        "choices": choices,
        "unresolved": unresolved,
        "new_choices": choices - known[0],
        "new_unresolved": unresolved - known[1],
    }


# -- asking the teacher ----------------------------------------------------------------


def script_of(table: t0.Table, raws: t0.Raws) -> teacher.GameScript:
    gid = table.game.game_id
    return teacher.prepare_game(
        events_for(gid, raws.read(table.game)),
        game_id=gid,
        bot_ids=table.bots,
        game_mode=GAME_PLAN.game_mode,
    )


def answer_path(folder: Path, game_id: str, seat: int) -> Path:
    return folder / f"{game_id}.{seat}.json"


def stop_path(folder: Path, game_id: str, seat: int) -> Path:
    return folder / f"{game_id}.{seat}.stop.json"


def answer_files(folder: Path, games: Iterable[str]) -> list[Path]:
    """The two files of every seat of these games."""
    answers = [
        answer_path(folder, g, n) for g in sorted(games) for n in range(tp.SEATS)
    ]
    return [p for a in answers for p in (a, a.with_suffix(".lines.gz"))]


def answers_digest(folder: Path, games: Iterable[str]) -> str:
    """One digest over the names and bytes of these files. A missing one is a STOP."""
    try:
        found = [[p.name, _file_digest(p)] for p in answer_files(folder, games)]
    except FileNotFoundError as error:
        raise Stop("an answer or its lines are missing") from error
    return _json_digest(found)


class Asker:
    """Asks whole seats, a fixed number at a time. The first failure stops them all."""

    def __init__(
        self,
        launch: Callable[[teacher.SeatScript], AbstractContextManager],
        identity: str,
        folder: Path,
        *,
        start_seconds: float,
        reply_seconds: float,
        workers: int,
    ):
        self._launch, self._identity, self._folder = launch, identity, folder
        self._seconds = {"start_seconds": start_seconds, "reply_seconds": reply_seconds}
        self._workers = workers
        self._stopped = threading.Event()

    def _check(self) -> None:
        if self._stopped.is_set():
            raise TeacherStop("cancelled", "another seat stopped")

    def _seat(self, game_id: str, script: teacher.SeatScript, again: bool) -> dict:
        try:
            with self._launch(script) as bot:
                found = teacher.ask_seat(
                    script, bot, **self._seconds, check=self._check
                )
                bot.finish()
            path = answer_path(self._folder, game_id, script.seat)
            document = found.to_document(game_id=game_id, teacher=self._identity)
            _require_whole(document, script, found.transcript)
            create_json(path, document)
            lines = json.dumps(found.transcript).encode("ascii")
            create(path.with_suffix(".lines.gz"), gzip.compress(lines, 6, mtime=0))
            if again:
                with self._launch(script) as bot:
                    require_same_replies(
                        bot, found.transcript, **self._seconds, check=self._check
                    )
                    bot.finish()
        except BaseException as error:
            # Where and why comes first, and to the disk: the others are cancelled only
            # then, and a cancelled seat leaves no such file.
            try:
                if not _cancelled(error):
                    self._leave_a_note(game_id, script.seat, error)
            except OSError as lost:
                error.add_note(f"the position could not be saved: {lost!r}")
            finally:
                self._stopped.set()
            raise
        return {
            "answers": len(found.answers),
            "optional": dict(found.optional),
            "asked": 1 + again,
        }

    def _leave_a_note(self, game_id: str, seat: int, error: BaseException) -> None:
        """For this PC only: it names a position and holds the teacher's raw answer."""
        found = {"game_id": game_id, "seat": seat, "error": repr(error)}
        found["context"] = json.loads(
            json.dumps(getattr(error, "context", {}), default=repr)
        )
        create_json(stop_path(self._folder, game_id, seat), found)

    def tables(self, scripts: Iterable, twice: set[tuple[str, int]]) -> dict:
        """`scripts` yields `(game_id, GameScript)`; it is read while seats are asked."""
        started = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        done: list[dict] = []
        running: set = set()

        def collect(everything: bool) -> None:
            while running and (everything or len(running) > self._workers):
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                running.difference_update(finished)
                errors = [e for f in finished if (e := f.exception()) is not None]
                if errors:
                    first = [e for e in errors if not _cancelled(e)]
                    raise (first or errors)[0]
                done.extend(f.result() for f in finished)

        with ThreadPoolExecutor(self._workers) as pool:
            try:
                for game_id, game in scripts:
                    for script in game.seats:
                        again = (game_id, script.seat) in twice
                        running.add(pool.submit(self._seat, game_id, script, again))
                    collect(False)
                collect(True)
            except BaseException as error:
                self._stopped.set()
                raise _origin(error, running) from error
        optional = [d["optional"] for d in done]
        return {
            "seats": len(done),
            "asked": sum(d["asked"] for d in done),
            "answers": sum(d["answers"] for d in done),
            "optional": {
                k: sum(o.get(k, 0) for o in optional)
                for k in sorted({k for o in optional for k in o})
            },
            "seconds": time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - started,
        }


def _cancelled(error: BaseException) -> bool:
    return isinstance(error, TeacherStop) and error.reason == "cancelled"


def _origin(error: BaseException, running: set) -> BaseException:
    """The seat that stopped first, not one that was cancelled because of it."""
    if not _cancelled(error):
        return error
    others = (f.exception() for f in running)
    return next((e for e in others if e is not None and not _cancelled(e)), error)


# -- the answers joined to the decisions -----------------------------------------------


LEFT_OUT = ("all", "part")


def left_out(supplied, declarations) -> str | None:
    """Whether the teacher left out all the declaration tiles of a riichi, or some."""
    if not supplied:
        return None
    return "all" if len(supplied) == len(declarations) else "part"


@dataclass(frozen=True)
class Taught:
    """One choice, with the reply and the shares of the teacher."""

    seat: int
    round_ordinal: int
    prefix: int  # counts the events of every seat: only names the decision
    decision: DecisionContext
    chosen: int
    shares: dict[int, float]
    declarations: tuple[DiscardAction, ...]  # every legal one, whatever was listed
    supplied: tuple[DiscardAction, ...] = ()  # left out by the teacher; never an input

    @property
    def left_out(self) -> str | None:
        return left_out(self.supplied, self.declarations)

    @property
    def families(self) -> frozenset[str]:
        return frozenset(map(action_family, self.decision.legal_actions))

    @property
    def chosen_family(self) -> str:
        return next(
            action_family(a)
            for a in self.decision.legal_actions
            if encode_action(a) == self.chosen
        )


def require_declarations(answer: dict, legal: Iterable[DiscardAction]) -> None:
    """The recorded tiles are all the legal ones, marked or not, each of them once.

    `legal` comes from the restored game: a record that lost a supplied tile together
    with its mark agrees with the lines and the raw answer of the teacher.
    """
    if sorted(i for i, _ in answer["declarations"]) != sorted(
        map(encode_action, legal)
    ):
        raise Stop("the declaration tiles are not all the legal ones")


def _require_whole(document: dict, script: teacher.SeatScript, transcript) -> None:
    """Before the answers of a seat are saved. A STOP says where, and what differs."""
    for answer in document["answers"]:
        step = script.steps[answer["line"]]
        try:
            require_declarations(answer, step.declarations)
        except Stop as error:
            error.context = {
                "line": answer["line"],
                "event_index": step.line.event_index,
                "round_ordinal": answer["round_ordinal"],
                "prefix_event_index": answer["prefix_event_index"],
                "declarations": [encode_action(a) for a in step.declarations],
                "recorded": answer["declarations"],
                "supplied": answer["supplied"],
                "answer": transcript[answer["line"]][1],
            }
            raise


def saved(folder: Path, game_id: str, seat: int, identity: str) -> dict:
    """The answers of one seat, which must follow from its saved lines."""
    document = load_json(answer_path(folder, game_id, seat))
    expected = {
        "schema": teacher.SCHEMA,
        "action_vocabulary": ACTION_VOCABULARY_VERSION,
        "game_id": game_id,
        "seat": seat,
        "teacher": identity,
    }
    if any(document.get(k) != v for k, v in expected.items()):
        raise Stop("an answer of another teacher, game, seat or version")
    out = {
        (a["round_ordinal"], a["prefix_event_index"]): a for a in document["answers"]
    }
    if len(out) != len(document["answers"]):
        raise Stop("two answers for one decision")
    path = answer_path(folder, game_id, seat).with_suffix(".lines.gz")
    text = gzip.decompress(path.read_bytes())
    if sha256(text).hexdigest() != document["transcript_sha256"]:
        raise Stop("a transcript differs from its answers")
    try:
        teacher.require_recorded(seat, document["answers"], json.loads(text))
    except TeacherStop as error:
        raise Stop(f"an answer does not follow from its lines: {error}") from error
    return out


def _used_up(decision: DecisionContext, declarations) -> set[DiscardAction]:
    """From the restored decision, not from the lines that the teacher got."""
    seen = decision.input
    melds = seen.players[int(seen.self_seat)].melds
    tiles = seen.own_hand.concealed_tiles
    return set(declarations) - set(living_declarations(tiles, melds, declarations))


def taught(
    table: t0.Table, raws: t0.Raws, folder: Path, identity: str
) -> tuple[list[Taught], int]:
    """Every choice but that of a declaration tile, and the number of unresolved ones."""
    gid = table.game.game_id
    seen: list = []
    events = events_for(gid, raws.read(table.game))
    result = materialize_game(
        events,
        game_id=gid,
        target_seats={Seat(n): bot for n, bot in enumerate(table.bots)},
        game_mode=GAME_PLAN.game_mode,
        decision_observer=seen.append,
    )
    if not result.supported:
        raise Stop("a game is not restored any more")
    answers = {n: saved(folder, gid, n, identity) for n in range(tp.SEATS)}
    out = []
    for o in seen:
        legal, seat = o.decision.legal_actions, int(o.actor_seat)
        if len(legal) < 2:
            continue
        if o.decision.input.players[seat].riichi is RiichiState.DECLARED:
            continue  # the tile of a declaration: always the parent's
        answer = answers[seat].pop((o.round_ordinal, o.prefix_event_index), None)
        if answer is None:
            raise Stop("a choice without an answer")
        shares = {i: p for i, p in answer["probabilities"]}
        by_id = {encode_action(a): a for a in legal}
        total = sum(shares.values())
        if shares.keys() != by_id.keys() or abs(total - 1) > TARGET_TOLERANCE:
            raise Stop("the shares do not belong to the legal actions")
        if answer["chosen"] not in by_id:
            raise Stop("the reply is not legal")
        possible = ()
        if any(type(a) is RiichiAction for a in legal):
            possible = teacher.legal_declarations(
                events[: o.prefix_event_index + 1],
                seat,
                legal,
                game_mode=GAME_PLAN.game_mode,
            )
        require_declarations(answer, possible)
        declarations = tuple(by_id[i] for i, _ in answer["declarations"])
        supplied = tuple(by_id[i] for i in answer["supplied"])
        if supplied and set(supplied) != _used_up(o.decision, declarations):
            raise Stop("the supplied tiles are not those without a wait that is left")
        out.append(
            Taught(
                seat,
                o.round_ordinal,
                o.prefix_event_index,
                o.decision,
                answer["chosen"],
                shares,
                declarations,
                supplied,
            )
        )
    if any(answers.values()):
        raise Stop("an answer without its choice")
    return out, result.unresolved_rows


# -- what the networks read ------------------------------------------------------------


def encoded(taught_here: Iterable[Taught], scope) -> Iterator[tuple[Taught, object]]:
    for item in taught_here:
        head = scope.head(item.families)
        if head is None:
            continue
        found = inputs.encode(item.decision, item.declarations)
        if found.head != head:
            raise Stop("a decision of another network")
        yield item, found


def flat(pairs: Iterable, number: int) -> dict[str, dict[str, bytes]]:
    """The columns of one table as the bytes of the files of each head."""
    out: dict[str, dict] = {}
    for item, found in pairs:
        columns = out.setdefault(
            found.head,
            {
                "shared": array("f"),
                "rows": array("f"),
                "target": array("d"),
                "count": array("q"),
                "table": array("q"),
            },
        )
        columns["shared"].extend(found.shared)
        for row in found.rows:
            columns["rows"].extend(row)
        columns["target"].extend(item.shares[i] for i in found.ids)
        columns["count"].append(len(found.ids))
        columns["table"].append(number)
    return {h: {k: v.tobytes() for k, v in c.items()} for h, c in out.items()}


def same_move(action) -> str:
    """Equal for a tile drawn or held, different for a red five."""
    family = action_family(action)
    if type(action) is DiscardAction:
        return f"{family} {tile_to_mjai(action.tile)}"
    return f"{family} {encode_action(action)}"


def parents_tile(policy, item: Taught) -> int:
    """The tile the parent discards after its own riichi at this decision."""
    seen = item.decision.input
    players = list(seen.players)
    players[item.seat] = replace(players[item.seat], riichi=RiichiState.DECLARED)
    declared = replace(seen, players=tuple(players))
    chosen = policy.choose_action(DecisionContext(declared, item.declarations))
    return encode_action(chosen)


def judged(item: Taught, found, policy) -> dict:
    """What SELECT saves of a decision, but for the scores of the models."""
    parent = policy.choose_action(item.decision)
    if parent not in item.decision.legal_actions:
        raise Stop("the parent's action is not legal")
    out = {
        "seat": item.seat,
        "round": item.round_ordinal,
        "prefix": item.prefix,
        "head": found.head,
        "ids": list(found.ids),
        "same": [same_move(a) for a in found.actions],
        "families": [action_family(a) for a in found.actions],
        "target": [item.shares[i] for i in found.ids],
        "teacher": item.chosen,
        "parent": encode_action(parent),
    }
    if item.declarations:
        if type(parent) is not RiichiAction:
            raise Stop("the parent does not declare a possible riichi")
        out |= {
            "riichi_choices": len({a.tile for a in item.declarations}),
            "left_out": item.left_out,
            "riichi_tile": same_move(found.riichi_tile),
            "parent_tile": same_move(
                next(
                    a
                    for a in item.declarations
                    if encode_action(a) == parents_tile(policy, item)
                )
            ),
        }
    return out
