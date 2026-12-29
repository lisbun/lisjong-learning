"""T1 stage C: the networks and their parent as one policy, for both engines.

The networks decide discards, chi, pon and the declaration of a riichi; everything else
is the parent's (Stable), with one reason each. What happened at every request is kept in
a log beside the game record: the head, the candidates, a digest of the inputs and the
action. `replay` makes all of it again from the saved observations in another process.

The engines count the live wall without the 14 tiles that are never drawn; the training
data counted them. `Reader` adds them for the networks only, and only once: it takes a
decision of the engine and returns inputs, never another decision.
"""

import json
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from hashlib import sha256

from lisjong.action_vocabulary import ACTION_VOCABULARY_VERSION, encode_action
from lisjong.policy_contract import (
    AnkanAction,
    ChiAction,
    DaiminkanAction,
    DecisionContext,
    DiscardAction,
    InternalAction,
    KakanAction,
    KyuushuKyuuhaiAction,
    PassAction,
    Policy,
    PonAction,
    RiichiAction,
    RiichiState,
    RonAction,
    TsumoAction,
    execute_policy,
)
from lisjong_arena.miai_teacher.calls import can_continue
from lisjong_arena.miai_teacher.riichi_waits import hand_declarations

from adapters import miai_inputs as inputs
from scripts import t1b_fit as fit
from scripts.t1b_stats import choice

IDENTITY = "miai-imitation-stage-c-v1"
LOG_SCHEMA = "lisjong-155-t1c-policy-log-v1"
INPUT_VERSION = "miai-inputs-84-tiles-v1"  # what the networks were taught with
DEAD_WALL, ALL_TILES_LEFT = 14, 84
HEADS = ("turn", "response")


class PolicyStop(RuntimeError):
    """The policy and its models, inputs or records do not fit together."""


class Wall(Enum):
    """How the caller counts `live_wall_tiles_remaining`. There is no default."""

    LIVE = "live-70"  # both engines
    WITH_DEAD = "with-dead-84"  # the logs restored by RiichiEnv


class Reason(Enum):
    """Why the parent decides, or nobody has to. The first that holds is the one."""

    DECLARATION = "declaration"
    SINGLE = "single"
    WIN = "win"
    NINE_TERMINALS = "nine_terminals"
    KAN = "kan"


_BY_KIND = (
    (Reason.WIN, {TsumoAction, RonAction}),
    (Reason.NINE_TERMINALS, {KyuushuKyuuhaiAction}),
    (Reason.KAN, {AnkanAction, KakanAction, DaiminkanAction}),
)
_NETWORK = {DiscardAction, RiichiAction, ChiAction, PonAction, PassAction}


def reason(decision: DecisionContext) -> Reason | None:
    """None if a network decides."""
    legal, seen = decision.legal_actions, decision.input
    if seen.players[int(seen.self_seat)].riichi is RiichiState.DECLARED:
        return Reason.DECLARATION
    if len(legal) == 1:
        return Reason.SINGLE
    kinds = set(map(type, legal))
    for found, members in _BY_KIND:
        if kinds & members:
            return found
    if kinds - _NETWORK:
        raise PolicyStop("an action that nobody was given")
    return None


# -- what the networks read ------------------------------------------------------------


@dataclass(frozen=True)
class Read:
    """The inputs of one decision, with the dead wall counted, and their digest."""

    inputs: inputs.Inputs
    removed: tuple[InternalAction, ...]  # calls after which nothing can be discarded
    sha256: str


def _digest(found: inputs.Inputs) -> str:
    """Over what a network reads: the head, the numbers of the actions and every f32."""
    values = [*found.shared, *(v for row in found.rows for v in row)]
    head = f"{INPUT_VERSION} {found.head} {len(found.ids)} {len(values)}\n"
    data = struct.pack(f"<{len(found.ids)}I{len(values)}f", *found.ids, *values)
    return sha256(head.encode() + data).hexdigest()


@dataclass(frozen=True)
class Reader:
    wall: Wall

    def __post_init__(self) -> None:
        if type(self.wall) is not Wall:
            raise PolicyStop("nobody said how the wall is counted")

    def _counted(self, decision: DecisionContext) -> DecisionContext:
        seen = decision.input.round
        left = seen.live_wall_tiles_remaining
        least, most, add = 0, ALL_TILES_LEFT - DEAD_WALL, DEAD_WALL
        if self.wall is Wall.WITH_DEAD:
            least, most, add = DEAD_WALL, ALL_TILES_LEFT, 0
        if not least <= left <= most:
            raise PolicyStop("the wall is not counted as the caller said")
        round_ = replace(seen, live_wall_tiles_remaining=left + add)
        return replace(decision, input=replace(decision.input, round=round_))

    def read(self, decision: DecisionContext) -> Read | None:
        """None if a pass is all that is left without the calls that cannot go on.

        Only a decision goes in and only inputs come out, so nothing is counted twice.
        """
        if type(decision) is not DecisionContext:
            raise PolicyStop("only a decision of the engine or of a log can be read")
        if reason(decision) is not None:
            raise PolicyStop("the parent decides here")
        legal = decision.legal_actions
        removed = tuple(
            a
            for a in legal
            if type(a) in (ChiAction, PonAction) and not can_continue(decision, a)
        )
        left = tuple(a for a in legal if a not in removed)
        if removed and len(left) == 1:
            return None
        counted = self._counted(DecisionContext(decision.input, left))
        found = inputs.encode(counted, hand_declarations(decision))
        return Read(found, removed, _digest(found))


# -- the models ------------------------------------------------------------------------


class Models:
    """The two networks as they are in memory. Their digests come from these weights."""

    def __init__(self, files: Mapping[str, bytes], expected: Mapping[str, str]):
        """`expected` are the SHA-256 that were fixed before; another file is a STOP."""
        if set(files) != set(HEADS) or set(expected) != set(HEADS):
            raise PolicyStop("not one model for each head")
        self._weights = {}
        for head in HEADS:
            if sha256(files[head]).hexdigest() != expected[head]:
                raise PolicyStop("another model than the fixed one")
            weights = fit.from_bytes(files[head])
            shapes = [weights[n].shape[1] for n in ("shared", "candidate")]
            if shapes != [inputs.SHARED, inputs.COLUMNS[head]]:
                raise PolicyStop("a model of other inputs")
            self._weights[head] = weights
        if self.digests() != dict(expected):
            raise PolicyStop("a model changes when it is read")

    def digests(self) -> dict[str, str]:
        """Of the weights in use now, not of the files they came from."""
        return {
            h: sha256(fit.to_bytes(w)).hexdigest() for h, w in self._weights.items()
        }

    def scores(self, found: inputs.Inputs) -> list[float]:
        scored = fit.Scored(found.ids, found.shared, found.rows)
        return fit.score(self._weights[found.head], [scored])[0]

    def choose(self, found: inputs.Inputs) -> int:
        return choice(found.ids, self.scores(found))


def configuration(digests: Mapping[str, str], wall: Wall, parent: Mapping) -> dict:
    """What a game record names for this policy. `parent` is its participant document."""
    return {
        "actions": ACTION_VOCABULARY_VERSION,
        "inputs": INPUT_VERSION,
        "model_sha256": dict(digests),
        "parent": dict(parent),
        "wall": wall.value,
    }


# -- the policy ------------------------------------------------------------------------


def _same_move(one: InternalAction, other: InternalAction) -> bool:
    """As in stage B: a tile drawn or held is the same move, a red five is another."""
    if type(one) is type(other) is DiscardAction:
        return one.tile == other.tile
    return one == other


class NetworkPolicy:
    """One seat of one hanchan. Neither the models nor the parent learn anything."""

    def __init__(
        self,
        models: Models,
        parent: Policy,
        *,
        wall: Wall,
        parent_document: Mapping,
        compare: bool,
    ) -> None:
        """With `compare`, the parent is also asked where a network decides."""
        self._models, self._parent, self._compare = models, parent, compare
        self._reader, self._document = Reader(wall), dict(parent_document)
        self._declared: frozenset[DiscardAction] | None = None
        self._log: list[dict] = []

    @property
    def participant(self) -> dict:
        """Made again from the weights in memory every time it is asked for."""
        given = configuration(self._models.digests(), self._reader.wall, self._document)
        return {"configuration": given, "identity": IDENTITY}

    @property
    def log(self) -> list[dict]:
        return [dict(item) for item in self._log]

    def choose_action(self, decision: DecisionContext) -> InternalAction:
        why = reason(decision)
        # A riichi names no tile: those expected are compared as soon as they are asked.
        declared, self._declared = self._declared, None
        if (why is Reason.DECLARATION) != (declared is not None) or (
            declared is not None and declared != frozenset(decision.legal_actions)
        ):
            raise PolicyStop("the declaration tiles are not the expected ones")
        if why is None:
            chosen, item = self._network(decision)
        else:
            chosen, item = execute_policy(self._parent, decision), {"reason": why.value}
        if type(chosen) is RiichiAction:
            self._declared = frozenset(hand_declarations(decision))
        self._log.append({"chosen": encode_action(chosen), **item})
        return chosen

    def _network(self, decision: DecisionContext) -> tuple[InternalAction, dict]:
        read = self._reader.read(decision)
        if read is None:
            only = next(a for a in decision.legal_actions if type(a) is PassAction)
            removed = [encode_action(a) for a in decision.legal_actions if a != only]
            return only, {"reason": Reason.SINGLE.value, "removed": sorted(removed)}
        found = read.inputs
        number = self._models.choose(found)
        chosen = found.actions[found.ids.index(number)]
        item = {
            "head": found.head,
            "ids": list(found.ids),
            "input_sha256": read.sha256,
            "removed": sorted(map(encode_action, read.removed)),
        }
        if self._compare:
            parent = execute_policy(self._parent, decision)
            item["parent"] = encode_action(parent)
            item["as_parent"] = _same_move(parent, chosen)
        return chosen, item


# -- the log of a seat -----------------------------------------------------------------

_NETWORK_FIELDS = {"chosen", "head", "ids", "input_sha256", "removed"}
_COMPARED = {"as_parent", "parent"}


def log_document(seat: int, participant: Mapping, log: Sequence[Mapping]) -> dict:
    return {
        "decisions": [dict(item) for item in log],
        "participant": dict(participant),
        "schema": LOG_SCHEMA,
        "seat": seat,
    }


def _numbers(value: object) -> bool:
    return type(value) is list and all(type(x) is int and x >= 0 for x in value)


def _ascending(value: object) -> bool:
    return _numbers(value) and value == sorted(set(value))


def _whole(item: object) -> bool:
    if type(item) is not dict or type(item.get("chosen")) is not int:
        return False
    if "reason" in item:
        if item["reason"] not in [r.value for r in Reason]:
            return False
        extra = set(item) - {"chosen", "reason"}
        return not extra or (
            extra == {"removed"}
            and item["reason"] == Reason.SINGLE.value
            and _ascending(item["removed"])
            and bool(item["removed"])
        )
    compared = set(item) & _COMPARED
    return (
        set(item) - compared == _NETWORK_FIELDS
        and compared in (set(), _COMPARED)
        and item["head"] in HEADS
        and _ascending(item["ids"])
        and len(item["ids"]) > 1
        and item["chosen"] in item["ids"]
        and _ascending(item["removed"])
        and not set(item["removed"]) & set(item["ids"])
        and type(item["input_sha256"]) is str
        and len(item["input_sha256"]) == 64
        and (
            not compared
            or type(item["parent"]) is int
            and type(item["as_parent"]) is bool
        )
    )


@dataclass(frozen=True)
class SavedLog:
    """What `read_log` checked: the decisions, and the participant that made them."""

    participant: str
    decisions: tuple[Mapping, ...]


def read_log(
    document: object, *, seat: int, participant: Mapping, compare: bool
) -> SavedLog:
    """A saved log. The other arguments come from the plan."""
    if (
        type(document) is not dict
        or set(document) != {"decisions", "participant", "schema", "seat"}
        or document["schema"] != LOG_SCHEMA
        or type(document["seat"]) is not int
        or document["seat"] != seat
        or _text(document["participant"]) != _text(participant)
    ):
        raise PolicyStop("the log of another seat, model or version")
    found = document["decisions"]
    if type(found) is not list or not all(map(_whole, found)):
        raise PolicyStop("the log is not whole")
    if any(("parent" in item) is not compare for item in found if "head" in item):
        raise PolicyStop("the parent was asked in another way")
    return SavedLog(_text(participant), tuple(found))


def _text(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def replay(
    decisions: Iterable[tuple[DecisionContext, InternalAction]],
    log: SavedLog,
    policy: Callable[[], NetworkPolicy],
) -> int:
    """Decide again from the saved observations. Every value of the log must return.

    `decisions` are those of the game record, with the action that the engine applied;
    `log` is what `read_log` returned. The policy that decides here must itself be the
    participant of the log, both models included: another one may choose the same.
    Returns how many a network decided.
    """
    fresh, count = policy(), 0
    if _text(fresh.participant) != log.participant:
        raise PolicyStop("another model or version than that of the log")
    for decision, applied in decisions:
        if execute_policy(fresh, decision) != applied:
            raise PolicyStop(f"decision {count}: another action than in the game")
        count += 1
    if _text(fresh.participant) != log.participant:
        raise PolicyStop("the models changed while they decided")
    again, saved = fresh.log, log.decisions
    if len(again) != len(saved):
        raise PolicyStop(f"{len(saved)} decisions saved, {len(again)} in the game")
    for index, (one, other) in enumerate(zip(again, saved, strict=True)):
        if _text(one) != _text(other):
            raise PolicyStop(f"decision {index}: not what was saved")
    return sum("head" in item for item in again)
