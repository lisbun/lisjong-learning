"""Optional bridge for an existing Arena host. Single synchronous score stream per policy."""

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from math import isfinite
from typing import BinaryIO

from lisjong.policy_contract import (
    AnalysisTrace,
    DecisionContext,
    DiscardAction,
    InternalAction,
    Policy,
    PolicyDecision,
    RiichiState,
    Tile,
    TileCategory,
    execute_policy,
)


class Route(Enum):
    MODEL = "model"
    FORCED = "parent_forced"
    NO_DRAW = "parent_no_draw"
    RIICHI = "parent_riichi"
    MIXED = "parent_non_discard_available"


@dataclass(frozen=True, slots=True)
class DiscardAnalysis(AnalysisTrace):
    route: Route
    logits: tuple[tuple[DiscardAction, float], ...] = ()


def _tile(tile: Tile) -> int:
    suit = (
        TileCategory.MANZU,
        TileCategory.PINZU,
        TileCategory.SOUZU,
        TileCategory.HONOR,
    ).index(tile.tile_type.category)
    return 34 + suit if tile.is_red else 9 * suit + tile.tile_type.rank - 1


def _action(action: DiscardAction) -> int:
    return 2 * _tile(action.tile) + action.tsumogiri


def _route(d: DecisionContext) -> Route:
    if len(d.legal_actions) == 1:
        return Route.FORCED
    if d.input.players[d.input.self_seat].riichi is not RiichiState.NONE:
        return Route.RIICHI
    if d.input.own_hand.drawn_tile is None:
        return Route.NO_DRAW
    if not all(type(a) is DiscardAction for a in d.legal_actions):
        return Route.MIXED
    return Route.MODEL


def _request(d: DecisionContext) -> tuple[bytes, dict[int, DiscardAction]]:
    # Explicit allowlist. No serialization of the context, observer, teacher or game.
    own = d.input.own_hand
    actions = {_action(a): a for a in d.legal_actions}
    if len(actions) != len(d.legal_actions):
        raise ValueError("ambiguous action identity")
    hand = ",".join(map(str, sorted(map(_tile, own.concealed_tiles))))
    legal = ",".join(map(str, sorted(actions)))
    return f"D1 {_tile(own.drawn_tile)} {hand} {legal}\n".encode("ascii"), actions


def training_row(d: DecisionContext, teacher: InternalAction) -> bytes | None:
    """For an exact replay observation only. Keep provisional rows private until game success."""
    if teacher not in d.legal_actions:
        raise ValueError("teacher not in exact legal set")
    if _route(d) is not Route.MODEL:
        return None
    request, _ = _request(d)
    return f"T1 {_action(teacher)} ".encode("ascii") + request


def parse_scores(line: bytes, action_ids) -> tuple[int, dict[int, float]]:
    """Check one `S1` line against the exact requested action IDs."""
    fields = line.split()
    keys = sorted(action_ids)
    if not line.endswith(b"\n") or len(fields) != 2 + len(keys) or fields[0] != b"S1":
        raise ValueError("invalid score response")
    scores = {}
    for key, pair in zip(keys, fields[2:], strict=True):
        label, _, raw = pair.partition(b":")
        score = float(raw)
        if label != str(key).encode("ascii") or not isfinite(score):
            raise ValueError("invalid candidate or logit")
        scores[key] = score
    # Rust uses the lowest action ID on exact ties. Check before resolving to a host object.
    best = max(scores, key=scores.__getitem__)
    if fields[1] != str(best).encode("ascii"):
        raise ValueError("choice disagrees with logits")
    return best, scores


def _response(line: bytes, actions: dict[int, DiscardAction]) -> PolicyDecision:
    best, scores = parse_scores(line, actions)
    logits = tuple((actions[k], v) for k, v in scores.items())
    return PolicyDecision(actions[best], DiscardAnalysis(Route.MODEL, logits))


def check_model(model: bytes, expected_sha256: str) -> None:
    """The exact approved artifact bytes, one framed line. Checked before any use."""
    if (
        type(model) is not bytes
        or len(model) > 1024
        or sha256(model).hexdigest() != expected_sha256
        or not model.startswith(b"discard-linear-v1 ")
        or model.count(b"\n") != 1
        or not model.endswith(b"\n")
    ):
        raise ValueError("unexpected model identity or framing")


class DiscardPolicy:
    """The caller owns process lifecycle and timeouts. On any error abort the stream."""

    def __init__(
        self,
        parent: Policy,
        model: bytes,
        expected_sha256: str,
        writer: BinaryIO,
        reader: BinaryIO,
    ):
        check_model(model, expected_sha256)
        self._parent = parent
        self._writer = writer
        self._reader = reader
        self._send(model)
        if self._reader.readline(16) != b"READY1\n":
            raise ValueError("scorer did not accept the model")

    def _send(self, data: bytes) -> None:
        if self._writer.write(data) != len(data):
            raise OSError("incomplete scorer write")
        self._writer.flush()

    def choose_action_with_analysis(self, decision: DecisionContext) -> PolicyDecision:
        route = _route(decision)
        if route is not Route.MODEL:
            return PolicyDecision(
                execute_policy(self._parent, decision), DiscardAnalysis(route)
            )
        request, actions = _request(decision)
        self._send(request)
        return _response(self._reader.readline(8192), actions)

    def choose_action(self, decision: DecisionContext) -> InternalAction:
        return self.choose_action_with_analysis(decision).action
