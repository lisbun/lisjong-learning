"""Optional bridge for an existing Arena host. Single synchronous score stream per policy."""

from dataclasses import dataclass, replace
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
    TileType,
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
    # The parent's choice for the same decision; only on MODEL routes with compare_parent.
    parent_action: InternalAction | None = None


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


@dataclass(frozen=True, slots=True)
class Version:
    """One worker protocol version. Rows, requests and models never cross versions."""

    label: bytes
    request: bytes
    model: bytes
    fit_command: str


V1 = Version(b"T1 ", b"D1 ", b"discard-linear-v1 ", "fit")
# Issue #15: v1 plus one riichi genbutsu flag. Offline comparison only; DiscardPolicy
# and WorkerPolicy (the play path) stay v1-only until a separate plan connects v2.
V2 = Version(b"T2 ", b"D2 ", b"discard-linear-v2 ", "fit-v2")
# Issue #19: one batch L2 Newton fit for both. C0 reads the v1 rows unchanged (local
# shape only); C2 adds eleven host-computed semantic columns. Offline comparison only.
C0 = Version(b"T1 ", b"D1 ", b"discard-batch-local-v1 ", "fit-batch-local")
C2 = Version(b"T3 ", b"D3 ", b"discard-batch-semantic-v1 ", "fit-batch-semantic")
# Issue #25: C2 plus one column, `tanyao_gap` (adapters.tanyao_features). Offline only;
# the one-player host and the play path accept neither its requests nor its models.
C3 = Version(b"T4 ", b"D4 ", b"discard-batch-semantic-v2 ", "fit-batch-semantic-v2")


def _kind(tile_type: TileType) -> int:
    """Base tile kind 0..33 (red fives fold into their five), as the worker's kind()."""
    return _tile(Tile(tile_type))


def genbutsu_kinds(d: DecisionContext) -> frozenset[int]:
    """Base kinds in the river of every other player who declared riichi.

    The same set as #12 stage C: `derive_riichi_safe_tiles` river tiles only (called
    and declaration discards included). Tiles passed after a riichi are left out: the
    furiten / fixed-wait assumption is unconfirmed for RiichiLab. Empty when nobody else
    declared riichi. Public information of this seat's own discard decision only.
    """
    # Imported here: the v1 play path keeps its import surface unchanged.
    from lisjong.belief.riichi_safe_tiles import derive_riichi_safe_tiles

    riichi = derive_riichi_safe_tiles(d.input).by_riichi_player
    if not riichi:
        return frozenset()
    common = frozenset.intersection(*(p.river_tile_types for p in riichi))
    return frozenset(map(_kind, common))


def request_v2(d: DecisionContext) -> tuple[bytes, dict[int, DiscardAction]]:
    """The v1 request plus the genbutsu kinds (`-` if none). Model route only."""
    if _route(d) is not Route.MODEL:
        raise ValueError("v2 requests exist only on model-route decisions")
    request, actions = _request(d)
    safe = ",".join(map(str, sorted(genbutsu_kinds(d)))) or "-"
    return V2.request + request[len(V1.request) : -1] + f" {safe}\n".encode(), actions


def training_row_v2(d: DecisionContext, teacher: InternalAction) -> bytes | None:
    """`T2` row from the same exact replay observation as `training_row`."""
    if teacher not in d.legal_actions:
        raise ValueError("teacher not in exact legal set")
    if _route(d) is not Route.MODEL:
        return None
    request, _ = request_v2(d)
    return V2.label + f"{_action(teacher)} ".encode("ascii") + request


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
        *,
        compare_parent: bool = False,
    ):
        check_model(model, expected_sha256)
        self._parent = parent
        self._compare_parent = compare_parent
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
        chosen = _response(self._reader.readline(8192), actions)
        if not self._compare_parent:
            return chosen
        # The parent is stateless; its choice is recorded and never used to act.
        parent = execute_policy(self._parent, decision)
        return replace(chosen, analysis=replace(chosen.analysis, parent_action=parent))

    def choose_action(self, decision: DecisionContext) -> InternalAction:
        return self.choose_action_with_analysis(decision).action


SUMMARY_SCHEMA = "lisjong-learning-discard-decision-summary-v1"


class DecisionSummary:
    """`DecisionTraceSink` for one seat of one game: routes and agreement with the parent.

    Counts only. Rejects traces that are not discard-v1 analyses rather than guessing.
    """

    def __init__(self):
        self._routes = dict.fromkeys(Route, 0)
        self._compared = 0
        self._disagreements = 0

    def on_decision(self, trace) -> None:
        analysis = trace.analysis
        if type(analysis) is not DiscardAnalysis:
            raise ValueError("not a discard-v1 decision analysis")
        if analysis.parent_action is not None and analysis.route is not Route.MODEL:
            raise ValueError("a parent comparison exists only on model decisions")
        self._routes[analysis.route] += 1
        if analysis.parent_action is not None:
            self._compared += 1
            self._disagreements += analysis.parent_action != trace.selected_action

    def document(self) -> dict:
        return {
            "schema": SUMMARY_SCHEMA,
            "decisions": sum(self._routes.values()),
            "model_decisions": self._routes[Route.MODEL],
            "parent_compared": self._compared,
            "parent_disagreements": self._disagreements,
            "routes": {route.value: count for route, count in self._routes.items()},
        }
