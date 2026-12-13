"""Issue #17 G-v1: the decisions a monzen hand-building model may take. Player-safe only.

The predicate reads one `DecisionContext` before any action is chosen: the seat's own
hand and drawn tile, the public riichi states, melds and discard counts and the exact
legal set. Teachers, inference, controls and diagnoses share this one function. It
never reads a teacher, a bot, a game ID, a later state or any hidden truth.

Order of the first failing condition (the recorded reason):

1. The discard-v1 route (`discard_policy._route`): forced, own riichi, no drawn tile,
   or a non-discard action is legal (riichi, tsumo, kan, nine terminals...).
2. Any player has declared riichi (declared or accepted).
3. Any player holds a meld or kan, own closed kan included.
4. Own discard ordinal (own discards so far + 1) is above 9.
5. The 13 tiles before the draw are structurally tenpai.
6. Some legal discard leaves the hand structurally tenpai.

Shanten is lisjong `calculate_shanten` (standard, seven pairs and thirteen orphans for
a closed hand). Inside G every legal discard stays a candidate: no shanten or ukeire
filter. The boundary is an experimental scope, not a safety claim.

Every decision is judged on its own (no latch within a hand). A seat can therefore
re-enter G after leaving it for a tenpai or non-discard reason; diagnoses count that.
"""

from dataclasses import dataclass
from enum import Enum

from lisjong.policy_contract import (
    AnalysisTrace,
    DecisionContext,
    DiscardAction,
    Policy,
    PolicyDecision,
    RiichiAction,
    RiichiState,
    execute_policy,
)

from .discard_policy import Route, _route

GATE_VERSION = "monzen-g-v1"
MAX_OWN_DISCARD_ORDINAL = 9


class Reason(Enum):
    IN_G = "in_g"
    FORCED = Route.FORCED.value
    SELF_RIICHI = Route.RIICHI.value
    NO_DRAW = Route.NO_DRAW.value
    NON_DISCARD = Route.MIXED.value
    RIICHI_DECLARED = "riichi_declared"
    MELD_OR_KAN = "meld_or_kan"
    LATE_TURN = "late_turn"
    PRE_DRAW_TENPAI = "pre_draw_tenpai"
    TENPAI_DISCARD = "tenpai_discard_available"


# Reasons in the fixed order of evaluation; IN_G last.
REASONS = tuple(Reason)[1:] + (Reason.IN_G,)
_BY_ROUTE = {
    Route.FORCED: Reason.FORCED,
    Route.RIICHI: Reason.SELF_RIICHI,
    Route.NO_DRAW: Reason.NO_DRAW,
    Route.MIXED: Reason.NON_DISCARD,
}


@dataclass(frozen=True, slots=True)
class ClosedTurn:
    """Structural facts of an own closed-hand turn with a drawn tile."""

    own_discard_ordinal: int
    pre_draw_shanten: int
    min_post_discard_shanten: int  # over the legal discards only
    riichi_legal: bool

    @property
    def tenpai_discard(self) -> bool:
        return self.min_post_discard_shanten <= 0


def closed_turn(d: DecisionContext) -> ClosedTurn | None:
    """Facts of a drawn-tile turn of a seat without melds; None for any other decision.

    Computed for every such turn, not only inside G, so that first opportunities
    (tenpai discard, riichi legal) are counted over all turns.
    """
    from lisjong.structural_efficiency import (
        StructuralShantenEvaluator,
        evaluate_post_discard_hands,
        post_discard_concealed_hand,
    )

    own = d.input.own_hand
    me = d.input.players[d.input.self_seat]
    discards = [a for a in d.legal_actions if type(a) is DiscardAction]
    if own.drawn_tile is None or me.melds or not discards:
        return None
    if len(own.concealed_tiles) != 14:
        raise ValueError("a closed drawn-tile turn must hold 14 tiles")
    evaluator = StructuralShantenEvaluator()
    post = evaluate_post_discard_hands(d.input, discards, evaluator)
    pre = post_discard_concealed_hand(own.concealed_tiles, own.drawn_tile)
    return ClosedTurn(
        own_discard_ordinal=len(me.discards) + 1,
        pre_draw_shanten=evaluator.calculate(pre),
        min_post_discard_shanten=min(e.post_discard_shanten for e in post),
        riichi_legal=any(type(a) is RiichiAction for a in d.legal_actions),
    )


@dataclass(frozen=True, slots=True)
class Gate:
    reason: Reason
    turn: ClosedTurn | None  # None when the route already excludes the decision

    @property
    def in_g(self) -> bool:
        return self.reason is Reason.IN_G


def evaluate(d: DecisionContext, turn: ClosedTurn | None = None) -> Gate:
    """G-v1 for one decision. `turn` may be passed if `closed_turn(d)` is known."""
    route = _route(d)
    if route is not Route.MODEL:
        return Gate(_BY_ROUTE[route], None)
    players = d.input.players
    if any(p.riichi is not RiichiState.NONE for p in players):
        return Gate(Reason.RIICHI_DECLARED, None)
    if any(p.melds for p in players):
        return Gate(Reason.MELD_OR_KAN, None)
    turn = closed_turn(d) if turn is None else turn
    if turn is None:
        raise ValueError("a model-route decision without melds must be a closed turn")
    if turn.own_discard_ordinal > MAX_OWN_DISCARD_ORDINAL:
        return Gate(Reason.LATE_TURN, turn)
    if turn.pre_draw_shanten <= 0:
        return Gate(Reason.PRE_DRAW_TENPAI, turn)
    if turn.tenpai_discard:
        return Gate(Reason.TENPAI_DISCARD, turn)
    return Gate(Reason.IN_G, turn)


@dataclass(frozen=True, slots=True)
class GateAnalysis(AnalysisTrace):
    gate: str
    reason: Reason
    inner: AnalysisTrace | None = None


class _Fixed:
    def __init__(self, action):
        self._action = action

    def choose_action(self, decision):
        return self._action


class GatedPolicy:
    """Inside G the inner Policy chooses, otherwise the parent. Both are validated.

    A failure of either side propagates; there is no fallback to the other. A fresh
    decision (e.g. the discard after a riichi declaration) is judged anew. With the
    parent as the inner Policy this is the control arm and acts exactly as the parent.
    """

    def __init__(self, parent: Policy, inner: Policy):
        self._parent = parent
        self._inner = inner

    def choose_action_with_analysis(self, decision: DecisionContext) -> PolicyDecision:
        gate = evaluate(decision)
        if not gate.in_g:
            action = execute_policy(self._parent, decision)
            return PolicyDecision(action, GateAnalysis(GATE_VERSION, gate.reason))
        inner = getattr(self._inner, "choose_action_with_analysis", None)
        if inner is None:
            action, trace = execute_policy(self._inner, decision), None
        else:
            chosen = inner(decision)
            if type(chosen) is not PolicyDecision:
                raise TypeError("inner Policy returned no PolicyDecision")
            # The contract's own canonical validation; no fallback on failure.
            action = execute_policy(_Fixed(chosen.action), decision)
            trace = chosen.analysis
        return PolicyDecision(action, GateAnalysis(GATE_VERSION, gate.reason, trace))

    def choose_action(self, decision: DecisionContext):
        return self.choose_action_with_analysis(decision).action
