"""Issue #22: the one-player arms C2, C0 and E and their common exit Policy X. Player-safe.

Every arm is `GatedPolicy(X, inner)` (Issue #17 G-v1, unchanged): inside G the inner
Policy chooses, outside G the common exit Policy X does. Only the inner Policy differs:

    C2   the #19 full-TRAIN semantic model (`D3` requests), argmax, lowest action ID on ties
    C0   the #19 full-TRAIN local model (`D1` requests), the same choice rule
    E    reference: lowest post-discard shanten, then most visible ukeire, then lowest ID

X, in this order:

1. Tsumo when it is legal (no missed wins, also before a legal riichi).
2. After an accepted riichi: the tsumogiri discard (the only legal discard).
3. On the declaration discard (own riichi declared, not yet accepted): the legal discard
   with the most unseen copies of its waits, then the most wait kinds (unseen or not),
   then the lowest action ID. A candidate that does not leave the hand tenpai stops.
4. Riichi as soon as it is legal (no dama).
5. Otherwise the E rule over the legal discards. Closed kan and nine terminals are
   never chosen.

Inputs are the seat's `DecisionContext` only: own hand and drawn tile, public rivers,
dora indicators, the round and the exact legal set. Shanten, waits and visible ukeire
are lisjong `structural_efficiency` (standard, seven pairs, thirteen orphans; one
pre-discard `known_tile_counts` per decision, as in #19). Waits are lisjong
`effective_tile_types` (never a kind held four times; a single wait on four held copies
is not tenpai there); unseen counts are Policy-visible, not the live wall. The host
(Arena #637) owns the game, its legal sets and the rule facts.

Every arm decision carries an `ArmAnalysis`; `GateSummary` counts them per arm and
start. That analysis is Learning's own and never an objective game record.
"""

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from math import isfinite

from lisjong.policy_contract import (
    AnalysisTrace,
    AnkanAction,
    DecisionContext,
    DiscardAction,
    KyuushuKyuuhaiAction,
    PolicyDecision,
    RiichiAction,
    RiichiState,
    TsumoAction,
)
from lisjong.structural_efficiency import (
    StructuralShantenEvaluator,
    effective_tile_types,
    evaluate_post_discard_hands,
    known_tile_counts,
    ukeire_count,
)

from .discard_policy import C0, C2, Route, Version, _action, _request, _response, _route
from .monzen_gate import GATE_VERSION, GateAnalysis, GatedPolicy, Reason, closed_turn
from .semantic_features import request_v3
from .worker import MAX_RESPONSE, ScoreProcess, WorkerError

ARMS = ("C2", "C0", "E")
MODEL_VERSIONS = {"C0": C0, "C2": C2}
MAX_MODEL_BYTES = 1024  # the worker reads one model line of at most 1025 bytes
SUMMARY_SCHEMA = "lisjong-learning-one-player-gate-summary-v1"

# The only actions of a one-player decision. Reactions (pass, ron, calls) never occur.
_ONE_PLAYER_ACTIONS = (
    DiscardAction,
    RiichiAction,
    TsumoAction,
    AnkanAction,
    KyuushuKyuuhaiAction,
)


def check_batch_model(model: bytes, expected_sha256: str, version: Version) -> None:
    """The exact approved #19 model bytes of `version`, one framed line. Before any use."""
    if version not in (C0, C2):
        raise ValueError("not a one-player model version")
    if (
        type(model) is not bytes
        or type(expected_sha256) is not str
        or len(model) > MAX_MODEL_BYTES
        or sha256(model).hexdigest() != expected_sha256
        or not model.startswith(version.model)
        or model.count(b"\n") != 1
        or not model.endswith(b"\n")
    ):
        raise ValueError("unexpected model identity or framing")


def _discards(d: DecisionContext) -> list[DiscardAction]:
    if not all(isinstance(a, _ONE_PLAYER_ACTIONS) for a in d.legal_actions):
        raise ValueError("not a one-player decision")
    discards = [a for a in d.legal_actions if type(a) is DiscardAction]
    if not discards:
        raise ValueError("a one-player decision needs a legal discard")
    return discards


def reference_choice(
    d: DecisionContext, candidates: list[DiscardAction]
) -> DiscardAction:
    """E: lowest post-discard shanten, then most visible ukeire, then lowest action ID."""
    evaluator = StructuralShantenEvaluator()
    known = known_tile_counts(d.input)  # before the discard, shared by every candidate
    post = evaluate_post_discard_hands(d.input, candidates, evaluator)
    low = min(e.post_discard_shanten for e in post)
    return min(
        (
            -ukeire_count(e.post_discard_hand, known, low, evaluator),
            _action(e.action),
            e.action,
        )
        for e in post
        if e.post_discard_shanten == low
    )[2]


def declaration_choice(
    d: DecisionContext, candidates: list[DiscardAction]
) -> DiscardAction:
    """X on the declaration discard: unseen wait copies, wait kinds, lowest action ID."""
    evaluator = StructuralShantenEvaluator()
    known = known_tile_counts(d.input)
    keys = []
    for e in evaluate_post_discard_hands(d.input, candidates, evaluator):
        if e.post_discard_shanten != 0:
            raise ValueError("a declaration discard must leave the hand tenpai")
        hand = e.post_discard_hand
        waits = effective_tile_types(hand, 0, evaluator)
        if not waits:
            raise ValueError("a declaration discard must leave a wait")
        unseen = ukeire_count(hand, known, 0, evaluator)
        keys.append((-unseen, -len(waits), _action(e.action), e.action))
    return min(keys)[3]


class ExitPolicy:
    """X: the common Policy outside G. Stateless; fails closed on a foreign decision."""

    def choose_action(self, d: DecisionContext):
        discards = _discards(d)
        riichi = d.input.players[d.input.self_seat].riichi
        kinds = {type(a) for a in d.legal_actions}
        if riichi is RiichiState.DECLARED and kinds != {DiscardAction}:
            raise ValueError("the declaration discard offers discards only")
        if riichi is RiichiState.ACCEPTED and kinds - {
            DiscardAction,
            TsumoAction,
            AnkanAction,
        }:
            raise ValueError("after riichi only tsumogiri, tsumo or closed kan")
        tsumo = [a for a in d.legal_actions if type(a) is TsumoAction]
        if len(tsumo) > 1:
            raise ValueError("more than one tsumo action")
        if tsumo:
            return tsumo[0]
        if riichi is RiichiState.ACCEPTED:
            if len(discards) != 1 or not discards[0].tsumogiri:
                raise ValueError("after riichi only the tsumogiri discard is legal")
            return discards[0]
        if riichi is RiichiState.DECLARED:
            return declaration_choice(d, discards)
        declare = [a for a in d.legal_actions if type(a) is RiichiAction]
        if declare:
            return declare[0]
        return reference_choice(d, discards)


class ReferencePolicy:
    """E inside G. Stateless."""

    def choose_action(self, d: DecisionContext):
        return reference_choice(d, _discards(d))


class _ModelPolicy:
    """C0 or C2 inside G: one #19 request per decision on the arm's own score stream."""

    def __init__(self, version: Version, stream: ScoreProcess):
        self._version = version
        self._stream = stream

    def choose_action_with_analysis(self, d: DecisionContext) -> PolicyDecision:
        if _route(d) is not Route.MODEL:
            raise ValueError("a model is asked only on model-route decisions")
        request, actions = request_v3(d) if self._version is C2 else _request(d)
        self._stream.write(request)
        self._stream.flush()
        return _response(self._stream.readline(MAX_RESPONSE), actions)

    def choose_action(self, d: DecisionContext):
        return self.choose_action_with_analysis(d).action


class Stage(Enum):
    """The counting unit of a decision, by the seat's own riichi state."""

    TURN = "turn"  # a drawn-tile turn before any riichi
    DECLARATION = "declaration"  # the declaration discard, a fresh decision
    RIICHI = "riichi"  # after the riichi is accepted


_STAGES = {
    RiichiState.NONE: Stage.TURN,
    RiichiState.DECLARED: Stage.DECLARATION,
    RiichiState.ACCEPTED: Stage.RIICHI,
}


@dataclass(frozen=True, slots=True)
class ArmAnalysis(AnalysisTrace):
    arm: str
    gate: GateAnalysis
    stage: Stage
    # Turns only: some legal discard leaves the hand tenpai (G-v1 `closed_turn`,
    # lisjong shanten). None on other stages.
    tenpai_discard: bool | None


class ArmPolicy:
    """One arm for one start. Errors abort its worker; nothing falls back to X or E.

    C0 and C2 own one worker `score` stream (model checked before spawning). Use the
    arm as a context manager: a clean worker exit is required at the end.

    The class attributes are the v1 arm table. `one_player_arms_v2` (Issue #29)
    subclasses with its own; v1 arms and behaviour stay as they are.
    """

    arms = ARMS
    model_versions = MODEL_VERSIONS
    rule_policies = {"E": ReferencePolicy}  # arms without a worker or model

    def __init__(
        self,
        arm: str,
        *,
        worker=None,
        model: bytes | None = None,
        expected_sha256: str | None = None,
        timeout: float | None = None,
        record: bool = False,
    ):
        if arm not in self.arms:
            raise ValueError("unknown one-player arm")
        self.arm = arm
        self.process = None
        if arm in self.rule_policies:
            if (worker, model, expected_sha256, timeout) != (None,) * 4 or record:
                raise ValueError(f"arm {arm} takes no worker or model")
            inner = self.rule_policies[arm]()
        else:
            version = self.model_versions[arm]
            check_batch_model(model, expected_sha256, version)  # before spawning
            if not isinstance(timeout, (int, float)) or not isfinite(timeout):
                raise ValueError("a finite worker timeout is required")
            self.process = ScoreProcess(worker, timeout=timeout, record=record)
            try:
                self.process.write(model)
                self.process.flush()
                if self.process.readline(16) != b"READY1\n":
                    raise WorkerError("worker did not accept the model")
            except BaseException:
                self.process.abort()
                raise
            inner = _ModelPolicy(version, self.process)
        self._gated = GatedPolicy(ExitPolicy(), inner)

    def choose_action_with_analysis(self, d: DecisionContext) -> PolicyDecision:
        if self.process is not None:
            self.process._require_open()
        try:
            chosen = self._gated.choose_action_with_analysis(d)
            stage = _STAGES[d.input.players[d.input.self_seat].riichi]
            turn = closed_turn(d) if stage is Stage.TURN else None
            if stage is Stage.TURN and turn is None:
                raise ValueError("a one-player turn has a drawn tile and no melds")
            tenpai = None if turn is None else turn.tenpai_discard
            analysis = ArmAnalysis(self.arm, chosen.analysis, stage, tenpai)
        except BaseException:
            if self.process is not None:
                self.process.abort()
            raise
        return PolicyDecision(chosen.action, analysis)

    def choose_action(self, d: DecisionContext):
        return self.choose_action_with_analysis(d).action

    def close(self) -> None:
        if self.process is not None:
            self.process.close()

    def abort(self) -> None:
        if self.process is not None:
            self.process.abort()

    @property
    def usage(self) -> dict | None:
        """Worker CPU seconds and peak RSS once closed or aborted; None for E."""
        return None if self.process is None else self.process.usage

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if self.process is not None:
            self.process.__exit__(kind, value, traceback)


def create_arm(arm: str, **kwargs) -> ArmPolicy:
    """A new arm Policy; the host creates one per arm and start."""
    return ArmPolicy(arm, **kwargs)


class GateSummary:
    """`DecisionTraceSink` for one arm and start: stages, G reasons and re-entries.

    A re-entry is a G decision after an earlier turn with a legal structurally tenpai
    discard (the #17 definition). Counts only; foreign analyses are refused.
    """

    arms = ARMS
    schema = SUMMARY_SCHEMA

    def __init__(self, arm: str):
        if arm not in self.arms:
            raise ValueError("unknown one-player arm")
        self._arm = arm
        self._stages = dict.fromkeys(Stage, 0)
        self._reasons = dict.fromkeys(Reason, 0)
        self._reentries = 0
        self._tenpai_seen = False

    def on_decision(self, trace) -> None:
        a = trace.analysis
        if (
            type(a) is not ArmAnalysis
            or a.arm != self._arm
            or type(a.gate) is not GateAnalysis
            or a.gate.gate != GATE_VERSION
            or type(a.stage) is not Stage
        ):
            raise ValueError("not a one-player arm analysis of this arm")
        if (a.stage is Stage.TURN) != (a.tenpai_discard is not None):
            raise ValueError("tenpai facts exist on turns only")
        if a.gate.reason is Reason.IN_G:
            if a.stage is not Stage.TURN:
                raise ValueError("G holds only turns before riichi")
            self._reentries += self._tenpai_seen
        self._stages[a.stage] += 1
        self._reasons[a.gate.reason] += 1
        self._tenpai_seen |= bool(a.tenpai_discard)

    def document(self) -> dict:
        return {
            "schema": self.schema,
            "gate": GATE_VERSION,
            "arm": self._arm,
            "decisions": sum(self._stages.values()),
            "stages": {s.value: n for s, n in self._stages.items()},
            "reasons": {r.value: n for r, n in self._reasons.items()},
            "g_decisions": self._reasons[Reason.IN_G],
            "reentries": self._reentries,
        }
