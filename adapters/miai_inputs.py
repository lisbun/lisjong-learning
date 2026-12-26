"""T1 stage B: the inputs of the two networks, for training and for play alike.

The shared 350 columns and the candidate columns (discard M1, reaction R1) are lisjong's.
Added here: the riichi of a turn as one more candidate. It copies the row of the legal
declaration tile with the most acceptance (the smallest action number of a tie) and sets
the last column. Only what the seat sees at its decision is read.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from lisjong.action_vocabulary import encode_action
from lisjong.learning.candidate_encoding import CANDIDATE_BLOCK_OFFSETS
from lisjong.learning.features import FEATURE_DIMENSION, build_player_safe_feature
from lisjong.learning.l2a_encoding import ENCODING_M1, ENCODING_R1
from lisjong.policy_contract import (
    ChiAction,
    DecisionContext,
    DiscardAction,
    InternalAction,
    PassAction,
    PonAction,
    RiichiAction,
)

SHARED = FEATURE_DIMENSION
COLUMNS = {"turn": ENCODING_M1.dimension + 1, "response": ENCODING_R1.dimension}
_UKEIRE = CANDIDATE_BLOCK_OFFSETS["current_ukeire"]
_TURN = (DiscardAction, RiichiAction)
_RESPONSE = (PassAction, ChiAction, PonAction)


class InputError(ValueError):
    """The decision does not belong to this network. Nothing is guessed."""


@dataclass(frozen=True)
class Inputs:
    head: str
    ids: tuple[int, ...]  # action numbers, ascending
    actions: tuple[InternalAction, ...]
    shared: tuple[float, ...]
    rows: tuple[tuple[float, ...], ...]
    riichi_tile: DiscardAction | None  # whose row the riichi copies


def _turn(decision: DecisionContext, declarations: Sequence[DiscardAction]):
    discards = tuple(a for a in decision.legal_actions if type(a) is DiscardAction)
    encoded = ENCODING_M1.encode(DecisionContext(decision.input, discards))
    rows = dict(zip(encoded.actions, encoded.vectors, strict=True))
    out = {action: (*row, 0.0) for action, row in rows.items()}
    riichi = [a for a in decision.legal_actions if type(a) is RiichiAction]
    if bool(riichi) != bool(declarations) or not set(declarations) <= set(rows):
        raise InputError("the declaration tiles do not belong to this decision")
    if not riichi:
        return out, None
    tile = min(declarations, key=lambda a: (-rows[a][_UKEIRE], encode_action(a)))
    out[riichi[0]] = (*rows[tile], 1.0)
    return out, tile


def encode(
    decision: DecisionContext, declarations: Sequence[DiscardAction] = ()
) -> Inputs:
    """`declarations` are the legal tiles of a riichi, if one is legal."""
    legal, tile = decision.legal_actions, None
    if any(type(a) is DiscardAction for a in legal):
        head, known = "turn", _TURN
    else:
        head, known = "response", _RESPONSE
    if len(legal) < 2 or any(type(a) not in known for a in legal):
        raise InputError("an action that the networks do not decide")
    if head == "turn":
        rows, tile = _turn(decision, declarations)
    else:
        encoded = ENCODING_R1.encode(decision)
        rows = dict(zip(encoded.actions, encoded.vectors, strict=True))
    if set(rows) != set(legal):
        raise InputError("the candidates are not the legal actions")
    order = sorted((encode_action(action), action) for action in rows)
    return Inputs(
        head,
        tuple(i for i, _ in order),
        tuple(a for _, a in order),
        tuple(build_player_safe_feature(decision.input)),
        tuple(rows[a] for _, a in order),
        tile,
    )
