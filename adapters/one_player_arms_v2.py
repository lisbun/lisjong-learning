"""Issue #29 (S3): the one-player arms M2, M0, E and HS. Player-safe.

The gate G-v1, the exit Policy X, the stages, the `D3` requests and the choice rules are
those of Issue #22 (`one_player_policies`, unchanged). Only the arm table differs:

    M2   the S2 full-TRAIN semantic model (Issue #25), argmax, lowest action ID on ties
    M0   the #19 full-TRAIN semantic model; the arm named C2 in Issue #22 / Arena #637
    E    reference: lowest post-discard shanten, then most visible ukeire, then lowest ID
    HS   lisjong `PlacementAwareSpeedCallPolicy()` without settings: the fixed
         four-player parent (docs/monzen-gate.md), asked for its discard inside G

M2 and M0 share one model format, so a header cannot tell them apart: the host binds each
by its SHA-256. HS is a new, stateless instance per arm and keeps its own tie-breaks. It
answers inside G only; riichi, waits, calls and defence never reach it, so the arm is not
the whole Heuristic Stable and says nothing about it. Its revision is the installed
lisjong, which the host binds. HS's own analysis is kept by neither the arm nor the
summary.
"""

from lisjong.policies import PlacementAwareSpeedCallPolicy
from lisjong.policy_contract import DecisionContext, DiscardAction, execute_policy

from .discard_policy import C2
from .one_player_policies import ArmPolicy, GateSummary, ReferencePolicy

ARMS = ("M2", "M0", "E", "HS")
MODEL_VERSIONS = {"M2": C2, "M0": C2}
SUMMARY_SCHEMA = "lisjong-learning-one-player-gate-summary-v2"


class ParentDiscardPolicy:
    """HS inside G: the fixed parent's own choice for the same decision, unchanged."""

    def __init__(self):
        self._parent = PlacementAwareSpeedCallPolicy()

    def choose_action(self, d: DecisionContext):
        action = execute_policy(self._parent, d)
        if type(action) is not DiscardAction:
            raise ValueError("HS must answer a G decision with a discard")
        return action


class ArmPolicyV2(ArmPolicy):
    """`ArmPolicy` over the S3 arms: same gate, exit Policy, lifecycle and failures."""

    arms = ARMS
    model_versions = MODEL_VERSIONS
    rule_policies = {"E": ReferencePolicy, "HS": ParentDiscardPolicy}


class GateSummaryV2(GateSummary):
    """`GateSummary` over the S3 arms: the same counts under their own schema."""

    arms = ARMS
    schema = SUMMARY_SCHEMA


def create_arm(arm: str, **kwargs) -> ArmPolicyV2:
    """A new arm Policy; the host creates one per arm and start."""
    return ArmPolicyV2(arm, **kwargs)
