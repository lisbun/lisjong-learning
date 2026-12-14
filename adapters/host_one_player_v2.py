"""Public one-player interface v2 for an execution host (Issue #29, S3). Import only this.

The contract of `adapters.host_one_player` (v1, unchanged) with another arm table. A host
binds an exact clean checkout of this repository, the installed lisjong, one worker binary
and the two model files by SHA-256, then for every start and arm:

- creates a new arm with `create_arm("M2" | "M0", worker=(path,), model=bytes,
  expected_sha256=hex, timeout=seconds)`, `create_arm("E")` or `create_arm("HS")`, and
  uses it as a context manager. M2 and M0 have the same model header: only the host's
  SHA-256 binding keeps them apart;
- creates one new `GateSummary(arm)` per start and arm, passes it to
  `execute_policy_with_trace` for every decision of the start, and stores its
  `document()` as Learning analysis, apart from objective records;
- reads `usage` after the start (None for E and HS).

Inputs, legal sets by stage, failures, the relations inside `document()` and the loading
rules are those of v1. `document()` carries this version's `SUMMARY_SCHEMA`.
"""

from .one_player_arms_v2 import (
    ARMS,
    MODEL_VERSIONS,
    SUMMARY_SCHEMA,
    create_arm,
)
from .one_player_arms_v2 import ArmPolicyV2 as ArmPolicy
from .one_player_arms_v2 import GateSummaryV2 as GateSummary
from .one_player_policies import ArmAnalysis, Stage
from .worker import WorkerError

INTERFACE_VERSION = "lisjong-learning-one-player-host-v2"
MODEL_HEADERS = {arm: version.model for arm, version in MODEL_VERSIONS.items()}

__all__ = [
    "ARMS",
    "INTERFACE_VERSION",
    "MODEL_HEADERS",
    "SUMMARY_SCHEMA",
    "ArmAnalysis",
    "ArmPolicy",
    "GateSummary",
    "Stage",
    "WorkerError",
    "create_arm",
]
