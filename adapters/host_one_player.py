"""Public one-player interface for an execution host (Arena #637). Import only this module.

Issue #22. A host binds an exact clean checkout of this repository, the #19 worker
binary and the two #19 full-TRAIN models by SHA-256, then for every start and arm:

- creates a new arm with `create_arm("C2" | "C0", worker=(path,), model=bytes,
  expected_sha256=hex, timeout=seconds)` or `create_arm("E")`, and uses it as a context
  manager: a clean worker exit is required after the start (`WorkerError` otherwise) and
  any error kills and reaps the worker; nothing falls back to another Policy;
- passes a new `GateSummary(arm)` to `execute_policy_with_trace` for every decision of
  that start, and stores `document()` as Learning analysis, apart from objective records;
- reads `usage` after the start: the worker's CPU seconds and peak RSS (None for E).

Inputs are the seat's player-safe `DecisionContext` only. The host owns the one-player
game: the wall, the legal sets (discards; riichi; tsumo; closed kan and nine terminals
where they apply; the declaration discard as a fresh decision with the own riichi
declared, whose legal discards all keep the hand tenpai; tsumogiri, and tsumo, after
the riichi is accepted), scoring and every objective fact. A decision with any other
action type, or a declaration discard that lisjong does not see as tenpai with a wait,
fails closed.

`GateSummary.document()` (`SUMMARY_SCHEMA`) always satisfies: the stage counts and the
reason counts each sum to `decisions`; `g_decisions` is the `in_g` reason count, all on
the `turn` stage; `reentries <= g_decisions`. A host may check these relations; their
meaning stays here and changes only with a new `SUMMARY_SCHEMA`.

Loading: as for `adapters.host` (host-v1, unchanged): `adapters` is a namespace package,
every file under `adapters/` must equal the commit's blob; run tests with `python -B`.
"""

from .one_player_policies import (
    ARMS,
    MODEL_VERSIONS,
    SUMMARY_SCHEMA,
    ArmAnalysis,
    ArmPolicy,
    GateSummary,
    Stage,
    create_arm,
)
from .worker import WorkerError

INTERFACE_VERSION = "lisjong-learning-one-player-host-v1"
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
