"""Public interface for an execution host such as Arena. Import only this module.

A host binds an exact clean checkout of this repository, a worker binary and a model by
SHA-256, then for every game and seat:

- creates a new `WorkerPolicy(parent, model, sha256, (worker,), timeout=...)` with a new
  stateless parent Policy, and uses it as a context manager: a clean exit is required
  after the game (`WorkerError` otherwise) and any error kills and reaps the worker;
- passes a new `DecisionSummary` to `execute_policy_with_trace` for that seat, and stores
  `document()` as Learning analysis, apart from objective game records;
- reads `usage` after the game: the worker's CPU seconds and peak RSS (on Linux an
  upper bound that includes the parent's image before exec).

`compare_parent=True` also records the parent's choice on model decisions, for the
disagreement rate. It never changes the action. Inputs are the player-safe
`DecisionContext` only.

`DecisionSummary.document()` (`SUMMARY_SCHEMA`) always satisfies: the route counts sum to
`decisions`; `model_decisions` is the `model` route; `parent_disagreements <=
parent_compared <= model_decisions`, with `parent_compared == model_decisions` when the
seat used `compare_parent=True`. A host may check these relations; their meaning stays
here and changes only with a new `SUMMARY_SCHEMA`.

Loading: `adapters` is a namespace package (no `__init__.py`). A host imports this module
from the bound files only: every file under `adapters/` must equal the commit's blob, so
extra files such as `__pycache__` are refused; run this repository's tests with `python -B`.
"""

from .discard_policy import SUMMARY_SCHEMA, DecisionSummary
from .worker import WorkerError, WorkerPolicy

INTERFACE_VERSION = "lisjong-learning-host-v1"

__all__ = [
    "INTERFACE_VERSION",
    "SUMMARY_SCHEMA",
    "DecisionSummary",
    "WorkerError",
    "WorkerPolicy",
]
