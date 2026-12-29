"""T1 stage C: the seeds of the plans against the live ledger of Arena (ticket v3, §10).

Five allocations: one for each round, one for the screening, one for the main comparison.
The caller gives the ledger as it is on Arena's `seed-registry` branch now; nothing here
reserves or changes anything. All of them are RESERVED until their part of the stage is
over, and are marked COMMITTED or RETIRED after that, each with its own approval.

The rounds use other rules than the comparison, but the walls come from the same engine:
all five are in the domain of its hanchans, so that no wall is used twice.
"""

from collections.abc import Mapping
from pathlib import Path

from lisjong_arena import measurement_allocation_guard as guard
from lisjong_arena.heuristic_candidate_engine_aabb.development import DEVELOPMENT_SEEDS
from lisjong_arena.heuristic_candidate_engine_aabb.protocol import SEED_DOMAIN

from scripts import t1c_limits as limits

OWNER_ISSUE = "lisbun/lisjong-arena#654"
PROTOCOL = "miai-teacher-stage-c-v1"
POPULATION = "miai-teacher-stage-c"
ROUNDS = ("ROUND-1", "ROUND-2", "ROUND-3")
SCREENING, MAIN = "SCREENING", "MAIN"
USED = tuple(range(seed, seed + 1) for seed in DEVELOPMENT_SEEDS)


class SeedStop(RuntimeError):
    """The ledger does not say that these seeds are ours and unused."""


def splits_of(segment: str) -> tuple[str, ...]:
    """What has to be reserved when the segment starts, used or not."""
    if limits.part(segment) == limits.ASKING:
        return ROUNDS
    return (SCREENING, MAIN) if segment.startswith("main-") else (SCREENING,)


def require_measured(seeds: tuple[int, ...]) -> None:
    """Only the time is measured with them. They were never part of a comparison."""
    if tuple(seeds) != tuple(DEVELOPMENT_SEEDS):
        raise SeedStop("the time is measured with the known development seeds")


def _preset(split: str, seeds: tuple[int, ...]) -> guard.AllocationPreset:
    return guard.AllocationPreset(
        owner_issue=OWNER_ISSUE,
        protocol=PROTOCOL,
        seed_domain=SEED_DOMAIN,
        population=POPULATION,
        split=split,
        seeds=seeds,
        splits=((split, seeds),),
        split_sizes=(len(seeds),),
        used_ranges=USED,
    )


def authorize(
    ledger: Path,
    segment: str,
    seeds: Mapping[str, tuple[int, ...]],
    allocations: Mapping[str, str],
    *,
    arena_revision: str,
    learning_revision: str,
) -> dict[str, dict]:
    """The bindings that the segment runs under, by split, for its record.

    `seeds` come from the sealed plans and `allocations` are the identities that were
    reserved for them. Both name exactly the splits that the segment needs.
    """
    needed = splits_of(segment)
    if tuple(seeds) != needed or tuple(allocations) != needed:
        raise SeedStop("other splits than the segment needs")
    found = {}
    try:
        live = guard.load_live_ledger(ledger)
        for split in needed:
            # The ledger keeps them in order; the plan may not name another order.
            if list(seeds[split]) != sorted(seeds[split]):
                raise SeedStop("the seeds are not in the order of the ledger")
            binding, record = guard.authorize(
                live,
                allocations[split],
                _preset(split, tuple(seeds[split])),
                arena_revision=arena_revision,
            )
            if record["protocol_revision"] != learning_revision:
                raise SeedStop("reserved for another revision of the scripts")
            found[split] = binding
    except (guard.AllocationGuardError, OSError) as error:
        raise SeedStop(str(error)) from error
    return found
