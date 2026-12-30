"""T1 stage C: one process for one segment, started by `t1c_launch` inside its limits.

    python -B -m scripts.t1c_step next CONFIG       what may come next; plays nothing
    python -B -m scripts.t1c_step perform CONFIG    the segment of the last attempt
    python -B -m scripts.t1c_step report CONFIG     the results, once the part is over

Every command first compares this computer with the pins of the config: the revisions,
clean checkouts, Python, PyTorch, the teacher's and the engine's environment. `next` also
asks the ledger. Only `report` prints a result, and only within every limit.
"""

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import _lisjong_native
import lisjong_arena
from lisjong_arena.heuristic_candidate_engine_aabb.kyoku_record import canonical_line
from lisjong_arena.miai_teacher import block

from scripts import s2_launch as sl
from scripts import t1b_run as tr
from scripts import t1c_config as tc
from scripts import t1c_limits as limits
from scripts import t1c_plan as plan
from scripts import t1c_rounds as rounds
from scripts import t1c_seeds as seeds
from scripts import t1c_stable as stable
from scripts import t1c_store as store

ROOT = Path(__file__).resolve().parents[1]


class StepStop(RuntimeError):
    """This is not what was fixed."""


def _plan(kind: type, value: dict, *tuples: str):
    """A plan from JSON. `sizes` is not a field here: they are those of the ticket."""
    fields = kind.__dataclass_fields__.keys() - {"sizes"}
    if type(value) is not dict or value.keys() != fields:
        raise StepStop(f"{kind.__name__}: other fields")
    lists = {name: tuple(value[name]) for name in tuples}
    if "rounds" in lists:
        lists["rounds"] = tuple(map(tuple, lists["rounds"]))
    return kind(**{**value, **lists})


def asking(config: tc.Config) -> rounds.Run:
    paths = config.paths
    return rounds.Run(
        plan=_plan(rounds.Plan, config.asking, "measured", "rounds"),
        root=paths["root"],
        work=paths["work"],
        m0=paths["m0"],
        stage_b=paths["stage_b"],
        bot=tr.read_bot(str(paths["bot"])),
        wheel_path=str(paths["wheel"]),
    )


def comparison(config: tc.Config) -> stable.Run:
    main = config.main and _plan(stable.MainPlan, config.main, "seeds")
    return stable.Run(
        _plan(stable.StablePlan, config.stable, "measured", "screening"),
        asking(config),
        str(config.paths["wheel"]),
        main,
    )


def run_of(config: tc.Config):
    """(module, run): both parts have the same `state`, `identity` and `perform`."""
    if config.part == limits.ASKING:
        return rounds, asking(config)
    return stable, comparison(config)


def identities(config: tc.Config, run) -> dict[str, str]:
    paths, pins, sealed = config.paths, config.pins, run.plan
    if (paths["learning"].resolve(), paths["arena"].resolve()) != (
        ROOT,
        Path(lisjong_arena.__file__).resolve().parents[2],
    ):
        raise StepStop("this code is not the one of the config")
    found = {
        "learning": sl.git(paths["learning"], "rev-parse", "HEAD"),
        "arena": sl.git(paths["arena"], "rev-parse", "HEAD"),
        "lisjong": _lisjong_native.SOURCE_REVISION,
        "python": platform.python_version(),
        "torch": version("torch"),
    }
    for name, value in found.items():
        if value != pins[name]:
            raise StepStop(f"{name} is not the pinned one")
    for name in ("learning", "arena"):
        if sl.git(paths[name], "status", "--porcelain") != "":
            raise StepStop(f"the checkout of {name} is not clean")
    if sealed.arena_revision != found["arena"]:
        raise StepStop("the plan was made for another Arena")
    measured = block.measure_environment(str(paths["wheel"]))
    if canonical_line(measured) != sealed.environment:
        raise StepStop("the plan was made for another environment")
    seeds.require_measured(sealed.measured)
    return found


def _seeds_of(config: tc.Config, run, segment: str) -> dict[str, tuple[int, ...]]:
    """From the sealed plans alone."""
    if config.part == limits.ASKING:
        return dict(zip(seeds.ROUNDS, run.plan.rounds, strict=True))
    found = {seeds.SCREENING: run.plan.screening}
    if segment.startswith("main-"):
        found[seeds.MAIN] = run.main.seeds
    return found


def _authorized(config: tc.Config, run, segment: str) -> dict[str, dict]:
    needed = seeds.splits_of(segment)
    if not set(needed) <= set(config.allocations):
        raise StepStop("an allocation is missing in the config")
    return seeds.authorize(
        config.paths["ledger"],
        segment,
        _seeds_of(config, run, segment),
        {split: config.allocations[split] for split in needed},
        arena_revision=config.pins["arena"],
        learning_revision=config.pins["learning"],
    )


def following(config: tc.Config) -> dict:
    """What `t1c_store.begin` has to record, or why nothing begins."""
    module, run = run_of(config)
    identities(config, run)
    at = module.state(run)
    seal = getattr(at, "seal", None)
    if at.next is None:
        return {"segment": None, "seal": seal}
    if limits.part(at.next) != config.part:
        raise StepStop("a segment of the other part")
    return {
        "segment": at.next,
        "seal": None,
        **module.identity(run, at),
        "bindings": _authorized(config, run, at.next),
    }


def perform(config: tc.Config) -> dict:
    module, run = run_of(config)
    identities(config, run)
    attempts = store.journal(run.root)
    if not attempts:
        raise StepStop("no attempt was recorded")
    return module.perform(run, attempts[-1])


def report(config: tc.Config) -> dict:
    """Counts and verdicts. `within` first: a result over a limit is none."""
    module, run = run_of(config)
    identities(config, run)
    used = limits.within(run.root)
    at = module.state(run)
    if at.next is not None or getattr(at, "seal", None) is not None:
        raise StepStop("the part is not over")
    seconds = {"used_seconds": dict(used.seconds), "stored_bytes": used.stored_bytes}
    if config.part == limits.STABLE:
        return {**seconds, **stable.result(run)}
    names = ("round", "update", "agreed", "added", "by_family", "models")
    found = []
    for number in range(1, plan.ROUNDS + 1):
        if not (run.root / rounds.back(number) / "confirmed.json").exists():
            break
        one = rounds._last(run, rounds.back(number))
        verdict = json.loads(rounds._read(run, one, "verdict"))
        found.append({name: verdict[name] for name in names})
    return {
        **seconds,
        "asking_plan": run.plan.digest,
        "confirmations": at.after,
        "model": dict(at.models[-1]),
        "rounds": found,
    }


COMMANDS = {"next": following, "perform": perform, "report": report}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    tr.forbid_network()
    tr.fit.one_thread()
    print(json.dumps(COMMANDS[args.command](tc.load(args.config)), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
