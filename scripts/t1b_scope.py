"""T1 stage B: which actions the networks may decide (plan v3.1 section 1). Stdlib only.

A decision is `(table, families, chosen)`: its table, the families of its legal actions
and the family of the teacher's reply. The answer does not depend on any order.
"""

from collections.abc import Iterable
from dataclasses import dataclass

FAMILIES = ("discard", "chi", "pon", "reach", "ankan", "kakan", "daiminkan")
PARENT_ONLY = frozenset({"ron", "tsumo", "kyuushu_kyuuhai"})
CALLS = frozenset({"chi", "pon", "daiminkan"})


@dataclass(frozen=True)
class Scope:
    kept: tuple[str, ...]
    rounds: tuple[dict, ...]  # what each pass counted and dropped

    @property
    def heads(self) -> tuple[str, ...]:
        turn = ("turn",) if "discard" in self.kept else ()
        return turn + (("response",) if CALLS & set(self.kept) else ())

    def head(self, families: Iterable[str]) -> str | None:
        """The network that decides, or None if the parent does."""
        found = frozenset(families)
        if found - {"pass"} - set(self.kept):
            return None
        head = "turn" if "discard" in found else "response"
        return head if head in self.heads else None


def _support(decisions: list) -> dict[str, dict[str, int]]:
    out = {}
    for family in FAMILIES:
        offered, chosen, declined, n = set(), set(), set(), 0
        for table, families, taken in decisions:
            if family in families:
                n += 1
                offered.add(table)
                (chosen if taken == family else declined).add(table)
        out[family] = {
            "opportunities": n,
            "tables": len(offered),
            "chosen_tables": len(chosen),
            "declined_tables": len(declined),
        }
    return out


def _enough(family: str, support: dict, plan) -> bool:
    if support["opportunities"] < plan.min_opportunities:
        return False
    if family == "discard":  # one is always discarded: not choosing it says nothing
        return support["tables"] >= plan.min_tables
    least = min(support["chosen_tables"], support["declined_tables"])
    return least >= plan.min_tables


def decide(decisions: Iterable, unresolved: int, plan) -> Scope:
    """`decisions` are all restored choices but those of a declaration tile.

    `unresolved` choices have no known families, so each counts against every family.
    """
    every = [(table, frozenset(f), chosen) for table, f, chosen in decisions]
    first = _support(every)
    share, of = plan.max_unresolved
    dropped = {
        family
        for family in FAMILIES
        if unresolved * of > share * (first[family]["opportunities"] + unresolved)
    }
    rounds = [
        {
            "decisions": len(every),
            "unresolved": unresolved,
            "support": first,
            "dropped": sorted(dropped),
        }
    ]
    left = [d for d in every if not d[1] & (PARENT_ONLY | dropped)]
    while True:
        support = _support(left)
        now = {
            family
            for family in FAMILIES
            if family not in dropped and not _enough(family, support[family], plan)
        }
        rounds.append(
            {"decisions": len(left), "support": support, "dropped": sorted(now)}
        )
        if not now:
            break
        dropped |= now
        left = [d for d in left if not d[1] & now]
    return Scope(tuple(f for f in FAMILIES if f not in dropped), tuple(rounds))
