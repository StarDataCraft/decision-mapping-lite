"""What a path would change in the days someone actually lives."""
from __future__ import annotations

from dataclasses import dataclass

from core.model import mark, named_options

ENOUGH_DAYS = 3
CLEAR_GAP = 0.7


@dataclass
class Changes:
    more: list[str]
    less: list[str]
    against_now: bool  # True: compared with life now. False: what there is plenty or little of


def changes(doc: dict, oid: str) -> Changes:
    """Against life as it is now when that was scored, otherwise in absolute terms. Most important first."""
    now = next((o for o in named_options(doc) if o["status_quo"]), None)
    crit = doc["criteria"]
    mine = {c["id"]: mark(doc, oid, c["id"]) for c in crit}
    if now and now["id"] != oid:
        gap = {c["id"]: mine[c["id"]] - mark(doc, now["id"], c["id"]) for c in crit}
        against = True
    else:
        gap = {c["id"]: (1 if mine[c["id"]] >= 4 else -1 if mine[c["id"]] <= 2 else 0) for c in crit}
        against = False
    order = sorted(crit, key=lambda c: -abs(gap[c["id"]]) * c["weight"])
    return Changes(
        [c["name"] for c in order if gap[c["id"]] > 0], [c["name"] for c in order if gap[c["id"]] < 0], against
    )


@dataclass
class Tried:
    tried: int
    tried_mean: float
    usual: int
    usual_mean: float
    verdict: str  # none, few, no_usual, better, worse or same


def tried(doc: dict, oid: str) -> Tried:
    """Days lived that way against ordinary days."""
    a = [d["feel"] for d in doc["days"] if d["path"] == oid]
    b = [d["feel"] for d in doc["days"] if not d["path"]]
    ma, mb = (sum(x) / len(x) if x else 0.0 for x in (a, b))
    if not a:
        v = "none"
    elif len(a) < ENOUGH_DAYS:
        v = "few"
    elif not b:
        v = "no_usual"
    else:
        v = "better" if ma - mb >= CLEAR_GAP else "worse" if mb - ma >= CLEAR_GAP else "same"
    return Tried(len(a), ma, len(b), mb, v)
