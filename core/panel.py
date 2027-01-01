"""The schools of decision theory as a parliament: each reads the same answers by its own rule and votes.

Several schools share the same inputs, so the count shows how far a conclusion depends on
one's theory of choice. It is not a probability.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from core.analysis import HIGH_RISK, Result, Row
from core.model import guess, NONE, mark

CAMPS = ("reason", "bounded", "safety", "explore", "values")
LOSS = 2.0  # how much heavier a loss feels; published estimates range from about 1.3 to 2.25
CURVE = 0.88


@dataclass
class Seat:
    key: str
    camp: str
    vote: Row | None
    why: str  # code for the reason, see core.report
    extra: str = ""


@dataclass
class Panel:
    seats: list[Seat]
    votes: dict[str, int]  # option id -> votes, trusted camps counted twice
    winner: Row
    cast: int
    camps: dict[str, Row | None]  # camp -> the path it favours, None when it is split or silent
    kind: str  # clear, complicated, complex or chaotic
    felt: Row  # where loss aversion would pull
    reference: str | None  # name of the status quo used as the reference point


def _top(rows: list[Row], key) -> Row:
    return max(rows, key=lambda r: (key(r), r.score, -r.number))


def _ruinous(o: dict) -> bool:
    return guess(o, "reversibility") <= 2 and (guess(o, "severity") == 5 or (guess(o, "severity") == 4 and guess(o, "likelihood") >= 3))


def consult(doc: dict, r: Result | None) -> Panel | None:
    if r is None or r.lead is None or r.second is None:
        return None
    rows = [x for x in r.rows if not x.blocked]
    by_id = {x.id: x for x in rows}
    opts = {o["id"]: o for o in doc["options"]}
    crit = doc["criteria"]
    m = {x.id: np.array([mark(doc, x.id, c["id"]) for c in crit]) for x in rows}
    w = np.array([c["weight"] for c in crit], dtype=float)
    seats: list[Seat] = []

    def sit(key: str, camp: str, vote: Row | None, why: str = "", extra: str = "") -> None:
        seats.append(Seat(key, camp, vote, why or key, extra))

    # Work it out
    sit("utility", "reason", r.lead)
    sit("bayes", "reason", _top(rows, lambda x: x.win))
    sit("franklin", "reason", _top(rows, lambda x: m[x.id].mean()))
    flow = {x.id: sum(float(w @ np.sign(m[x.id] - m[y.id])) for y in rows if y is not x) for x in rows}
    sit("outrank", "reason", _top(rows, lambda x: flow[x.id]))

    # Good enough
    ok = [x for x in sorted(rows, key=lambda x: x.number) if (m[x.id] >= 3).all()]
    sit("simon", "bounded", ok[0] if ok else None, "simon" if ok else "simon_none")
    order = sorted(range(len(crit)), key=lambda i: -w[i])
    left, used = rows, ""
    for i in order:
        best = max(m[x.id][i] for x in left)
        kept = [x for x in left if m[x.id][i] == best]
        if len(kept) < len(left):
            used = crit[i]["name"]
        left = kept
        if len(left) == 1:
            break
    sit("takebest", "bounded", _top(left, lambda x: x.score) if used else None, "takebest" if used else "tie", used)
    gut = by_id.get(doc["gut"])
    trained = gut and opts[gut.id]["confidence"] == "firsthand"
    sit("klein", "bounded", gut if trained else None, "klein" if trained else "klein_no" if gut else "crossed" if doc["gut"] else "no_answer")

    # Stay in the game
    sit("wald", "safety", max(rows, key=lambda x: (tuple(sorted(m[x.id])), x.score, -x.number)))
    sit("savage", "safety", r.futures.best if r.futures else None, "savage" if r.futures else "todo_futures")
    safe = [x for x in rows if not _ruinous(opts[x.id])]
    sit("kelly", "safety", _top(safe, lambda x: x.score) if safe else None, "kelly" if safe else "kelly_none")

    # Find out by going
    sit("options", "explore", r.route.first if r.route else None, "options" if r.route else "todo_route")
    sit("friston", "explore", _top(rows, lambda x: x.score + (0 if x.status_quo else x.high - x.score)))
    light = [x for x in rows if guess(opts[x.id], "severity") <= 2 and x.risk < HIGH_RISK and not x.status_quo]
    sit("taleb", "explore", _top(light, lambda x: x.high) if light else None, "taleb" if light else "taleb_none")

    # Who you are
    sit("later", "values", r.selves.later if r.selves else None, "later" if r.selves else "todo_selves")
    for key in ("identity", "others", "friend"):
        pick = doc["picks"].get(key)
        vote = by_id.get(pick)
        sit(key, "values", vote, key if vote else "crossed" if pick else "no_answer")

    votes: Counter = Counter({x.id: 0 for x in rows})
    camps: dict[str, Row | None] = {}
    for camp in CAMPS:
        inside = Counter(s.vote.id for s in seats if s.camp == camp and s.vote)
        for k, n in inside.items():
            votes[k] += n * (2 if camp in doc["trust"] else 1)
        top = inside.most_common(2)
        camps[camp] = by_id[top[0][0]] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None

    # Prospect theory describes people rather than advising them, so it gets no seat, only a warning.
    quo = next((x for x in rows if x.status_quo), None)
    ref = m[quo.id] if quo else np.full(len(crit), 3.0)

    def feels(x: Row) -> float:
        d = m[x.id] - ref
        return float(w @ np.where(d >= 0, np.abs(d) ** CURVE, -LOSS * np.abs(d) ** CURVE))

    return Panel(
        seats=seats,
        votes=dict(votes),
        winner=_top(rows, lambda x: votes[x.id]),
        cast=sum(s.vote is not None for s in seats),
        camps=camps,
        kind=_kind(doc, r, opts),
        felt=_top(rows, feels),
        reference=quo.name if quo else None,
    )


def _kind(doc: dict, r: Result, opts: dict) -> str:
    """Snowden's Cynefin: what sort of problem is this, and so what sort of move fits it."""
    if r.unsteady and doc["deadline"] == "week":
        return "chaotic"
    if r.lead.win >= 0.95 and r.evpi < 1:
        return "clear"
    if "guess" in (opts[r.lead.id]["confidence"], opts[r.second.id]["confidence"]):
        return "complex"
    return "complicated"


def biases(doc: dict, r: Result, p: Panel) -> list[tuple[str, dict]]:
    """Pulls worth knowing about, as (code, names) pairs."""
    out: list[tuple[str, dict]] = []
    by_id = {x.id: x for x in r.rows}
    opts = {o["id"]: o for o in doc["options"]}
    if p.felt.id != r.lead.id:
        out.append(("loss", {"felt": p.felt.name, "lead": r.lead.name}))
    sunk = by_id.get(doc["sunk"]) if doc["sunk"] != NONE else None
    if sunk:
        out.append(("sunk", {"name": sunk.name}))
    quo = next((x for x in r.rows if x.status_quo), None)
    if quo and doc["reversal"] == "stay" and doc["gut"] == quo.id:
        out.append(("quo_gut", {"name": quo.name}))
    elif quo and doc["reversal"] == "stay" and r.lead.id == quo.id:
        out.append(("quo_lead", {"name": quo.name}))
    target = r.target
    seen = opts[target.id]["outside"]
    if seen is not None and seen <= 3 and target.score >= 50:
        out.append(("outside", {"name": target.name, "n": seen}))
    return out
