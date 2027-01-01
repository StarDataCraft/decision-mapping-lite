"""All the arithmetic behind a result. Pure functions, no text for people in here."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from core.model import limits, lines, named_options, score

RUNS = 4000
CLEAR_WIN = 0.75  # share of runs in which the leader must stay first to count as clear
WEAK_SCORE = 45  # out of 100
HIGH_RISK = 12  # severity x likelihood, out of 25
# How far a 1-5 score may be off, as a standard deviation, by how well it is grounded.
SCORE_SD = {"guess": 1.0, "some": 0.6, "firsthand": 0.3}
WEIGHT_SD = 0.3
WINDOW = {"none": 14, "month": 10, "week": 3}


def to100(x: float) -> float:
    return (x - 1) / 4 * 100


@dataclass
class Row:
    id: str
    name: str
    number: int
    score: float
    low: float
    high: float
    win: float
    reversibility: int
    risk: int
    blocked: list[str]
    status_quo: bool


@dataclass
class Flip:
    criterion: str
    now: int
    at: float
    up: bool


@dataclass
class Result:
    verdict: str
    rows: list[Row]
    lead: Row | None = None
    second: Row | None = None
    flips: list[Flip] = field(default_factory=list)
    check: tuple[str, str] | None = None  # (option name, criterion name) worth verifying first
    dominated: list[tuple[str, str]] = field(default_factory=list)  # (worse, better)
    unsteady: bool = False
    days: int = 14

    @property
    def target(self) -> Row | None:
        """The path to act on. Staying put teaches nothing, so when it is close, test the challenger."""
        if self.lead and self.lead.status_quo and self.second and self.verdict in ("test", "either"):
            return self.second
        return self.lead

    def row(self, oid: str | None) -> Row | None:
        return next((r for r in self.rows if r.id == oid), None)


def missing(doc: dict) -> list[tuple[str, int, dict]]:
    """What still stands between this document and a result: (code, step, details)."""
    out: list[tuple[str, int, dict]] = []
    opts = named_options(doc)
    if not doc["decision"].strip():
        out.append(("decision", 1, {}))
    if len(opts) < 2:
        out.append(("options", 2, {}))
    if len(doc["criteria"]) < 2:
        out.append(("criteria", 3, {}))
    for o in opts:
        gaps = sum(score(doc, o["id"], c["id"]) is None for c in doc["criteria"])
        gaps += sum(o[k] is None for k in ("reversibility", "severity", "likelihood"))
        if gaps:
            out.append(("scores", 4, {"name": o["name"], "n": gaps}))
    return out


def is_unsteady(doc: dict) -> bool:
    return doc["emotion"] == "intense" or (doc["sleep"] == "bad" and doc["emotion"] != "calm")


def risk(o: dict) -> int:
    return (o["severity"] or 0) * (o["likelihood"] or 0)


def analyze(doc: dict, runs: int = RUNS) -> Result | None:
    if [m for m in missing(doc) if m[0] != "decision"]:
        return None
    opts = named_options(doc)
    crit = doc["criteria"]
    known_limits = set(limits(doc))

    w = np.array([c["weight"] for c in crit], dtype=float)
    s = np.array([[score(doc, o["id"], c["id"]) for c in crit] for o in opts], dtype=float)
    base = s @ (w / w.sum())
    blocked = [[b for b in o["breaks"] if b in known_limits] for o in opts]
    open_ = np.array([not b for b in blocked])

    # Shake the weights and the scores together and count who comes first.
    rng = np.random.default_rng(7)
    sd = np.array([SCORE_SD[o["confidence"]] for o in opts])
    ws = w * np.exp(rng.normal(0, WEIGHT_SD, (runs, len(crit))))
    ws /= ws.sum(axis=1, keepdims=True)
    ss = np.clip(s + rng.normal(0, 1, (runs, *s.shape)) * sd[None, :, None], 1, 5)
    totals = np.einsum("roc,rc->ro", ss, ws)
    wins = np.zeros(len(opts))
    if open_.any():
        race = np.where(open_, totals + rng.normal(0, 1e-6, totals.shape), -np.inf)
        wins = np.bincount(race.argmax(axis=1), minlength=len(opts)) / runs

    numbers = {o["id"]: i + 1 for i, o in enumerate(doc["options"]) if o["name"].strip()}
    low, high = np.percentile(totals, [10, 90], axis=0)
    rows = [
        Row(
            id=o["id"],
            name=o["name"].strip(),
            number=numbers[o["id"]],
            score=to100(base[i]),
            low=min(to100(low[i]), to100(base[i])),
            high=max(to100(high[i]), to100(base[i])),
            win=float(wins[i]),
            reversibility=o["reversibility"],
            risk=risk(o),
            blocked=blocked[i],
            status_quo=o["status_quo"],
        )
        for i, o in enumerate(opts)
    ]
    order = sorted((i for i in range(len(opts)) if open_[i]), key=lambda i: (-base[i], -wins[i]))

    res = Result("blocked", rows, unsteady=is_unsteady(doc), days=WINDOW[doc["deadline"]])
    for i in range(len(opts)):
        for j in range(len(opts)):
            if i != j and open_[j] and (s[i] <= s[j]).all() and (s[i] < s[j]).any():
                res.dominated.append((rows[i].name, rows[j].name))
                break
    if not order:
        return res

    a = order[0]
    res.lead = rows[a]
    if len(order) > 1:
        b = order[1]
        res.second = rows[b]
        res.flips = _flips(crit, w, s[a] - s[b])
        pull = [(w[c] * sd[o], -abs(w[c]), opts[o]["name"].strip(), crit[c]["name"]) for o in (a, b) if not opts[o]["status_quo"] for c in range(len(crit))]
        best = max(pull, key=lambda p: p[0])
        res.check = (best[2], best[3])
    res.verdict = _verdict(res)
    return res


def _flips(crit: list[dict], w: np.ndarray, d: np.ndarray) -> list[Flip]:
    """For each criterion alone: the weight at which the runner-up would catch the leader."""
    gap = float(w @ d)
    out = []
    for c, wc, dc in zip(crit, w, d):
        if dc == 0 or gap <= 0:
            continue
        at = wc - gap / dc
        if 0 <= at <= 5:
            out.append(Flip(c["name"], int(wc), round(float(at), 1), bool(at > wc)))
    return sorted(out, key=lambda f: abs(f.at - f.now))


def _verdict(r: Result) -> str:
    a, b = r.lead, r.second
    hard = a.reversibility <= 2
    risky = a.risk >= HIGH_RISK
    if r.unsteady and (hard or risky) and not a.status_quo:
        return "steady"
    if a.score < WEAK_SCORE:
        return "weak"
    if a.win >= CLEAR_WIN and a.status_quo:
        return "stay"
    if a.win >= CLEAR_WIN:
        return "evidence" if hard or risky else "go"
    if b and min(a.reversibility, b.reversibility) >= 4 and max(a.risk, b.risk) < HIGH_RISK:
        return "either"
    return "test"


# ---------- reading the person's own words ----------

_NUM = re.compile(r"\d|[一二两三四五六七八九十百千半]+\s*(?:个|次|份|人|家|小时|天|周|月|篇|页|元|块|万)|\b(?:one|two|three|four|five|six|ten)\b", re.IGNORECASE)
_TIME = re.compile(
    r"天|周|星期|月|小时|分钟|年底|之前|以内|内|\b(?:days?|weeks?|months?|hours?|hrs?|minutes?|by|before|within|until)\b", re.IGNORECASE
)
_DO = re.compile(
    r"写|做|完成|提交|投|复盘|整理|联系|约|访谈|搭|上线|发布|练|准备|测试|记录|产出|交付|报名|申请|谈|问|存|"
    r"\b(?:build|ship|draft|write|test|submit|apply|review|schedule|interview|deliver|publish|call|ask|talk|save|finish|track|book)\b",
    re.IGNORECASE,
)


def concreteness(line: str) -> int:
    return 3 * bool(_NUM.search(line)) + 2 * bool(_TIME.search(line)) + 2 * bool(_DO.search(line))


def best_lever(o: dict) -> str:
    ls = lines(o["controls"])
    return max(ls, key=concreteness) if ls else ""


def signal_gaps(text: str) -> list[str]:
    """A usable signal has a number and a time limit."""
    if not text.strip():
        return ["empty"]
    gaps = []
    if not _NUM.search(text):
        gaps.append("number")
    if not _TIME.search(text):
        gaps.append("time")
    return gaps


def triggers(doc: dict, r: Result) -> list[str]:
    """Which situations apply, most pressing first. Used to choose the cards."""
    out = []
    target = next((o for o in doc["options"] if r.target and o["id"] == r.target.id), None)
    if r.unsteady:
        out.append("unsteady")
    if r.verdict in ("weak", "blocked"):
        out.append("stuck")
    if r.target and r.target.reversibility <= 2:
        out.append("hard_to_undo")
    if r.target and r.target.risk >= HIGH_RISK:
        out.append("high_risk")
    if target and target["confidence"] == "guess":
        out.append("guessing")
    if r.verdict in ("test", "either"):
        out.append("close")
    if target and r.verdict != "stay" and not lines(target["controls"]):
        out.append("no_lever")
    if target and r.verdict != "stay" and "empty" in signal_gaps(target["stop"]):
        out.append("no_stop")
    if doc["regret"] == "not_trying":
        out.append("fear_of_missing")
    if doc["regret"] == "failing":
        out.append("fear_of_failing")
    out.append("always")
    return out
