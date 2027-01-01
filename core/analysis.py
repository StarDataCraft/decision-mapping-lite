"""All the arithmetic behind a result. Pure functions, no text for people in here."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from core.model import MIDDLE, first_mark, guess, limits, lines, mark, named_options, second_round_done

RUNS = 4000
CLEAR_WIN = 0.75  # share of runs in which the leader must stay first to count as clear
WEAK_SCORE = 45  # out of 100
HIGH_RISK = 12  # severity x likelihood, out of 25
# How far a 1-5 score may be off, as a standard deviation, by how well it is grounded.
SCORE_SD = {"guess": 1.0, "some": 0.6, "firsthand": 0.3}
WEIGHT_SD = 0.3
SWITCH_COST = 3  # points lost when a path is tried and then left for another
ROUTE_GAIN = 2  # points by which another first step must beat the leader to change the advice
ENOUGH, WORTH_IT = 2, 6  # points: below the first, more information is hardly worth it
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
    sure: bool = True  # False when the person never said whether this can be undone


@dataclass
class Flip:
    criterion: str
    now: int
    at: float
    up: bool


@dataclass
class Route:
    """Paths in sequence: what each first step is worth once the ways out are counted."""
    first: Row
    then: Row | None
    closes: list[Row]
    values: dict[str, float]  # option id -> value as a first step, 0-100
    holds: bool


@dataclass
class Futures:
    best: Row  # smallest worst-case regret
    regret: dict[str, float]  # option id -> largest gap to the best path, in marks
    where: dict[str, str]  # option id -> the future in which that gap occurs
    holds: bool


@dataclass
class Selves:
    later: Row  # the leader under the weights of ten years on
    shared: Row  # the path whose lower score across both selves is highest
    scores: dict[str, float]
    holds: bool


@dataclass
class Again:
    drift: float  # typical gap between the two rounds, in marks
    first_lead: str
    widest: tuple[str, str, int, int]  # option, criterion, first mark, second mark
    holds: bool


@dataclass
class Result:
    verdict: str
    rows: list[Row]
    lead: Row | None = None
    second: Row | None = None
    flips: list[Flip] = field(default_factory=list)
    check: tuple[str, str] | None = None  # (option name, criterion name) worth verifying first
    kind: str | None = None
    dominated: list[tuple[str, str]] = field(default_factory=list)  # (worse, better)
    unsteady: bool = False
    days: int = 14
    evpi: float = 0.0  # points expected from removing all doubt; the most that checking can add
    route: Route | None = None
    futures: Futures | None = None
    selves: Selves | None = None
    again: Again | None = None

    @property
    def tests(self) -> list:
        return [self.route, self.futures, self.selves, self.again]

    @property
    def target(self) -> Row | None:
        """The path to act on. Staying put teaches nothing, so when it is close, test the challenger."""
        if self.verdict == "route":
            return self.route.first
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
    return out


def differences(doc: dict) -> int:
    """How many marks stand out from the middle."""
    return sum(first_mark(doc, o["id"], c["id"]) != MIDDLE for o in named_options(doc) for c in doc["criteria"])


def all_alike(doc: dict) -> bool:
    """True while no path has been marked as different from another. Untouched marks count as the middle."""
    return len({tuple(first_mark(doc, o["id"], c["id"]) for c in doc["criteria"]) for o in named_options(doc)}) <= 1


def is_unsteady(doc: dict) -> bool:
    return doc["emotion"] == "intense" or (doc["sleep"] == "bad" and doc["emotion"] != "calm")


def risk(o: dict) -> int:
    return guess(o, "severity") * guess(o, "likelihood")


def analyze(doc: dict, runs: int = RUNS) -> Result | None:
    if [m for m in missing(doc) if m[0] != "decision"]:
        return None
    opts = named_options(doc)
    crit = doc["criteria"]
    known_limits = set(limits(doc))

    w = np.array([c["weight"] for c in crit], dtype=float)
    s = np.array([[mark(doc, o["id"], c["id"]) for c in crit] for o in opts], dtype=float)
    base = s @ (w / w.sum())
    blocked = [[b for b in o["breaks"] if b in known_limits] for o in opts]
    open_ = np.array([not b for b in blocked])

    # Shake the weights and the scores together and count who comes first.
    rng = np.random.default_rng(7)
    sd = np.array([SCORE_SD[o["confidence"]] for o in opts])
    again = _again(doc, opts, crit, w, open_)
    if again:  # measured inconsistency replaces the assumed one wherever it is larger
        sd = np.maximum(sd, again.drift / np.sqrt(2))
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
            reversibility=guess(o, "reversibility"),
            sure=o["reversibility"] is not None,
            risk=risk(o),
            blocked=blocked[i],
            status_quo=o["status_quo"],
        )
        for i, o in enumerate(opts)
    ]
    order = sorted((i for i in range(len(opts)) if open_[i]), key=lambda i: (-base[i], -wins[i]))

    res = Result("blocked", rows, unsteady=is_unsteady(doc), days=WINDOW[doc["deadline"]], again=again, kind=doc["kind"])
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
        mean = totals.mean(axis=0)
        res.evpi = float(np.where(open_, totals, -np.inf).max(axis=1).mean() - mean[open_].max()) * 25
        res.check = _worth_checking(ss, mean, w / w.sum(), opts, crit, open_, rows)
    res.route = _route(doc, rows, ss @ (w / w.sum()), open_, res.lead)
    res.futures = _futures(doc, rows, open_, res.lead)
    res.selves = _selves(doc, rows, s, w, crit, open_, res.lead)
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


def _worth_checking(ss, mean, share, opts, crit, open_, rows) -> tuple[str, str] | None:
    """The single mark whose true value would improve the choice most (its partial value of information)."""
    best, found = 0.05 / 25, None
    now = mean[open_].max()
    for o in np.flatnonzero(open_):
        if opts[o]["status_quo"]:
            continue
        rest = max((mean[j] for j in np.flatnonzero(open_) if j != o), default=-np.inf)
        for c in range(len(crit)):
            known = mean[o] + share[c] * (ss[:, o, c] - ss[:, o, c].mean())
            gain = float(np.maximum(known, rest).mean() - now)
            if gain > best:
                best, found = gain, (rows[o].name, crit[c]["name"])
    return found


def _route(doc, rows, outcomes, open_, lead) -> Route | None:
    """Try a path, see how it really is, then stay or move to the best path still open.

    An uncertain path with ways out is worth more than its score; one that closes doors is not.
    """
    keeps = doc["keeps"]
    if len(rows) < 2 or any(not keeps.get(r.id) for r in rows):
        return None
    usable = {r.id: r for r, ok in zip(rows, open_) if ok}
    values, nxt = {}, {}
    for i, r in enumerate(rows):
        if r.id not in usable:
            continue
        ways = [usable[k] for k in keeps[r.id] if k in usable and k != r.id]
        nxt[r.id] = max(ways, key=lambda x: x.score, default=None)
        seen = np.full(len(outcomes), r.score) if r.status_quo else r.score + (outcomes[:, i] - outcomes[:, i].mean()) * 25
        out = nxt[r.id].score - SWITCH_COST if nxt[r.id] else -np.inf
        values[r.id] = float(np.maximum(seen, out).mean())
    top = max(values, key=values.get)
    holds = top == lead.id or values[top] - values[lead.id] < ROUTE_GAIN
    first = lead if holds else usable[top]
    closes = [r for r in usable.values() if r.id != first.id and r.id not in keeps[first.id]]
    return Route(first, nxt[first.id], closes, values, holds)


def _futures(doc, rows, open_, lead) -> Futures | None:
    """Minimax regret across futures nobody can put honest odds on."""
    marks = [[doc["outcomes"].get(f["id"], {}).get(r.id) for r in rows] for f in doc["futures"]]
    if any(m is None for row in marks for m in row):
        return None
    m = np.array(marks, dtype=float)
    gap = np.where(open_, m, -np.inf).max(axis=1, keepdims=True) - m
    worst = gap.max(axis=0)
    idx = np.flatnonzero(open_)
    i_lead = next(i for i, r in enumerate(rows) if r.id == lead.id)
    holds = worst[i_lead] <= worst[idx].min()
    best = lead if holds else rows[min(idx, key=lambda i: (worst[i], -m[:, i].sum(), -rows[i].score))]
    return Futures(
        best,
        {r.id: float(worst[i]) for i, r in enumerate(rows)},
        {r.id: doc["futures"][int(gap[:, i].argmax())]["name"] for i, r in enumerate(rows)},
        bool(holds),
    )


def _selves(doc, rows, s, w, crit, open_, lead) -> Selves | None:
    later = [doc["weights_later"].get(c["id"]) for c in crit]
    if any(x is None for x in later):
        return None
    lw = np.array(later, dtype=float)
    then = to100(s @ (lw / lw.sum()))
    now = to100(s @ (w / w.sum()))
    idx = np.flatnonzero(open_)
    i_lead = next(i for i, r in enumerate(rows) if r.id == lead.id)
    holds = then[i_lead] >= then[idx].max() - 1e-9
    top = i_lead if holds else max(idx, key=lambda i: then[i])
    shared = max(idx, key=lambda i: (min(now[i], then[i]), now[i] + then[i]))
    return Selves(rows[top], rows[shared], {r.id: float(then[i]) for i, r in enumerate(rows)}, bool(holds))


def _again(doc, opts, crit, w, open_) -> Again | None:
    """Two rounds by the same person: how far apart they are, and whether the answer moves."""
    if not second_round_done(doc) or not open_.any():
        return None
    one = np.array([[first_mark(doc, o["id"], c["id"]) for c in crit] for o in opts], dtype=float)
    two = np.array([[doc["scores_again"][o["id"]][c["id"]] for c in crit] for o in opts], dtype=float)
    share = w / w.sum()
    a1, both = (np.where(open_, x @ share, -np.inf) for x in (one, (one + two) / 2))
    o, c = np.unravel_index(np.abs(one - two).argmax(), one.shape)
    return Again(
        float(np.sqrt(((one - two) ** 2).mean())),
        opts[int(a1.argmax())]["name"].strip(),
        (opts[o]["name"].strip(), crit[c]["name"], int(one[o, c]), int(two[o, c])),
        bool(a1[int(both.argmax())] >= a1.max() - 1e-9),
    )


def _verdict(r: Result) -> str:
    a, b = r.lead, r.second
    once, small = r.kind == "once", r.kind == "small"
    hard = a.reversibility <= 2 or (once and not a.status_quo)
    risky = a.risk >= HIGH_RISK
    if small:  # not worth a trial, whatever the numbers say
        return "stay" if a.status_quo else "go"
    if r.unsteady and (hard or risky) and not a.status_quo:
        return "steady"
    if a.score < WEAK_SCORE:
        return "weak"
    if r.kind in (None, "try") and r.route and not r.route.holds and r.route.first.risk < HIGH_RISK:
        return "route"
    if a.win >= CLEAR_WIN and a.status_quo:
        return "stay"
    if a.win >= CLEAR_WIN:
        return "evidence" if hard or risky or not a.sure else "go"
    if not once and b and min(a.reversibility, b.reversibility) >= 4 and max(a.risk, b.risk) < HIGH_RISK:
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
