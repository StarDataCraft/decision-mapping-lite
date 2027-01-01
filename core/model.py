"""The decision document: one JSON-friendly dict that holds everything the person wrote."""
from __future__ import annotations

import re
import uuid
from copy import deepcopy
from typing import Any

VERSION = 7
MAX_DAYS = 400
MAX_OPTIONS = 6
MAX_CRITERIA = 8

CONFIDENCE = ("guess", "some", "firsthand")
SLEEP = ("good", "ok", "bad")
EMOTION = ("calm", "mixed", "intense")
KIND = ("try", "talk", "once", "small")  # can be lived first, needs a talk first, cannot be taken back, a small thing
DEADLINE = ("none", "month", "week")
REGRET = ("not_trying", "failing", "same")
CHANCES = (10, 30, 50, 70, 90)
OUTSIDE = (1, 3, 5, 7, 9)
PICKS = ("identity", "others", "friend")
REVERSAL = ("back", "stay")
NONE = "none"  # an explicit "none of these", so that it differs from "not answered"


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def new_option(name: str = "", **extra: Any) -> dict:
    base = {
        "id": new_id(),
        "name": name,
        "status_quo": False,
        "day": "",  # an ordinary day a year into this path
        "best": "",  # asked for by earlier versions; still shown when present
        "worst": "",
        "controls": "",
        "reversibility": None,  # 1 very hard to undo .. 5 easy to undo. None: never answered, see `guess`
        "severity": None,  # 1 mild .. 5 hard to bear
        "likelihood": None,  # 1 unlikely .. 5 very likely
        "confidence": "some",
        "breaks": [],  # ids of limits this path would cross
        "commit": "",
        "stop": "",
        "chance": None,  # how likely the person thinks the signal to continue is, in percent
        "outside": None,  # of ten people in a similar spot, how many were glad they took this path
    }
    base.update(extra)
    return base


def new_criterion(name: str, weight: int = 3) -> dict:
    return {"id": new_id(), "name": name, "weight": weight}


def new_future(name: str) -> dict:
    return {"id": new_id(), "name": name}


def blank(lang: str = "zh") -> dict:
    zh = lang == "zh"
    names = (
        ["和在乎的人在一起", "钱够用", "有精力", "做喜欢的事", "以后还有得选"]
        if zh
        else ["Time with people I love", "Enough money", "Sleep and energy", "Doing what I enjoy", "Keeping options open"]
    )
    return {
        "version": VERSION,
        "decision": "",
        "kind": None,  # one of KIND; decides what the plan may ask for
        "asked": [],  # questions put to the person and what they answered: {"q", "a"}
        "today": "",  # an ordinary day now
        "people": "",  # who would live with the outcome
        "good_time": "",  # a time when life felt right
        "added": [],  # small steps the person took over from a reading
        "days": [],  # diary: {"date", "path" (option id or "" for an ordinary day), "feel" 1..5, "note"}
        "baseline_6m": "",
        "baseline_2y": "",
        "sleep": "ok",
        "emotion": "mixed",
        "deadline": "none",
        "stabilizer": "",
        "options": [
            new_option("维持现状" if zh else "Keep things as they are", status_quo=True),
            new_option(),
            new_option(),
        ],
        "gut": None,
        "criteria": [new_criterion(n) for n in names],
        "limits": "",
        "scores": {},  # {option id: {criterion id: 1..5}}
        "regret": None,
        "identity": "",
        "reviews": [],
        # Stress tests. All optional, and each one is ignored until it is complete.
        "keeps": {},  # {option id: option ids still open after trying it, or [NONE]}
        "futures": [new_future(n) for n in (("一切顺利", "和预想差不多", "家里或工作出了意外") if zh else ("All goes well", "Much as expected", "Trouble at home or work"))],
        "outcomes": {},  # {future id: {option id: 1..5}}
        "weights_later": {},  # {criterion id: 1..5}, as the person ten years on would set them
        "changes_me": [],  # option ids that may change what the person cares about
        "scores_again": {},  # a second, blind round of scores
        # For the panel of schools.
        "picks": {},  # {"identity" | "others" | "friend": option id}
        "trust": [],  # camps whose votes count twice
        "sunk": None,  # option id kept mainly for what has gone into it, or NONE
        "reversal": None,  # already living the alternative: would they switch back to how things are?
        "premortem": "",
    }


def lines(text: str) -> list[str]:
    """Split free text into clean lines, dropping bullet marks and numbering."""
    out = []
    for raw in (text or "").replace("\r", "\n").split("\n"):
        s = re.sub(r"^\s*(?:[-*•·]|\d{1,2}[.、)](?!\d))\s*", "", raw).strip()
        if s:
            out.append(s)
    return out


def limits(doc: dict) -> list[str]:
    return list(dict.fromkeys(lines(doc.get("limits", ""))))


def named_options(doc: dict) -> list[dict]:
    return [o for o in doc["options"] if o["name"].strip()]


def score(doc: dict, oid: str, cid: str) -> int | None:
    return doc["scores"].get(oid, {}).get(cid)


def second_round_done(doc: dict) -> bool:
    opts, again = named_options(doc), doc["scores_again"]
    return bool(opts and doc["criteria"]) and all(again.get(o["id"], {}).get(c["id"]) for o in opts for c in doc["criteria"])


GUESS = {"reversibility": 3, "severity": 3, "likelihood": 2}


def guess(o: dict, k: str) -> int:
    """The answer, or a middling stand-in for the arithmetic. Never say a stand-in back to the person as theirs."""
    return o[k] or GUESS[k]


MIDDLE = 3  # what an untouched mark stands for


def first_mark(doc: dict, oid: str, cid: str) -> int:
    return score(doc, oid, cid) or MIDDLE


def mark(doc: dict, oid: str, cid: str) -> float:
    """The score the analysis uses: the average of both rounds once there are two."""
    first = first_mark(doc, oid, cid)
    return (first + doc["scores_again"][oid][cid]) / 2 if second_round_done(doc) else float(first)


def _text(x: Any, cap: int = 4000) -> str:
    return x.strip()[:cap] if isinstance(x, str) else ""


def _scale(x: Any) -> int | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x:
        return None
    return int(x) if 1 <= x <= 5 else None


def _scale_in(x: Any, allowed: tuple) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x in allowed


def _grid(raw: Any, rows: list[dict], cols: list[dict]) -> dict:
    """Keep only valid 1-5 marks whose row and column still exist."""
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for a in rows:
        row = raw.get(a["id"])
        if isinstance(row, dict):
            out[a["id"]] = {b["id"]: _scale(row.get(b["id"])) for b in cols if _scale(row.get(b["id"]))}
    return out


def _choice(x: Any, allowed: tuple, default: Any) -> Any:
    return x if isinstance(x, str) and x in allowed else default


def _ident(x: Any, seen: set[str]) -> str:
    ident = x if isinstance(x, str) and re.fullmatch(r"[0-9A-Za-z_-]{1,32}", x) else new_id()
    if ident in seen:
        ident = new_id()
    seen.add(ident)
    return ident


def normalize(raw: Any, lang: str = "zh") -> dict:
    """Turn an uploaded file into a valid document. Raises ValueError if it is not one of ours."""
    if not isinstance(raw, dict):
        raise ValueError("not a decision file")
    if "a_name" in raw and "options" in raw and not isinstance(raw["options"], list):
        return _from_v2(raw, lang)
    if not isinstance(raw.get("options"), list) or "decision" not in raw:
        raise ValueError("not a decision file")

    doc = blank(lang)
    for k in ("decision", "today", "people", "good_time", "baseline_6m", "baseline_2y", "stabilizer", "limits", "identity", "premortem"):
        doc[k] = _text(raw.get(k))
    doc["sleep"] = _choice(raw.get("sleep"), SLEEP, "ok")
    doc["emotion"] = _choice(raw.get("emotion"), EMOTION, "mixed")
    doc["kind"] = _choice(raw.get("kind"), KIND, None)
    if isinstance(raw.get("asked"), list):
        doc["asked"] = [{"q": _text(x.get("q"), 300), "a": _text(x.get("a"), 1000)} for x in raw["asked"][-3:] if isinstance(x, dict) and _text(x.get("q"))]
    doc["deadline"] = _choice(raw.get("deadline"), DEADLINE, "none")
    doc["regret"] = _choice(raw.get("regret"), REGRET, None)

    seen: set[str] = set()
    options = []
    for o in raw["options"][:MAX_OPTIONS]:
        if not isinstance(o, dict):
            continue
        item = new_option(_text(o.get("name"), 80), id=_ident(o.get("id"), seen))
        item["status_quo"] = o.get("status_quo") is True
        for k in ("day", "best", "worst", "controls", "commit", "stop"):
            item[k] = _text(o.get(k))
        for k in ("reversibility", "severity", "likelihood"):
            item[k] = _scale(o.get(k))
        item["confidence"] = _choice(o.get("confidence"), CONFIDENCE, "some")
        item["outside"] = o.get("outside") if _scale_in(o.get("outside"), OUTSIDE) else None
        item["chance"] = o.get("chance") if _scale_in(o.get("chance"), CHANCES) else None
        breaks = o.get("breaks")
        item["breaks"] = [b for b in breaks if isinstance(b, str)] if isinstance(breaks, list) else []
        options.append(item)
    doc["options"] = options or doc["options"]

    raw_criteria = raw.get("criteria")
    if isinstance(raw_criteria, list):
        criteria = []
        for c in raw_criteria[:MAX_CRITERIA]:
            if isinstance(c, dict) and _text(c.get("name")):
                criteria.append(
                    {
                        "id": _ident(c.get("id"), seen),
                        "name": _text(c["name"], 40),
                        "weight": _scale(c.get("weight")) or 3,
                    }
                )
        doc["criteria"] = criteria

    doc["scores"] = _grid(raw.get("scores"), doc["options"], doc["criteria"])
    doc["scores_again"] = _grid(raw.get("scores_again"), doc["options"], doc["criteria"])
    ids = {o["id"] for o in doc["options"]}

    if isinstance(raw.get("futures"), list):
        named = [f for f in raw["futures"][:3] if isinstance(f, dict)]
        if len(named) == 3:
            doc["futures"] = [{"id": _ident(f.get("id"), seen), "name": _text(f.get("name"), 30)} for f in named]
    doc["outcomes"] = _grid(raw.get("outcomes"), doc["futures"], doc["options"])
    later = raw.get("weights_later") if isinstance(raw.get("weights_later"), dict) else {}
    doc["weights_later"] = {c["id"]: _scale(later.get(c["id"])) for c in doc["criteria"] if _scale(later.get(c["id"]))}
    keeps = raw.get("keeps") if isinstance(raw.get("keeps"), dict) else {}
    for oid in ids & set(keeps):
        if isinstance(keeps[oid], list):
            doc["keeps"][oid] = [x for x in keeps[oid] if isinstance(x, str) and (x == NONE or x in ids - {oid})]
    picks = raw.get("picks") if isinstance(raw.get("picks"), dict) else {}
    doc["picks"] = {k: picks[k] for k in PICKS if isinstance(picks.get(k), str) and picks[k] in ids}
    doc["sunk"] = raw.get("sunk") if isinstance(raw.get("sunk"), str) and raw.get("sunk") in ids | {NONE} else None
    doc["reversal"] = _choice(raw.get("reversal"), REVERSAL, None)
    if isinstance(raw.get("trust"), list):
        doc["trust"] = [x for x in raw["trust"] if x in ("reason", "bounded", "safety", "explore", "values")]
    if isinstance(raw.get("changes_me"), list):
        doc["changes_me"] = [x for x in raw["changes_me"] if isinstance(x, str) and (x == NONE or x in ids)]
    doc["gut"] = raw.get("gut") if isinstance(raw.get("gut"), str) and raw.get("gut") in ids else None

    if isinstance(raw.get("added"), list):
        doc["added"] = [_text(x, 400) for x in raw["added"] if _text(x)][-5:]
    if isinstance(raw.get("days"), list):
        for d in raw["days"][-MAX_DAYS:]:
            if isinstance(d, dict) and _scale(d.get("feel")) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(d.get("date"))):
                path = d.get("path") if isinstance(d.get("path"), str) and d.get("path") in ids else ""
                doc["days"].append({"date": d["date"], "path": path, "feel": _scale(d["feel"]), "note": _text(d.get("note"), 500)})
    if isinstance(raw.get("reviews"), list):
        for r in raw["reviews"][-50:]:
            if isinstance(r, dict):
                doc["reviews"].append({str(k)[:30]: _text(v, 1000) for k, v in r.items()})
    return doc


def _from_v2(raw: dict, lang: str) -> dict:
    """Files saved by the first version held two paths and free text, without scores."""
    doc = blank(lang)
    doc["decision"] = _text(raw.get("decision"))
    doc["baseline_6m"] = _text(raw.get("status_6m"))
    doc["baseline_2y"] = _text(raw.get("status_2y"))
    doc["stabilizer"] = _text(raw.get("partial_control"))
    doc["identity"] = _text(raw.get("identity_anchor"))
    pair = [
        new_option(
            _text(raw.get(f"{p}_name"), 80),
            best=_text(raw.get(f"{p}_best")),
            worst=_text(raw.get(f"{p}_worst")),
            controls=_text(raw.get(f"{p}_controls")),
        )
        for p in ("a", "b")
    ]
    # The old file kept one shared list of signals, so it goes to the first path only.
    pair[0]["commit"] = _text(raw.get("evidence_to_commit"))
    pair[0]["stop"] = _text(raw.get("evidence_to_stop"))
    doc["options"] = [doc["options"][0], *pair]
    return doc


def clone(doc: dict) -> dict:
    return deepcopy(doc)
