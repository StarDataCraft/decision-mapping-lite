"""The decision document: one JSON-friendly dict that holds everything the person wrote."""
from __future__ import annotations

import re
import uuid
from copy import deepcopy
from typing import Any

VERSION = 3
MAX_OPTIONS = 6
MAX_CRITERIA = 8

CONFIDENCE = ("guess", "some", "firsthand")
SLEEP = ("good", "ok", "bad")
EMOTION = ("calm", "mixed", "intense")
DEADLINE = ("none", "month", "week")
REGRET = ("not_trying", "failing", "same")


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def new_option(name: str = "", **extra: Any) -> dict:
    base = {
        "id": new_id(),
        "name": name,
        "status_quo": False,
        "best": "",
        "worst": "",
        "controls": "",
        "reversibility": None,  # 1 very hard to undo .. 5 easy to undo
        "severity": None,  # 1 mild .. 5 hard to bear
        "likelihood": None,  # 1 unlikely .. 5 very likely
        "confidence": "some",
        "breaks": [],  # ids of limits this path would cross
        "commit": "",
        "stop": "",
    }
    base.update(extra)
    return base


def new_criterion(name: str, weight: int = 3) -> dict:
    return {"id": new_id(), "name": name, "weight": weight}


def blank(lang: str = "zh") -> dict:
    zh = lang == "zh"
    names = (
        ["长期选择权", "收入与财务", "成长", "健康与精力", "家庭与关系"]
        if zh
        else ["Long-term options", "Money", "Growth", "Health and energy", "Family and relationships"]
    )
    return {
        "version": VERSION,
        "decision": "",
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


def _text(x: Any, cap: int = 4000) -> str:
    return x.strip()[:cap] if isinstance(x, str) else ""


def _scale(x: Any) -> int | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x:
        return None
    return int(x) if 1 <= x <= 5 else None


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
    for k in ("decision", "baseline_6m", "baseline_2y", "stabilizer", "limits", "identity"):
        doc[k] = _text(raw.get(k))
    doc["sleep"] = _choice(raw.get("sleep"), SLEEP, "ok")
    doc["emotion"] = _choice(raw.get("emotion"), EMOTION, "mixed")
    doc["deadline"] = _choice(raw.get("deadline"), DEADLINE, "none")
    doc["regret"] = _choice(raw.get("regret"), REGRET, None)

    seen: set[str] = set()
    options = []
    for o in raw["options"][:MAX_OPTIONS]:
        if not isinstance(o, dict):
            continue
        item = new_option(_text(o.get("name"), 80), id=_ident(o.get("id"), seen))
        item["status_quo"] = o.get("status_quo") is True
        for k in ("best", "worst", "controls", "commit", "stop"):
            item[k] = _text(o.get(k))
        for k in ("reversibility", "severity", "likelihood"):
            item[k] = _scale(o.get(k))
        item["confidence"] = _choice(o.get("confidence"), CONFIDENCE, "some")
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

    raw_scores = raw.get("scores") if isinstance(raw.get("scores"), dict) else {}
    for o in doc["options"]:
        row = raw_scores.get(o["id"])
        if isinstance(row, dict):
            doc["scores"][o["id"]] = {
                c["id"]: _scale(row.get(c["id"])) for c in doc["criteria"] if _scale(row.get(c["id"]))
            }
    ids = {o["id"] for o in doc["options"]}
    doc["gut"] = raw.get("gut") if isinstance(raw.get("gut"), str) and raw.get("gut") in ids else None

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
