"""Asks an open model, free of charge on Groq, to read what the visitor wrote. Only on request.

Needs GROQ_API_KEY in the app's secrets. Without it, nothing about this shows.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from datetime import datetime, timezone

import requests
import streamlit as st

from core import reader
from core.model import MAX_OPTIONS, new_option
from ui import parts
from ui.state import T, go, ss

URL = os.environ.get("READER_URL") or "https://api.groq.com/openai/v1/chat/completions"  # the override is for tests
# The first is best at Chinese. It answers directly: when it thinks first, the thinking can use up the whole reply
# and much of the free daily tokens. It is a preview model, so a second stands by on the same key.
MODELS = (
    ("qwen/qwen3.8-27b", {"reasoning_effort": "none"}),
    ("openai/gpt-oss-120b", {"reasoning_effort": "medium", "include_reasoning": False, "response_format": {"type": "json_object"}}),
)
NAMES = {"qwen/qwen3.8-27b": "Qwen3.8", "openai/gpt-oss-120b": "GPT-OSS"}
MAX_WAIT = 12  # seconds
PER_VISIT = 5
PER_DAY = 180  # the free plan allows 100 a day for each model


def _key() -> str:
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:  # no secrets file at all
        return os.environ.get("GROQ_API_KEY", "").strip()


@st.cache_resource
def _meter() -> dict:
    return {"lock": threading.Lock(), "day": "", "used": 0}


def _take_turn() -> bool:
    """Count one reading against today's shared free allowance."""
    m, day = _meter(), datetime.now(timezone.utc).date().isoformat()
    with m["lock"]:
        if m["day"] != day:
            m["day"], m["used"] = day, 0
        if m["used"] >= PER_DAY:
            return False
        m["used"] += 1
        return True


def _post(model: str, extra: dict, messages: list[dict], key: str) -> requests.Response:
    """One request, tried again after a short wait when the service is full or the minute's allowance frees soon."""
    for pause in (1.5, 4, None):
        res = requests.post(
            URL,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": messages, "temperature": 0.6, "max_completion_tokens": 2400, **extra},
            timeout=40,
        )
        if res.status_code != 429:
            return res
        try:
            wait = float(res.headers.get("retry-after", ""))
        except ValueError:  # no time given: the model is crowded, not our allowance
            wait = pause or 0
        left = {k: res.headers.get(f"x-ratelimit-remaining-{k}") for k in ("requests", "tokens")}
        print(f"reader: {model} 429 retry-after {wait:g} left {left}", flush=True)
        if pause is None or not 0 <= wait <= MAX_WAIT:
            return res
        time.sleep(wait)
    return res


def _why(e: Exception) -> str:
    """The service's short error code. Its message can repeat what was written, so that is never used."""
    res = getattr(e, "response", None)
    try:
        return f"{res.status_code} {str(res.json()['error'].get('code', ''))[:40]}"
    except (AttributeError, ValueError, KeyError, TypeError):
        return str(getattr(res, "status_code", ""))


def _ask(doc: dict, lang: str, key: str) -> tuple[str, list[dict], str]:
    """("ok" | "care" | "busy" | "down", items, model). Logs model, status and counts, never what was written."""
    busy = False
    for model, extra in MODELS:
        dropped: list[str] = []
        try:
            res = _post(model, extra, reader.messages(doc, lang), key)
            if res.status_code == 429:
                busy = True
                continue
            res.raise_for_status()
            data = res.json()
            print(f"reader: {model} {data['choices'][0].get('finish_reason')} {(data.get('usage') or {}).get('total_tokens')} tokens", flush=True)
            care, items = reader.parse(data["choices"][0]["message"]["content"], doc, dropped)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, RecursionError) as e:
            print(f"reader: {model} {type(e).__name__} {_why(e)}", flush=True)
            continue
        print(f"reader: {model} kept {len(items)} dropped {' '.join(dropped) or 0}", flush=True)
        if care:
            return "care", [], model
        if items:
            return "ok", items, model
    return ("busy" if busy else "down"), [], ""


def _mark(doc: dict, lang: str) -> str:
    return hashlib.sha256((lang + reader.material(doc, lang)).encode()).hexdigest()


def _read() -> None:
    mark = _mark(ss.doc, ss.lang)
    if ss.get("readings", 0) >= PER_VISIT or not _take_turn():
        ss.reading = {"mark": mark, "state": "spent", "items": []}
        return
    ss.readings = ss.get("readings", 0) + 1
    state, items, model = _ask(ss.doc, ss.lang, _key())
    ss.reading = {"mark": mark, "state": state, "items": items, "model": model}


def _keep_step(text: str) -> None:
    if text not in ss.doc["added"]:
        ss.doc["added"] = [*ss.doc["added"], text][-5:]


def _keep_path(name: str) -> None:
    if len(ss.doc["options"]) < MAX_OPTIONS:
        ss.doc["options"].append(new_option(name[:80]))
        ss.view = "map"
        go(2)


def care_message() -> None:
    st.warning(
        T(
            "你写的话让人有点担心。如果你有伤害自己的念头，或者正处在危险里，先别管这个决定。现在就拨打当地的急救电话，或者打给一个你信任的人。各地的求助热线可以在 [findahelpline.com](https://findahelpline.com) 找到。",
            "Something you wrote is worrying. If you are thinking of hurting yourself, or you are in danger, leave this decision for now. Call your local emergency number, or someone you trust. You can find a helpline where you live at [findahelpline.com](https://findahelpline.com).",
        )
    )


def section(where: str) -> None:
    doc = ss.doc
    if not _key() or reader.in_danger(doc) or not reader.enough(doc):
        return
    st.subheader(T("让 AI 读一读你写的", "Let an AI read what you wrote"))
    now = ss.get("reading") or {}
    fresh = now.get("mark") == _mark(doc, ss.lang)
    if fresh and now["state"] == "care":
        care_message()
        return
    if fresh and now["state"] == "ok":
        for n, x in enumerate(now["items"]):
            parts.reading(reader.KINDS[x["kind"]][0 if ss.lang == "zh" else 1], x)
            if x["kind"] == "step":
                kept = x["text"] in doc["added"]
                st.button(
                    T("已放进计划", "In your plan") if kept else T("放进计划", "Add to my plan"), key=f"keep_{where}_{n}",
                    on_click=_keep_step, args=(x["text"],), disabled=kept,
                )
            elif x["kind"] == "path" and len(doc["options"]) < MAX_OPTIONS:
                st.button(T("加成一条路，再比一比", "Add it as a path and compare"), key=f"path_{where}_{n}", on_click=_keep_path, args=(x["title"],))
        name = NAMES.get(now.get("model", ""))
        by = (f"（{name}）", f" ({name})") if name else ("", "")
        st.caption(
            T(f"这是 AI{by[0]}读完以后挑的，可能看走眼。觉得不对，就信你自己。", f"An AI{by[1]} picked these out and may have misread you. Where it feels wrong, trust yourself.")
        )
        return
    st.markdown(
        T(
            "它不会替你选。它只从你写的话里，挑一到三样也许对你有用的东西。",
            "It will not choose for you. It picks one to three things out of your own words that may be of use.",
        )
    )
    if fresh and now["state"] in ("busy", "down", "spent"):
        st.info(
            {
                "busy": T("现在排队的人有点多，过一分钟再试。", "It is busy right now. Try again in a minute."),
                "down": T("这次没读出什么可靠的东西。过一会儿再试，或者多写几句那样的一天。", "Nothing reliable came back this time. Try again later, or write a little more about those days."),
                "spent": T("今天的免费次数用完了，明天再来。", "The free readings for today are used up. Come back tomorrow."),
            }[now["state"]]
        )
    if not (fresh and now["state"] == "spent"):
        if st.button(T("读一读", "Read it"), key=f"read_{where}", icon=":material/menu_book:"):
            with st.spinner(T("正在读，大概要几秒…", "Reading, a few seconds…")):
                _read()
            st.rerun()
    st.caption(
        T(
            "点了以后，你写的文字会发给美国公司 Groq，由开源模型处理。Groq 说默认不保存；排查故障或滥用时，可能临时保留最多 30 天。不想给出去的，先删掉再点。",
            "When you press this, what you wrote goes to Groq, a US company, and is read by an open model. Groq says it keeps nothing by default, but may hold it for up to 30 days to look into faults or abuse. Remove anything you would rather not share first.",
        )
    )
