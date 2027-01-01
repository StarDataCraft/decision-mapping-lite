"""Asks an open model, free of charge on Groq, to read what the visitor wrote. Only on request.

Needs GROQ_API_KEY in the app's secrets. Without it, nothing about this shows.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone

import requests
import streamlit as st

from core import reader
from core.model import MAX_OPTIONS, blank, new_criterion, new_option
from core.report import md_escape
from ui import parts
from ui.state import T, bind, go, ss, unbind

URL = os.environ.get("READER_URL") or "https://api.groq.com/openai/v1/chat/completions"  # the override is for tests
# The first is best at Chinese. It answers directly: when it thinks first, the thinking can use up the whole reply
# and much of the free daily tokens. It is a preview model, so a second stands by on the same key.
MODELS = (
    ("qwen/qwen3.8-27b", {"reasoning_effort": "none"}),
    ("openai/gpt-oss-120b", {"reasoning_effort": "medium", "include_reasoning": False, "response_format": {"type": "json_object"}}),
)
NAMES = {"qwen/qwen3.8-27b": "Qwen3.8", "openai/gpt-oss-120b": "GPT-OSS"}
MAX_WAIT = 12  # seconds
PER_VISIT = 8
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
            json={"model": model, "messages": messages, "temperature": 0.4, "max_completion_tokens": 2400, **extra},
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


def _ask(messages: list[dict], read: Callable, key: str) -> tuple[str, list | dict, str]:
    """("ok" | "care" | "busy" | "down", what came back, model). `read` turns a reply into (needs care, result). Logs model, status and counts, never what was written."""
    busy = False
    for model, extra in MODELS:
        dropped: list[str] = []
        try:
            res = _post(model, extra, messages, key)
            if res.status_code == 429:
                busy = True
                continue
            res.raise_for_status()
            data = res.json()
            print(f"reader: {model} {data['choices'][0].get('finish_reason')} {(data.get('usage') or {}).get('total_tokens')} tokens", flush=True)
            care, got = read(data["choices"][0]["message"]["content"], dropped)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, RecursionError) as e:
            print(f"reader: {model} {type(e).__name__} {_why(e)}", flush=True)
            continue
        print(f"reader: {model} kept {len(got)} dropped {' '.join(dropped) or 0}", flush=True)
        if care:
            return "care", [], model
        if got:
            return "ok", got, model
    return ("busy" if busy else "down"), [], ""


def _mark(doc: dict, lang: str) -> str:
    return hashlib.sha256((lang + reader.material(doc, lang)).encode()).hexdigest()


def _allowed() -> bool:
    if ss.get("readings", 0) >= PER_VISIT or not _take_turn():
        return False
    ss.readings = ss.get("readings", 0) + 1
    return True


def _read() -> None:
    doc, mark = ss.doc, _mark(ss.doc, ss.lang)
    if not _allowed():
        ss.reading = {"mark": mark, "state": "spent", "items": []}
        return
    state, items, model = _ask(reader.messages(doc, ss.lang), lambda raw, dropped: reader.parse(raw, doc, dropped), _key())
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


def _privacy() -> None:
    st.caption(
        T(
            "点了以后，你写的文字会发给美国公司 Groq，由开源模型处理。Groq 说默认不保存；排查故障或滥用时，可能临时保留最多 30 天。不想给出去的，先删掉再点。",
            "When you press this, what you wrote goes to Groq, a US company, and is read by an open model. Groq says it keeps nothing by default, but may hold it for up to 30 days to look into faults or abuse. Remove anything you would rather not share first.",
        )
    )


def _excuse(state: str, down: str) -> None:
    st.info(
        {
            "busy": T("现在排队的人有点多，过一分钟再试。", "It is busy right now. Try again in a minute."),
            "down": down,
            "spent": T("今天的免费次数用完了。", "The free readings for today are used up."),
        }[state]
    )


# ---------- sorting out the first thing someone writes ----------


def _answer_key() -> str:
    """A new box for each question, so that an old answer never sits under a new one."""
    return f"sort_answer{ss.gen}_{(ss.get('sorted') or {}).get('round', 0)}"


def _sort_mark() -> str:
    return hashlib.sha256((ss.lang + ss.doc["decision"]).encode()).hexdigest()


def _sort(again: bool = False) -> None:
    doc, old = ss.doc, ss.get("sorted") or {}
    before = list(doc["asked"])
    if again and old.get("got"):
        answer = (ss.get(_answer_key()) or "").strip()
        if answer:
            doc["asked"] = [*doc["asked"], {"q": old["got"]["ask"], "a": answer[:1000]}][-3:]
    elif not again:
        doc["asked"] = []
    state, got = "spent", None
    if _allowed():
        state, got, _ = _ask(reader.sort_messages(doc, ss.lang), lambda raw, dropped: reader.parse_sort(raw, doc), _key())
    if again and state not in ("ok", "care"):  # keep what was already sorted out, and the answer in its box
        doc["asked"] = before
        ss.sort_trouble = state
        return
    ss.sorted = {"mark": _sort_mark(), "state": state, "got": got, "round": old.get("round", 0) + 1}
    for k in ("sort_paths", "sort_matters"):
        ss.pop(f"{k}{ss.gen}", None)
    if state == "ok" and got["kind"]:
        doc["kind"] = got["kind"]
        unbind("kind")


def _untouched(o: dict) -> bool:
    return not any(str(o[k]).strip() for k in ("day", "worst", "controls", "commit", "stop"))


def _take() -> None:
    """Carry what was heard into the document, keeping anything the person has already written."""
    doc, got = ss.doc, ss.sorted["got"]
    answer = (ss.get(_answer_key()) or "").strip()
    if answer and got["ask"]:
        doc["asked"] = [*doc["asked"], {"q": got["ask"], "a": answer[:1000]}][-3:]
    names = ss.get(f"sort_paths{ss.gen}") or []
    default = {o["name"] for lang in ("zh", "en") for o in blank(lang)["options"]}
    keep = [o for o in doc["options"] if not (o["name"] in default | set(names) | {""} and _untouched(o))]
    quo = next((o for o in doc["options"] if o["status_quo"]), None)
    fresh = []
    for name in names:
        if name in {o["name"] for o in keep}:
            continue
        if name == got["stay"]:
            if quo is None or quo not in keep:
                fresh.insert(0, new_option(name, status_quo=True))
        else:
            fresh.append(new_option(name))
    doc["options"] = [*keep, *fresh][:MAX_OPTIONS]
    while len(doc["options"]) < 2:
        doc["options"].append(new_option())
    matters = ss.get(f"sort_matters{ss.gen}") or []
    usual = {c["name"] for lang in ("zh", "en") for c in blank(lang)["criteria"]}
    own = [c for c in doc["criteria"] if c["name"] not in usual or c["weight"] != 3]
    if len(matters) + len(own) >= 2:
        doc["criteria"] = [*own, *(new_criterion(m[:40]) for m in matters if m not in {c["name"] for c in own})][:8]
    ids, cids = {o["id"] for o in doc["options"]}, {c["id"] for c in doc["criteria"]}
    doc["scores"] = {k: {c: v for c, v in row.items() if c in cids} for k, row in doc["scores"].items() if k in ids}
    if doc["gut"] not in ids:
        doc["gut"] = None
    if got["who"] and not doc["people"].strip():
        doc["people"] = got["who"]
        unbind("people")
    if doc["kind"] == "small":
        ss.view = "small"
    go(2)


def ready() -> bool:
    return bool(_key())


def kind_picker() -> None:
    bind(
        st.segmented_control, T("这件事，能先试几天吗？", "Could you try this out for a few days?"), "kind", options=["try", "talk", "once", "small"],
        format_func={
            "try": T("能先试", "Yes"), "talk": T("要先谈", "Talk first"),
            "once": T("难回头", "No way back"), "small": T("是小事", "Small thing"),
        }.get,
    )


def sorter() -> bool:
    """On the first step: say one thing, and get it back in order. True when there is something to go on with."""
    doc = ss.doc
    if not _key():
        return False
    if reader.in_danger(doc):
        care_message()
        return False
    now = ss.get("sorted") or {}
    fresh = now.get("mark") == _sort_mark()
    if fresh and now["state"] == "care":
        care_message()
        return False
    if not (fresh and now["state"] == "ok"):
        if fresh and now["state"] in ("busy", "down", "spent"):
            _excuse(now["state"], T("这次没理出来。再试一次，或者自己往下写，也一样能用。", "That did not work this time. Try again, or carry on by yourself. Everything still works."))
        if st.button(T("陪我理一理", "Help me sort this out"), type="primary", key="sort"):
            if reader.sort_ready(doc):
                with st.spinner(T("正在听你说的，几秒就好…", "Listening, a few seconds…")):
                    _sort()
                st.rerun()
            st.info(T("再多写一句，比如卡在哪里。", "Write one more line, such as where you are stuck."))
        _privacy()
        return False

    got = now["got"]
    parts.heard(got["heard"])
    kind_picker()
    g = ss.gen
    paths = [x for x in (got["stay"], *got["paths"]) if x]
    ss.setdefault(f"sort_paths{g}", paths)
    ss.setdefault(f"sort_matters{g}", got["matters"])
    st.pills(T("你也许有这几条路。不对的，点一下去掉", "You may have these paths. Tap to drop any that do not fit"), paths, selection_mode="multi", key=f"sort_paths{g}")
    small = doc["kind"] == "small"  # a small thing is not worth more questions
    if got["matters"] and not small:
        st.pills(T("这件事里，你好像在意这些", "You seem to care about these here"), got["matters"], selection_mode="multi", key=f"sort_matters{g}")
    if got["first"] and not small:
        st.subheader(T("今天就能做的一件小事", "One small thing for today"))
        st.markdown(md_escape(got["first"]))
        kept = got["first"] in doc["added"]
        st.button(
            T("已放进计划", "In your plan") if kept else T("放进计划", "Add to my plan"), key="keep_first",
            on_click=_keep_step, args=(got["first"],), disabled=kept,
        )
    if got["ask"] and not small:
        st.subheader(T("先想这一个问题", "Think about this one question"))
        st.text_area(md_escape(got["ask"]), key=_answer_key(), height=100, max_chars=1000, placeholder=T("想到什么写什么，不答也可以", "Whatever comes to mind. You can also leave it"))
        if st.button(T("我补充了，再理一遍", "I have added to it, sort it again"), key="sort_again"):
            if not (ss.get(_answer_key()) or "").strip():
                st.info(T("先在上面写一句。", "Write a line above first."))
                st.stop()
            with st.spinner(T("正在听你说的，几秒就好…", "Listening, a few seconds…")):
                _sort(again=True)
            st.rerun()
    trouble = ss.pop("sort_trouble", None)
    if trouble:
        _excuse(trouble, T("这次没理出来。你写的还在，再点一次就行。", "That did not work this time. What you wrote is still here, so just try again."))
    st.caption(T("这是 AI 听到的，可能听岔了。以你自己的感觉为准。", "This is what an AI heard, and it may have misheard. Go by your own sense of it."))
    st.button(T("两分钟定下来", "Settle it in two minutes") if small else T("照这些往下走", "Go on with this"), type="primary", on_click=_take, key="sort_take")
    return True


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
        _excuse(now["state"], T("这次没读出什么可靠的东西。过一会儿再试，或者多写几句那样的一天。", "Nothing reliable came back this time. Try again later, or write a little more about those days."))
    if not (fresh and now["state"] == "spent"):
        if st.button(T("读一读", "Read it"), key=f"read_{where}", icon=":material/menu_book:"):
            with st.spinner(T("正在读，大概要几秒…", "Reading, a few seconds…")):
                _read()
            st.rerun()
    _privacy()
