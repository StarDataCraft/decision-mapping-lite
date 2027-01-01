"""Optional memory in the visitor's own browser, so a trial of several days survives a closed tab.

Nothing is kept on the server. It is off until the visitor turns it on.
"""
from __future__ import annotations

import json

import streamlit as st

from core.analysis import all_alike, analyze
from core.model import normalize
from ui.state import go, load, ss

_JS = """
export default function(component) {
  const { data, setStateValue } = component;
  const KEY = 'decision-mapping-lite';
  try {
    if (data.ask) setStateValue('saved', localStorage.getItem(KEY) || '');
    else if (data.clear) localStorage.removeItem(KEY);
    else if (data.save) localStorage.setItem(KEY, data.save);
  } catch (e) {
    if (data.ask) setStateValue('saved', '');
  }
}
"""


def _mount(data: dict):
    component = st.components.v2.component("dml_store", js=_JS)
    return component(key="dml_store", data=data, default={"saved": None}, on_saved_change=lambda: None, height=1)


def sync() -> None:
    """Call once per run, at the end of the page."""
    ask = not ss.get("store_asked")
    box = _mount(
        {
            "ask": ask,
            "clear": bool(ss.pop("store_clear", False)),
            "save": json.dumps(ss.doc | {"lang": ss.lang}, ensure_ascii=False) if ss.get("remember") and not ask else "",
        }
    )
    if not ask or box.saved is None:
        return
    ss.store_asked = True
    if box.saved and ss.doc == ss.untouched:  # never overwrite something already being typed
        try:
            raw = json.loads(box.saved)
            doc = normalize(raw, ss.lang)
        except (ValueError, TypeError, RecursionError):
            return
        if "lang" not in st.query_params and raw.get("lang") in ("zh", "en"):
            ss.lang, ss.lang_changed = raw["lang"], True  # the picker itself follows on the next run
        load(doc)
        ss.remember = ss.welcome_back = True
        r = analyze(doc)
        if doc["days"] or (r and r.target and not all_alike(doc)):
            ss.view = "try"
        elif doc["decision"]:
            go(2)
    st.rerun()


def _flip(key: str) -> None:
    ss.remember = bool(ss.get(key))
    if not ss.remember:
        ss.store_clear = True


def toggle(key: str, label: str, note: str) -> None:
    ss[key] = bool(ss.get("remember"))
    st.toggle(label, key=key, on_change=_flip, args=(key,))
    st.caption(note)
