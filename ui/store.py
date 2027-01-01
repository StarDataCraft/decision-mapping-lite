"""Memory in the visitor's own browser, so that closing the page does not lose anything.

Nothing is kept on the server. It is off until the visitor says yes, since what is written
here is private and a device may be shared.
"""
from __future__ import annotations

import json

import streamlit as st

from core.model import normalize
from ui.state import MAX_PAST, T, own, resume, ss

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


def _saving() -> str:
    """What to write this run. An example as it came is not the person's, so it never replaces theirs."""
    if not ss.get("remember") or (ss.example and not own()):
        return ""
    return json.dumps(ss.doc | {"lang": ss.lang, "past": ss.get("past", [])}, ensure_ascii=False)


def sync() -> None:
    """Call once per run, at the end of the page."""
    ask = not ss.get("store_asked")
    box = _mount({"ask": ask, "clear": bool(ss.pop("store_clear", False)), "save": "" if ask else _saving()})
    if not ask or box.saved is None:
        return
    ss.store_asked = True
    if box.saved and not own():  # never overwrite something already being typed
        restore(box.saved)
    st.rerun()


def restore(saved: str) -> None:
    try:
        raw = json.loads(saved)
        doc = normalize(raw, ss.lang)
    except (ValueError, TypeError, RecursionError):
        return
    past = []
    for x in raw["past"] if isinstance(raw.get("past"), list) else []:
        try:
            past.append(normalize(x, ss.lang))
        except (ValueError, TypeError, RecursionError):
            continue
    if "lang" not in st.query_params and raw.get("lang") in ("zh", "en"):
        ss.lang, ss.lang_changed = raw["lang"], True  # the picker itself follows on the next run
    ss.past, ss.remember = past[:MAX_PAST], True
    if doc["decision"].strip() or doc["days"]:
        resume(doc)
        ss.welcome_back = True


def _remember(yes: bool) -> None:
    ss.remember, ss.declined = yes, not yes


def _forget() -> None:
    ss.remember, ss.declined, ss.store_clear = False, True, True


def offer() -> None:
    """One plain question, and only once there is something worth keeping."""
    if ss.get("remember"):
        st.caption(
            T(
                "已经帮你记住了，用这台设备再打开，会接着来。太久没打开，浏览器可能会自己清掉。",
                "This is remembered. Open the page on this device again and you carry on from here. If you stay away too long, the browser may clear it by itself.",
            )
        )
        st.button(T("别记了，全部清掉", "Stop, and clear everything"), on_click=_forget, type="tertiary", key="forget")
    elif not own():
        return
    elif ss.get("declined"):
        st.button(T("还是帮我记住吧", "Remember it for me after all"), on_click=_remember, args=(True,), type="tertiary", key="remember_yes")
    else:
        with st.container(border=True):
            st.markdown(f"**{T('下次打开，想接着写吗？', 'Want to carry on from here next time?')}**")
            st.caption(
                T(
                    "会存在你这台设备的浏览器里。别人也用这台设备的话，他们也看得到。",
                    "It is kept in the browser on this device. Anyone else who uses the device could see it too.",
                )
            )
            with st.container(horizontal=True):
                st.button(T("帮我记住", "Remember it"), on_click=_remember, args=(True,), key="remember_yes")
                st.button(T("不用", "No need"), on_click=_remember, args=(False,), key="no_remember")
