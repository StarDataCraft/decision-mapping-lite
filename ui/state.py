"""Session state: one document, and widgets that write straight into it.

Streamlit forgets a widget's value once the widget is off screen, so the document is the
only source of truth and every widget saves itself through on_change.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import streamlit as st

from core import examples
from core.model import blank, clone

ss = st.session_state
STEPS = 4


def init(default_lang: str) -> None:
    if "doc" in ss:
        return
    asked = st.query_params.get("lang")
    ss.lang = asked if asked in ("zh", "en") else default_lang
    ss.step, ss.view, ss.nav, ss.example = 1, "map", 0, None
    load(blank(ss.lang))


def T(zh: str, en: str) -> str:
    return zh if ss.lang == "zh" else en


def load(doc: dict, step: int = 1, example: str | None = None) -> None:
    ss.doc = doc
    ss.untouched = clone(doc)
    ss.example = example
    ss.coin = None
    ss.gen = ss.get("gen", 0) + 1  # new keys, so no widget keeps a value from the old document
    go(step)


def go(step: int) -> None:
    ss.step = max(1, min(STEPS, step))
    ss.nav = ss.get("nav", 0) + 1


def set_lang() -> None:
    picked = ss.get("lang_pick")
    if not picked or picked == ss.lang:
        return
    ss.lang = picked
    st.query_params["lang"] = picked
    if ss.doc == ss.untouched:  # nothing typed yet, so the starting text can change language too
        step = ss.step
        load(examples.load(ss.example, picked) if ss.example else blank(picked), step, ss.example)


def _slot(path: tuple) -> tuple[Any, Any]:
    """Resolve ("options", id, "name") to its container and last key."""
    node: Any = ss.doc
    for p in path[:-1]:
        node = next(x for x in node if x["id"] == p) if isinstance(node, list) else node.setdefault(p, {})
    return node, path[-1]


def _save(path: tuple, key: str) -> None:
    try:
        node, last = _slot(path)
    except StopIteration:  # the item was removed in the same run
        return
    node[last] = ss.get(key)


def bind(widget: Callable, label: str, *path: str, **kw: Any) -> Any:
    """Draw a widget that reads from and writes to the document at this path."""
    options = kw.get("options")
    tag = hashlib.md5(repr(options).encode()).hexdigest()[:6] if options is not None else ""
    key = f"{ss.gen}|{'|'.join(path)}|{tag}"
    if key not in ss:
        node, last = _slot(path)
        value = node.get(last)
        if options is not None and not isinstance(value, list) and value not in options:
            value = None
        elif isinstance(value, list):
            value = [v for v in value if v in options]
        if value is None and kw.get("selection_mode") == "multi":
            value = []
        ss[key] = value
    return widget(label, key=key, on_change=_save, args=(path, key), **kw)


def unbind(*path: str) -> None:
    """Forget the widgets at this path, so that they are drawn from the document again."""
    start = f"{ss.gen}|{'|'.join(path)}|"
    for k in [k for k in ss if isinstance(k, str) and k.startswith(start)]:
        del ss[k]
