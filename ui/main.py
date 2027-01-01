"""Pages and steps. The surface talks about days; the theory stays one tap away."""
from __future__ import annotations

import json
import secrets
from datetime import date, datetime, timedelta, timezone

import streamlit as st

from core import examples, panel, playbook, reader, report, schools
from core.analysis import CLEAR_WIN, ENOUGH, RUNS, SWITCH_COST, Result, analyze, missing, signal_gaps, triggers
from core.model import CHANCES, MAX_CRITERIA, MAX_OPTIONS, NONE, OUTSIDE, PICKS, blank, limits, named_options, new_criterion, new_option, normalize
from ui import ai, parts, store
from ui.state import STEPS, T, bind, go, init, load, set_lang, ss

esc = report.md_escape


def today() -> date:
    """The visitor's date, not the server's."""
    try:
        return (datetime.now(timezone.utc) - timedelta(minutes=st.context.timezone_offset or 0)).date()
    except Exception:
        return date.today()


def run(default_lang: str = "zh") -> None:
    st.set_page_config(page_title="Decision Mapping Lite", page_icon="🧭", layout="centered")
    init(default_lang)
    st.html(parts.CSS)
    parts.band(small=ss.view != "map" or ss.step > 1)
    main = {"map": T("做决定", "Decide"), "try": T("试着过", "Try it"), "review": T("回头看", "Look back")}

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        if ss.view not in main:
            st.button(T("返回", "Back"), on_click=_back, key="how_back")
        else:
            ss.view_pick = ss.view
            st.segmented_control(
                T("页面", "Page"), list(main), format_func=main.get, key="view_pick", required=True,
                label_visibility="collapsed", on_change=_set_view,
            )
        if ss.pop("lang_changed", False) or ss.get("lang_pick") is None:
            ss.lang_pick = ss.lang
        st.segmented_control(
            "Language", ["zh", "en"], format_func={"zh": "中文", "en": "EN"}.get, key="lang_pick", required=True,
            label_visibility="collapsed", on_change=set_lang,
        )

    {"map": page_map, "try": page_try, "stress": page_stress, "panel": page_panel, "review": page_review, "how": page_how}[ss.view]()

    st.divider()
    if ss.view != "how":
        st.button(T("结果是怎么算的，依据是什么", "How this works, and the research behind it"), on_click=_show, args=("how",), type="tertiary", key="to_how")
    if ss.get("remember"):
        kept = T(
            "你写的内容记在这台设备的浏览器里，用同一台设备的人也能看到。服务器处理完就丢，不保存。",
            "What you write is kept in this device's browser, where anyone using the device can see it. The server handles it and keeps nothing.",
        )
    else:
        kept = T(
            "你写的内容只在这次打开期间处理，不会保存。刷新或关闭就会清空。",
            "What you write is handled only while this page is open and is not stored. Refreshing or closing clears it.",
        )
    st.caption(kept + T("这里帮你理清自己的想法，不是医疗、法律或财务建议。", " This helps you sort out your own thoughts. It is not medical, legal or financial advice."))
    parts.scroll_top(ss.nav)
    store.sync()


def _set_view() -> None:
    ss.view = ss.view_pick or "map"
    ss.nav += 1


def _show(view: str, step: int | None = None) -> None:
    if view in ("how", "stress", "panel"):
        ss.trail = [*ss.get("trail", []), ss.view][-8:]
    ss.view = view
    go(step or ss.step)


def _back() -> None:
    trail = list(ss.get("trail", []))
    ss.view = trail.pop() if trail else "map"
    ss.trail = trail
    go(ss.step)


# ---------- the six steps ----------


def page_map() -> None:
    names = [
        T("现在", "Now"), T("几条路", "Paths"), T("在意的", "Matters"),
        T("比一比", "Compare"), T("试一试", "Trial"), T("结果", "Result"),
    ]
    ss.step_pick = ss.step
    st.segmented_control(
        T("步骤", "Step"), list(range(1, STEPS + 1)), format_func=lambda n: names[n - 1], key="step_pick",
        required=True, label_visibility="collapsed", on_change=lambda: go(ss.step_pick or ss.step), width="stretch",
    )
    (step_question, step_paths, step_criteria, step_scores, step_signals, step_result)[ss.step - 1]()

    if ss.step < STEPS:
        with st.container(horizontal=True, horizontal_alignment="distribute"):
            if ss.step > 1:
                st.button(T("上一步", "Back"), on_click=go, args=(ss.step - 1,), key="back")
            st.button(
                T(f"下一步：{names[ss.step]}", f"Next: {names[ss.step]}"),
                type="primary", on_click=go, args=(ss.step + 1,), key="next",
            )


def _read_upload(key: str, step: int) -> None:
    f = ss.get(key)
    if f is None:
        return
    try:
        doc = normalize(json.loads(f.getvalue().decode("utf-8-sig")), ss.lang)
    except (ValueError, UnicodeDecodeError, RecursionError):
        ss.upload_error = True
        return
    ss.upload_error = False
    load(doc, step)


def _uploader(key: str, step: int, label: str) -> None:
    # The generation in the key clears the box once a file has loaded.
    k = f"{key}{ss.gen}"
    st.file_uploader(label, type="json", key=k, on_change=_read_upload, args=(k, step), max_upload_size=2)
    if ss.get("upload_error"):
        st.error(
            T(
                "这个文件打不开。请选之前从这里下载的 .json 存档。",
                "That file could not be opened. Choose a .json file you downloaded from here.",
            )
        )


def step_question() -> None:
    if ss.pop("welcome_back", False):
        st.info(T("接着上次写的继续。", "Picking up where you left off."))
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(T("看看写好的例子：", "See a finished example:"), width="content")
        for k, v in examples.TITLES.items():
            st.button(T(*v), key=f"ex_{k}", on_click=lambda k=k: load(examples.load(k, ss.lang), STEPS, k))

    st.subheader(T("你在纠结什么？", "What are you stuck on?"))
    bind(
        st.text_area, T("像跟朋友说话那样写就行", "Write it the way you would tell a friend"), "decision", height=90,
        placeholder=T("例如：爸妈年纪大了，我要不要离开大城市？", "For example: my parents are getting older. Should I leave the big city?"),
    )
    bind(
        st.text_area, T("你现在普通的一天，是怎么过的？", "What is an ordinary day like for you now?"), "today", height=110,
        placeholder=T("几点起床，白天在做什么，和谁在一起，睡前在想什么", "When you get up, what fills the day, who you are with, what is on your mind before sleep"),
    )
    bind(
        st.text_input, T("这个决定，还会改变谁的生活？（选填）", "Whose life would this change besides yours? (optional)"), "people",
        placeholder=T("例如：爸妈和对象", "For example: my parents and my partner"),
    )
    bind(
        st.segmented_control, T("最晚什么时候必须定？", "When do you have to decide by?"), "deadline",
        options=["none", "month", "week"], required=True,
        format_func={"none": T("没有期限", "No deadline"), "month": T("一个月内", "Within a month"), "week": T("一周内", "Within a week")}.get,
    )

    st.subheader(T("你最近怎么样？", "How have you been lately?"))
    bind(
        st.segmented_control, T("这一周睡得好吗？", "Have you slept well this week?"), "sleep",
        options=["good", "ok", "bad"], required=True,
        format_func={"good": T("不错", "Well"), "ok": T("一般", "So-so"), "bad": T("很差", "Badly")}.get,
    )
    bind(
        st.segmented_control, T("想到这件事，心里是什么感觉？", "How does it feel to think about this?"), "emotion",
        options=["calm", "mixed", "intense"], required=True,
        format_func={"calm": T("平静", "Calm"), "mixed": T("有起伏", "Up and down"), "intense": T("很激烈", "Very intense")}.get,
    )
    if ss.doc["emotion"] == "intense" or ss.doc["sleep"] == "bad":
        bind(
            st.text_input, T("这一周，先照顾好自己的哪一件事？（选填）", "What one thing could you look after for yourself this week? (optional)"), "stabilizer",
            placeholder=T("例如：每天 12 点前睡", "For example: in bed by midnight every night"),
        )

    with st.expander(T("接着上次的存档继续", "Continue from a saved file")):
        _uploader("up_map", 1, T("选择你下载过的 .json 存档", "Choose a .json file you downloaded"))


def _add_option() -> None:
    ss.doc["options"].append(new_option())


def _drop_option(oid: str) -> None:
    d = ss.doc
    d["options"] = [o for o in d["options"] if o["id"] != oid]
    for grid in (d["scores"], d["scores_again"], d["keeps"]):
        grid.pop(oid, None)
    for row in d["outcomes"].values():
        row.pop(oid, None)
    d["changes_me"] = [x for x in d["changes_me"] if x != oid]
    d["picks"] = {k: v for k, v in d["picks"].items() if v != oid}
    if d["sunk"] == oid:
        d["sunk"] = None
    if d["gut"] == oid:
        d["gut"] = None


def step_paths() -> None:
    st.subheader(T("有哪几条路？", "Which paths are there?"))
    st.caption(
        T(
            "两到六条。继续现在的日子也算一条，建议留着，好拿来比。",
            "Two to six. Carrying on as you are is one of them, and worth keeping so there is something to compare with.",
        )
    )
    opts = ss.doc["options"]
    for n, o in enumerate(opts, 1):
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                bind(
                    st.text_input, T(f"第 {n} 条路", f"Path {n}"), "options", o["id"], "name", max_chars=80,
                    placeholder=T("给它起个短名字", "Give it a short name"),
                )
                st.button(
                    T("删除", "Remove"), key=f"del_{o['id']}", on_click=_drop_option, args=(o["id"],), disabled=len(opts) <= 2,
                )
            bind(
                st.text_area,
                T("就这样过下去，一年后普通的一天是什么样？", "If you carry on, what is an ordinary day like a year from now?")
                if o["status_quo"]
                else T("走了这条路，一年后普通的一天是什么样？", "A year into this path, what is an ordinary day like?"),
                "options", o["id"], "day", height=110,
                placeholder=T(
                    "别写最风光的那天，写一个平常的星期二：几点起，做什么，和谁吃饭，累不累",
                    "Not the best day. A plain Tuesday: when you get up, what you do, who you eat with, how tired you are",
                ),
            )
            bind(st.text_input, T("最难的时候，会是什么样？", "What would it be like at its hardest?"), "options", o["id"], "worst")
            if not o["status_quo"]:
                bind(
                    st.text_area, T("现在就能做的小事，一行一个（选填）", "Small things you could do now, one per line (optional)"), "options", o["id"], "controls", height=80,
                    placeholder=T("例如：找个周三，下班后坐车回家吃顿饭", "For example: pick a Wednesday and go home for dinner after work"),
                )
            if o["best"].strip():
                st.caption(T("你以前写过的顺利情况：", "What you wrote earlier about it going well: ") + esc(o["best"]))
    st.button(T("加一条路", "Add a path"), on_click=_add_option, disabled=len(opts) >= MAX_OPTIONS, key="add_opt")

    named = named_options(ss.doc)
    if len(named) >= 2:
        st.subheader(T("别想理由，你现在最想过哪种日子？", "Without giving reasons, which of these days do you want?"))
        labels = {o["id"]: esc(o["name"]) for o in named}
        bind(st.pills, T("直觉", "Gut feeling"), "gut", options=list(labels), format_func=lambda i: labels.get(i, ""), label_visibility="collapsed")


def _suggestions() -> list[str]:
    pool = [
        ("和在乎的人在一起", "Time with people I love"), ("钱够用", "Enough money"), ("有精力", "Sleep and energy"),
        ("做喜欢的事", "Doing what I enjoy"), ("以后还有得选", "Keeping options open"), ("学到东西", "Learning"),
        ("自己说了算", "Running my own day"), ("有自己的时间", "Time to myself"), ("心里踏实", "Peace of mind"),
        ("被人需要", "Being needed"), ("住得舒服", "A home I like"), ("身体好", "Good health"),
    ]
    have = {c["name"] for c in ss.doc["criteria"]}
    return [T(*x) for x in pool if T(*x) not in have]


def _add_criterion(key: str) -> None:
    name = (ss.get(key) or "").strip()[:40]
    if name and name not in {c["name"] for c in ss.doc["criteria"]} and len(ss.doc["criteria"]) < MAX_CRITERIA:
        ss.doc["criteria"].append(new_criterion(name))
    ss[key] = None if key == "crit_pick" else ""


def _drop_criterion(cid: str) -> None:
    ss.doc["criteria"] = [c for c in ss.doc["criteria"] if c["id"] != cid]
    ss.doc["weights_later"].pop(cid, None)
    for row in (*ss.doc["scores"].values(), *ss.doc["scores_again"].values()):
        row.pop(cid, None)


def step_criteria() -> None:
    st.subheader(T("什么时候，你觉得日子过对了？", "When did life feel right?"))
    bind(
        st.text_area, T("想一个具体的时候，哪怕只有几天。那时有什么？（选填）", "Think of a particular time, even a few days. What was there? (optional)"), "good_time", height=90,
        placeholder=T("例如：去年国庆在家待了一周，每天陪我爸散步，晚上十点就困了", "For example: a week at home last autumn, a walk with my dad every day, sleepy by ten"),
    )
    st.subheader(T("你的日子里，不能少什么？", "What can your days not do without?"))
    st.caption(
        T(
            "照着刚才想到的选。1 是有更好，5 是没有不行。总有几样比别的重要，别都选 5。",
            "Go by what came to mind just now. 1 is nice to have, 5 is essential. Some matter more than others, so do not give everything a 5.",
        )
    )
    crit = ss.doc["criteria"]
    for c in crit:
        with st.container(key=f"wrow_{c['id']}", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap="small"):
            st.markdown(f"**{esc(c['name'])}**", width="content")
            with st.container(horizontal=True, width="content", wrap=False, vertical_alignment="center"):
                bind(
                    st.segmented_control, c["name"], "criteria", c["id"], "weight", options=[1, 2, 3, 4, 5], required=True,
                    label_visibility="collapsed",
                )
                st.button(
                    "", icon=":material/close:", key=f"delc_{c['id']}", on_click=_drop_criterion, args=(c["id"],),
                    type="tertiary", help=T(f"去掉「{c['name']}」", f"Remove “{c['name']}”"),
                )
    if len(crit) < MAX_CRITERIA:
        st.pills(T("再加一条", "Add another"), _suggestions(), key="crit_pick", on_change=_add_criterion, args=("crit_pick",))
        st.text_input(
            T("或者自己写，按回车添加", "Or write your own and press Enter"), key="crit_new", max_chars=40,
            on_change=_add_criterion, args=("crit_new",),
        )
    else:
        st.caption(T("已经八条了。再多就分不清轻重，先去掉一条再加。", "That is eight. More would blur what matters, so remove one before adding."))

    st.subheader(T('有什么是绝对不行的？', 'What is out of the question?'))
    st.caption(
        T('一行一条。会碰到它的路，别的再好也不会推荐给你。', 'One per line. A path that crosses one will not be recommended, however good it is otherwise.')
    )
    bind(
        st.text_area, T('绝对不行的（选填）', 'Out of the question (optional)'), "limits", height=90, label_visibility="collapsed",
        placeholder=T('例如：不和对象长期异地', 'For example: no long-term distance from my partner'),
    )


def step_scores() -> None:
    doc = ss.doc
    opts, crit = named_options(doc), doc["criteria"]
    st.subheader(T('在那样的日子里，这些够不够？', 'In days like that, is there enough of this?'))
    if len(opts) < 2 or len(crit) < 2:
        st.info(T('先写下两条路的名字，再留两样你在意的，才能比。', 'Name two paths and keep two things that matter, and then you can compare.'))
        short = 2 if len(opts) < 2 else 3
        st.button(T("去补上", "Fill that in"), on_click=go, args=(short,), key="fix_scores")
        return
    st.caption(T("想着你写的那一天来选。1 几乎没有，5 很充足。", "Picture the day you described as you choose. 1 is almost none, 5 is plenty."))
    written = [o for o in opts if o["day"].strip()]
    if written:
        with st.expander(T("再看一眼你写的那几天", "Look again at the days you described")):
            for o in written:
                st.markdown(f"**{esc(o['name'])}**  \n{esc(o['day'])}")
    for c in crit:
        with st.container(border=True):
            st.markdown(f"**{esc(c['name'])}**")
            for o in opts:
                bind(st.segmented_control, esc(o["name"]), "scores", o["id"], c["id"], options=[1, 2, 3, 4, 5])

    st.subheader(T('如果走错了', 'If it turns out wrong'))
    lim = limits(doc)
    for o in opts:
        with st.container(border=True):
            st.markdown(f"**{esc(o['name'])}**")
            if o["worst"].strip():
                st.caption(T('你写的最难的时候：', 'What you wrote about its hardest: ') + esc(o["worst"]))
            bind(st.segmented_control, T('还回得来吗？1 很难，5 很容易', 'Could you come back from it? 1 very hard, 5 easily'), "options", o["id"], "reversibility", options=[1, 2, 3, 4, 5])
            bind(st.segmented_control, T('最难的时候，有多难熬？1 还好，5 熬不过去', 'How hard would its worst be to bear? 1 fine, 5 unbearable'), "options", o["id"], "severity", options=[1, 2, 3, 4, 5])
            bind(st.segmented_control, T('真会走到那一步吗？1 不太会，5 很可能', 'How likely is it to come to that? 1 unlikely, 5 very likely'), "options", o["id"], "likelihood", options=[1, 2, 3, 4, 5])
            bind(
                st.segmented_control, T('这样的日子，你有多了解？', 'How well do you know this kind of day?'), "options", o["id"], "confidence",
                options=["guess", "some", "firsthand"], required=True,
                format_func={"guess": T('全靠想象', 'Only imagining'), "some": T('听人说过', 'Heard from others'), "firsthand": T('自己过过', 'Lived it')}.get,
            )
            if lim:
                bind(st.pills, T('它会碰到哪条绝对不行的？没有就不选', 'Does it cross anything out of the question? Leave empty if not'), "options", o["id"], "breaks", options=lim, format_func=esc, selection_mode="multi")

    left = sum(m[2].get("n", 0) for m in missing(doc) if m[0] == "scores")
    if left:
        st.caption(T(f"还差 {left} 格没选。", f"{left} still to choose."))


def _draft(oid: str, days: int) -> None:
    o = next(x for x in ss.doc["options"] if x["id"] == oid)
    commit, stop = report.suggest_signals(o, days, ss.lang)
    for k, v in (("commit", commit), ("stop", stop)):
        if not o[k].strip():
            o[k] = v
            ss.pop(f"{ss.gen}|options|{oid}|{k}|", None)


def _signal(o: dict, k: str, label: str, hint: str) -> None:
    text = bind(st.text_area, label, "options", o["id"], k, height=80, placeholder=hint)
    gaps = signal_gaps(text or "")
    if gaps and gaps != ["empty"]:
        need = T("和", " and ").join({"number": T("数字", "a number"), "time": T("期限", "a time limit")}[g] for g in gaps)
        st.caption(T(f"加上{need}，到时候才好判断。", f"Add {need}, so you can tell when it happens."))


def step_signals() -> None:
    doc = ss.doc
    r = analyze(doc)
    st.subheader(T("先过几天，怎么知道合不合适？", "After a few days of it, how will you know?"))
    st.caption(
        T(
            "趁现在心里清楚，先写下来。真过起来会累、会心软，到时候就照这个看。",
            "Write it while your head is clear. Once you are in it you will get tired or soft-hearted, and this is what you will go by.",
        )
    )
    opts = named_options(doc)
    if r and r.lead:
        ids = [x.id for x in (r.target, r.lead, r.second) if x and not x.status_quo]
        ids = list(dict.fromkeys(ids)) or [r.lead.id]
        opts = [next(o for o in opts if o["id"] == i) for i in ids]
        st.caption(T('只写需要去试的那几条。', 'Only for the paths that call for a trial.'))
    if not opts:
        st.info(T('还没有写下几条路。', 'No paths written down yet.'))
        st.button(T('去写', 'Write them down'), on_click=go, args=(2,), key="fix_signals")
    for o in opts:
        with st.container(border=True):
            st.markdown(f"**{esc(o['name'])}**")
            _signal(o, "commit", T('看到什么，说明这样的日子适合你？', 'What would show that this life suits you?'), T('例如：两周里回家吃 3 次晚饭，至少 2 次觉得不累', 'For example: 3 dinners at home in two weeks, and not tired after at least 2'))
            bind(
                st.segmented_control, T('你估计有多大可能看到它？回头看时会拿来对照', 'How likely do you think that is? You will check this when you look back'),
                "options", o["id"], "chance", options=list(CHANCES), format_func=lambda n: f"{n}%",
            )
            _signal(o, "stop", T('看到什么，说明不适合？', 'What would show that it does not?'), T('例如：连着 5 天，到了晚上只想逃开', 'For example: 5 days in a row of wanting to get away by evening'))
            if not o["commit"].strip() or not o["stop"].strip():
                st.button(T("帮我起草空着的", "Draft the empty ones"), key=f"draft_{o['id']}", on_click=_draft, args=(o["id"], r.days if r else 14))

    st.subheader(T('假设一年后，你后悔了', 'Suppose that a year from now you regret it'))
    bind(
        st.text_area, T('最可能是因为什么？（选填）', 'What most likely went wrong? (optional)'), "premortem", height=80,
        placeholder=T("例如：太累，连着几周没碰，慢慢就停了", "For example: too tired, skipped a few weeks, and it quietly died"),
    )
    st.caption(T("会变成计划里的一步，让它少发生一点。", "It becomes a step in your plan, to make it less likely."))

    bind(
        st.segmented_control, T("哪种后悔更难受？", "Which regret would be harder?"), "regret", options=["not_trying", "failing", "same"],
        format_func={"not_trying": T("没去试", "Not having tried"), "failing": T("试了却不行", "Trying and it not working"), "same": T("差不多", "About the same")}.get,
    )


def _save_file() -> bytes:
    return json.dumps(ss.doc, ensure_ascii=False, indent=2).encode("utf-8")


def _restart() -> None:
    ss.remember, ss.store_clear = False, True
    load(blank(ss.lang))


def step_result() -> None:
    doc = ss.doc
    gaps = missing(doc)
    r = analyze(doc)
    if r is None:
        st.subheader(T('还差一点', 'Almost there'))
        text = {
            "decision": T("写下你要做的决定", "Write down the decision"),
            "options": T('至少写下两条路的名字', 'Name at least two paths'),
            "criteria": T('至少留两样你在意的', 'Keep at least two things that matter'),
        }
        for n, (code, step, info) in enumerate(gaps):
            label = text.get(code) or T(f"「{info.get('name')}」还差 {info.get('n')} 格没选", f"“{info.get('name')}” has {info.get('n')} left to choose")
            st.button(esc(label), on_click=go, args=(step,), key=f"gap_{n}", icon=":material/edit:")
        return

    if reader.in_danger(doc) and not ss.get("im_ok"):
        ai.care_message()
        st.button(T("我没事，继续看", "I am all right, go on"), on_click=lambda: ss.update(im_ok=True), key="im_ok_button")
        return
    now = today()
    title, body = report.verdict(doc, r, ss.lang)
    if doc["decision"].strip():
        st.caption(esc(doc["decision"]))
    st.html(f"<h2 lang='{ss.lang}' class='dm-verdict' style='padding:0'>{parts.escape(title)}</h2><p class='dm-lede'>{parts.escape(body)}</p>")
    if r.verdict == "either":
        _coin(r)

    shown = list(dict.fromkeys(x.id for x in (r.target, r.lead, r.second) if x))[:2]
    others = [x.id for x in r.rows if x.id not in shown]
    if not shown:
        shown, others = others, []
    for oid in shown:
        parts.life_card(doc, r, oid)
    if others:
        with st.expander(T("其他的路", "The other paths")):
            for oid in others:
                parts.life_card(doc, r, oid)
    gut = report.gut_note(doc, r, ss.lang)
    if gut:
        st.markdown(esc(gut))

    trying = r.verdict not in ("weak", "blocked", "steady", "stay")
    st.subheader(T("先过一小段", "Live a small piece of it first") if trying else T("接下来", "What to do now"))
    steps = report.plan(doc, r, ss.lang, now)
    parts.timeline(steps)
    with st.container(horizontal=True):
        if trying:
            st.button(T("开始试着过", "Start living it"), type="primary", on_click=_show, args=("try",), key="to_try")
        st.download_button(
            T("加到日历", "Add to calendar"), report.to_ics(steps, doc["decision"]).encode(), "decision_plan.ics", "text/calendar",
            on_click="ignore", icon=":material/event:", key="dl_ics",
        )
    if trying:
        _signals_summary(doc, r)

    ai.section("result")

    st.subheader(T("想得再深一点", "Go a little deeper"))
    if r.lead and r.second:
        st.markdown(T("不急，想放心一点的时候再看。", "No hurry. Look at these when you want to feel surer."))
        with st.container(horizontal=True):
            st.button(T("换个角度问自己", "Ask yourself from other angles"), on_click=_show, args=("panel",), key="to_panel")
            st.button(T("万一想错了呢", "What if I am wrong?"), on_click=_show, args=("stress",), key="to_stress")
    if st.toggle(T("看地图和分数", "Show the map and scores"), key="show_map"):
        _numbers(doc, r)

    st.subheader(T("留着它", "Keep it"))
    store.toggle(
        "remember_result", T("记在这台设备上", "Remember on this device"),
        T("下次打开会接着今天的继续。别人也用这台设备的话，别开。", "Next time you can carry on from here. Leave it off if others use this device."),
    )
    memo = report.blocks(doc, r, ss.lang, now)
    stamp = now.strftime("%Y%m%d")
    with st.container(horizontal=True):
        st.download_button(T("下载存档", "Save a file"), _save_file(), f"decision_{stamp}.json", "application/json", on_click="ignore", key="dl_json")
        st.download_button(T("备忘录（可打印）", "Memo (printable)"), report.to_html(memo, ss.lang).encode(), f"decision_memo_{stamp}.html", "text/html", on_click="ignore", key="dl_html")
        st.download_button(T("备忘录（Markdown）", "Memo (Markdown)"), report.to_markdown(memo).encode(), f"decision_memo_{stamp}.md", "text/markdown", on_click="ignore", key="dl_md")
    with st.container(horizontal=True):
        st.button(T("回去改", "Go back and change things"), on_click=go, args=(4,), key="to_scores")
        with st.popover(T("重新开始", "Start over")):
            st.markdown(T("现在写的内容会清空，包括记在这台设备上的。", "Everything you wrote will be cleared, including what is kept on this device."))
            st.button(T("清空并重新开始", "Clear and start over"), on_click=_restart, key="restart")


def _numbers(doc: dict, r: Result) -> None:
    parts.decision_map(r)
    parts.path_table(r)
    parts.score_table(doc, r)
    more = report.worth_thinking(r, ss.lang)
    if more:
        st.markdown(f"**{T('还值得再想吗？', 'Is it worth thinking more? ')}{more[0]}**  \n{esc(more[1])}")
    found = report.notes(doc, r, ss.lang)
    if found:
        parts.bullet_list(found)


def _toss(names: list[str]) -> None:
    ss.coin = secrets.choice(names)
    ss.pop(f"coin_feel{ss.gen}", None)


def _coin(r: Result) -> None:
    names = [r.lead.name, r.second.name]
    if not ss.coin or ss.coin not in names:
        st.button(T("抛一枚硬币", "Toss a coin"), on_click=_toss, args=(names,), key="toss", icon=":material/paid:")
        return
    st.markdown(T(f"硬币说：**{esc(ss.coin)}**", f"The coin says: **{esc(ss.coin)}**"))
    feel = st.segmented_control(
        T("你的第一反应是？", "What was your first reaction?"), ["relief", "regret", "none"],
        format_func={"relief": T("松一口气", "Relief"), "regret": T("有点失望", "Disappointment"), "none": T("没感觉", "Nothing")}.get,
        key=f"coin_feel{ss.gen}",
    )
    other = names[1] if ss.coin == names[0] else names[0]
    if feel:
        st.info(
            {
                "relief": T(f"那就是它了：{esc(ss.coin)}。", f"Then that is the one: {esc(ss.coin)}."),
                "regret": T(f"你其实已经有答案了：{esc(other)}。", f"You already had your answer: {esc(other)}."),
                "none": T("那就真的都行。照硬币说的走，把精力留给走好它。", "Then either really is fine. Go with the coin and save your energy for doing it well."),
            }[feel]
        )
    if r.lead.status_quo or r.second.status_quo:
        st.caption(
            T(
                "有一项两万多次抛硬币的实验：为大事纠结的人里，被硬币指向改变的那些，半年后平均更开心。平均不等于你，但僵持不下时，可以给改变多一点分量。",
                "In an experiment with over 20,000 coin tosses, people stuck on a big decision were on average happier six months later if the coin told them to change. An average is not you, but in a tie, change deserves a little extra weight.",
            )
        )


def _signals_summary(doc: dict, r: Result) -> None:
    st.subheader(T('到时候看什么', 'What to look for'))
    o = report.target(doc, r)
    if not (o["commit"].strip() or o["stop"].strip()):
        st.markdown(T("还没写怎么算合适、怎么算不合适。", "You have not yet said what would show that it suits you, or does not."))
        st.button(T("现在写", "Write them now"), on_click=go, args=(5,), key="to_signals")
        return
    st.markdown(f"**{T('这样就继续', 'Go on if')}**  \n{esc(o['commit']) or '–'}")
    st.markdown(f"**{T('这样就停下', 'Stop if')}**  \n{esc(o['stop']) or '–'}")


# ---------- living it ----------


def _log_day() -> None:
    g = ss.gen
    path = ss.get(f"day_path{g}")
    ss.doc["days"].append(
        {
            "date": today().isoformat(),
            "path": "" if path in (None, NONE) else path,
            "feel": ss[f"day_feel{g}"],
            "note": (ss.get(f"day_note{g}") or "").strip()[:500],
        }
    )
    ss[f"day_feel{g}"], ss[f"day_note{g}"] = None, ""
    ss.day_logged = True


def _drop_day(n: int) -> None:
    if n < len(ss.doc["days"]):
        ss.doc["days"].pop(n)


def _trying(doc: dict, r: Result | None) -> dict | None:
    """The path being lived: the one with days noted, else the one to act on. Never the life already being lived."""
    if r is None:
        return None
    opts = {o["id"]: o for o in named_options(doc) if not o["status_quo"]}
    noted = [d["path"] for d in doc["days"] if d["path"] in opts]
    if noted:
        return opts[max(opts, key=noted.count)]
    if r.target and r.target.id in opts:
        return opts[r.target.id]
    rest = [x for x in r.rows if x.id in opts and not x.blocked]
    return opts[max(rest, key=lambda x: x.score).id] if rest else None


def page_try() -> None:
    doc, g = ss.doc, ss.gen
    r = analyze(doc)
    o = _trying(doc, r)
    if ss.pop("welcome_back", False):
        st.info(T("你回来了，接着记今天。", "Welcome back. Carry on with today."))
    st.subheader(T("先过几天，再做决定", "Live a few days of it, then decide"))
    if o is None:
        st.markdown(T("先写下几条路，看看哪一条值得试。", "Write down your paths first and see which one is worth trying."))
        st.button(T("去写", "Write them down"), on_click=_show, args=("map", 6 if named_options(doc) else 1), type="primary", key="try_fix")
        return
    if o["day"].strip():
        parts.day_quote(o["name"], o["day"])
    st.markdown(
        T(
            "挑一天，照这样过。过不了的部分，去陪正在过这种日子的人待半天，问他昨天是怎么过的。别只问喜不喜欢，多问细节。",
            "Pick a day and live it this way. For the parts you cannot, spend half a day with someone who does, and ask how yesterday went. Ask for details, not just whether they like it.",
        )
    )

    st.subheader(T("今天过得怎么样？", "How was today?"))
    opts = named_options(doc)
    names = {NONE: T("平常的一天", "An ordinary day")} | {x["id"]: esc(x["name"]) for x in opts if not x["status_quo"]}
    st.pills(T("今天照哪种日子过的？", "Which kind of day was it?"), list(names), format_func=names.get, key=f"day_path{g}")
    feel = st.segmented_control(
        T("到了晚上，你是什么状态？1 被掏空，5 很有力气", "How are you by evening? 1 drained, 5 full of energy"), [1, 2, 3, 4, 5], key=f"day_feel{g}",
    )
    st.text_input(
        T("一句话：今天哪一刻，最像或最不像你想要的日子？", "One line: which moment was most, or least, like the life you want?"), key=f"day_note{g}", max_chars=300,
    )
    st.button(T("记下今天", "Save today"), type="primary", disabled=not (feel and ss.get(f"day_path{g}")), on_click=_log_day, key="log_day")
    if ss.pop("day_logged", False):
        later = "" if ss.get("remember") else T("想明天接着记，打开下面的开关，或者下载存档。", " To carry on tomorrow, turn on the switch below or save a file.")
        st.success(T("记下了。", "Saved.") + later)

    store.toggle(
        "remember_try", T("记在这台设备上", "Remember on this device"),
        T("明天打开，会直接回到这里。别人也用这台设备的话，别开。", "Tomorrow it opens right here. Leave it off if others use this device."),
    )

    if doc["days"]:
        st.subheader(T("这些天", "These days"))
        for x in opts:
            line = report.tried_line(doc, x["id"], ss.lang)
            if line:
                st.markdown(esc(line))
        label = {x["id"]: x["name"].strip() for x in opts} | {"": T("平常的一天", "An ordinary day")}
        order = sorted(range(len(doc["days"])), key=lambda n: (doc["days"][n]["date"], n), reverse=True)
        for n in order[:60]:
            d = doc["days"][n]
            with st.container(horizontal=True, vertical_alignment="top", wrap=False, gap="small"):
                parts.day_row(d, label.get(d["path"], ""), bool(d["path"]))
                st.button(
                    "", icon=":material/close:", key=f"dd_{n}_{len(doc['days'])}", type="tertiary", on_click=_drop_day, args=(n,),
                    help=T("删掉这天", "Remove this day"),
                )
        ai.section("try")
        with st.container(horizontal=True):
            st.button(T("够了，回头看看", "That is enough, look back"), on_click=_show, args=("review",), key="to_review")
            st.download_button(T("下载存档", "Save a file"), _save_file(), f"decision_{today():%Y%m%d}.json", "application/json", on_click="ignore", key="dl_try")


# ---------- review ----------


def _save_review() -> None:
    g = ss.gen
    o = _trying(ss.doc, analyze(ss.doc))
    seen = ss.get(f"rv_c{g}")
    ss.doc["reviews"].append(
        {
            "chance": str(o["chance"] or "") if seen in ("yes", "no") else "",
            "hit": {"yes": "1", "no": "0"}.get(seen, ""),
            "date": today().isoformat(),
            "decision": ss[f"rv_dec{g}"],
            "happened": (ss.get(f"rv_hap{g}") or "").strip(),
            "learned": (ss.get(f"rv_learn{g}") or "").strip(),
        }
    )
    for k in ("rv_c", "rv_s", "rv_proc", "rv_res", "rv_dec", "rv_hap", "rv_learn"):
        ss.pop(f"{k}{g}", None)
    ss.review_saved = True


def page_review() -> None:
    doc, g = ss.doc, ss.gen
    r = analyze(doc)
    st.subheader(T('过了这些天，你怎么想？', 'After these days, what do you think?'))
    if _trying(doc, r) is None:
        st.markdown(T('打开当时的存档，看看你写过什么，再看看后来真实发生了什么。', 'Open the file you saved, see what you wrote then, and set it beside what really happened.'))
        _uploader("up_review", STEPS, T("选择你的 .json 存档", "Choose your .json file"))
        return

    o = _trying(doc, r)
    st.markdown(esc(doc["decision"]))
    st.markdown(T(f"你试的是「{esc(o['name'])}」。", f"The path you are trying is “{esc(o['name'])}”."))
    if o["day"].strip():
        parts.day_quote(T("你当时想象的一天", "The day you imagined"), o["day"])
    said = report.tried_line(doc, o["id"], ss.lang)
    if said:
        st.markdown(f"**{T('真过起来', 'How it really went')}**  \n{esc(said)}")
        lines = [d["note"] for d in doc["days"] if d["path"] == o["id"] and d["note"]][-5:]
        if lines:
            parts.bullet_list(lines)
    with st.expander(T("换一个存档", "Open a different file")):
        _uploader("up_review", STEPS, T("选择你的 .json 存档", "Choose your .json file"))

    yn = {"yes": T("出现了", "Yes"), "partly": T("部分", "Partly"), "no": T("没有", "No")}
    st.markdown(f"**{T('你说过，这样说明适合', 'You said this would show it suits you')}**  \n{esc(o['commit']) or T('（当时没有写）', '(None written)')}")
    c = st.segmented_control(T("它出现了吗？", "Did it happen?"), list(yn), format_func=yn.get, key=f"rv_c{g}")
    st.markdown(f"**{T('你说过，这样说明不适合', 'You said this would show it does not')}**  \n{esc(o['stop']) or T('（当时没有写）', '(None written)')}")
    s = st.segmented_control(T("它出现了吗？", "Did it happen?") + " ", list(yn), format_func=yn.get, key=f"rv_s{g}")

    if c and s:
        if s == "yes" and c == "yes":
            msg = T('两样都出现了，说明当初写得不够清楚。改一改，再过几天。', 'Both happened, so what you wrote was not clear enough. Rewrite it and live a few more days.')
        elif s == "yes":
            msg = T('不适合的样子出现了。这是你心里清楚的时候写下的，信它。停下不是失败，是你提前知道了。', 'What you feared showed up. You wrote this while your head was clear, so trust it. Stopping is not failing. You found out early.')
        elif c == "yes":
            msg = T('这样的日子适合你。可以往前再走一步，再过长一点。', 'This life suits you. Take the next step and live it for longer.')
        else:
            msg = T('还看不出来。别只是再等等，换个地方试：试一天里的另一段，或者换个人问。', 'Not clear yet. Do not simply wait longer. Try another part of the day, or ask someone else.')
        st.info(msg)

    st.subheader(T('别只看结果', 'Look past the outcome'))
    proc = st.segmented_control(
        T("以当时能知道的信息，那个决定做得合理吗？", "Given what you could have known then, was it a sound decision?"), ["good", "bad"],
        format_func={"good": T("合理", "Yes"), "bad": T("漏了该查的", "I missed something")}.get, key=f"rv_proc{g}",
    )
    res = st.segmented_control(
        T("结果怎么样？", "How did it turn out?"), ["good", "bad"],
        format_func={"good": T("好", "Well"), "bad": T("不好", "Badly")}.get, key=f"rv_res{g}",
    )
    if proc and res:
        st.info(
            {
                ("good", "good"): T("想得清楚，结果也好。把这次的做法留下来，下次照用。", "Sound decision, good outcome. Keep what you did and use it again."),
                ("good", "bad"): T("决定没有错，是运气不好。别因为这次的结果，就丢掉好的方法。", "The decision was sound and luck was not. Do not drop a good method because of one result."),
                ("bad", "good"): T("这次是运气好。结果掩盖了漏洞，下次未必。把漏掉的那一步写下来。", "You were lucky. The outcome hides a gap that may cost you next time. Write down the step you missed."),
                ("bad", "bad"): T("代价已经付了，别浪费它。写下一个下次一定会先查的问题。", "You have already paid for this one, so use it. Write down one question you will always check next time."),
            }[(proc, res)]
        )

    st.text_area(T("实际发生了什么？", "What actually happened?"), key=f"rv_hap{g}", height=90)
    st.text_area(T("下次会做的一点不同（选填）", "One thing you will do differently (optional)"), key=f"rv_learn{g}", height=70)
    names = {k: T(*v) for k, v in report.DECISIONS.items()}
    dec = st.segmented_control(T("现在决定", "Your decision now"), list(names), format_func=names.get, key=f"rv_dec{g}")
    st.button(T('记下这次', 'Record this'), type="primary", disabled=not dec, on_click=_save_review, key="rv_save")

    if doc["reviews"]:
        st.subheader(T('以前的回看', 'Earlier looks back'))
        parts.bullet_list([report.review_line(x, ss.lang) for x in doc["reviews"]])
        if ss.pop("review_saved", False):
            st.success(T("已记下。下载新存档，这条记录才会留下来。", "Recorded. Download the new file to keep it."))
        with st.container(horizontal=True):
            st.download_button(
                T("下载新存档", "Download the new file"), _save_file(), f"decision_{today():%Y%m%d}.json", "application/json",
                on_click="ignore", key="dl_review",
            )
            st.button(T('带着这些，再比一次', 'Compare again with what you know now'), on_click=_show, args=("map", 4), key="rv_again")

    _calibration()


def _calibration() -> None:
    """Forecasts against outcomes, across this file and any older ones the person adds."""
    st.subheader(T("你的预测准不准？", "How good are your forecasts?"))
    st.caption(
        T('你估过可能性。把以前的存档也放进来，次数越多越看得清。', 'You gave a chance each time. Add older files too: the more there are, the clearer the picture.')
    )
    files = st.file_uploader(
        T("其他存档（可多选）", "Other files (choose several)"), type="json", accept_multiple_files=True, key=f"cal{ss.gen}", max_upload_size=2,
    )
    docs, bad = {json.dumps(ss.doc["reviews"], sort_keys=True): ss.doc["reviews"]}, 0
    for f in files or []:
        try:
            old = normalize(json.loads(f.getvalue().decode("utf-8-sig")), ss.lang)["reviews"]
            docs[json.dumps(old, sort_keys=True)] = old  # the same history twice counts once
        except (ValueError, UnicodeDecodeError, RecursionError):
            bad += 1
    if bad:
        st.error(T(f"有 {bad} 个文件打不开，已跳过。", f"{bad} could not be opened and were skipped."))
    got = report.calibration([x for v in docs.values() for x in v])
    if not got:
        st.markdown(T('还没有可以对照的。在「试一试」那步估一个可能性，回头看时就会出现在这里。', 'Nothing to check yet. Give a chance at the Trial step and it will show up here when you look back.'))
        return
    n, said, came = got
    st.markdown(
        T(
            f"{n} 次预测里，你平均估 **{said:.0f}%**，实际出现了 **{came:.0f}%**。",
            f"Over {n} forecast{'s' if n > 1 else ''} you gave **{said:.0f}%** on average, and **{came:.0f}%** came true.",
        )
    )
    if n < 5:
        st.caption(T("不到 5 次，先别下结论。", "Fewer than 5, so draw no conclusion yet."))
    elif abs(said - came) < 10:
        st.caption(T("你的把握和现实对得上。", "Your confidence matches reality."))
    elif said > came:
        st.caption(T("你偏乐观。下次估完，先减一点再写。", "You lean optimistic. Next time, take a little off before writing it down."))
    else:
        st.caption(T("你偏悲观。事情比你以为的更常成。", "You lean pessimistic. Things work out more often than you expect."))


# ---------- stress tests ----------


def page_stress() -> None:
    doc = ss.doc
    r = analyze(doc)
    st.subheader(T('万一想错了呢？', 'What if you are wrong?'))
    if r is None or r.lead is None or r.second is None:
        st.markdown(
            T('先把前面几步写完，并且至少有两条路不碰你说的绝对不行的事。', 'Finish the earlier steps, with at least two paths that cross nothing you ruled out.')
        )
        st.button(T("去看还差什么", "See what is missing"), on_click=_show, args=("map", 6), type="primary", key="stress_fix")
        return
    st.markdown(
        T(
            f"现在看起来最合适的是「{esc(r.lead.name)}」。这么说，其实默认了四件事，下面一件一件地拆。每件一两分钟，做哪件都行。",
            f"“{esc(r.lead.name)}” looks best for now. Saying so takes four things for granted. Take them apart one at a time. Each takes a minute or two, in any order.",
        )
    )
    items = report.stress(doc, r, ss.lang)
    parts.test_list(items)
    names = {k: n for k, n, _, _ in items}
    if ss.get("test_pick") is None:
        ss.test_pick = next((k for k, _, held, _ in items if held is None), "route")
    st.segmented_control(
        T("选一项", "Pick one"), list(names), format_func=names.get, key="test_pick", required=True, label_visibility="collapsed", width="stretch",
    )
    {"route": _test_route, "futures": _test_futures, "selves": _test_selves, "again": _test_again}[ss.test_pick](doc, r)

    st.subheader(T("找一个不会顺着你说的 AI", "Get an AI that will not agree with you"))
    st.markdown(
        T(
            "直接问 AI 该选哪个，它容易顺着你的倾向说。这段话故意不告诉它你的分数、直觉和领先的路径，只让它挑错。复制给你常用的 AI，再带着它的反对意见回来改分数。",
            "Ask an AI which to choose and it tends to go along with what you already lean towards. This text leaves out your scores, your gut feeling and the leader, and asks only for faults. Paste it into the AI you use, then bring its objections back to your scores.",
        )
    )
    with st.expander(T("看这段话，右上角可以复制", "See the text, with a copy button at the top right")):
        st.code(report.brief(doc, ss.lang), language=None, wrap_lines=True)
        st.caption(T("里面有你写的路径和底线。不想让那个 AI 知道的，先删掉。", "It includes your paths and limits. Remove anything you would rather not share with that AI."))


def _test_route(doc: dict, r: Result) -> None:
    st.markdown(
        T(
            "**路可以有先有后。** 一条没把握但留有退路的路，常常比分数更高、却会关上门的路更值得先走。",
            "**Paths can come in sequence.** An uncertain path with ways out is often a better first step than a higher-scoring one that closes doors.",
        )
    )
    opts = named_options(doc)
    labels = {o["id"]: esc(o["name"]) for o in opts} | {NONE: T("都转不了", "None of them")}
    for o in opts:
        others = [x["id"] for x in opts if x["id"] != o["id"]] + [NONE]
        bind(
            st.pills, T(f"先走「{esc(o['name'])}」一段时间，之后还能转去哪几条？", f"After a while on “{esc(o['name'])}”, which could you still move to?"),
            "keeps", o["id"], options=others, format_func=lambda k: labels.get(k, ""), selection_mode="multi",
        )
    t = r.route
    if t:
        parts.route_strip(r)
        order = sorted(t.values, key=lambda k: -t.values[k])
        parts.number_table(
            [T("第一步", "First step"), T("只看分数", "Score alone"), T("算上退路", "With ways out")],
            [(r.row(k), [f"{r.row(k).score:.0f}", f"{t.values[k]:.0f}"], k == t.first.id) for k in order],
        )
        if t.closes:
            st.caption(T("走这一步会关上：", "This step closes: ") + esc(T("、", ", ").join(x.name for x in t.closes)))


def _test_futures(doc: dict, r: Result) -> None:
    st.markdown(
        T('**生活不会照计划来。** 家人生病、公司裁员、孩子出生，都可能发生。找一条不管发生什么都不会太后悔的路。下面三种情况，可以改成你自己担心的。', '**Life will not go to plan.** Someone falls ill, a company lays people off, a baby arrives. Look for the path you would not badly regret whatever happens. Change the three below to what worries you.')
    )
    opts = named_options(doc)
    for n, f in enumerate(doc["futures"], 1):
        with st.container(border=True):
            bind(st.text_input, T(f"情况 {n}", f"Case {n}"), "futures", f["id"], "name", max_chars=30)
            st.caption(T('这时候，每条路的日子过得怎么样？1 很差，5 很好', 'How are your days on each path then? 1 bad, 5 very good'))
            for o in opts:
                bind(st.segmented_control, esc(o["name"]), "outcomes", f["id"], o["id"], options=[1, 2, 3, 4, 5])
    t = r.futures
    if t:
        rows = sorted((x for x in r.rows if not x.blocked), key=lambda x: (t.regret[x.id], x.id != t.best.id))
        parts.number_table(
            [T("路径", "Path"), T("最坏差多少", "Worst gap"), T("发生在", "In")],
            [(x, [f"{t.regret[x.id]:g}", t.where[x.id] if t.regret[x.id] else "–"], x.id == t.best.id) for x in rows],
        )
        st.caption(T("最坏差多少：在最不利的未来里，它比当时最好的路径低几分。越小越稳。", "Worst gap: how far it falls behind the best path in its least favourable case. Smaller is steadier."))


def _test_selves(doc: dict, r: Result) -> None:
    st.markdown(
        T(
            "**你也会变。** 想象十年后的你，已经过着其中一种生活，正回头看今天。那时的你，会觉得每条标准有多重要？",
            "**You will change too.** Picture yourself in ten years, living one of these lives and looking back at today. How much would each criterion matter to that person?",
        )
    )
    for c in doc["criteria"]:
        with st.container(key=f"wrow_{c['id']}", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap="small"):
            st.markdown(f"**{esc(c['name'])}**  \n" + T(f"现在是 {c['weight']}", f"Now {c['weight']}"), width="content")
            bind(st.segmented_control, c["name"], "weights_later", c["id"], options=[1, 2, 3, 4, 5], label_visibility="collapsed")
    opts = named_options(doc)
    labels = {o["id"]: esc(o["name"]) for o in opts}
    bind(
        st.pills, T("哪几条路走过之后，你可能会变成另一个人？（选填）", "Which paths might change who you are? (optional)"), "changes_me",
        options=list(labels), format_func=lambda k: labels.get(k, ""), selection_mode="multi",
    )
    changing = [labels[k] for k in doc["changes_me"] if k in labels]
    if changing:
        st.info(
            T(
                f"对「{'、'.join(changing)}」，你现在的想象参考价值有限：想象它的人，和走完它的人，在意的可能不是同一件事。与其继续想象，不如去问两个走过的人，他们后来在意的东西变了没有。",
                f"Your scores for {', '.join(changing)} can only tell you so much. The person scoring it and the person who has lived it may not want the same things. Rather than imagine harder, ask two people who did it whether what they care about changed.",
            )
        )
    t = r.selves
    if t:
        rows = sorted((x for x in r.rows if not x.blocked), key=lambda x: -min(x.score, t.scores[x.id]))
        parts.number_table(
            [T("路径", "Path"), T("现在的你", "You now"), T("十年后的你", "You in ten years")],
            [(x, [f"{x.score:.0f}", f"{t.scores[x.id]:.0f}"], x.id == t.shared.id) for x in rows],
        )
        st.caption(T("排在最前的，是两个你都比较能接受的那条。", "The one at the top is the path both of you can best live with."))


def _clear_again() -> None:
    ss.doc["scores_again"] = {}
    for k in [k for k in ss if isinstance(k, str) and k.startswith(f"{ss.gen}|scores_again|")]:
        del ss[k]


def _test_again(doc: dict, r: Result) -> None:
    st.markdown(
        T(
            "**同一个问题，你换个时间会给出不同的答案。** 先假设第一遍打错了，想想错在哪，再凭现在的判断重打一遍。最好隔一两天，用存档回来做。第一遍的分数先不给你看。",
            "**Ask yourself the same thing at another time and the answer moves.** Assume your first round was wrong, think about why, then score again on what you believe now. Best done a day or two later, from your saved file. Your first scores stay hidden.",
        )
    )
    opts = list(reversed(named_options(doc)))  # a different order, so the first round is harder to copy
    for c in reversed(doc["criteria"]):
        with st.container(border=True):
            st.markdown(f"**{esc(c['name'])}**")
            for o in opts:
                bind(st.segmented_control, esc(o["name"]), "scores_again", o["id"], c["id"], options=[1, 2, 3, 4, 5])
    t = r.again
    if t:
        o, c, one, two = t.widest
        if one != two:
            st.info(
                T(
                    f"差得最多的是「{esc(o)}」在「{esc(c)}」上：第一遍 {one}，第二遍 {two}。这一格你其实还不知道，值得去查。",
                    f"The widest gap is “{esc(o)}” on “{esc(c)}”: {one} the first time, {two} the second. That is the one you do not really know yet, so find out.",
                )
            )
        st.caption(T("现在所有结果都用两遍的平均分来算。", "All results now use the average of both rounds."))
    left = sum(not doc["scores_again"].get(o["id"], {}).get(c["id"]) for o in opts for c in doc["criteria"])
    if left:
        st.caption(T(f"还差 {left} 格。全部打完才会生效。", f"{left} to go. Nothing changes until all are done."))
    if any(doc["scores_again"].values()):
        st.button(T("清掉第二遍", "Clear the second round"), on_click=_clear_again, key="clear_again")


# ---------- the panel of schools ----------


def page_panel() -> None:
    doc = ss.doc
    r = analyze(doc)
    p = panel.consult(doc, r)
    i = 0 if ss.lang == "zh" else 1
    st.subheader(T('换个角度问自己', 'Ask yourself from other angles'))
    if p is None:
        st.markdown(
            T('先把前面几步写完，并且至少有两条路不碰你说的绝对不行的事。', 'Finish the earlier steps, with at least two paths that cross nothing you ruled out.')
        )
        st.button(T("去看还差什么", "See what is missing"), on_click=_show, args=("map", 6), type="primary", key="panel_fix")
        return
    st.caption(T("一个人想久了，容易只剩一个角度。", "Think alone for long enough and only one angle is left."))
    opts = named_options(doc)
    labels = {o["id"]: esc(o["name"]) for o in opts}
    for k in PICKS:
        bind(st.pills, schools.QUESTIONS[k][i], "picks", k, options=list(labels), format_func=lambda x: labels.get(x, ""))

    st.subheader(T('是什么在拉着你？', 'What is pulling at you?'))
    quo = next((o for o in opts if o["status_quo"]), None)
    if quo:
        bind(
            st.segmented_control,
            T(f"假如你早已过上另一种生活，会主动换回「{esc(quo['name'])}」吗？", f"If you already lived one of the alternatives, would you switch back to “{esc(quo['name'])}”?"),
            "reversal", options=["back", "stay"], format_func={"back": T("会换回来", "Yes, switch back"), "stay": T("不会", "No")}.get,
        )
    sunk = labels | {NONE: T("没有", "None")}
    bind(
        st.pills, T("有没有哪条路，主要是因为已经投入很多才放不下？", "Is there a path you hold on to mostly for what has already gone into it?"), "sunk",
        options=list(sunk), format_func=lambda x: sunk.get(x, ""),
    )
    st.markdown(T("找 10 个情况和你差不多、走了这条路的人，几年后大概有几个觉得值？", "Of 10 people like you who took this path, about how many were glad a few years on?"))
    for o in opts:
        bind(st.segmented_control, labels[o["id"]], "options", o["id"], "outside", options=list(OUTSIDE), format_func=str)
    found = report.bias_lines(doc, r, p, ss.lang)
    for name, text in found:
        st.info(f"**{name}**  \n{esc(text)}")
    if not found:
        st.caption(T('目前看不出有什么在把你拉偏。', 'Nothing seems to be pulling you off course.'))
    st.subheader(T("几句提醒", "A few reminders"))
    for c in playbook.pick(triggers(doc, r), ss.lang):
        st.markdown(f"**{c['title']}**  \n{c['text']}")

    if st.toggle(T("看看各个决策流派会怎么选", "See what the schools of decision theory would choose"), key="show_schools"):
        st.markdown(T("十七个流派，各按自己的规则，用你写过的内容投一票。", "Seventeen schools, each applying its own rule to what you wrote, cast one vote each."))
        kind = schools.KINDS[p.kind]
        st.markdown(f"**{T('这是', 'This is ')}{kind[0][i] if i == 0 else kind[0][i][0].lower() + kind[0][i][1:]}**  \n{kind[1][i]}")
        parts.vote_table(r, p)
        st.markdown(esc(schools.split(p, ss.lang)))
        if schools.versus(r, p, ss.lang):
            st.markdown(esc(schools.versus(r, p, ss.lang)))

        names = {k: v[i] for k, v in schools.CAMPS.items()}
        bind(
            st.pills, T("你更信哪一派？选中的算两票（选填）", "Which camp do you trust more? Its votes count twice (optional)"), "trust",
            options=list(names), format_func=names.get, selection_mode="multi",
        )
        parts.seat_list(r, p, ss.lang)
        if any(s.why.startswith("todo_") for s in p.seats):
            st.button(T("补上缺席的几票", "Fill the empty seats"), on_click=_show, args=("stress",), key="panel_stress")

        st.caption(
            T(
                "票数不是概率。好几个流派用的是同一组分数，所以它说明的是：你的结论有多依赖你相信哪种想法。",
                "Votes are not probabilities. Several schools read the same scores, so this shows how far your conclusion depends on which way of thinking you trust.",
            )
        )


# ---------- how it works ----------


def page_how() -> None:
    st.subheader(T("结果是怎么来的", "Where the result comes from"))
    st.markdown(
        T(
            f"""
结论全部来自看得见的算术，AI 不参与。只有你点了「读一读」，AI 才会读一遍你写的话，从里面挑出一到三样给你。它不知道哪条路领先，也不知道你偏向哪条；每一样都要能在你的原文里找到依据，找不到的会被丢掉。

**得分。** 每条标准的 1 到 5 分按权重平均，再换算成 0 到 100。

**排第一的比例。** 把权重和打分随机晃动 {RUNS:,} 次，数每条路径有多少次排第一。越靠猜，晃动越大。它说的是结论稳不稳，不是成功的概率。

**还值得再想吗。** 假设每次晃动你都能提前看到真相，选择平均会好多少分，这就是继续查的价值上限。低于 {ENOUGH} 分就不值得再想。

**先后顺序。** 先走一条路，看清它真实的样子，再决定留下还是转去还开着的最好的那条。转一次扣 {SWITCH_COST} 分。

**生活出意外时。** 不给意外定概率，只看每条路在最不利的那种情况里，比当时最好的路差多少。

**十年后的你。** 用另一组权重重算，再找两组权重下较低的那个分数最高的路径。

**改天再问一遍。** 两遍取平均。如果你前后不一致的程度比原来假设的大，晃动也跟着变大。

**结论。** 按顺序判断，遇到第一个符合的就停：

1. 所有路径都碰到底线：先找新路径
2. 睡眠或情绪不稳，而领先的路径难回头或风险偏高：先稳住
3. 最高分低于 45：现有路径都不够好
4. 算上先后顺序，另一条更适合当第一步：先走它
5. 维持现状至少 {CLEAR_WIN:.0%} 的次数排第一：主动选择维持现状
6. 其他路径这样领先，不难回头且风险不高：可以动手
7. 同样领先，但难回头或风险偏高：先小规模验证
8. 前两名接近，都容易回头、风险不高：选更想做的那条
9. 其他情况：还分不出高下，先小规模试

这些分界线是经验值，不是科学常数。
""",
            f"""
The conclusion is all visible arithmetic, with no AI involved. Only if you press “Read it” does an AI read what you wrote and pick out one to three things for you. It is not told which path leads or which you lean towards, and anything it cannot tie to your own words is thrown away.

**Score.** Your 1 to 5 marks are averaged by weight and rescaled to 0 to 100.

**Share in first place.** Weights and marks are shaken at random {RUNS:,} times to count how often each path comes first. The more you were guessing, the harder it shakes. It tells you how stable the conclusion is, not your chance of success.

**Is it worth thinking more.** Suppose you could see the truth in every one of those runs. How much better would your choice be on average? That is the most that checking can add. Under {ENOUGH} points, stop.

**Sequence.** Take a path, see what it is really like, then stay or move to the best one still open. Each move costs {SWITCH_COST} points.

**If life shifts.** No odds are put on what may happen. Each path is judged by how far it falls behind the best one in its least favourable case.

**In ten years.** Scores are worked out again with a second set of weights, then compared by each path's lower score of the two.

**Ask again.** The two rounds are averaged. If you turn out less consistent than assumed, the shaking grows to match.

**Verdict.** Checked in order, stopping at the first match:

1. Every path crosses a limit: find a new path
2. Sleep or mood is unsettled and the leader is hard to undo or risky: steady yourself first
3. The best score is under 45: no path is good enough
4. Counting sequence, another path makes a better first step: start there
5. Keeping things as they are comes first at least {CLEAR_WIN:.0%} of the time: stay, on purpose
6. Another path leads that clearly, is not hard to undo and not risky: go ahead
7. Same, but hard to undo or risky: test it small first
8. The top two are close, both easy to undo and low risk: take the one you want more
9. Anything else: too close to call, run a small trial

These cut-offs are rules of thumb, not scientific constants.
""",
        )
    )
    st.subheader(T("背后的研究，和它们的局限", "The research behind it, and its limits"))
    st.markdown(
        T(
            """
- **写普通的一天**：人想象将来时，容易只盯着那件大事，忘了那时还有别的日常。[实验](https://dtg.sites.fas.harvard.edu/Wilson%20et%20al%20%28Focalism%29.pdf)里，先想想还要做的其他事，对心情的预测就没那么夸张。那些实验问的是球赛输赢，不是人生选择。
- **去问正在过这种日子的人**：[吉尔伯特的研究](https://www.nationalgeographic.com/science/article/to-predict-what-will-make-you-happy-ask-a-stranger-rather-than-guessing-yourself)发现，知道一个陌生人的真实感受，比自己凭资料想象猜得更准，而多数人并不相信这一点。
- **先后顺序**借自深度不确定性下的决策方法，原本用来规划莱茵河三角洲的水利：[适应性路径](https://doi.org/10.1016/j.gloenvcha.2012.12.006)。用在个人决定上是这里的改编，没有专门验证过。
- **还值得再想吗**来自医疗经济学常用的[信息价值分析](https://pmc.ncbi.nlm.nih.gov/articles/PMC7373630)。
- **改天再问一遍**：同一个人两次估计取平均，通常比一次更准，[重复实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC4112915)也得到了这个结果。这些研究考的是有标准答案的问题，不是人生选择。
- **十年后的你**：一项[一万九千多人的研究](https://midus.wisc.edu/wp-content/uploads/2024/04/1256.pdf)认为，人会低估自己将来的变化。后来有人用另一批数据得出相反结论，[双方还在争论](https://midus.wisc.edu/wp-content/uploads/2024/04/2073.pdf)。
- **抛硬币**来自[莱维特的实验](https://academic.oup.com/restud/article-abstract/88/1/378/5834495)。参加的人是自己找上门的，不一定代表所有人。
- **估计可能性再对照**：在[多年的预测比赛](https://escholarship.org/uc/item/1700r340)里，有及时反馈的人，把握和准确度大体对得上。
- **各个流派投票**的想法来自[道德议会](https://ora.ox.ac.uk/objects/uuid:b6b3bc2e-ba48-41d2-af7e-83f07c1fe141)：不确定该信哪种理论时，让它们按可信度派代表投票。原本谈的是道德，用来选人生路径是这里的改编。
- **损失厌恶**：前景理论的主要结论在[一项跨国重复研究](https://www.publichealth.columbia.edu/public-health-now/news/global-study-confirms-influential-theory-behind-loss-aversion)里大体成立。但损失到底比收益重多少，说法从 [1.3 倍到 2.25 倍](https://www.cambridge.org/core/product/5B1998E9F1E47F3006235CC57AB51AB7/core-reader)都有，这里取 2 倍，只用来提醒。
- **专家直觉**：[卡尼曼和克莱因](https://pubmed.ncbi.nlm.nih.gov/19739881/)吵了几年后达成一致：环境有规律、又有机会从反馈里学，直觉才可靠。自我感觉很准，不算证据。
- **简单规则**：[吉仁泽的研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC3629675)发现，有些情况下，少看一点信息反而更准。哪些情况，事先不容易判断。
- **探索与主动推断**：把[有用和能学到东西](https://pmc.ncbi.nlm.nih.gov/articles/PMC5167251)放在一起算。这里只借了这个思路，没有实现完整的模型。
- **不顺着你说的 AI**：2026 年[《科学》上的实验](https://www.science.org/doi/10.1126/science.aec8352)发现，讨好型 AI 会让人在人际冲突里更确信自己没错。同年[另一项实验](https://arxiv.org/pdf/2607.28133)却发现，AI 的建议平均会让人离开原来的倾向。所以这里只做一件稳妥的事：不告诉它你偏向哪边。
""",
            """
- **Describing an ordinary day**: when we picture the future we fix on the big event and forget everything else that will fill our days. In [experiments](https://dtg.sites.fas.harvard.edu/Wilson%20et%20al%20%28Focalism%29.pdf), thinking first about other activities made people's predictions of their feelings less extreme. Those studies asked about football results, not life choices.
- **Asking someone who lives it**: [Gilbert and colleagues](https://www.nationalgeographic.com/science/article/to-predict-what-will-make-you-happy-ask-a-stranger-rather-than-guessing-yourself) found that knowing how a stranger really felt predicted people's own feelings better than imagining from the facts, and that most people do not believe it.
- **Sequence** is borrowed from methods for deciding under deep uncertainty, first used to plan water management in the Rhine delta: [adaptive pathways](https://doi.org/10.1016/j.gloenvcha.2012.12.006). Applying it to personal decisions is this app's adaptation and has not been tested as such.
- **Is it worth thinking more** comes from [value of information analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC7373630), common in health economics.
- **Ask again**: averaging two estimates by the same person usually beats one, and a [replication](https://pmc.ncbi.nlm.nih.gov/articles/PMC4112915) found the same. Those studies used questions with a right answer, not life choices.
- **In ten years**: a [study of over 19,000 people](https://midus.wisc.edu/wp-content/uploads/2024/04/1256.pdf) argued that we underestimate how much we will change. Others reached the opposite conclusion from different data, and [the two sides still disagree](https://midus.wisc.edu/wp-content/uploads/2024/04/2073.pdf).
- **The coin** comes from [Levitt's experiment](https://academic.oup.com/restud/article-abstract/88/1/378/5834495). People volunteered for it, so they may not stand for everyone.
- **Giving a chance and checking it**: in a [multi-year forecasting tournament](https://escholarship.org/uc/item/1700r340), people who got timely feedback had confidence that broadly matched their accuracy.
- **The vote of the schools** takes its idea from the [moral parliament](https://ora.ox.ac.uk/objects/uuid:b6b3bc2e-ba48-41d2-af7e-83f07c1fe141): when unsure which theory to trust, let each send delegates in proportion to how much you believe it. That work is about ethics. Using it for life choices is this app's adaptation.
- **Loss aversion**: the main findings of prospect theory [largely held up across many countries](https://www.publichealth.columbia.edu/public-health-now/news/global-study-confirms-influential-theory-behind-loss-aversion). How much heavier a loss feels is disputed, with estimates [from 1.3 to 2.25 times](https://www.cambridge.org/core/product/5B1998E9F1E47F3006235CC57AB51AB7/core-reader). This app uses 2, and only to raise a flag.
- **Trained intuition**: after years of debate [Kahneman and Klein](https://pubmed.ncbi.nlm.nih.gov/19739881/) agreed that gut feeling is reliable only where the world is regular and you have had feedback to learn from. Feeling sure is not evidence.
- **Simple rules**: [Gigerenzer's work](https://pmc.ncbi.nlm.nih.gov/articles/PMC3629675) found that looking at less can sometimes be more accurate. Knowing when is the hard part.
- **Exploration and active inference**: weighs [usefulness together with what you would learn](https://pmc.ncbi.nlm.nih.gov/articles/PMC5167251). This app borrows the idea, not the full model.
- **An AI that will not agree with you**: a 2026 [experiment in Science](https://www.science.org/doi/10.1126/science.aec8352) found that flattering AI made people surer they were right in conflicts with others. [Another that year](https://arxiv.org/pdf/2607.28133) found AI advice moved people away from their first leaning on average. So this app does one safe thing: it does not tell the AI which way you lean.
""",
        )
    )
    i = 0 if ss.lang == "zh" else 1
    st.subheader(T("用到了哪些理论", "Which theories are in here"))
    st.markdown(T("除了「换个角度」里投票的 17 个流派，还有这些：", "Besides the 17 schools that vote under other angles:"))
    for family, items in schools.LIBRARY:
        st.markdown(f"**{family[i]}**\n\n" + "\n".join(f"- **{a[i]}**  \n  {b[i]}" for a, b in items))
    st.subheader(T("哪些没有放进来，为什么", "What is left out, and why"))
    st.markdown("\n".join(f"- **{a[i]}**{T('：', ': ')}{b[i]}" for a, b in schools.LEFT_OUT))
