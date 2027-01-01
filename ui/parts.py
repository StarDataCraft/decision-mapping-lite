"""Look and charts."""
from __future__ import annotations

from html import escape
from urllib.parse import quote

import altair as alt
import streamlit as st

from core.analysis import Result
from core.model import mark
from core import report, schools
from core.panel import CAMPS, Panel
from core.report import pct
from ui.state import T

INK, SOFT, LEAD, OTHER = "#16303F", "#4C6675", "#A3195B", "#4A7389"
WATER, SHALLOW, SHOAL, LINE = "#CFE6EE", "#EAF3F6", "#F7EBC6", "#B9D2DB"

# Depth contours, drawn once by hand: the app's only decoration.
_CONTOURS = quote(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 700 180' preserveAspectRatio='xMaxYMid slice' fill='none' stroke='#9CC4D2' stroke-width='1'>"
    "<path fill='#F7EBC6' stroke='#D9C27A' d='M610 62c22-14 54-8 62 14s-10 44-38 46-52-12-50-32c1-12 14-21 26-28z'/>"
    "<path d='M598 42c34-20 84-10 94 24s-18 70-62 72-76-22-72-52c3-20 22-33 40-44z'/>"
    "<path d='M584 22c46-26 116-12 130 36s-26 98-88 100-104-32-98-74c4-28 32-47 56-62z'/>"
    "<path d='M566 0c60-32 152-14 168 50s-36 128-116 130-136-44-128-98c5-38 44-62 76-82z'/>"
    "<path d='M540-26c78-38 196-12 214 72s-50 164-150 164-172-58-160-130c8-48 56-82 96-106z'/>"
    "<path d='M508-58c98-42 250-4 268 98s-70 206-194 200-210-76-192-164c12-58 70-108 118-134z'/></svg>"
)


CSS = f"""<style>
.stMainBlockContainer{{max-width:46rem;padding-top:3.5rem;padding-bottom:5rem}}
[data-testid="stHeader"]{{background:transparent}}
h1,h2,h3{{letter-spacing:0!important}}
[data-testid="stHeading"] h3{{font-family:'Noto Serif SC','Songti SC','Noto Serif CJK SC',serif;font-weight:600;font-size:1.35rem;line-height:1.45;padding:1rem 0 .25rem}}
.st-key-step_pick button,.st-key-test_pick button{{min-width:0;flex:1 1 0;padding-left:.15rem;padding-right:.15rem;white-space:nowrap}}
.st-key-step_pick [role=radiogroup],.st-key-test_pick [role=radiogroup]{{flex-wrap:nowrap}}
.dm-band{{position:relative;overflow:hidden;background:{SHALLOW};border-radius:.3rem;padding:1.6rem 1.4rem 1.5rem;margin-bottom:.25rem}}
.dm-band:not(.dm-small){{background:{SHALLOW} url("data:image/svg+xml,{_CONTOURS}") right -2rem center/cover no-repeat}}
.dm-name{{font-family:'Noto Serif SC','Songti SC','Noto Serif CJK SC',serif;font-weight:600;color:{INK};font-size:1.9rem;line-height:1.3;margin:0}}
.dm-tag{{color:{INK};margin:.35rem 0 0;max-width:27rem;line-height:1.65}}
.dm-small .dm-name{{font-size:1.15rem}}.dm-small{{padding:.7rem 1rem}}
.dm-verdict{{font-family:'Noto Serif SC','Songti SC','Noto Serif CJK SC',serif;font-weight:600;font-size:1.75rem;line-height:1.4;color:{INK};margin:.25rem 0 .5rem;text-wrap:balance}}
.dm-lede{{font-size:1.05rem;line-height:1.8;margin:0 0 .5rem}}
.dm-rows{{width:100%;border-collapse:collapse;font-size:.95rem}}
.dm-rows th{{font-weight:400;color:{SOFT};text-align:left;font-size:.85rem;padding:.3rem .5rem .3rem 0;border:0;border-bottom:1px solid {LINE}}}
.dm-rows td{{padding:.6rem .5rem .6rem 0;border:0;border-bottom:1px solid #DDE9EE;vertical-align:middle}}
.dm-num{{font-variant-numeric:tabular-nums;white-space:nowrap}}
.dm-dot{{display:inline-flex;align-items:center;justify-content:center;width:1.5rem;height:1.5rem;border-radius:50%;color:#fff;font-size:.82rem;font-weight:600;margin-right:.55rem;flex:none}}
.dm-path{{display:flex;align-items:center;line-height:1.4}}
.dm-path small{{display:block;color:{SOFT};font-size:.82rem}}
.dm-bar{{display:flex;align-items:center;gap:.5rem;min-width:7rem}}
.dm-bar i{{display:block;height:.7rem;border-radius:0 4px 4px 0;min-width:2px}}
.dm-heat{{border-collapse:separate;border-spacing:2px;width:100%;font-size:.92rem}}
.dm-heat th{{font-weight:400;color:{SOFT};text-align:left;padding:.35rem .4rem;border:0;vertical-align:bottom;font-size:.85rem}}
.dm-heat td{{padding:.45rem .4rem;border:0;text-align:center;font-variant-numeric:tabular-nums}}
.dm-heat td:first-child{{text-align:left}}
.dm-scroll{{overflow-x:auto}}
.dm-steps{{list-style:none;margin:0!important;padding:0!important}}
.dm-steps li{{display:grid;grid-template-columns:5.2rem 1fr;gap:.5rem;padding:.6rem 0;margin:0!important;border-bottom:1px solid #DDE9EE;line-height:1.6}}
.dm-steps time{{color:{SOFT};font-variant-numeric:tabular-nums}}
.dm-tests{{list-style:none;margin:0!important;padding:0!important}}
.dm-tests li{{display:grid;grid-template-columns:4.6rem 1fr;gap:.75rem;padding:.7rem 0;margin:0!important;border-bottom:1px solid #DDE9EE;line-height:1.6;align-items:start}}
.dm-tag2{{font-size:.82rem;text-align:center;border-radius:.2rem;padding:.1rem 0;border:1px solid {LINE};color:{SOFT};background:#fff;margin-top:.1rem}}
.dm-tag2.ok{{background:{WATER};color:{INK};border-color:{WATER}}}.dm-tag2.no{{background:{LEAD};color:#fff;border-color:{LEAD}}}
.dm-route{{display:flex;align-items:stretch;margin:.5rem 0 .75rem}}
.dm-stop{{flex:1 1 0;min-width:0}}.dm-stop b{{display:flex;align-items:center;height:2rem;font-weight:600}}
.dm-stop b:after{{content:'';flex:1;border-top:2px dashed {OTHER};margin:0 .5rem 0 .6rem}}.dm-stop:last-child b:after{{display:none}}
.dm-stop:last-child{{flex:0 1 42%}}.dm-stop .dm-dot{{width:1.9rem;height:1.9rem;font-size:.95rem;margin:0}}
.dm-stop small{{display:block;color:{SOFT};font-size:.85rem;margin-top:.2rem}}.dm-stop span.n{{display:block;line-height:1.45;padding-right:.6rem}}
.dm-life{{border-left:3px solid {LINE};padding:.1rem 0 .1rem 1.1rem;margin:1.1rem 0}}.dm-life.dm-hot{{border-left-color:{LEAD}}}
.dm-life h3{{font-family:'Noto Serif SC','Songti SC','Noto Serif CJK SC',serif;font-weight:600;font-size:1.25rem;line-height:1.4;color:{INK};margin:0 0 .35rem;padding:0}}
.dm-life p,.dm-day p{{font-size:1.05rem;line-height:1.85;margin:0 0 .6rem;color:{INK}}}
.dm-life dl{{display:grid;grid-template-columns:max-content 1fr;gap:.3rem .9rem;margin:0!important;padding:0!important;line-height:1.6}}.dm-life dt{{color:{SOFT};margin:0!important;padding:0!important;font-weight:400}}.dm-life dd{{margin:0!important;padding:0!important}}
.dm-day{{background:{SHALLOW};border-radius:.3rem;padding:1rem 1.1rem .5rem;margin:.25rem 0 .5rem}}.dm-day figcaption{{color:{SOFT};font-size:.88rem;margin-bottom:.25rem}}
.dm-heard{{border-left:3px solid {LEAD};padding:.1rem 0 .1rem 1.1rem;margin:.6rem 0 .4rem}}.dm-heard small{{color:{SOFT};font-size:.88rem}}
.dm-heard p{{font-family:'Noto Serif SC','Songti SC','Noto Serif CJK SC',serif;font-size:1.2rem;line-height:1.75;color:{INK};margin:.15rem 0 0}}
.dm-read{{padding:.2rem 0 .3rem;margin:.5rem 0 0}}.dm-read small{{color:{SOFT};font-size:.88rem}}
.dm-read h3{{font-family:'Noto Serif SC','Songti SC','Noto Serif CJK SC',serif;font-weight:600;font-size:1.15rem;line-height:1.45;color:{INK};margin:.1rem 0 .3rem;padding:0}}
.dm-read p{{line-height:1.8;margin:0 0 .5rem;color:{INK}}}.dm-read blockquote{{margin:0!important;padding:0 0 0 .8rem!important;border-left:3px solid {LINE};color:{SOFT};line-height:1.6;font-size:.95rem}}
.dm-log{{border-bottom:1px solid #DDE9EE;padding:.5rem 0}}.dm-log>div{{display:flex;align-items:center;gap:.7rem;flex-wrap:wrap}}.dm-log time,.dm-log small{{color:{SOFT};font-size:.88rem}}.dm-log p{{margin:.25rem 0 0;line-height:1.6}}
.dm-five{{display:inline-flex;gap:3px}}.dm-five i{{width:.7rem;height:.7rem;border-radius:50%;border:1.5px solid}}
.dm-camp{{font-family:'Noto Serif SC','Songti SC','Noto Serif CJK SC',serif;font-weight:600;font-size:1.1rem;color:{INK};margin:1.1rem 0 .2rem;padding:0}}
.dm-seats{{list-style:none;margin:0!important;padding:0!important}}
.dm-seats li{{display:grid;grid-template-columns:1.5rem 1fr;gap:.75rem;padding:.6rem 0;margin:0!important;border-bottom:1px solid #DDE9EE;line-height:1.55;align-items:start}}
.dm-seats .dm-dot{{margin:.1rem 0 0}}.dm-seats small{{color:{SOFT};font-size:.82rem}}.dm-empty{{background:#fff!important;color:{SOFT};border:1px solid {LINE}}}
.dm-list{{margin:0!important;padding-left:1.15rem!important}}.dm-list li{{line-height:1.75;margin:.35rem 0}}
.dm-verdict:lang(en){{font-family:Georgia,'Noto Serif','Times New Roman',serif}}
@media (max-width:640px){{
 .st-key-step_pick button,.st-key-step_pick button p,.st-key-test_pick button,.st-key-test_pick button p{{font-size:.84rem}}
 .dm-tag{{max-width:15.5rem}}.dm-band:not(.dm-small){{background-position:right -6.5rem center}}
 .stMainBlockContainer{{padding-left:1rem;padding-right:1rem}}
 [class*="st-key-wrow_"] [role=radiogroup] button{{padding-left:.65rem;padding-right:.65rem;min-width:0}}
 .st-key-view_pick button,.st-key-lang_pick button{{padding-left:.5rem;padding-right:.5rem;min-width:0}}
 .st-key-view_pick button p,.st-key-lang_pick button p{{font-size:.84rem;white-space:nowrap}}
 .dm-name{{font-size:1.6rem}}.dm-verdict{{font-size:1.45rem}}.dm-bar{{min-width:5.2rem}}
}}
</style>"""


def band(small: bool) -> None:
    name = T("决策地图", "Decision Mapping Lite")
    tag = T(
        "选哪条路，其实是在选以后的每一天怎么过。",
        "To choose a path is to choose how your days will go.",
    )
    st.html(
        f"<div class='dm-band{' dm-small' if small else ''}'>"
        f"<div><h1 class='dm-name' style='padding:0'>{name}</h1>{'' if small else f'<p class=dm-tag>{tag}</p>'}</div></div>"
    )


def color(r: Result, oid: str) -> str:
    """One highlight per page: the path the verdict tells you to take."""
    hot = r.target if r.verdict == "route" else r.lead
    return LEAD if hot and hot.id == oid else OTHER


def decision_map(r: Result) -> None:
    """Score against ease of undoing. Numbers match the list below the chart."""
    spread: dict[int, list] = {}
    for x in sorted(r.rows, key=lambda x: x.number):
        spread.setdefault(x.reversibility, []).append(x)
    data = []
    for x in r.rows:
        mates = spread[x.reversibility]
        data.append(
            {
                "x": x.reversibility + (mates.index(x) - (len(mates) - 1) / 2) * 0.3,
                "y": round(x.score),
                "low": round(x.low),
                "high": round(x.high),
                "n": str(x.number),
                "name": x.name,
                "color": color(r, x.id),
                "undo": f"{x.reversibility} / 5",
                "range": f"{x.low:.0f}–{x.high:.0f}",
                "win": pct(x.win),
            }
        )
    lo, mid, hi = 0.4, 3.0, 5.6
    zones = [
        {"x": lo, "x2": mid, "y": 50, "y2": 100, "c": SHALLOW, "t": T("先小规模验证", "Test it small first")},
        {"x": mid, "x2": hi, "y": 50, "y2": 100, "c": WATER, "t": T("可以动手", "Go ahead")},
        {"x": lo, "x2": mid, "y": 0, "y2": 50, "c": SHOAL, "t": T("避开", "Steer clear")},
        {"x": mid, "x2": hi, "y": 0, "y2": 50, "c": SHALLOW, "t": T("顺手试试也行", "Cheap to try")},
    ]
    sx = alt.Scale(domain=[lo, hi], nice=False)
    sy = alt.Scale(domain=[0, 100], nice=False)
    z = alt.Chart(alt.Data(values=zones))
    tiles = z.mark_rect(stroke="#fff", strokeWidth=2).encode(
        x=alt.X(
            "x:Q",
            scale=sx,
            axis=alt.Axis(
                values=[1, 5],
                labelExpr=f"datum.value == 1 ? '{T('很难回头', 'Hard to undo')}' : '{T('容易回头', 'Easy to undo')}'",
                title=None, grid=False, ticks=False, domain=False, labelColor=SOFT, labelFontSize=13, labelPadding=8, labelAngle=0,
                labelFlush=False, labelOverlap=False, labelLimit=140,
            ),
        ),
        x2="x2:Q",
        y=alt.Y(
            "y:Q",
            scale=sy,
            axis=alt.Axis(values=[0, 50, 100], title=T("得分", "Score"), titleColor=SOFT, titleFontWeight="normal", titleFontSize=13,
                          grid=False, ticks=False, domain=False, labelColor=SOFT, labelFontSize=12),
        ),
        y2="y2:Q",
        color=alt.Color("c:N", scale=None),
    )
    names = z.mark_text(align="left", baseline="top", dx=8, dy=8, fontSize=13, color=SOFT).encode(
        x=alt.X("x:Q", scale=sx), y=alt.Y("y2:Q", scale=sy), text="t:N"
    )
    base = alt.Chart(alt.Data(values=data)).encode(
        x=alt.X("x:Q", scale=sx),
        tooltip=[
            alt.Tooltip("name:N", title=T("路径", "Path")),
            alt.Tooltip("y:Q", title=T("得分", "Score")),
            alt.Tooltip("range:N", title=T("大致范围", "Likely range")),
            alt.Tooltip("undo:N", title=T("容易回头", "Ease of undoing")),
            alt.Tooltip("win:N", title=T("排第一的比例", "Share in first place")),
        ],
    )
    c = alt.Color("color:N", scale=None)
    rng = base.mark_rule(strokeWidth=2).encode(y=alt.Y("low:Q", scale=sy), y2="high:Q", color=c)
    dots = base.mark_circle(size=620, opacity=1, stroke="#fff", strokeWidth=2).encode(y=alt.Y("y:Q", scale=sy), color=c)
    nums = base.mark_text(color="#fff", fontSize=14, fontWeight=600, baseline="middle", dy=1).encode(y=alt.Y("y:Q", scale=sy), text="n:N")
    st.altair_chart(
        alt.layer(tiles, names, rng, dots, nums).properties(height=340).configure_view(stroke=None),
        width="stretch",
        theme=None,
        alt=T("决策地图：每条路径的得分和回头难易", "Decision map: score against ease of undoing for each path"),
    )
    st.caption(
        T(
            "圆点上的竖线是分数的大致范围：打分越没把握，线越长。",
            "The vertical line on each dot is the likely range of its score. The less sure your scores, the longer the line.",
        )
    )


def path_table(r: Result) -> None:
    rows = []
    for x in sorted(r.rows, key=lambda x: (bool(x.blocked), -x.score)):
        c = color(r, x.id)
        sub = (
            f"<small>{T('会碰到底线：', 'Crosses a limit: ')}{escape(T('、', ', ').join(x.blocked))}</small>" if x.blocked else ""
        )
        rows.append(
            f"<tr><td><div class='dm-path'><span class='dm-dot' style='background:{c}'>{x.number}</span>"
            f"<span>{escape(x.name)}{sub}</span></div></td><td class='dm-num'>{x.score:.0f}</td>"
            f"<td><div class='dm-bar dm-num'><i style='width:{x.win * 4:.2f}rem;background:{c}'></i>{pct(x.win)}</div></td></tr>"
        )
    st.html(
        f"<table class='dm-rows'><thead><tr><th>{T('路径', 'Path')}</th><th>{T('得分', 'Score')}</th>"
        f"<th>{T('排第一的比例', 'Share in first place')}</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


_HEAT = {1: "#FFFFFF", 2: "#EAF3F6", 3: "#C5DFE8", 4: "#8DBCCD", 5: "#2F6F89"}


def score_table(doc: dict, r: Result) -> None:
    head = "".join(f"<th>{escape(x.name)}</th>" for x in r.rows)
    body = ""
    for c in sorted(doc["criteria"], key=lambda c: -c["weight"]):
        cells = ""
        for x in r.rows:
            s = mark(doc, x.id, c["id"])
            shade = int(s + 0.5)
            cells += f"<td style='background:{_HEAT[shade]};color:{'#fff' if shade == 5 else INK}'>{s:g}</td>"
        body += f"<tr><td>{escape(c['name'])} ×{c['weight']}</td>{cells}</tr>"
    body += f"<tr><td>{T('风险（满 25）', 'Risk (max 25)')}</td>" + "".join(f"<td>{x.risk}</td>" for x in r.rows) + "</tr>"
    st.html(f"<div class='dm-scroll'><table class='dm-heat'><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def day_quote(name: str, day: str) -> None:
    st.html(f"<figure class='dm-day'><figcaption>{escape(name)}</figcaption><p>{escape(day)}</p></figure>")


def day_of(doc: dict, o: dict) -> str:
    """The day written for a path. For life as it is now, that is the day being lived."""
    return o["day"].strip() or (doc["today"].strip() if o["status_quo"] else "")


def life_card(doc: dict, r: Result, oid: str) -> None:
    """One path as a life: an ordinary day, what there is more and less of, and its hardest."""
    o = next(x for x in doc["options"] if x["id"] == oid)
    row = r.row(oid)
    hot = r.target and r.target.id == oid
    lines = list(report.change_lines(doc, oid, st.session_state.lang))
    if o["worst"].strip():
        lines.append((T("最难的时候", "At its hardest"), o["worst"].strip()))
    if row and row.blocked:
        lines.append((T("会碰到底线", "Crosses a limit"), T("、", ", ").join(row.blocked)))
    day = day_of(doc, o)
    body = f"<p>{escape(day)}</p>" if day else ""
    facts = "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in lines)
    st.html(
        f"<section class='dm-life{' dm-hot' if hot else ''}'><h3>{escape(o['name'])}</h3>{body}"
        f"{f'<dl>{facts}</dl>' if facts else ''}</section>"
    )


def heard(text: str) -> None:
    st.html(f"<section class='dm-heard'><small>{escape(T('我听到的是', 'What I heard'))}</small><p>{escape(text)}</p></section>")


def reading(kind: str, x: dict) -> None:
    st.html(
        f"<section class='dm-read'><small>{escape(kind)}</small><h3>{escape(x['title'])}</h3><p>{escape(x['text'])}</p>"
        f"<blockquote>{escape(x['quote'])}</blockquote></section>"
    )


def day_row(d: dict, name: str, hot: bool) -> None:
    c = LEAD if hot else OTHER
    marks = "".join(f"<i style='background:{c if n < d['feel'] else '#fff'};border-color:{c}'></i>" for n in range(5))
    when = T(f"{int(d['date'][5:7])}月{int(d['date'][8:])}日", d["date"][5:])
    note = f"<p>{escape(d['note'])}</p>" if d["note"] else ""
    st.html(
        f"<div class='dm-log'><div><time>{when}</time><span class='dm-five' role='img' aria-label='{d['feel']} / 5'>{marks}</span>"
        f"<small>{escape(name)}</small></div>{note}</div>"
    )


def test_list(items: list[tuple]) -> None:
    tag = {True: ("ok", T("没变", "Held")), False: ("no", T("会变", "Changes")), None: ("", T("还没做", "Not done"))}
    rows = "".join(
        f"<li><span class='dm-tag2 {tag[held][0]}'>{tag[held][1]}</span><span><strong>{escape(name)}</strong><br>{escape(text)}</span></li>"
        for _, name, held, text in items
    )
    st.html(f"<ul class='dm-tests'>{rows}</ul>")


def route_strip(r: Result) -> None:
    """The recommended order, drawn as a course: start here, and where to go if it does not fit."""
    t = r.route

    def stop(x, c, note):
        return f"<div class='dm-stop'><b><span class='dm-dot' style='background:{c}'>{x.number}</span></b><span class='n'>{escape(x.name)}</span><small>{note}</small></div>"

    html = stop(t.first, LEAD, T("先走", "Start here"))
    if t.then:
        html += stop(t.then, OTHER, T("不合适就转去", "If it does not fit"))
    st.html(f"<div class='dm-route'>{html}</div>")


def number_table(head: list[str], rows: list[tuple]) -> None:
    """Rows of (Row, cells, highlight)."""
    th = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = ""
    for x, cells, hot in rows:
        td = "".join(f"<td class='dm-num'>{escape(c)}</td>" for c in cells)
        body += (
            f"<tr><td><div class='dm-path'><span class='dm-dot' style='background:{LEAD if hot else OTHER}'>{x.number}</span>"
            f"<span>{escape(x.name)}</span></div></td>{td}</tr>"
        )
    st.html(f"<table class='dm-rows'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>")


def vote_table(r: Result, p: Panel) -> None:
    most = max(p.votes.values()) or 1
    rows = ""
    for x in sorted((x for x in r.rows if x.id in p.votes), key=lambda x: (-p.votes[x.id], -x.score)):
        c = LEAD if x.id == p.winner.id else OTHER
        n = p.votes[x.id]
        bar = f"<i style='width:{n / most * 6:.2f}rem;background:{c}'></i>" if n else ""
        rows += (
            f"<tr><td><div class='dm-path'><span class='dm-dot' style='background:{c}'>{x.number}</span><span>{escape(x.name)}</span></div></td>"
            f"<td><div class='dm-bar dm-num'>{bar}{n}</div></td></tr>"
        )
    st.html(f"<table class='dm-rows'><thead><tr><th>{T('路径', 'Path')}</th><th>{T('票数', 'Votes')}</th></tr></thead><tbody>{rows}</tbody></table>")


def seat_list(r: Result, p: Panel, lang: str) -> None:
    i = 0 if lang == "zh" else 1
    html = ""
    for camp in CAMPS:
        html += f"<h4 class='dm-camp'>{schools.CAMPS[camp][i]}</h4><ul class='dm-seats'>"
        for s in (s for s in p.seats if s.camp == camp):
            name, who, why = schools.seat(s, lang)
            if s.vote:
                c = LEAD if s.vote.id == p.winner.id else OTHER
                dot = f"<span class='dm-dot' style='background:{c}' title='{escape(s.vote.name, quote=True)}'>{s.vote.number}</span>"
            else:
                dot = "<span class='dm-dot dm-empty'>–</span>"
            html += f"<li>{dot}<span><strong>{escape(name)}</strong> <small>{escape(who)}</small><br>{escape(why)}</span></li>"
        html += "</ul>"
    st.html(html)


def bullet_list(items: list[str]) -> None:
    st.html("<ul class='dm-list'>" + "".join(f"<li>{escape(x)}</li>" for x in items) + "</ul>")


def timeline(steps: list[tuple]) -> None:
    def day(d):
        return T(f"{d.month}月{d.day}日", f"{d:%b} {d.day}")

    st.html("<ol class='dm-steps'>" + "".join(f"<li><time>{day(d)}</time><span>{escape(t)}</span></li>" for d, t in steps) + "</ol>")


def scroll_top(token: int) -> None:
    """After a step change, start the new step at its top (phones would otherwise stay at the bottom)."""
    st.html(
        # remembered on the page, because this element can be drawn again and would run again
        f"<script>if(window.dmNav!=={token}){{window.dmNav={token};(document.querySelector('[data-testid=\"stMain\"]')||document.scrollingElement).scrollTo(0,0)}}</script>",
        unsafe_allow_javascript=True,
    )
