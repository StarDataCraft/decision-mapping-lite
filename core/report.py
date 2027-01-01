"""Turns a result into words: the verdict, the plan, and the files people take away."""
from __future__ import annotations

import hashlib
import html
import random
import re
from datetime import date, timedelta

from core import panel, playbook, schools
from core.analysis import ENOUGH, HIGH_RISK, WORTH_IT, Result, best_lever, signal_gaps, triggers
from core.model import limits, lines, mark, named_options


def _i(lang: str) -> int:
    return 0 if lang == "zh" else 1


def pct(x: float) -> str:
    return ">99%" if 0.995 <= x < 1.01 else f"{round(x * 100)}%"


def target(doc: dict, r: Result) -> dict | None:
    return next((o for o in doc["options"] if r.target and o["id"] == r.target.id), None)


def verdict(doc: dict, r: Result, lang: str) -> tuple[str, str]:
    i = _i(lang)
    a, b = r.lead, r.second
    if r.verdict == "blocked":
        return ("每条路径都会碰到你的底线", "Every path crosses one of your limits")[i], (
            "先别在它们之间选。要么找一条不碰底线的新路径，要么确认那条底线是不是真的不能动。",
            "Do not choose between them yet. Find a path that stays inside your limits, or check whether that limit is really fixed.",
        )[i]

    hard, risky = a.reversibility <= 2, a.risk >= HIGH_RISK
    why = (
        {(1, 1): "它很难回头，最坏结果也不轻", (1, 0): "它很难回头", (0, 1): "它的最坏结果不轻"}
        if i == 0
        else {
            (1, 1): "it is hard to undo and its worst case is heavy",
            (1, 0): "it is hard to undo",
            (0, 1): "its worst case is heavy",
        }
    ).get((int(hard), int(risky)), "")
    lead_line = (
        (
            "其他路径都会碰到你的底线，只剩它。",
            "Every other path crosses one of your limits, so this is the one left.",
        )[i]
        if b is None
        else (
            f"把你的权重和打分反复晃动，它有 {pct(a.win)} 的次数排第一。",
            f"When your weights and scores are shaken over and over, it comes first {pct(a.win)} of the time.",
        )[i]
    )
    v = r.verdict
    if v == "route":
        f, then = r.route.first, r.route.then or a
        gain = r.route.values[f.id] - r.route.values[a.id]
        cost = (
            (f"代价是这些路会关上：{'、'.join(x.name for x in r.route.closes)}。", f" The price is that this closes: {', '.join(x.name for x in r.route.closes)}.")
            if r.route.closes
            else ("它也不会关上别的路。", " It closes none of the others.")
        )[i]
        return (f"先走「{f.name}」，「{then.name}」留作后手", f"Start with “{f.name}” and keep “{then.name}” in reserve")[i], (
            f"单看分数，「{a.name}」更高（{a.score:.0f} 比 {f.score:.0f}）。但路可以有先有后：先试「{f.name}」，不合适再转走，期望反而多 {gain:.0f} 分。",
            f"On score alone “{a.name}” is ahead ({a.score:.0f} to {f.score:.0f}). But paths can come in sequence. Trying “{f.name}” first and moving on if it does not fit is worth {gain:.0f} points more.",
        )[i] + cost
    if v == "steady":
        return ("先稳住，再做决定", "Steady yourself first, then decide")[i], (
            f"目前领先的是「{a.name}」，但{why}，而你说最近睡眠或情绪不稳。这种时候不适合做难回头的决定。先用一周把状态稳下来，再回来看这张图，分数很可能会变。",
            f"“{a.name}” leads for now, but {why}, and you said your sleep or mood is unsettled. That is a bad moment for a decision you cannot take back. Spend a week getting steadier, then look again. Your scores may well change.",
        )[i]
    if v == "weak":
        return ("现有的路径都不够好", "None of these paths is good enough")[i], (
            f"得分最高的「{a.name}」也只有 {a.score:.0f} 分（满分 100）。与其在里面挑一个，不如先花几天找一条新的路。",
            f"Even the best one, “{a.name}”, scores only {a.score:.0f} out of 100. Rather than pick from this set, spend a few days looking for another path.",
        )[i]
    if v == "stay":
        return (f"目前最好的是「{a.name}」", f"For now, “{a.name}” is the best path")[i], lead_line + (
            "这是一个主动的选择，不是拖延。写下什么情况会让你重新考虑，然后放下这件事。",
            " That is a real choice, not a delay. Write down what would make you reconsider, then let it rest.",
        )[i]
    if v == "go":
        return (f"可以动手：{a.name}", f"Go ahead: {a.name}")[i], lead_line + (
            "做错了也容易回头，最坏结果你承受得住。继续想下去，收益已经很小。",
            " If it turns out wrong you can turn back, and the worst case is bearable. More thinking will not add much.",
        )[i]
    if v == "evidence":
        return (f"方向是「{a.name}」，先别一次押上", f"Lean towards “{a.name}”, but do not commit yet")[i], lead_line + (
            f"问题不在方向，而在于{why}。先用 {r.days} 天做一次小规模验证，过了门槛再承诺。",
            f" The direction is not the problem. The problem is that {why}. Run a small test for {r.days} days and commit only if it passes.",
        )[i]
    if v == "either":
        return ("两条都行，选你更想做的那条", "Either is fine. Take the one you want more")[i], (
            f"「{a.name}」和「{b.name}」很接近，都容易回头，风险也不高。选错的代价，比继续纠结的代价小。",
            f"“{a.name}” and “{b.name}” are close, both easy to undo, and neither carries much risk. Choosing wrong costs less than staying stuck.",
        )[i]
    return (f"「{a.name}」和「{b.name}」还分不出高下", f"“{a.name}” and “{b.name}” are too close to call")[i], (
        f"「{a.name}」分数略高，但把权重和打分晃动之后，只有 {pct(a.win)} 的次数排第一。再想不会让它变清楚，小规模试一试才会。",
        f"“{a.name}” scores a little higher, but comes first only {pct(a.win)} of the time once weights and scores are shaken. More thinking will not settle it. A small trial will.",
    )[i]


def notes(doc: dict, r: Result, lang: str) -> list[str]:
    """Observations that could change the person's mind, strongest first."""
    i = _i(lang)
    out = []
    a, b = r.lead, r.second
    gut = r.row(doc["gut"])
    if a and gut:
        if gut.id == a.id:
            out.append((f"你的直觉和计算指向同一条：{a.name}。", f"Your gut and the numbers agree on {a.name}.")[i])
        elif gut.blocked:
            out.append(
                (
                    f"你的直觉选了「{gut.name}」，但它会碰到你的底线：{'、'.join(gut.blocked)}。想清楚是底线写严了，还是直觉忽略了它。",
                    f"Your gut picked “{gut.name}”, but it crosses your limit: {', '.join(gut.blocked)}. Either the limit is too strict or your gut skipped it.",
                )[i]
            )
        else:
            out.append(
                (
                    f"你的直觉选了「{gut.name}」，计算指向「{a.name}」。先别急着改分数。通常是有一条你在意的标准还没写进来，或者某个权重写的是应该，不是真的。",
                    f"Your gut picked “{gut.name}” and the numbers point to “{a.name}”. Do not rush to change scores. Usually something you care about is not on the list yet, or a weight says what you think you should want.",
                )[i]
            )
    if a and b and a.status_quo and r.target is b:
        out.append(
            (
                f"「{a.name}」不用试，你已经知道它是什么样。所以接下来试的是「{b.name}」。",
                f"You already know what “{a.name}” is like, so the thing to test is “{b.name}”.",
            )[i]
        )
    if a and b:
        if r.flips:
            f = r.flips[0]
            out.append(
                (
                    f"最容易翻盘的地方是「{f.criterion}」的权重：从 {f.now} {'升到' if f.up else '降到'} {f.at:g}，「{b.name}」就会追平。",
                    f"The result is most sensitive to the weight of “{f.criterion}”: {'raise' if f.up else 'lower'} it from {f.now} to {f.at:g} and “{b.name}” draws level.",
                )[i]
            )
        elif a.score > b.score:
            out.append(
                (
                    f"单独改任何一个权重，都不会让「{b.name}」追上来。",
                    f"Changing any single weight would not let “{b.name}” catch up.",
                )[i]
            )
    for worse, better in r.dominated[:2]:
        out.append(
            (
                f"「{worse}」没有任何一项标准比「{better}」强，可以考虑划掉。",
                f"“{worse}” beats “{better}” on nothing. Consider dropping it.",
            )[i]
        )
    if len(doc["criteria"]) > 2 and len({c["weight"] for c in doc["criteria"]}) == 1:
        out.append(
            (
                "你给所有标准的权重都一样，等于还没有取舍。回去拉开差距，结果会更像你。",
                "Every criterion has the same weight, so no trade-off has been made yet. Spread them out and the result will fit you better.",
            )[i]
        )
    return out


STRESS = {
    "route": ("先后顺序", "Sequence"),
    "futures": ("不同的未来", "Futures"),
    "selves": ("十年后的你", "In ten years"),
    "again": ("再打一遍分", "Second score"),
}


def stress(doc: dict, r: Result, lang: str) -> list[tuple[str, str, bool | None, str]]:
    """(key, name, did the conclusion hold, what was found) for each test. None means not done yet."""
    i = _i(lang)
    lead = r.lead.name
    out = []

    def add(key, test, held, moved, todo):
        text = todo if test is None else held if test.holds else moved
        out.append((key, STRESS[key][i], None if test is None else test.holds, text))

    t = r.route
    add(
        "route", t,
        t and (f"算上退路，第一步还是「{lead}」。", f"Counting the ways out, the first step is still “{lead}”.")[i],
        t and (f"算上退路，第一步该走的是「{t.first.name}」。", f"Counting the ways out, the first step should be “{t.first.name}”.")[i],
        ("现在假设只能选一条。其实路可以有先有后。", "So far only one path can be chosen. In truth they can come in sequence.")[i],
    )
    t = r.futures
    gap = t and t.regret[r.lead.id]
    add(
        "futures", t,
        t and (
            ("三种未来里，它都不输给别的路径。", "In all three futures no other path beats it.")[i]
            if gap == 0
            else (f"三种未来里，它最坏也只比最好的路径差 {gap:g} 分（满分 5）。没有别的路更稳。", f"Across three futures it is at worst {gap:g} behind the best path (out of 5). Nothing else is steadier.")[i]
        ),
        t and (
            f"如果遇到「{t.where[r.lead.id]}」，「{lead}」会比最好的路径差 {gap:g} 分（满分 5）。更稳的是「{t.best.name}」，最坏只差 {t.regret[t.best.id]:g} 分。",
            f"In “{t.where[r.lead.id]}”, “{lead}” falls {gap:g} behind the best path (out of 5). “{t.best.name}” is steadier, at worst {t.regret[t.best.id]:g} behind.",
        )[i],
        ("现在假设未来只有一种。换几种未来，它还站得住吗？", "So far there is only one future. Does it stand up in others?")[i],
    )
    t = r.selves
    both = t and t.shared.name
    add(
        "selves", t,
        t and ("用十年后你的标准来看，领先的还是它。", "By the standards of you in ten years, it still leads.")[i],
        t and (
            f"用十年后你的标准来看，领先的是「{t.later.name}」。"
            + ("两个你都最能接受的也是它。" if both == t.later.name else f"两个你都最能接受的是「{both}」。"),
            f"By the standards of you in ten years, “{t.later.name}” leads. "
            + ("It is also the one both of you can best live with." if both == t.later.name else f"The one both of you can best live with is “{both}”."),
        )[i],
        ("现在假设你在意的东西不会变。十年后的你会同意吗？", "So far what you care about never changes. Would you in ten years agree?")[i],
    )
    t = r.again
    drift = t and (f"两遍打分一般相差 {t.drift:.1f} 分。", f"The two rounds typically differ by {t.drift:.1f}. ")[i]
    add(
        "again", t,
        t and drift + ("取平均以后，领先的没有变。", "Averaged, the leader is the same.")[i],
        t and drift + (f"第一遍领先的是「{t.first_lead}」，取平均以后是「{lead}」。", f"“{t.first_lead}” led the first round; averaged, it is “{lead}”.")[i],
        ("现在假设你的打分是准的。隔一天再打，会一样吗？", "So far your scores are taken as accurate. Would they be the same tomorrow?")[i],
    )
    return out


def stress_summary(doc: dict, r: Result, lang: str) -> str:
    i = _i(lang)
    done = [t for t in r.tests if t]
    held = sum(t.holds for t in done)
    if not done:
        return ("这个结论还没做过压力测试。", "This conclusion has not been stress-tested yet.")[i]
    if held == len(done):
        return (f"做过 {len(done)} 项压力测试，结论都没有变。", f"Stress-tested {len(done)} way{'s' if len(done) > 1 else ''}, and the conclusion held each time.")[i]
    return (
        f"做过 {len(done)} 项压力测试，其中 {len(done) - held} 项会改变结论。",
        f"Stress-tested {len(done)} way{'s' if len(done) > 1 else ''}. {len(done) - held} would change the conclusion.",
    )[i]


def worth_thinking(r: Result, lang: str) -> tuple[str, str] | None:
    """Is it still worth thinking or checking? An answer, and the reason for it."""
    i = _i(lang)
    if r.second is None or r.verdict in ("weak", "blocked", "steady"):
        return None
    x = f"{r.evpi:.1f}"
    why = (
        f"就算把所有拿不准的都查清楚，平均也只能让你的选择好 {x} 分（满分 100）。",
        f"Even if every doubt were cleared up, your choice would on average improve by only {x} points out of 100. ",
    )[i]
    cell = (
        (f"先查这一格：「{r.check[0]}」在「{r.check[1]}」上到底怎么样。", f"Check this first: how “{r.check[0]}” really does on “{r.check[1]}”.")[i]
        if r.check
        else ""
    )
    if r.evpi < ENOUGH:
        return ("不值得了", "No, you have thought enough")[i], why + ("剩下的问题，走起来才知道。", "What is left you will only learn by moving.")[i]
    why = (
        f"把拿不准的都查清楚，平均能让你的选择好 {x} 分（满分 100）。",
        f"Clearing up every doubt would on average improve your choice by {x} points out of 100. ",
    )[i]
    if r.evpi < WORTH_IT:
        return ("值得花几个小时，别花几个星期", "Worth a few hours, not a few weeks")[i], why + cell
    return ("值得认真查一查", "Yes, it is worth finding out more")[i], why + cell


def bias_lines(doc: dict, r: Result, council: panel.Panel, lang: str) -> list[tuple[str, str]]:
    i = _i(lang)
    return [(schools.BIASES[k][0][i], schools.BIASES[k][1][i].format(**names)) for k, names in panel.biases(doc, r, council)]


def brief(doc: dict, lang: str) -> str:
    """A prompt for any AI that leaves out scores, gut feeling and leader, so there is nothing to agree with."""
    i = _i(lang)

    def p(zh, en):
        return (zh, en)[i]

    opts = named_options(doc)
    # Shuffled but stable, so the order does not hint at a favourite.
    random.Random("".join(sorted(o["id"] for o in opts))).shuffle(opts)
    out = [
        p("我在做一个决定。请你当挑错的人，不要当顾问。", "I am making a decision. Act as a critic, not an adviser."),
        "",
        p("规则：", "Rules:"),
        p("- 不要推荐任何一条路径，也不要猜我偏向哪条。我故意没有告诉你。", "- Do not recommend a path or guess which one I favour. I left that out on purpose."),
        p("- 不要安慰我，也不要夸这些想法。", "- Do not reassure me or praise these ideas."),
        p("- 不知道的就说不知道。给数字时写明来源，没有来源就不要给。", "- Say so when you do not know. Give a source for every number, or leave the number out."),
        "",
        p("决定：", "Decision: ") + (doc["decision"].strip() or p("（见下面的路径）", "(see the paths below)")),
        "",
        p("路径（顺序随机）：", "Paths (in random order):"),
    ]
    for n, o in enumerate(opts):
        out.append(f"{chr(65 + n)}. {o['name'].strip()}")
        for k, label in (("best", p("顺利的话", "If it goes well")), ("worst", p("最坏的话", "If it goes badly"))):
            if o[k].strip():
                out.append(f"   {label}{p('：', ': ')}{p('；', '; ').join(lines(o[k]))}")
    out += ["", p("我在意的（顺序随机）：", "What I care about (in random order): ") + p("、", ", ").join(sorted(c["name"] for c in doc["criteria"]))]
    if limits(doc):
        out.append(p("不能碰的底线：", "Limits I will not cross: ") + p("；", "; ").join(limits(doc)))
    out += [
        "",
        p("请依次回答：", "Answer in this order:"),
        p("1. 还有哪一条我没写出来的路径？最多两条。", "1. Which path have I not listed? Two at most."),
        p("2. 对每条路径，各写一个最有力的反对理由，力度要一样。", "2. For each path, give the single strongest argument against it, with equal force."),
        p("3. 走过每条路的人，后来通常怎么样？有可靠数据就引用，没有就说没有。", "3. How do people who took each path usually fare? Cite reliable data, or say there is none."),
        p("4. 我的描述里，哪一句最像愿望而不是事实？", "4. Which sentence in my description sounds most like a wish rather than a fact?"),
        p("5. 给我三个问题，让我去问真正走过这条路的人。", "5. Give me three questions to put to someone who has really taken these paths."),
    ]
    return "\n".join(out)


def calibration(reviews: list[dict]) -> tuple[int, float, float] | None:
    """(number of forecasts, average chance given, share that came true), from past reviews."""
    got = [(int(x["chance"]), x["hit"] == "1") for x in reviews if str(x.get("chance", "")).isdigit() and x.get("hit") in ("0", "1")]
    if not got:
        return None
    return len(got), sum(c for c, _ in got) / len(got), sum(h for _, h in got) / len(got) * 100


def plan(doc: dict, r: Result, lang: str, start: date | None = None) -> list[tuple[date, str]]:
    """Dated steps, built from the person's own lever and signals where they exist."""
    i = _i(lang)
    start = start or date.today()

    def on(day: int) -> date:
        return start + timedelta(days=day - 1)

    if r.verdict == "steady":
        base = doc["stabilizer"].strip()
        return [
            (on(1), (f"先稳住这一件：{base}", f"Start with this one thing: {base}")[i] if base else ("固定睡觉和起床的时间", "Fix the time you go to bed and get up")[i]),
            (on(2), ("告诉一个信任的人你在考虑这件事，请对方听你说，不用给建议", "Tell someone you trust what you are weighing. Ask them to listen, not to advise")[i]),
            (on(7), ("回来重新打一遍分。如果一直没好转，先找人帮忙，决定可以等", "Come back and score again. If things have not eased, get some support first. The decision can wait")[i]),
        ]
    if r.verdict in ("weak", "blocked"):
        return [
            (on(1), ("假设这几条路全被堵死，写下你会怎么办", "Suppose all of these paths were closed. Write down what you would do")[i]),
            (on(2), ("把两条路径各自最好的部分拼成一条新的", "Combine the best part of two paths into a new one")[i]),
            (on(4), ("找一个做过类似决定的人，问他当时还考虑过什么", "Ask someone who faced something similar what else they considered")[i]),
            (on(7), ("把新路径加进来，重新打分", "Add the new path and score again")[i]),
        ]
    if r.verdict == "stay":
        return [
            (on(1), ("写下一两个会让你重新考虑的情况，越具体越好", "Write one or two things that would make you reconsider, as concretely as you can")[i]),
            (on(2), ("选一件小事，把现状里最难受的部分改善一点", "Pick one small thing that eases the worst part of how things are now")[i]),
            (on(90), ("重新打一次分，看看答案变了没有", "Score again and see whether the answer has changed")[i]),
        ]
    o = target(doc, r)
    lever = best_lever(o)
    n = r.days
    ready = o["commit"].strip() and o["stop"].strip()
    first = (
        ("告诉一个人你要试什么，把你的两条信号也说给对方听", "Tell someone what you are testing, and read them your two signals")
        if ready
        else ("定下一条继续信号和一条停止信号，告诉一个人你要试什么", "Settle one signal to continue and one to stop, and tell someone what you are testing")
    )
    steps = [
        (on(1), first[i]),
        (
            on(2),
            (f"开始做：{lever}", f"Start: {lever}")[i]
            if lever
            else (f"为「{o['name']}」选一个 5 小时以内能做完的小动作，开始做", f"Pick one action for “{o['name']}” that takes under 5 hours, and start")[i],
        ),
    ]
    if r.check and r.evpi >= ENOUGH and r.verdict in ("test", "evidence", "route") and n > 3:
        steps.append(
            (
                on(round(n / 2)),
                (
                    f"查清楚「{r.check[0]}」在「{r.check[1]}」上到底怎么样：问一个亲身经历过的人",
                    f"Find out how “{r.check[0]}” really does on “{r.check[1]}”: ask someone who has lived it",
                )[i],
            )
        )
    if doc["premortem"].strip():
        steps.insert(2, (on(min(3, n - 1)), (f"做一件事，让它少发生一点：{doc['premortem'].strip()}", f"Do one thing that makes this less likely: {doc['premortem'].strip()}")[i]))
    if r.verdict == "route" and r.route.then:
        then = r.route.then.name
        steps.append((on(n), (f"对照信号：继续走「{o['name']}」，还是转去「{then}」", f"Hold it against your signals: stay with “{o['name']}” or move to “{then}”")[i]))
        return steps
    steps.append((on(n), ("对照信号，三选一：加码、调整、停下", "Hold it against your signals and pick one: commit, adjust or stop")[i]))
    return steps


def suggest_signals(o: dict, days: int, lang: str) -> tuple[str, str]:
    """A draft the person can edit, built from the most concrete action they wrote."""
    lever = best_lever(o).rstrip("。.;；")
    if lang == "zh":
        return (
            f"{days} 天内做到「{lever}」，并拿到 1 个外部反馈" if lever else f"{days} 天内做出 1 个能拿给别人看的结果",
            f"{days} 天内没做到「{lever}」，就把动作缩小一半再试一次" if lever else f"{days} 天内没有任何产出或反馈，就换一种验证方式",
        )
    return (
        f"Within {days} days: “{lever}”, plus 1 piece of outside feedback" if lever else f"Within {days} days, 1 result I can show to someone",
        f"If “{lever}” has not happened within {days} days, halve it and try once more" if lever else f"No output or feedback within {days} days means trying another way to find out",
    )


# ---------- files ----------


def blocks(doc: dict, r: Result, lang: str, today: date | None = None) -> list[tuple]:
    """The memo as plain blocks, so Markdown and HTML always say the same thing."""
    i = _i(lang)
    today = today or date.today()

    def p(zh, en):
        return (zh, en)[i]

    title, body = verdict(doc, r, lang)
    out: list[tuple] = [
        ("h1", p("决策备忘录", "Decision memo")),
        ("p", doc["decision"].strip() or p("（没有写下决定）", "(No decision written)")),
        ("p", today.isoformat()),
        ("h2", title),
        ("p", body),
    ]
    ns = notes(doc, r, lang)
    if ns:
        out.append(("ul", ns))

    out += [("h2", p("接下来做什么", "What to do next")), ("ul", [f"{d.isoformat()}  {t}" for d, t in plan(doc, r, lang, today)])]

    signals = []
    for row in dict.fromkeys(x.id for x in (r.target, r.lead, r.second) if x):
        o = next((x for x in doc["options"] if x["id"] == row), None)
        if o and (o["commit"].strip() or o["stop"].strip()):
            signals.append([o["name"], o["commit"].strip() or "–", o["stop"].strip() or "–"])
    if signals:
        out += [
            ("h2", p("证据门槛", "Signals")),
            ("table", [p("路径", "Path"), p("继续", "Continue if"), p("停下", "Stop if")], signals),
        ]

    more = worth_thinking(r, lang)
    if more:
        out += [("h2", p("还值得再想吗？", "Is it worth thinking more?")), ("p", f"{more[0]}{p('。', '. ')}{more[1]}")]
    if r.lead and any(r.tests):
        out += [
            ("h2", p("压力测试", "Stress tests")),
            ("p", stress_summary(doc, r, lang)),
            ("ul", [f"{name}{p('：', ': ')}{text}" for _, name, held, text in stress(doc, r, lang) if held is not None]),
        ]

    council = panel.consult(doc, r)
    if council:
        name = {x.id: x.name for x in r.rows}
        out += [
            ("h2", p("流派会诊", "The panel")),
            ("p", " ".join(x for x in (schools.headline(council, lang), schools.versus(r, council, lang)) if x)),
            ("table", [p("路径", "Path"), p("票数", "Votes")], [[name[k], str(v)] for k, v in sorted(council.votes.items(), key=lambda x: -x[1])]),
        ]
        warn = bias_lines(doc, r, council, lang)
        if warn:
            out.append(("ul", [f"{a}{p('：', ': ')}{b}" for a, b in warn]))

    opts = named_options(doc)
    out += [
        ("h2", p("得分", "Scores")),
        (
            "table",
            [p("标准（权重）", "Criterion (weight)"), *[o["name"] for o in opts]],
            [[f"{c['name']} ({c['weight']})", *[format(mark(doc, o["id"], c["id"]), "g") for o in opts]] for c in doc["criteria"]]
            + [[p("总分（0–100）", "Total (0–100)"), *[f"{x.score:.0f}" for x in r.rows]]]
            + [[p("晃动后排第一的比例", "Share of runs in first place"), *[pct(x.win) for x in r.rows]]]
            + [[p("回头的难易（1 很难，5 很容易）", "Ease of undoing (1 hard, 5 easy)"), *[str(x.reversibility) for x in r.rows]]]
            + [[p("风险（严重 × 可能，满 25）", "Risk (severity × likelihood, max 25)"), *[str(x.risk) for x in r.rows]]],
        ),
    ]
    if limits(doc):
        items = [
            x + "".join(p(f"（{row.name}会碰到）", f" (crossed by {row.name})") for row in r.rows if x in row.blocked)
            for x in limits(doc)
        ]
        out += [("h2", p("底线", "Limits")), ("ul", items)]

    out.append(("h2", p("路径细节", "The paths in detail")))
    for o in opts:
        out.append(("h3", o["name"]))
        facts = []
        for k, label in (("best", p("最好", "Best case")), ("worst", p("最坏", "Worst case")), ("controls", p("我能做的", "What I can do"))):
            if o[k].strip():
                facts.append(f"{label}{p('：', ': ')}{p('；', '; ').join(lines(o[k]))}")
        if facts:
            out.append(("ul", facts))

    extra = []
    for k, label in (
        ("baseline_6m", p("什么都不变，6 个月后", "If nothing changes, in 6 months")),
        ("baseline_2y", p("什么都不变，2 年后", "If nothing changes, in 2 years")),
        ("identity", p("我想成为的人", "Who I want to become")),
    ):
        if doc[k].strip():
            extra.append(f"{label}{p('：', ': ')}{doc[k].strip()}")
    if extra:
        out += [("h2", p("背景", "Background")), ("ul", extra)]

    out.append(("h2", p("给你的提醒", "Worth remembering")))
    for c in playbook.pick(triggers(doc, r), lang):
        out += [("h3", c["title"]), ("p", c["text"])]

    if doc["reviews"]:
        out.append(("h2", p("复盘记录", "Reviews")))
        out.append(("ul", [review_line(x, lang) for x in doc["reviews"]]))
    out.append(
        (
            "p",
            p(
                "这份备忘录整理的是你自己的判断，不是医疗、法律或财务建议。",
                "This memo organises your own judgement. It is not medical, legal or financial advice.",
            ),
        )
    )
    return out


DECISIONS = {
    "commit": ("加码", "Commit"),
    "adjust": ("调整后再试", "Adjust and retry"),
    "stop": ("停下", "Stop"),
}


def review_line(x: dict, lang: str) -> str:
    i = _i(lang)
    head = f"{x.get('date', '')}  {DECISIONS.get(x.get('decision'), ('', ''))[i]}"
    rest = [x.get("happened", ""), x.get("learned", "")]
    return "  ".join([head.strip(), *[" ".join(s.split()) for s in rest if s]])


def md_escape(s: str) -> str:
    s = re.sub(r"([\\`*_\[\]<>|$~])", r"\\\1", " ".join(str(s).split()))
    return re.sub(r"^(\s*)([#+\-]|\d+[.)])(?=\s)", r"\1\\\2", s)


def to_markdown(bs: list[tuple]) -> str:
    out = []
    for b in bs:
        if b[0] in ("h1", "h2", "h3"):
            out.append("#" * int(b[0][1]) + " " + md_escape(b[1]))
        elif b[0] == "p":
            out.append(md_escape(b[1]))
        elif b[0] == "ul":
            out.append("\n".join("- " + md_escape(x) for x in b[1]))
        else:
            rows = [b[1], ["---"] * len(b[1]), *b[2]]
            out.append("\n".join("| " + " | ".join(x if x == "---" else md_escape(x) for x in row) + " |" for row in rows))
    return "\n\n".join(out) + "\n"


_CSS = (
    "body{font:16px/1.75 system-ui,-apple-system,'PingFang SC','Hiragino Sans GB','Noto Sans SC','Microsoft YaHei',sans-serif;"
    "color:#16303f;max-width:44rem;margin:2.5rem auto;padding:0 1.25rem}"
    "h1,h2,h3{font-family:'Songti SC','Noto Serif SC',Georgia,serif;line-height:1.35;margin:2rem 0 .5rem}"
    "h1{font-size:1.9rem;margin-top:0}h2{font-size:1.35rem;border-top:1px solid #b9d2db;padding-top:1.25rem}h3{font-size:1.05rem}"
    "p,ul{margin:.5rem 0}ul{padding-left:1.25rem}.t{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.92rem}"
    "th,td{border-bottom:1px solid #d5e4ea;padding:.5rem .6rem;text-align:left;vertical-align:top}th{background:#e6f1f5}"
    "@media print{body{margin:0;max-width:none}h2,h3{break-after:avoid}tr{break-inside:avoid}}"
)


def to_html(bs: list[tuple], lang: str) -> str:
    e = html.escape
    out = []
    for b in bs:
        if b[0] in ("h1", "h2", "h3", "p"):
            out.append(f"<{b[0]}>{e(b[1])}</{b[0]}>")
        elif b[0] == "ul":
            out.append("<ul>" + "".join(f"<li>{e(x)}</li>" for x in b[1]) + "</ul>")
        else:
            head = "".join(f"<th>{e(x)}</th>" for x in b[1])
            rows = "".join("<tr>" + "".join(f"<td>{e(x)}</td>" for x in row) + "</tr>" for row in b[2])
            out.append(f"<div class='t'><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>")
    return (
        f"<!DOCTYPE html><html lang='{'zh-CN' if lang == 'zh' else 'en'}'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{e(bs[1][1])}</title>"
        f"<style>{_CSS}</style></head><body>{''.join(out)}</body></html>"
    )


def _ics_text(s: str) -> str:
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\r", "").replace("\n", "\\n")


def _fold(line: str) -> str:
    """RFC 5545 caps a line at 75 bytes; cut between characters, never inside one."""
    out, cur = [], ""
    for ch in line:
        if len((cur + ch).encode()) > 73:
            out.append(cur)
            cur = " "
        cur += ch
    return "\r\n".join([*out, cur])


def to_ics(steps: list[tuple[date, str]], decision: str) -> str:
    rows = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Decision Mapping Lite//EN", "CALSCALE:GREGORIAN"]
    for n, (d, t) in enumerate(steps):
        rows += [
            "BEGIN:VEVENT",
            f"UID:{d:%Y%m%d}-{n}-{hashlib.sha1((decision + t).encode()).hexdigest()[:12]}@decision-mapping-lite",
            f"DTSTAMP:{date.today():%Y%m%d}T000000Z",
            f"DTSTART;VALUE=DATE:{d:%Y%m%d}",
            f"DTEND;VALUE=DATE:{d + timedelta(days=1):%Y%m%d}",
            f"SUMMARY:{_ics_text(t)}",
            f"DESCRIPTION:{_ics_text(decision)}",
            "TRANSP:TRANSPARENT",
            "BEGIN:VALARM",
            "ACTION:DISPLAY",
            f"DESCRIPTION:{_ics_text(t)}",
            "TRIGGER:PT9H",
            "END:VALARM",
            "END:VEVENT",
        ]
    rows.append("END:VCALENDAR")
    return "\r\n".join(_fold(x) for x in rows) + "\r\n"


__all__ = [
    "bias_lines", "blocks", "brief", "calibration", "notes", "pct", "plan", "review_line", "signal_gaps", "stress", "stress_summary", "suggest_signals",
    "target", "to_html", "to_ics", "to_markdown", "verdict", "worth_thinking",
]
