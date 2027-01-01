"""Turns a result into words: the verdict, the plan, and the files people take away."""
from __future__ import annotations

import hashlib
import html
import random
import re
from datetime import date, timedelta

from core import life, panel, playbook, schools
from core.analysis import ENOUGH, HIGH_RISK, WORTH_IT, Result, best_lever, signal_gaps, triggers
from core.model import limits, lines, mark, named_options


def _i(lang: str) -> int:
    return 0 if lang == "zh" else 1


def pct(x: float) -> str:
    return ">99%" if 0.995 <= x < 1.01 else f"{round(x * 100)}%"


def target(doc: dict, r: Result) -> dict | None:
    return next((o for o in doc["options"] if r.target and o["id"] == r.target.id), None)


def verdict(doc: dict, r: Result, lang: str) -> tuple[str, str]:
    """A heading and a few sentences, about days rather than scores."""
    i = _i(lang)
    a, b, v = r.lead, r.second, r.verdict
    if v == "blocked":
        return ("每条路，都要你放弃不能放弃的", "Every path asks for something you will not give up")[i], (
            "先别在它们之间选。要么找一条不用放弃它的路，要么想清楚，它是不是真的不能动。",
            "Do not choose between them yet. Look for a path that leaves it intact, or ask yourself whether it is really fixed.",
        )[i]
    hard, risky = a.reversibility <= 2, a.risk >= HIGH_RISK
    why = (
        {(1, 1): "一旦走上去很难回头，最坏的日子也不好熬", (1, 0): "一旦走上去很难回头", (0, 1): "最坏的日子不好熬"}
        if i == 0
        else {(1, 1): "it is hard to turn back from and its worst days would be heavy", (1, 0): "it is hard to turn back from", (0, 1): "its worst days would be heavy"}
    ).get((int(hard), int(risky)), ("你还没想过，万一走错了会怎样", "you have not yet said what happens if it turns out wrong")[i])
    bearable = next((o["severity"] or 5 for o in doc["options"] if o["id"] == a.id), 5) <= 4
    only = (
        ("其他路都会碰到你的底线，只剩这一条。", "Every other path crosses one of your limits, so this is the one left. ")[i] if b is None else ""
    )
    if v == "steady":
        return ("先把日子过稳，再做决定", "Get your days steady first, then decide")[i], (
            f"「{a.name}」看起来最合适，但{why}，而你最近睡不好，或者情绪起伏很大。人在这种时候，看什么都会偏。先照顾自己一周，再回来看，答案很可能会变。",
            f"“{a.name}” looks best, but {why}, and lately you have been sleeping badly or feeling a lot at once. Everything looks different in that state. Look after yourself for a week, then come back. The answer may well change.",
        )[i]
    if v == "weak":
        return ("这几条，都不是你想过的日子", "None of these is a life you want")[i], (
            "连最好的一条，也给不了你在意的一半。先别选。回到你觉得日子过对了的那个时候，看看那时有什么，再去找能通向它的路。",
            "Even the best one gives you less than half of what matters to you. Do not choose yet. Go back to the time when life felt right, see what was there, and look for a path that leads to it.",
        )[i]
    if v == "route":
        f, then = r.route.first, r.route.then or a
        closes = "、".join(x.name for x in r.route.closes) if i == 0 else ", ".join(x.name for x in r.route.closes)
        return (f"先过一段「{f.name}」的日子", f"Live “{f.name}” for a while first")[i], (
            f"「{a.name}」看起来更好一点。但「{f.name}」到底什么滋味，你现在只能猜，而走了它，「{then.name}」还在那里等你。先过一段，不合适再转。"
            + (f"要想清楚的是，这样「{closes}」就走不成了。" if closes else ""),
            f"“{a.name}” looks slightly better. But you can only guess what “{f.name}” is like, and “{then.name}” will still be there afterwards. Live it for a while and move on if it does not suit you."
            + (f" Be aware that this closes off {closes}." if closes else ""),
        )[i]
    if r.kind == "small" and v in ("go", "stay"):
        return (f"就「{a.name}」吧", f"Go with “{a.name}”")[i], (
            "这是件小事，选错了也没什么。定了就放下，别再回头比。",
            "It is a small thing, and a wrong pick costs little. Settle it, and do not reopen it.",
        )[i]
    if r.kind in ("talk", "once") and v in ("go", "evidence", "either", "test"):
        return _before(doc, r, i)
    if v == "stay":
        return ("现在的日子，就是最好的那条", "The life you have is the best of these")[i], only + (
            "这不是没做决定，是你比过以后选了它。把最难受的那一处改一改，然后放下这件事。",
            "That is not a failure to decide. You compared, and you chose it. Ease the part that hurts most, then let the question rest.",
        )[i]
    if v == "go":
        return (f"可以走「{a.name}」了", f"You can go with “{a.name}”")[i], only + (
            f"你在意的那些，它给得最多。走错了也回得来{'，最坏的日子也熬得过去' if bearable else ''}。再想下去不会更清楚，过起来才会。",
            f"It gives you the most of what you care about. You can turn back if it is wrong{', and its worst days are bearable' if bearable else ''}. More thinking will not make it clearer. Living it will.",
        )[i]
    if v == "evidence":
        return (f"想走「{a.name}」，先试着过几天", f"Drawn to “{a.name}”? Live it for a few days first")[i], only + (
            f"它最接近你想要的日子，但{why}。先别签、别辞、别搬。用 {r.days} 天过一小段，合适再定。",
            f"It is closest to the life you want, but {why}. Do not sign, quit or move yet. Take {r.days} days to live a small piece of it, and decide after that.",
        )[i]
    if v == "either":
        return ("两种日子，你都过得下去", "You could live well either way")[i], (
            f"「{a.name}」和「{b.name}」给你的差不多，走错了也都回得来。选那条让你早上更愿意起床的。",
            f"“{a.name}” and “{b.name}” give you much the same, and you can turn back from both. Take the one you would rather get up for.",
        )[i]
    return (f"「{a.name}」和「{b.name}」，光靠想分不出来", f"Thinking alone will not separate “{a.name}” and “{b.name}”")[i], (
        "它们给你的差不多，而你现在多半在猜。各过几天，比再想几个星期有用。",
        "They give you much the same, and for now you are mostly guessing. A few days of each will tell you more than weeks of thought.",
    )[i]


def _before(doc: dict, r: Result, i: int) -> tuple[str, str]:
    """Verdicts for what cannot be tried out: something to be talked through first, or something that cannot be taken back."""
    a, b = r.lead, r.second
    clear = b is None or r.verdict in ("go", "evidence")
    near = (f"你更靠近「{a.name}」", f"You lean towards “{a.name}”")[i]
    level = ("这两边，你现在分不出轻重", "For now the two weigh much the same")[i]
    if r.kind == "talk":
        who = doc["people"].strip() or ("对方", "the other person")[i]
        return near + ("，先把话说开", ", but talk first")[i] if clear else level, (
            f"这件事不是你一个人想得完的，有一半答案在{who}那里。好好谈一次，再回来看，轻重可能会变。",
            f"You cannot finish this one alone. Half of the answer is with {who}. Have one proper talk, then come back. The balance may shift.",
        )[i]
    return near + ("，但不用今天就做", ", but it need not be today")[i] if clear else level, (
        f"这一步做了就很难回头，也没法先试。给自己 {r.days} 天：先在心里当作已经定了，谁也不用说，留意自己是松了口气，还是心里发沉。",
        f"This cannot be tried out and is hard to take back. Give yourself {r.days} days. Carry on as if it were settled, tell no one, and notice whether you feel relief or a weight.",
    )[i]


def gut_note(doc: dict, r: Result, lang: str) -> str:
    i = _i(lang)
    a, gut = r.lead, r.row(doc["gut"])
    if not a or not gut:
        return ""
    if gut.id == a.id:
        return (f"你一开始凭直觉选的也是「{gut.name}」。", f"Your first instinct was “{gut.name}” too.")[i]
    if gut.blocked:
        return (
            f"你一开始凭直觉选了「{gut.name}」，但它会碰到你的底线：{'、'.join(gut.blocked)}。是底线写严了，还是那一刻忘了它？",
            f"Your first instinct was “{gut.name}”, but it crosses your limit: {', '.join(gut.blocked)}. Is the limit too strict, or did you forget it for a moment?",
        )[i]
    return (
        f"你一开始凭直觉选了「{gut.name}」，而按你写下的这些，「{a.name}」更接近。想一想：那样的一天里，是哪一刻让你想选它？那一刻里有的东西，可能还没写进来。",
        f"Your first instinct was “{gut.name}”, while what you wrote points to “{a.name}”. Ask yourself which moment of that day drew you. Whatever is in that moment may not be on your list yet.",
    )[i]


def change_lines(doc: dict, oid: str, lang: str) -> list[tuple[str, str]]:
    """(label, what) pairs for the life card of a path."""
    i = _i(lang)
    c = life.changes(doc, oid)
    join = ("、", ", ")[i]
    labels = (("会变好", "Better"), ("会变差", "Worse")) if c.against_now else (("够的", "Plenty of"), ("不够的", "Short of"))
    return [(label[i], join.join(names)) for label, names in zip(labels, (c.more, c.less)) if names]


def tried_line(doc: dict, oid: str, lang: str) -> str:
    i = _i(lang)
    t = life.tried(doc, oid)
    o = next(x for x in doc["options"] if x["id"] == oid)
    name = o["name"].strip()
    if t.verdict == "none":
        return ""
    verb = ("心里当作定了" if doc["kind"] == "once" else "照", "")[i]
    head = (
        f"{verb}「{name}」过了 {t.tried} 天，平均 {t.tried_mean:.1f}。" + (f"平常的 {t.usual} 天，平均 {t.usual_mean:.1f}。" if t.usual else ""),
        f"{t.tried} day{'s' if t.tried > 1 else ''} lived as “{name}”, {t.tried_mean:.1f} on average. " + (f"{t.usual} ordinary, {t.usual_mean:.1f}. " if t.usual else ""),
    )[i]
    return head + {
        "few": ("再多过几天，一两天说明不了什么。", "Live a few more. One or two days say little."),
        "no_usual": ("也记几天平常的日子，才有得比。", "Note a few ordinary days too, so there is something to compare."),
        "better": ("那样想着的时候，你心里更松。", "You feel lighter with that one.") if doc["kind"] in ("once", "talk") else ("那样的日子让你更有力气。", "Those days leave you with more energy."),
        "worse": ("那样想着的时候，你心里更沉。翻翻你写的句子，看是哪一刻沉下去的。", "You feel heavier with that one. Read back what you wrote and find the moment it sank.") if doc["kind"] in ("once", "talk") else ("那样的日子更累。翻翻你写的句子，看是哪一部分累，那一部分能不能换掉。", "Those days wear you out more. Read back what you wrote, find which part does it, and see whether it can change."),
        "same": ("两种日子差别不大。分数看不出来的，去看你写的句子。", "There is little between them. Where the numbers are silent, read what you wrote."),
    }[t.verdict][i]


def notes(doc: dict, r: Result, lang: str) -> list[str]:
    """Observations that could change the person's mind, strongest first."""
    i = _i(lang)
    out = []
    a, b = r.lead, r.second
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
    "futures": ("生活出意外时", "If life shifts"),
    "selves": ("十年后的你", "In ten years"),
    "again": ("改天再问一遍", "Ask again"),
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
        ("现在默认只能选一条。其实路可以有先有后。", "So far only one path can be chosen. In truth they can come in sequence.")[i],
    )
    t = r.futures
    gap = t and t.regret[r.lead.id]
    add(
        "futures", t,
        t and (
            ("三种情况里，它都不输给别的路。", "In all three cases no other path beats it.")[i]
            if gap == 0
            else (f"三种情况里，它最坏也只比最好的路差 {gap:g} 分（满分 5）。没有别的路更稳。", f"Across the three cases it is at worst {gap:g} behind the best path (out of 5). Nothing else is steadier.")[i]
        ),
        t and (
            f"如果遇到「{t.where[r.lead.id]}」，「{lead}」会比最好的路径差 {gap:g} 分（满分 5）。更稳的是「{t.best.name}」，最坏只差 {t.regret[t.best.id]:g} 分。",
            f"In “{t.where[r.lead.id]}”, “{lead}” falls {gap:g} behind the best path (out of 5). “{t.best.name}” is steadier, at worst {t.regret[t.best.id]:g} behind.",
        )[i],
        ("现在默认一切照计划。要是生活出了意外呢？", "So far everything goes to plan. What if it does not?")[i],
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
        ("现在默认你在意的东西不会变。十年后的你会同意吗？", "So far what you care about never changes. Would you in ten years agree?")[i],
    )
    t = r.again
    drift = t and (f"两遍的答案一般相差 {t.drift:.1f} 分。", f"The two rounds typically differ by {t.drift:.1f}. ")[i]
    add(
        "again", t,
        t and drift + ("取平均以后，领先的没有变。", "Averaged, the leader is the same.")[i],
        t and drift + (f"第一遍领先的是「{t.first_lead}」，取平均以后是「{lead}」。", f"“{t.first_lead}” led the first round; averaged, it is “{lead}”.")[i],
        ("现在默认你的答案是准的。隔一天再问自己，会一样吗？", "So far your answers are taken as accurate. Would they be the same tomorrow?")[i],
    )
    return out


def stress_summary(doc: dict, r: Result, lang: str) -> str:
    i = _i(lang)
    done = [t for t in r.tests if t]
    held = sum(t.holds for t in done)
    if not done:
        return ("还没从「万一想错了」的角度看过。", "Not yet looked at from the “what if I am wrong” side.")[i]
    if held == len(done):
        return (f"从 {len(done)} 个方面挑过错，结论都没有变。", f"Stress-tested {len(done)} way{'s' if len(done) > 1 else ''}, and the conclusion held each time.")[i]
    return (
        f"从 {len(done)} 个方面挑过错，其中 {len(done) - held} 个会改变结论。",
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
        for k, label in (("day", p("一年后普通的一天", "An ordinary day a year on")), ("best", p("顺利的话", "If it goes well")), ("worst", p("最坏的话", "If it goes badly"))):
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
    """The dated steps, starting with whatever the person chose to add."""
    start = start or date.today()
    steps = _steps(doc, r, lang, start)
    return sorted([*((start, x) for x in doc["added"]), *steps], key=lambda x: x[0])


def _steps(doc: dict, r: Result, lang: str, start: date) -> list[tuple[date, str]]:
    """Dated steps, built from the person's own lever and signals where they exist."""
    i = _i(lang)

    def on(day: int) -> date:
        return start + timedelta(days=day - 1)

    if r.verdict == "steady":
        base = doc["stabilizer"].strip()
        return [
            (on(1), (f"先稳住这一件：{base}", f"Start with this one thing: {base}")[i] if base else ("固定睡觉和起床的时间", "Fix the time you go to bed and get up")[i]),
            (on(2), ("告诉一个信任的人你在考虑这件事，请对方听你说，不用给建议", "Tell someone you trust what you are weighing. Ask them to listen, not to advise")[i]),
            (on(7), ("回来再读一遍你写的。如果一直没好转，先找人帮忙，决定可以等", "Come back and read what you wrote. If things have not eased, get some support first. The decision can wait")[i]),
        ]
    if r.verdict in ("weak", "blocked"):
        return [
            (on(1), ("假设这几条路全被堵死，写下你会怎么办", "Suppose all of these paths were closed. Write down what you would do")[i]),
            (on(2), ("把两条路径各自最好的部分拼成一条新的", "Combine the best part of two paths into a new one")[i]),
            (on(4), ("找一个做过类似决定的人，问他当时还考虑过什么", "Ask someone who faced something similar what else they considered")[i]),
            (on(7), ("把新的路加进来，再比一次", "Add the new path and compare again")[i]),
        ]
    if r.verdict == "stay":
        return [
            (on(1), ("写下一两个会让你重新考虑的情况，越具体越好", "Write one or two things that would make you reconsider, as concretely as you can")[i]),
            (on(2), ("选一件小事，把现状里最难受的部分改善一点", "Pick one small thing that eases the worst part of how things are now")[i]),
            (on(90), ("再比一次，看看答案变了没有", "Compare again and see whether the answer has changed")[i]),
        ]
    o = target(doc, r)
    lever = best_lever(o)
    n = r.days
    people = doc["people"].strip()
    if r.kind == "small":
        return [(on(1), (f"今天就定「{o['name']}」，做掉第一步，然后放下这件事", f"Settle on “{o['name']}” today, do the first bit of it, and let the question go")[i])]
    if r.kind == "talk":
        who = people or ("对方", "them")[i]
        return [
            (on(1), (f"写下两句话：你最想让{who}知道的一句，和你最想问的一句", f"Write two lines: the one thing you most want {who} to know, and the one you most want to ask")[i]),
            (on(2), (f"挑一个大家都不赶时间的时候，跟{who}约好", f"Agree on a time with {who} when nobody is in a hurry")[i]),
            (on(3 if n <= 3 else 5), ("谈的时候先问，听完再说你的。不用当场有结论", "When you talk, ask first and hear it out before saying yours. Nothing has to be settled on the spot")[i]),
            (on(n if n <= 3 else 6), ("记下对方说了什么，和你听完是什么感觉", "Note what was said, and how you felt afterwards")[i]),
            *([(on(n), ("带着听到的，回来再比一次", "Come back with what you heard and compare again")[i])] if n > 6 else []),
        ]
    if r.kind == "once":
        other = next((x.name for x in (r.second, r.lead) if x and x.id != o["id"]), "")
        steps = [
            (on(1), (f"先在心里当作已经定了「{o['name']}」，照常过日子，谁也不用说。睡前记一句：松了口气，还是心里发沉", f"Carry on as if “{o['name']}” were settled, and tell no one. Before sleep, note one line: relief, or a weight?")[i]),
        ]
        if other:
            steps.append((on(2 if n <= 3 else 4), (f"换过来，当作定了「{other}」，同样记一句", f"Now swap: carry on as if it were “{other}”, and note a line again")[i]))
        if n > 3:
            steps.append((on(n // 2 + 1), ("找一个走过这一步的人，问他哪一刻最难，后来是怎么过来的", "Find someone who has been through it. Ask which moment was hardest and how they got past it")[i]))
        steps.append((on(n), ("读一遍这几天记的，再定。还是定不下来，就再约一个日子，到那天以前先不想", "Read back what you noted, then decide. If you still cannot, set another date and leave it alone until then")[i]))
        return steps
    steps = [
        (
            on(1),
            (
                (f"把你写的那一天讲给{people}听，问问听完的感受" if people else "把你写的那一天讲给一个在乎你的人听，问问听完的感受",
                 f"Tell {people} about the day you described and ask how it sounds to them" if people else "Tell someone who cares about you about the day you described, and ask how it sounds")
                if o["day"].strip()
                else (f"写几句：照「{o['name']}」过，一年后一个平常的星期二是什么样", f"Write a few lines: a plain Tuesday a year into “{o['name']}”")
            )[i],
        ),
        (
            on(2),
            (f"开始做：{lever}", f"Start: {lever}")[i]
            if lever
            else (f"想一想照「{o['name']}」过一天，最先缺什么，今天就去准备好", f"Think what you would need first to live one day of “{o['name']}”, and get it ready today")[i],
        ),
    ]
    if n > 3:
        steps.append(
            (
                on(round(n / 2)),
                (
                    f"挑一天，照「{o['name']}」那样过。过不了的话，去陪正在过这种日子的人待半天，问他昨天是怎么过的",
                    f"Pick a day and live it as “{o['name']}”. If you cannot, spend half a day with someone who does, and ask how yesterday went",
                )[i],
            )
        )
    if doc["premortem"].strip():
        steps.insert(2, (on(min(3, n - 1)), (f"做一件事，让它少发生一点：{doc['premortem'].strip()}", f"Do one thing that makes this less likely: {doc['premortem'].strip()}")[i]))
    if r.verdict == "route" and r.route.then:
        then = r.route.then.name
        steps.append((on(n), (f"翻翻这几天记的：继续「{o['name']}」，还是转去「{then}」", f"Read back these days: stay with “{o['name']}” or move to “{then}”")[i]))
        return steps
    steps.append((on(n), ("翻翻这几天记的，三选一：继续、调整、停下", "Read back these days and pick one: go on, adjust or stop")[i]))
    return steps


def suggest_signals(o: dict, days: int, lang: str, kind: str | None = None) -> tuple[str, str]:
    """A draft the person can edit, in terms of days they can actually live and note down."""
    if kind == "talk":
        return (
            ("谈完 1 周内，至少有 1 件事真的不一样了", "谈了 2 次，过了 1 周还是老样子")
            if lang == "zh"
            else ("Within 1 week of talking, at least 1 thing is really different", "After 2 talks and 1 week, nothing has changed")
        )
    if kind == "once":
        k = 2 if days <= 3 else 3
        return (
            (f"当作已经定了，过 {k} 天，至少 2 天觉得松了口气", f"当作已经定了，过 {k} 天，至少 2 天心里发沉、想反悔")
            if lang == "zh"
            else (f"Living as if it were settled for {k} days, relief on at least 2", f"Living as if it were settled for {k} days, a weight and second thoughts on at least 2")
        )
    n, good = (3, 2) if days > 3 else (2, 1)
    if lang == "zh":
        return f"{days} 天里照那样过 {n} 天，至少 {good} 天觉得有力气", f"{days} 天里照那样过 {n} 天，没有 1 天想再过一次"
    return f"Within {days} days, live it for {n}, and feel good on at least {good}", f"Within {days} days, live it for {n}, and not want to repeat even 1"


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
    gut = gut_note(doc, r, lang)
    if gut:
        out.append(("p", gut))
    for row in dict.fromkeys(x.id for x in (r.target, r.lead, r.second) if x):
        o = next(x for x in doc["options"] if x["id"] == row)
        out.append(("h3", o["name"]))
        if o["day"].strip():
            out.append(("p", o["day"].strip()))
        facts = [f"{k}{p('：', ': ')}{v}" for k, v in change_lines(doc, row, lang)]
        if o["worst"].strip():
            facts.append(f"{p('最难的时候', 'At its hardest')}{p('：', ': ')}{o['worst'].strip()}")
        if facts:
            out.append(("ul", facts))

    out += [("h2", p("接下来做什么", "What to do next")), ("ul", [f"{d.isoformat()}  {t}" for d, t in plan(doc, r, lang, today)])]

    signals = []
    for row in dict.fromkeys(x.id for x in (r.target, r.lead, r.second) if x):
        o = next((x for x in doc["options"] if x["id"] == row), None)
        if o and (o["commit"].strip() or o["stop"].strip()):
            signals.append([o["name"], o["commit"].strip() or "–", o["stop"].strip() or "–"])
    if signals:
        out += [
            ("h2", p("到时候看什么", "What to look for")),
            ("table", [p("路径", "Path"), p("这样就继续", "Go on if"), p("这样就停下", "Stop if")], signals),
        ]

    if doc["days"]:
        names = {o["id"]: o["name"].strip() for o in doc["options"]}
        out.append(("h2", p("试着过的日子", "Days lived")))
        said = [x for x in (tried_line(doc, o["id"], lang) for o in named_options(doc)) if x]
        if said:
            out.append(("p", " ".join(said)))
        out.append(("ul", [f"{d['date']}  {names.get(d['path']) or p('平常的一天', 'An ordinary day')}  {d['feel']}/5  {d['note']}".strip() for d in sorted(doc["days"], key=lambda d: d["date"])]))

    ns = notes(doc, r, lang)
    if ns:
        out += [("h2", p("值得留意", "Worth noticing")), ("ul", ns)]
    more = worth_thinking(r, lang)
    if more:
        out += [("h2", p("还值得再想吗？", "Is it worth thinking more?")), ("p", f"{more[0]}{p('。', '. ')}{more[1]}")]
    if r.lead and any(r.tests):
        out += [
            ("h2", p("万一想错了呢", "What if I am wrong")),
            ("p", stress_summary(doc, r, lang)),
            ("ul", [f"{name}{p('：', ': ')}{text}" for _, name, held, text in stress(doc, r, lang) if held is not None]),
        ]

    council = panel.consult(doc, r)
    if council:
        name = {x.id: x.name for x in r.rows}
        out += [
            ("h2", p("换个角度看", "Other angles")),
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
        for k, label in (("day", p("普通的一天", "An ordinary day")), ("best", p("最好", "Best case")), ("worst", p("最坏", "Worst case")), ("controls", p("我能做的", "What I can do"))):
            if o[k].strip():
                facts.append(f"{label}{p('：', ': ')}{p('；', '; ').join(lines(o[k]))}")
        if facts:
            out.append(("ul", facts))

    extra = []
    for k, label in (
        ("today", p("现在普通的一天", "An ordinary day now")),
        ("good_time", p("日子过对了的时候", "When life felt right")),
        ("people", p("和这件事有关的人", "Who this touches")),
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
        out.append(("h2", p("回头看", "Looking back")))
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
    "commit": ("往前再走一步", "Go further"),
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


def to_ics(steps: list[tuple[date, str]], decision: str, link: str = "") -> str:
    about = f"{decision}\n{link}" if link else decision
    rows = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Decision Mapping Lite//EN", "CALSCALE:GREGORIAN"]
    for n, (d, t) in enumerate(steps):
        rows += [
            "BEGIN:VEVENT",
            f"UID:{d:%Y%m%d}-{n}-{hashlib.sha1((decision + t).encode()).hexdigest()[:12]}@decision-mapping-lite",
            f"DTSTAMP:{date.today():%Y%m%d}T000000Z",
            f"DTSTART;VALUE=DATE:{d:%Y%m%d}",
            f"DTEND;VALUE=DATE:{d + timedelta(days=1):%Y%m%d}",
            f"SUMMARY:{_ics_text(t)}",
            f"DESCRIPTION:{_ics_text(about)}",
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
    "bias_lines", "blocks", "brief", "change_lines", "gut_note", "tried_line", "calibration", "notes", "pct", "plan", "review_line", "signal_gaps", "stress", "stress_summary", "suggest_signals",
    "target", "to_html", "to_ics", "to_markdown", "verdict", "worth_thinking",
]
