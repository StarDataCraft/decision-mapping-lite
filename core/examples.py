"""Two worked examples. They are fictional and only load when the person asks for one."""
from __future__ import annotations

from core.model import NONE, blank, new_criterion, new_option

TITLES = {
    "phd": ("读博还是工作", "PhD or a job"),
    "startup": ("要不要辞职做产品", "Quit to build a product"),
}


def _build(lang, decision, base6, base2, crit, opts, limits, **extra):
    doc = blank(lang)
    doc.update(decision=decision, baseline_6m=base6, baseline_2y=base2, limits=limits, **extra)
    doc["criteria"] = [new_criterion(n, w) for n, w in crit]
    doc["options"], doc["scores"] = [], {}
    for o in opts:
        marks = o.pop("marks")
        item = new_option(o.pop("name"), **o)
        doc["options"].append(item)
        doc["scores"][item["id"]] = {c["id"]: m for c, m in zip(doc["criteria"], marks)}
    return doc


def load(key: str, lang: str) -> dict:
    z = lang == "zh"

    def p(zh, en):
        return zh if z else en

    if key == "phd":
        doc = _build(
            lang,
            p("硕士还有半年毕业，我要不要接着读博？", "I finish my master's in six months. Should I go on to a PhD?"),
            p("论文交了，但没有方向，简历还是空的", "Thesis handed in, no direction, an empty résumé"),
            p("随便找了份工作，一直觉得当时没想清楚", "In a job I fell into, still feeling I never decided"),
            [
                (p("长期选择权", "Long-term options"), 5),
                (p("收入与财务", "Money"), 3),
                (p("研究兴趣", "Interest in research"), 4),
                (p("健康与精力", "Health and energy"), 4),
            ],
            [
                dict(
                    name=p("读博", "Do the PhD"),
                    best=p("做出自己的方向，三四年后能进研究岗", "Build my own line of work and reach a research role in four years"),
                    worst=p("导师不合适，拖到第六年，中途退出", "A poor fit with the supervisor, six years in, then dropping out"),
                    controls=p("2 周内和 3 个在读博士各聊 30 分钟\n这个月写完一页研究计划，发给 2 位导师", "Talk to 3 current PhD students for 30 minutes each within 2 weeks\nWrite a one-page proposal this month and send it to 2 supervisors"),
                    reversibility=2, severity=4, likelihood=3, confidence="guess", marks=[4, 2, 5, 2],
                    commit=p("14 天内有 1 位导师愿意继续谈，并且 3 个在读博士里至少 2 个说会再选一次", "Within 14 days, 1 supervisor wants to keep talking and at least 2 of 3 PhD students say they would do it again"),
                    stop=p("14 天内写不完一页研究计划，或者写的时候只觉得煎熬", "I cannot finish a one-page proposal within 14 days, or writing it is only a grind"),
                ),
                dict(
                    name=p("进公司做研发", "Join a company in R&D"),
                    best=p("两年内独立带项目，收入稳定", "Lead a project within two years on a steady income"),
                    worst=p("做的事和兴趣无关，想回学校又难了", "Work unrelated to what I like, and harder to return to study"),
                    controls=p("2 周内投 15 份简历\n找 2 个同方向的学长问真实的工作内容", "Send 15 applications within 2 weeks\nAsk 2 people in the field what the work is really like"),
                    reversibility=4, severity=2, likelihood=3, confidence="some", marks=[4, 5, 3, 3],
                    commit=p("3 周内拿到 3 个面试", "3 interviews within 3 weeks"),
                    stop=p("投了 40 份没有 1 个面试，就重做简历", "40 applications and not 1 interview means the résumé needs a rewrite"),
                ),
                dict(
                    name=p("一年研究助理", "A year as a research assistant"),
                    best=p("用一年看清自己适不适合做研究", "A year to find out whether research suits me"),
                    worst=p("收入低，一年后还是没决定", "Low pay, and still undecided a year later"),
                    controls=p("这周给 3 个实验室发邮件问有没有岗位", "Email 3 labs this week to ask about openings"),
                    reversibility=5, severity=2, likelihood=2, confidence="guess", marks=[4, 2, 4, 4],
                    commit=p("10 天内有 1 个实验室愿意让我先试做一周", "Within 10 days, 1 lab agrees to a one-week trial"),
                    stop=p("发出 10 封邮件，2 周内没有 1 个回复，就转去投简历", "10 emails and not 1 reply within 2 weeks means I switch to job applications"),
                    chance=50,
                ),
            ],
            p("存款不低于 3 个月生活费", "Keep at least 3 months of living costs in savings"),
            sleep="ok", emotion="mixed", deadline="month", regret="not_trying",
            identity=p("能在不确定里稳定往前走的人", "Someone who keeps moving steadily under uncertainty"),
        )
    else:
        doc = _build(
            lang,
            p("要不要辞职，全职做自己的产品？", "Should I quit my job and build my own product full time?"),
            p("还在上班，产品停在想法阶段", "Still employed, the product still an idea"),
            p("存款多了一些，但会一直想着这件事", "More savings, and still thinking about it"),
            [
                (p("自主", "Autonomy"), 4),
                (p("收入与财务", "Money"), 4),
                (p("成长", "Growth"), 5),
                (p("家庭与关系", "Family and relationships"), 4),
            ],
            [
                dict(
                    name=p("维持现状", "Keep things as they are"), status_quo=True,
                    best=p("收入稳定，压力可控", "Steady income, manageable pressure"),
                    worst=p("两年后还在原地", "Two years on, in the same place"),
                    reversibility=5, severity=2, likelihood=4, confidence="firsthand", marks=[1, 5, 2, 4],
                ),
                dict(
                    name=p("辞职全职做", "Quit and go full time"),
                    best=p("一年内有稳定付费用户", "Steady paying customers within a year"),
                    worst=p("一年花光存款，产品没人要", "Savings gone in a year and nobody wants it"),
                    controls=p("辞职前先找到 10 个愿意付费的人", "Find 10 people willing to pay before resigning"),
                    reversibility=2, severity=5, likelihood=3, confidence="guess", marks=[5, 1, 5, 2],
                ),
                dict(
                    name=p("在职每周做 10 小时", "Build it 10 hours a week beside the job"),
                    best=p("三个月内验证有没有人付费，工作还在", "Learn within three months whether people pay, with the job intact"),
                    worst=p("太累，两边都做不好", "Too tired, and both suffer"),
                    controls=p("每周六上午固定 4 小时，工作日晚上 3 次各 2 小时\n14 天内上线一个能收款的页面", "4 hours every Saturday morning and 3 weekday evenings of 2 hours\nPut a page that takes payment online within 14 days"),
                    reversibility=5, severity=2, likelihood=3, confidence="some", marks=[4, 5, 4, 3],
                    commit=p("14 天内有 3 个陌生人付费", "3 strangers pay within 14 days"),
                    stop=p("连续 2 周做不到每周 6 小时，就先缩小范围", "Under 6 hours a week for 2 weeks in a row means cutting the scope"),
                ),
            ],
            p("存款不低于 6 个月生活费", "Keep at least 6 months of living costs in savings"),
            sleep="good", emotion="mixed", deadline="none", regret="not_trying",
        )
        doc["options"][1]["breaks"] = [doc["limits"]]
    a, b, c = (o["id"] for o in doc["options"])
    good, same, bad = (f["id"] for f in doc["futures"])
    crit = [x["id"] for x in doc["criteria"]]
    if key == "phd":
        doc["keeps"] = {a: [b], b: [NONE], c: [a, b]}
        doc["outcomes"] = {good: {a: 5, b: 4, c: 4}, same: {a: 3, b: 4, c: 3}, bad: {a: 1, b: 2, c: 3}}
        doc["weights_later"] = dict(zip(crit, (4, 2, 5, 5)))
        doc["changes_me"] = [a]
        doc["picks"] = {"identity": a, "others": b, "friend": c}
        doc["sunk"], outside = NONE, (3, 7, 5)
        doc["premortem"] = p("实验室只让我打杂，一年后还是不知道自己适不适合", "The lab only gave me chores, and a year on I still cannot tell if research suits me")
    else:
        doc["keeps"] = {a: [b, c], b: [NONE], c: [a, b]}
        doc["outcomes"] = {good: {a: 2, b: 5, c: 4}, same: {a: 3, b: 2, c: 4}, bad: {a: 3, b: 1, c: 3}}
        doc["weights_later"] = dict(zip(crit, (5, 3, 4, 5)))
        doc["changes_me"] = [b]
        doc["picks"] = {"identity": b, "others": c, "friend": c}
        doc["sunk"], doc["reversal"], outside = NONE, "stay", (5, 3, 7)
        doc["premortem"] = p("太累，连着几周没碰，慢慢就停了", "Too tired, skipped a few weeks, and it quietly died")
    for o, n in zip(doc["options"], outside):
        o["outside"] = n
    doc["gut"] = a if key == "phd" else b
    return doc
