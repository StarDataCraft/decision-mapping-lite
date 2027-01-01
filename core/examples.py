"""Three worked examples. They are fictional and only load when the person asks for one."""
from __future__ import annotations

from datetime import date, timedelta

from core.model import NONE, blank, new_criterion, new_option

TITLES = {
    "home": ("要不要回老家", "Move back home?"),
    "phd": ("读博还是工作", "PhD or a job"),
    "startup": ("要不要辞职做产品", "Quit to build a product"),
}


def _build(lang: str, crit: list, opts: list, **extra) -> dict:
    doc = blank(lang)
    doc.update(extra)
    doc["criteria"] = [new_criterion(n, w) for n, w in crit]
    doc["options"], doc["scores"] = [], {}
    for o in opts:
        o = dict(o)
        marks = o.pop("marks")
        item = new_option(o.pop("name"), **o)
        doc["options"].append(item)
        doc["scores"][item["id"]] = {c["id"]: m for c, m in zip(doc["criteria"], marks)}
    return doc


def _diary(rows: list) -> list[dict]:
    """(days ago, option id or "", feel, note)"""
    return [{"date": (date.today() - timedelta(days=n)).isoformat(), "path": path, "feel": feel, "note": note} for n, path, feel, note in rows]


def load(key: str, lang: str) -> dict:
    def p(zh, en):
        return zh if lang == "zh" else en

    people = p("和在乎的人在一起", "Time with people I love")
    money = p("钱够用", "Enough money")
    energy = p("有精力", "Sleep and energy")
    enjoy = p("做喜欢的事", "Doing what I enjoy")
    later = p("以后还有得选", "Keeping options open")

    if key == "home":
        doc = _build(
            lang,
            [(people, 5), (money, 4), (energy, 4), (enjoy, 3), (later, 3)],
            [
                dict(
                    name=p("留在大城市", "Stay in the city"), status_quo=True,
                    day=p("七点半出门，地铁一小时。晚上九点到家，和爸妈视频十分钟。周末补觉。", "Out at half past seven, an hour on the train. Home at nine, a ten-minute call with my parents. Weekends go on sleep."),
                    worst=p("爸妈生病的时候，我赶不回去", "My parents fall ill and I cannot get there in time"),
                    reversibility=5, severity=3, likelihood=3, confidence="firsthand", marks=[1, 5, 2, 4, 5],
                ),
                dict(
                    name=p("回老家", "Move back home"),
                    day=p("七点起床，走路上班。中午回家吃饭，晚饭后陪我爸散步，十点就困了。", "Up at seven, walk to work. Lunch at home, a stroll with my dad after dinner, sleepy by ten."),
                    worst=p("工作没意思，和对象开始异地，慢慢没话说", "Dull work, a long-distance relationship, and less and less to say"),
                    controls=p("这个月回去住一周，照常上班时间远程工作\n问 2 个已经回去的同学，昨天是怎么过的", "Go back for a week this month and work my usual hours from there\nAsk 2 friends who moved back how yesterday went"),
                    reversibility=2, severity=3, likelihood=3, confidence="guess", marks=[5, 2, 5, 2, 2],
                ),
                dict(
                    name=p("搬到离家一小时的城市", "Move to a city an hour from home"),
                    day=p("八点出门，骑车二十分钟。周三下班坐车回家吃晚饭，周末带爸妈出去转转。", "Out at eight, twenty minutes by bike. Dinner at my parents' on Wednesdays, a walk with them at the weekend."),
                    worst=p("两头跑，哪边都没顾好", "Always travelling and not really present anywhere"),
                    controls=p("找个周三，下班后坐车回家吃顿饭\n投 5 家那边的公司", "Pick a Wednesday and go home for dinner after work\nApply to 5 companies there"),
                    reversibility=4, severity=2, likelihood=2, confidence="some", marks=[4, 4, 4, 3, 4],
                    commit=p("两周里回家吃 3 次晚饭，至少 2 次觉得不累", "3 dinners at home in two weeks, and not tired after at least 2"),
                    stop=p("两周里有 2 次，到了周三只想躺着", "Twice in two weeks I get to Wednesday and only want to lie down"),
                    chance=70,
                ),
            ],
            decision=p("爸妈年纪大了，我要不要离开大城市？", "My parents are getting older. Should I leave the big city?"),
            today=p("七点半出门，地铁一小时。晚上九点到家，和爸妈视频十分钟。周末补觉。", "Out at half past seven, an hour on the train. Home at nine, a ten-minute call with my parents. Weekends go on sleep."),
            people=p("爸妈和对象", "my parents and my partner"),
            good_time=p("去年国庆在家待了一周，每天陪我爸散步，晚上十点就困了", "A week at home last autumn: a walk with my dad every day, sleepy by ten"),
            limits=p("不和对象长期异地", "No long-term distance from my partner"),
            sleep="ok", emotion="mixed", deadline="none", regret="not_trying",
            premortem=p("搬过去以后工作更忙，周三晚上总是取消", "Work gets busier after the move and Wednesdays keep being cancelled"),
        )
        doc["options"][1]["breaks"] = [doc["limits"]]
        gut, keeps, outcomes, after, changing = 1, ((1, 2), (), (0, 1)), ((3, 4, 5), (3, 3, 4), (1, 4, 4)), (5, 3, 5, 3, 2), (1,)
        picks, outside, reversal = (2, 2, 2), (5, 5, 7), "stay"
        days = [(6, None, 2, p("加班，视频的时候我爸已经睡了", "Worked late. Dad was asleep by the time I called")), (4, 2, 4, p("坐车回家吃饭，我妈做了鱼。回来的路上不觉得累", "Went home for dinner. Mum made fish. The ride back did not feel long")), (3, None, 3, p("平常的一天，想起昨晚的鱼", "An ordinary day. Thought about last night's fish"))]
    elif key == "phd":
        doc = _build(
            lang,
            [(later, 5), (money, 3), (p("喜欢每天在做的事", "Liking what I do all day"), 4), (energy, 4)],
            [
                dict(
                    name=p("读博", "Do the PhD"),
                    day=p("九点到实验室，一个人看论文看到中午。下午改代码，没跑通。晚上和师兄吃饭，聊到一个新想法，兴奋得睡不着。", "In the lab by nine, reading alone till noon. The code still fails all afternoon. Over dinner a labmate and I hit on an idea, and I am too excited to sleep."),
                    worst=p("导师不合适，拖到第六年，中途退出", "A poor fit with the supervisor, six years in, then dropping out"),
                    controls=p("2 周内和 3 个在读博士各聊 30 分钟，问他们昨天怎么过的\n这个月写完一页研究计划，发给 2 位导师", "Talk to 3 current PhD students within 2 weeks and ask how yesterday went\nWrite a one-page proposal this month and send it to 2 supervisors"),
                    reversibility=2, severity=4, likelihood=3, confidence="guess", marks=[4, 2, 5, 2],
                    commit=p("14 天内有 1 位导师愿意继续谈，写计划的时候常常忘了时间", "Within 14 days 1 supervisor wants to keep talking, and I lose track of time while writing"),
                    stop=p("14 天内写不完一页研究计划，或者写的时候只觉得煎熬", "I cannot finish a one-page proposal within 14 days, or writing it is only a grind"),
                ),
                dict(
                    name=p("进公司做研发", "Join a company in R&D"),
                    day=p("十点开站会，下午赶需求，七点下班。工资到账那天请朋友吃饭。周末不想碰电脑。", "Stand-up at ten, chasing a deadline all afternoon, out by seven. Dinner with friends on payday. I do not touch a computer at the weekend."),
                    worst=p("做的事和兴趣无关，想回学校又难了", "Work unrelated to what I like, and harder to return to study"),
                    controls=p("2 周内投 15 份简历\n找 2 个同方向的学长问真实的工作内容", "Send 15 applications within 2 weeks\nAsk 2 people in the field what the work is really like"),
                    reversibility=4, severity=2, likelihood=3, confidence="some", marks=[4, 5, 3, 3],
                    commit=p("3 周内拿到 3 个面试", "3 interviews within 3 weeks"),
                    stop=p("投了 40 份没有 1 个面试，就重做简历", "40 applications and not 1 interview means the résumé needs a rewrite"),
                ),
                dict(
                    name=p("一年研究助理", "A year as a research assistant"),
                    day=p("上午帮老师跑实验，下午做自己的小课题。六点走，晚上还有力气看书。月底算钱要小心。", "Running experiments for the lab in the morning, my own small project after lunch. Out at six with energy left to read. Careful with money at the end of the month."),
                    worst=p("收入低，一年后还是没决定", "Low pay, and still undecided a year later"),
                    controls=p("这周给 3 个实验室发邮件问有没有岗位", "Email 3 labs this week to ask about openings"),
                    reversibility=5, severity=2, likelihood=2, confidence="guess", marks=[4, 2, 4, 4],
                    commit=p("10 天内有 1 个实验室愿意让我先试做一周", "Within 10 days, 1 lab agrees to a one-week trial"),
                    stop=p("发出 10 封邮件，2 周内没有 1 个回复，就转去投简历", "10 emails and not 1 reply within 2 weeks means I switch to job applications"),
                    chance=50,
                ),
            ],
            decision=p("硕士还有半年毕业，我要不要接着读博？", "I finish my master's in six months. Should I go on to a PhD?"),
            today=p("睡到九点半，改论文，刷手机，晚上焦虑，一点多才睡。", "Up at half past nine, thesis edits, scrolling, worrying in the evening, asleep after one."),
            people=p("爸妈", "my parents"),
            good_time=p("去年夏天连着两周只做一个实验，吃饭都在想它", "Two weeks last summer on a single experiment, thinking about it over every meal"),
            limits=p("存款不低于 3 个月生活费", "Keep at least 3 months of living costs in savings"),
            sleep="ok", emotion="mixed", deadline="month", regret="not_trying",
            premortem=p("实验室只让我打杂，一年后还是不知道自己适不适合", "The lab only gave me chores, and a year on I still cannot tell if research suits me"),
        )
        gut, keeps, outcomes, after, changing = 0, ((1,), (), (0, 1)), ((5, 4, 4), (3, 4, 3), (1, 2, 3)), (4, 2, 5, 5), (0,)
        picks, outside, reversal, days = (0, 1, 2), (3, 7, 5), None, []
    else:
        doc = _build(
            lang,
            [(p("自己说了算", "Running my own day"), 4), (money, 4), (p("学到东西", "Learning"), 5), (people, 4)],
            [
                dict(
                    name=p("维持现状", "Keep things as they are"), status_quo=True,
                    day=p("开一天会，六点半下班，陪孩子写作业。睡前想起那个产品，又放下。", "Meetings all day, home at half past six, homework with my kid. The product crosses my mind before bed, and I let it go."),
                    worst=p("两年后还在原地", "Two years on, in the same place"),
                    reversibility=5, severity=2, likelihood=4, confidence="firsthand", marks=[1, 5, 2, 4],
                ),
                dict(
                    name=p("辞职全职做", "Quit and go full time"),
                    day=p("八点开始写代码，中午忘了吃饭。下午给三个用户打电话，两个没接。晚上算还剩几个月的钱。", "Coding from eight, lunch forgotten. Three calls to users, two unanswered. In the evening I count the months of money left."),
                    worst=p("一年花光存款，产品没人要", "Savings gone in a year and nobody wants it"),
                    controls=p("辞职前先找到 10 个愿意付费的人", "Find 10 people willing to pay before resigning"),
                    reversibility=2, severity=5, likelihood=3, confidence="guess", marks=[5, 1, 5, 2],
                ),
                dict(
                    name=p("在职每周做 10 小时", "Build it 10 hours a week beside the job"),
                    day=p("照常上班。孩子睡了以后写两小时，十一点停。周六上午去咖啡馆，中午回家做饭。", "Work as usual. Two hours of building once my kid is asleep, stopping at eleven. A café on Saturday morning, home to cook lunch."),
                    worst=p("太累，两边都做不好", "Too tired, and both suffer"),
                    controls=p("每周六上午固定 4 小时，工作日晚上 3 次各 2 小时\n14 天内上线一个能收款的页面", "4 hours every Saturday morning and 3 weekday evenings of 2 hours\nPut a page that takes payment online within 14 days"),
                    reversibility=5, severity=2, likelihood=3, confidence="some", marks=[4, 5, 4, 3],
                    commit=p("14 天内有 3 个陌生人付费", "3 strangers pay within 14 days"),
                    stop=p("连续 2 周做不到每周 6 小时，就先缩小范围", "Under 6 hours a week for 2 weeks in a row means cutting the scope"),
                ),
            ],
            decision=p("要不要辞职，全职做自己的产品？", "Should I quit my job and build my own product full time?"),
            today=p("开一天会，六点半下班，陪孩子写作业。睡前想起那个产品，又放下。", "Meetings all day, home at half past six, homework with my kid. The product crosses my mind before bed, and I let it go."),
            people=p("爱人和孩子", "my partner and our kid"),
            limits=p("存款不低于 6 个月生活费", "Keep at least 6 months of living costs in savings"),
            sleep="good", emotion="mixed", deadline="none", regret="not_trying",
            premortem=p("太累，连着几周没碰，慢慢就停了", "Too tired, skipped a few weeks, and it quietly died"),
        )
        doc["options"][1]["breaks"] = [doc["limits"]]
        gut, keeps, outcomes, after, changing = 1, ((1, 2), (), (0, 1)), ((2, 5, 4), (3, 2, 4), (3, 1, 3)), (5, 3, 4, 5), (1,)
        picks, outside, reversal, days = (1, 2, 2), (5, 3, 7), "stay", []

    ids = [o["id"] for o in doc["options"]]
    doc["gut"], doc["kind"] = ids[gut], "try"
    doc["keeps"] = {ids[n]: [ids[k] for k in ways] or [NONE] for n, ways in enumerate(keeps)}
    doc["outcomes"] = {f["id"]: dict(zip(ids, row)) for f, row in zip(doc["futures"], outcomes)}
    doc["weights_later"] = dict(zip((c["id"] for c in doc["criteria"]), after))
    doc["changes_me"] = [ids[n] for n in changing]
    doc["picks"] = dict(zip(("identity", "others", "friend"), (ids[n] for n in picks)))
    doc["sunk"], doc["reversal"] = NONE, reversal
    doc["days"] = _diary([(n, "" if path is None else ids[path], feel, note) for n, path, feel, note in days])
    for o, n in zip(doc["options"], outside):
        o["outside"] = n
    return doc
