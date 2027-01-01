"""Words for the panel, and an honest list of which ideas are in the app and which are not."""
from __future__ import annotations

from core.analysis import Result
from core.panel import Panel, Seat

CAMPS = {
    "reason": ("算清楚", "Work it out"),
    "bounded": ("够好就行", "Good enough"),
    "safety": ("先别出局", "Stay in the game"),
    "explore": ("边走边看", "Find out by going"),
    "values": ("你是谁", "Who you are"),
}

# key: (name, who)
SEATS = {
    "utility": (("多属性效用", "Multi-attribute utility"), ("伯努利、冯·诺依曼、基尼与莱法", "Bernoulli, von Neumann, Keeney and Raiffa")),
    "bayes": (("贝叶斯决策", "Bayesian decision"), ("拉姆齐、萨维奇", "Ramsey, Savage")),
    "franklin": (("道德代数", "Moral algebra"), ("富兰克林、道斯", "Franklin, Dawes")),
    "outrank": (("级别优先", "Outranking"), ("法国学派，罗伊", "The French school, Roy")),
    "simon": (("满意即可", "Satisficing"), ("西蒙", "Simon")),
    "takebest": (("只看最重要的一条", "Take the best"), ("吉仁泽", "Gigerenzer")),
    "klein": (("专家直觉", "Trained intuition"), ("克莱因、卡尼曼", "Klein, Kahneman")),
    "wald": (("补短板", "Maximin"), ("瓦尔德、罗尔斯", "Wald, Rawls")),
    "savage": (("最小后悔", "Minimax regret"), ("萨维奇", "Savage")),
    "kelly": (("先为不可胜", "Avoid ruin first"), ("孙子、凯利、遍历性经济学", "Sun Tzu, Kelly, ergodicity economics")),
    "options": (("实物期权", "Real options"), ("迪克西特、平狄克", "Dixit and Pindyck")),
    "friston": (("探索与主动推断", "Exploration and active inference"), ("弗里斯顿", "Friston")),
    "taleb": (("反脆弱", "Antifragility"), ("塔勒布", "Taleb")),
    "later": (("未来的自己", "Your later self"), ("帕菲特、保罗", "Parfit, L. A. Paul")),
    "identity": (("成为谁", "Who you become"), ("亚里士多德、张美露", "Aristotle, Ruth Chang")),
    "others": (("关系与关怀", "Care and relationships"), ("孔子、吉利根", "Confucius, Gilligan")),
    "friend": (("旁观者清", "Advice to a friend"), ("格罗斯曼、克罗斯", "Grossmann and Kross")),
}

WHY = {
    "utility": ("每条标准乘上权重，总分最高", "Highest total once each criterion is weighted"),
    "bayes": ("把不确定也算进去，它是最好的那条的机会最大", "With doubt counted in, it is most likely to be the best"),
    "franklin": ("不管权重，优缺点一比一地抵消，它剩得最多", "Ignore weights, cancel pros against cons, and it has most left"),
    "outrank": ("两两对决，它在更重要的标准上赢得更多", "In head-to-head contests it wins on more of what matters"),
    "simon": ("按你写下的顺序，第一条每项都不低于 3 分的路", "In the order you wrote them, the first with nothing below 3"),
    "simon_none": ("没有一条每项都够 3 分。要么找新路，要么降低要求", "None scores 3 or more on everything. Look further or ask for less"),
    "takebest": ("分出胜负的是「{x}」，后面的不用看", "“{x}” settles it, and the rest can be ignored"),
    "tie": ("每条标准都打平，分不出来", "Level on every criterion"),
    "klein": ("你对它有亲身经验，这时的直觉值得信", "You have first-hand experience of it, so your gut is worth trusting"),
    "klein_no": ("你的直觉还没经过足够的亲身反馈，先不算数", "Your gut has not had enough first-hand feedback here to count"),
    "wald": ("最弱的一项，比别人最弱的一项强", "Its weakest point is stronger than the others' weakest"),
    "savage": ("不管来的是哪种未来，它都最不容易让你后悔", "Whichever future comes, it leaves the least to regret"),
    "kelly": ("先排除输一次就回不来的路，剩下的里它最好", "Rule out paths you could not come back from, and it is the best left"),
    "kelly_none": ("每条路最坏都可能回不来。先把赌注变小", "Every path could go beyond recovery. Shrink the stakes first"),
    "options": ("算上退路，它最值得当第一步", "Counting the ways out, it is the best first step"),
    "friston": ("分数不低，又最能让你学到不知道的事", "Good enough on score, and you would learn the most"),
    "taleb": ("最坏承受得起，最好还有惊喜", "The worst is bearable and the best could surprise you"),
    "taleb_none": ("没有哪条路的最坏结果足够轻", "No path has a light enough worst case"),
    "later": ("按十年后你的标准，它最好", "Best by the standards of you in ten years"),
    "identity": ("你说它最像你想成为的人会走的", "You said the person you want to be would take it"),
    "others": ("你说受影响最大的人希望你走它", "You said those most affected would want it"),
    "friend": ("换成朋友，你会劝他走它", "It is what you would tell a friend to do"),
    "no_answer": ("等你回答", "Waiting for your answer"),
    "crossed": ("你选的那条碰到了底线", "The path you picked crosses a limit"),
    "todo_route": ("做完「先后顺序」才能投", "Votes once the sequence test is done"),
    "todo_futures": ("做完「生活出意外时」才能投", "Votes once the “if life shifts” test is done"),
    "todo_selves": ("做完「十年后的你」才能投", "Votes once the ten-years test is done"),
}

KINDS = {
    "clear": (
        ("清楚的问题", "A clear problem"),
        ("答案已经很明显。适合直接做，不适合再开会。", "The answer is plain. Act on it rather than discuss it further."),
    ),
    "complicated": (
        ("复杂但有解的问题", "A complicated problem"),
        ("答案存在，只是你还不知道。适合找懂的人问，把关键的一两格查清楚。", "There is an answer you do not have yet. Ask people who know and pin down the one or two scores that matter."),
    ),
    "complex": (
        ("走了才知道的问题", "A complex problem"),
        ("问不出答案，因为答案要走起来才会出现。适合做小实验，不适合继续分析。", "Nobody can tell you the answer, because it only appears once you move. Run small experiments rather than analyse."),
    ),
    "chaotic": (
        ("正在着火的问题", "A problem on fire"),
        ("状态不稳，时间又紧。先止住最急的那一件，再来谈选择。", "You are unsettled and short of time. Deal with the most urgent thing first, then come back to the choice."),
    ),
}

BIASES = {
    "loss": (
        ("损失厌恶", "Loss aversion"),
        (
            "你可能会被「{felt}」吸引，因为它让你失去的最少。但按你自己的标准，「{lead}」更好。问自己：我是在选它，还是在躲开损失？",
            "“{felt}” may pull at you because it asks you to give up least. By your own standards “{lead}” is better. Are you choosing, or avoiding a loss?",
        ),
    ),
    "sunk": (
        ("沉没成本", "Sunk cost"),
        (
            "你说放不下「{name}」，主要是因为已经投入了很多。投入过的不会因为继续走就回来。假装今天才第一次听说它，改天再问一遍。",
            "You said you hold on to “{name}” mostly for what has gone into it. Going on does not bring that back. Pretend you first heard of it today and score it again.",
        ),
    ),
    "quo_gut": (
        ("现状偏差", "Status quo bias"),
        (
            "你的直觉想留在「{name}」，可如果已经过上另一种生活，你并不会换回来。留住你的可能是习惯，不是它更好。",
            "Your gut wants to stay with “{name}”, yet if you already lived the alternative you would not switch back. Habit may be holding you rather than merit.",
        ),
    ),
    "quo_lead": (
        ("现状偏差", "Status quo bias"),
        (
            "「{name}」分数领先，可如果已经过上另一种生活，你并不会换回来。回去看看，是不是把熟悉的东西看得太好了。",
            "“{name}” leads on score, yet if you already lived the alternative you would not switch back. Check whether you scored the familiar too high.",
        ),
    ),
    "outside": (
        ("内部视角", "The inside view"),
        (
            "你估计情况相似的 10 个人里，走「{name}」的只有 {n} 个觉得值。你凭什么是例外？写得出具体理由，就继续；写不出，就把分数调低。",
            "You reckon only {n} in 10 people like you were glad they took “{name}”. Why would you be the exception? If you can name a concrete reason, go on. If not, lower its scores.",
        ),
    ),
}

QUESTIONS = {
    "identity": ("哪条路，最像你想成为的那个人会走的？", "Which path would the person you want to become take?"),
    "others": ("受这个决定影响最大的人，会希望你走哪条？", "Which would the people most affected by this want for you?"),
    "friend": ("如果是最好的朋友处在你的位置，你会劝他走哪条？", "If your best friend were in your place, which would you tell them to take?"),
}


def _i(lang: str) -> int:
    return 0 if lang == "zh" else 1


def seat(s: Seat, lang: str) -> tuple[str, str, str]:
    """(school, who, reason)"""
    i = _i(lang)
    (name, who) = SEATS[s.key]
    return name[i], who[i], WHY[s.why][i].format(x=s.extra)


def headline(p: Panel, lang: str) -> str:
    i = _i(lang)
    total = sum(p.votes.values())
    n = p.votes[p.winner.id]
    doubled = total != p.cast
    count = (
        (f"{p.cast} 个流派投了票" + (f"，加权后共 {total} 票" if doubled else "") + f"，{n} 票给「{p.winner.name}」。"),
        (f"{p.cast} schools voted" + (f", {total} votes once weighted" if doubled else "") + f". {n} went to “{p.winner.name}”. "),
    )[i]
    return count + split(p, lang)


def split(p: Panel, lang: str) -> str:
    """Where the schools part ways, which is often what the decision is really about."""
    i = _i(lang)
    total = sum(p.votes.values())
    if p.votes[p.winner.id] >= 0.75 * total:
        return ("不管信哪一派，大多指向同一条。", "Whichever school you trust, most point the same way.")[i]
    safe, bold = p.camps["safety"], p.camps["explore"]
    if safe and bold and safe.id != bold.id:
        return (
            f"求稳的选「{safe.name}」，想探索的选「{bold.name}」。你真正在选的，也许不是哪条路，而是这一次要稳还是要闯。",
            f"Those who play safe pick “{safe.name}”. Those who explore pick “{bold.name}”. What you are really choosing may be not a path, but whether to play safe this time.",
        )[i]
    head, heart = p.camps["reason"], p.camps["values"]
    if head and heart and head.id != heart.id:
        return (
            f"算账的选「{head.name}」，看重你是谁的选「{heart.name}」。通常是有一样你很在意的东西，还没写进标准里。",
            f"The ones who calculate pick “{head.name}”. The ones who ask who you are pick “{heart.name}”. Usually something you care about is missing from your criteria.",
        )[i]
    return ("流派之间分歧不小，说明结论很看你相信哪一种想法。", "The schools disagree, so the conclusion depends on which way of thinking you trust.")[i]


def versus(r: Result, p: Panel, lang: str) -> str:
    """How the majority squares with the verdict, when the two name different paths."""
    i = _i(lang)
    if r.target is None or r.target.id == p.winner.id or r.verdict in ("weak", "steady"):
        return ""
    if r.verdict == "route":
        return (
            f"这和「先走{r.target.name}」不矛盾：多数流派比的是哪条最好，不看先后。先走它，再决定要不要转去别的路。",
            f"This does not contradict starting with “{r.target.name}”. Most schools ask which path is best, not which comes first. Start there, then decide whether to move.",
        )[i]
    return (
        f"多数流派选的和上面的结论不同。动手走「{r.target.name}」之前，先弄清楚你不同意它们的哪一点。",
        f"The majority differs from the verdict. Before you act on “{r.target.name}”, work out where you disagree with them.",
    )[i]


# What is in the app, by family: (idea, where it lives)
LIBRARY = [
    (
        ("怎么理清问题", "Framing the problem"),
        [
            (("决策分析，霍华德与莱法", "Decision analysis, Howard and Raiffa"), ("整个流程：路径、标准、不确定性分开写", "The whole flow: paths, criteria and doubt kept apart")),
            (("价值先行，基尼", "Value-focused thinking, Keeney"), ("先写标准，再打分", "Criteria come before scores")),
            (("Cynefin，斯诺登", "Cynefin, Snowden"), ("换个角度：判断这是哪一类问题", "Other angles: what kind of problem this is")),
            (("中介评估，卡尼曼、洛瓦洛、西博尼", "Mediating assessments, Kahneman, Lovallo and Sibony"), ("一次只比一条标准；直觉先记下来，最后才对照", "One criterion at a time, with gut feeling noted first and compared last")),
        ],
    ),
    (
        ("怎么面对不确定", "Facing uncertainty"),
        [
            (("信息价值，霍华德", "Value of information, Howard"), ("结果页：还值得再想吗", "Result: is it worth thinking more")),
            (("资源理性，利德与格里菲思", "Resource rationality, Lieder and Griffiths"), ("同上：思考本身也有成本", "The same: thinking has a cost")),
            (("深度不确定性与适应性路径", "Deep uncertainty and adaptive pathways"), ("万一想错了：先后顺序、生活出意外时", "What if I am wrong: sequence, and if life shifts")),
            (("敏感度分析", "Sensitivity analysis"), ("结果页：改哪个权重会翻盘", "Result: which weight would flip it")),
        ],
    ),
    (
        ("怎么防住自己", "Guarding against yourself"),
        [
            (("前景理论，卡尼曼与特沃斯基", "Prospect theory, Kahneman and Tversky"), ("偏差检查：损失厌恶", "Bias check: loss aversion")),
            (("反转测试，博斯特罗姆与奥德", "Reversal test, Bostrom and Ord"), ("偏差检查：现状偏差", "Bias check: status quo")),
            (("沉没成本，阿克斯", "Sunk cost, Arkes"), ("偏差检查", "Bias check")),
            (("外部视角，卡尼曼与洛瓦洛", "The outside view, Kahneman and Lovallo"), ("偏差检查：10 个人里几个觉得值", "Bias check: how many in ten were glad")),
            (("事前验尸，克莱因", "Premortem, Klein"), ("「试一试」那步，并写进计划", "Trial step, and carried into the plan")),
            (("噪声，卡尼曼、西博尼、桑斯坦", "Noise, Kahneman, Sibony and Sunstein"), ("万一想错了：改天再问一遍", "What if I am wrong: ask again")),
        ],
    ),
    (
        ("怎么行动和学习", "Acting and learning"),
        [
            (("执行意图，戈尔维策", "Implementation intentions, Gollwitzer"), ("提前写好继续和停下的信号", "Signals to continue and stop, written in advance")),
            (("OODA 循环，博伊德", "The OODA loop, Boyd"), ("小步试，按日期回来看", "Small trials with dates to look again")),
            (("超级预测，泰特洛克", "Superforecasting, Tetlock"), ("回头看：你的预测准不准", "Looking back: how good your forecasts are")),
            (("决策质量与结果分开，杜克", "Decisions apart from outcomes, Duke"), ("回头看：把过程和结果分开看", "Looking back: process and outcome kept apart")),
            (("道德议会，纽伯里与奥德", "The moral parliament, Newberry and Ord"), ("换个角度：不确定该信谁时，让它们投票", "Other angles: when unsure which theory to trust, let them vote")),
        ],
    ),
]

LEFT_OUT = [
    (("博弈论与谈判", "Game theory and negotiation"), ("需要知道对方的选择和收益。这里只有你一个人在填。谈薪、分手、合伙这类决定，请另外想对方会怎么应对。", "It needs the other side's options and payoffs, and only you are filling this in. For pay talks, break-ups or partnerships, think separately about how they will respond.")),
    (("最优停止，37% 法则", "Optimal stopping, the 37% rule"), ("适合机会一个接一个来、错过就没有的情况，比如看房。这里的路径是同时摆在面前的。", "It suits chances that come one at a time and vanish, like flat-hunting. Here the paths are all in front of you.")),
    (("量子认知", "Quantum cognition"), ("它解释提问顺序为什么会改变答案，目前还给不出怎么选的建议。第二遍打分时倒过来问，算是用到了一点。", "It explains why the order of questions changes answers but does not yet say how to choose. Asking in reverse order in the second round borrows a little of it.")),
    (("因果与证据决策论之争", "Causal versus evidential decision theory"), ("两边只在很特殊的思想实验里才给出不同答案。", "They part ways only in very unusual thought experiments.")),
    (("群体决策与社会选择", "Group decision and social choice"), ("一起做决定需要每个人分别打分，现在还只支持一个人。", "Deciding together needs separate scores from each person, and the app handles one person for now.")),
    (("占卜类方法", "Divination"), ("没有可靠证据说明它能预测结果。想借偶然看清自己的心意，抛硬币就够了。", "There is no reliable evidence that it predicts outcomes. If you want chance to show you what you feel, the coin will do.")),
]
