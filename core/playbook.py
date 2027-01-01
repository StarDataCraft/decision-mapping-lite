"""Thinking cards, in the author's own voice. Each one is shown only when its situation applies."""
from __future__ import annotations

# when: the situations (see analysis.triggers) that call for the card, and why, in both languages.
CARDS = [
    {
        "id": "cool-down",
        "when": {"unsteady": ("你说最近睡眠或情绪不稳", "You said your sleep or mood is unsettled")},
        "title": ("先把系统降温", "Cool the system down first"),
        "text": (
            "睡眠差、冲突多、信息过载的时候，你以为自己在思考，其实更像在放大噪声。稳定是判断准确的前置条件。先把波动降下来，再让理性上场。",
            "When sleep is poor, conflict is high and there is too much coming in, thinking turns into amplifying noise. Steadiness comes before good judgement. Bring the swings down, then reason.",
        ),
    },
    {
        "id": "third-path",
        "when": {"stuck": ("现有的路径都不理想", "None of the current paths is good")},
        "title": ("别在坏选项里挑最不坏的", "Do not pick the least bad of a bad set"),
        "text": (
            "问自己：如果这几条路明天全被堵死，我会怎么办？那个答案往往就是还没写进来的第三条路。",
            "Ask yourself: if every one of these paths closed tomorrow, what would I do? That answer is often the path you have not written down yet.",
        ),
    },
    {
        "id": "stop-first",
        "when": {
            "hard_to_undo": ("要走的路径很难回头", "The path to act on is hard to undo"),
            "no_stop": ("你还没写止损信号", "You have not written a stop signal"),
        },
        "title": ("提前写止损", "Write the stop signal in advance"),
        "text": (
            "你是在做实验，不是在做信仰。不提前写止损，后面会被沉没成本锁死。这不是悲观，是给未来的自己留出口：把错误变小，把回头变容易。",
            "You are running an experiment, not taking a vow. Without a stop signal, sunk cost will lock you in later. This is not pessimism. It leaves your future self a way out.",
        ),
    },
    {
        "id": "fear-to-variables",
        "when": {"high_risk": ("要走的路径最坏结果不轻", "The path to act on has a heavy worst case")},
        "title": ("把最坏结果拆成变量", "Break the worst case into variables"),
        "text": (
            "你不需要一次性变勇敢，只需要把恐惧翻译成变量，然后对变量动手。把最坏结果拆成两三个原因，每个原因写一个能让它少发生一点的动作，48 小时内先做一个。",
            "You do not have to become brave all at once. Translate the fear into variables and work on those. Split the worst case into two or three causes, write one action that makes each less likely, and do one within 48 hours.",
        ),
    },
    {
        "id": "map-territory",
        "when": {
            "guessing": ("要走的路径，你对那种日子多半靠想象", "You are mostly imagining what the path to act on is like"),
            "close": ("几条路径分不出高下", "The paths are too close to call"),
        },
        "title": ("地图不是领土", "The map is not the territory"),
        "text": (
            "你脑中的推演和路径真实的反馈经常不一致。所以问题不是选哪条，而是做什么动作能让真实反馈早点出现。没有反馈的自洽，只是更精致的拖延。",
            "What you imagine about a path and what it is really like often differ. So the question is not which to choose, but what would bring real feedback sooner. Reasoning that never meets feedback is a refined form of delay.",
        ),
    },
    {
        "id": "two-interviews",
        "when": {"guessing": ("要走的路径，你对那种日子多半靠想象", "You are mostly imagining what the path to act on is like")},
        "title": ("两次信息访谈", "Two short interviews"),
        "text": (
            "找 2 个已经走在这条路上的人，各聊 20 到 30 分钟。只问四件事：真实的门槛、常见的失败方式、最快的证明方法、他们后悔什么。聊完回来再比一次。",
            "Find two people already on this path and talk for 20 to 30 minutes each. Ask four things: the real bar, how people usually fail, the fastest way to prove yourself, and what they regret. Then come back and compare again.",
        ),
    },
    {
        "id": "externalize",
        "when": {"no_lever": ("要走的路径还没写任何可控动作", "The path to act on has no action you control yet")},
        "title": ("把决策搬到纸面上", "Get the decision out of your head"),
        "text": (
            "写三个清单，各三条就够：我能控制的抓手，我最怕的变量，我认可的证据门槛。外化不是记录癖，是减少认知幻觉。",
            "Write three short lists, three lines each: what I can control, what I fear most, and what evidence would convince me. Writing it down is how you catch your own illusions.",
        ),
    },
    {
        "id": "small-output",
        "when": {"close": ("几条路径分不出高下", "The paths are too close to call")},
        "title": ("5 小时可展示输出", "Something to show in five hours"),
        "text": (
            "挑一个 5 小时以内能做完、能拿给别人看的东西。它不用完美，作用是让下一步更清晰。如果连 5 小时都拿不出来，要先处理的是时间结构，而不是路径选择。",
            "Pick something you can finish within five hours and show to someone. It does not need to be perfect. It needs to make the next step clearer. If you cannot find five hours, fix your time before you choose a path.",
        ),
    },
    {
        "id": "optionality",
        "when": {"fear_of_missing": ("你更怕的是没去试", "You fear not trying more")},
        "title": ("你在经营的是选择权", "You are managing your options"),
        "text": (
            "你真正怕的通常不是选错，而是窗口变窄、路径锁定、未来的选项变少。那么划算的做法不是一次性押注，而是用小步试探让选择权变多。",
            "What you fear is usually not choosing wrong but the window narrowing and your future options shrinking. So the good move is not one big bet. It is small tests that open more doors.",
        ),
    },
    {
        "id": "antifragile",
        "when": {"fear_of_failing": ("你更怕的是试了却失败", "You fear trying and failing more")},
        "title": ("波动是输入，不是人格失败", "Setbacks are input, not a verdict on you"),
        "text": (
            "你不需要消灭不确定性，只需要把它变成可控的输入。把试探做小，失败的代价就小，而每次失败都会告诉你一件原来不知道的事。",
            "You do not need to remove uncertainty, only to turn it into input you can handle. Keep the test small and failure stays cheap, while each failure tells you something you did not know.",
        ),
    },
    {
        "id": "act-in-fear",
        "when": {"always": ("适合所有决定", "Useful for any decision")},
        "title": ("在恐惧里仍能行动", "Act while still afraid"),
        "text": (
            "不需要等有信心才行动，信心常常是行动的副产品。现在只做一个 30 分钟以内的最小动作。",
            "You do not have to wait for confidence. It is often a by-product of acting. Do one thing now that takes less than 30 minutes.",
        ),
    },
    {
        "id": "closed-loop",
        "when": {"always": ("适合所有决定", "Useful for any decision")},
        "title": ("把想清楚换成做出证据", "Trade thinking it through for evidence"),
        "text": (
            "你要的不是更完整的解释，而是更早的反馈。给试探定一个总投入上限，再定一个必须产出的东西。",
            "You do not need a fuller explanation. You need earlier feedback. Cap the total effort for the test, and name the one thing it must produce.",
        ),
    },
]


def pick(active: list[str], lang: str, n: int = 3) -> list[dict]:
    """Cards for the active situations, in order of urgency, one per situation before any repeats."""
    i = 0 if lang == "zh" else 1
    chosen: list[dict] = []
    for _ in range(2):
        for trig in active:
            card = next((c for c in CARDS if trig in c["when"] and c["id"] not in {x["id"] for x in chosen}), None)
            if card and len(chosen) < n:
                chosen.append(
                    {"id": card["id"], "title": card["title"][i], "text": card["text"][i], "why": card["when"][trig][i]}
                )
    return chosen
