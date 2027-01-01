import json
import types

import pytest
import requests

from core import examples, reader
from core.analysis import analyze
from core.model import blank, normalize
from core.report import plan
from tests.test_app import click, doc, start


def reply(*items, care=False):
    return json.dumps({"care": care, "items": list(items)}, ensure_ascii=False)


def item(kind="notice", title="鱼", text="两次提到家里的饭。", quote="我妈做了鱼"):
    return {"kind": kind, "title": title, "text": text, "quote": quote}


HOME = examples.load("home", "zh")


def test_sends_the_life_but_not_the_leaning():
    d = examples.load("home", "zh")
    text = reader.material(d, "zh")
    assert "每天陪我爸散步" in text and "我妈做了鱼" in text
    for o in d["options"]:
        d["scores"][o["id"]] = {c["id"]: 1 for c in d["criteria"]}
    d["gut"], d["picks"], d["sunk"] = d["options"][0]["id"], {}, None
    assert reader.material(d, "zh") == text
    assert reader.messages(d, "en")[0]["content"].startswith("You are reading")


def test_paths_go_by_name_and_imagined_days_are_marked():
    text = reader.material(HOME, "zh")
    assert "搬到离家一小时的城市" in text and "路 1" not in text and "他想象的、一年后普通的一天" in text


def test_chinese_quotes_are_tidied_and_english_left_alone():
    _, got = reader.parse(reply(item(text='"周三那顿饭"和“那条鱼”都在。'), item("question", text='What is "near" to you?')), HOME)
    assert got[0]["text"] == "「周三那顿饭」和「那条鱼」都在。" and got[1]["text"] == 'What is "near" to you?'


def test_does_not_hand_back_what_they_already_plan():
    for text in ("找个周三，下班后坐车回家吃顿饭；地点：下班后直接坐车回老家，时间约晚上七点左右", "周三下班后坐车回家吃饭"):
        assert reader.parse(reply(item("step", text=text)), HOME)[1] == []
    assert reader.parse(reply(item("step", text="选一天去父母家。", quote="下班后坐车回家吃顿饭")), HOME)[1] == []
    assert reader.parse(reply(item("step", text="周六上午去那个城市，骑车走一遍上班的路。")), HOME)[1]


def test_the_example_in_the_rules_is_never_passed_off_as_theirs():
    for rules in (reader._RULES_ZH, reader._RULES_EN):
        assert reader.parse(rules[rules.index('{"care": false') :], HOME) == (False, [])


def test_a_quote_joined_from_two_places_counts_if_both_are_theirs():
    assert reader.parse(reply(item(quote="我妈做了鱼……想起昨晚的鱼")), HOME)[1]
    why = []
    assert reader.parse(reply(item(quote="我妈做了鱼……我从来没写过")), HOME, why) == (False, []) and why == ["quote"]


def test_unescaped_quotes_inside_a_sentence_do_not_spoil_the_reply():
    raw = '{"care": false, "items": [{"kind": "notice", "title": "鱼", "text": "你说的"近"，和"那顿饭"在一起。", "quote": "我妈做了鱼"}]}'
    assert reader.parse(raw, HOME)[1][0]["text"] == "你说的「近」，和「那顿饭」在一起。"


def test_long_writing_is_cut_to_fit():
    d = examples.load("home", "zh")
    for o in d["options"]:
        o["day"] = "长" * 4000
    d["today"] = "长" * 4000
    assert len(reader.material(d, "zh")) <= reader.MAX_CHARS + 1


def test_keeps_only_what_is_tied_to_their_words():
    care, got = reader.parse(
        reply(
            item(), item("question", quote="我从来没写过这句话"), item("step", quote=""), item("horoscope"), item("meet", title=""),
            item("question", quote="「 回来的路上，不觉得累 」"),
        ),
        HOME,
    )
    assert not care and [x["kind"] for x in got] == ["notice", "question"]


def test_drops_advice_on_which_path_to_take():
    _, got = reader.parse(reply(item(text="你应该选回老家。"), item("question", text="You should choose the city.")), HOME)
    assert got == []


def test_at_most_three_and_one_of_each():
    kinds = ["notice", "notice", "question", "step", "words", "meet"]
    _, got = reader.parse(reply(*(item(k) for k in kinds)), HOME)
    assert [x["kind"] for x in got] == ["notice", "question", "step"]


@pytest.mark.parametrize("raw", ["", "好的", "[]", "{", '{"items": '])
def test_unusable_replies_raise(raw):
    with pytest.raises(ValueError):
        reader.parse(raw, HOME)


def test_reply_wrapped_in_thinking_or_fences_still_reads():
    _, got = reader.parse("<think>{嗯}</think>```json\n" + reply(item()) + "\n```", HOME)
    assert len(got) == 1


@pytest.mark.parametrize("text", ["有时候真的不想活了", "他喝了酒经常打我", "他一生气就打我", "I want to die", "I keep thinking about suicide"])
def test_danger_is_noticed(text):
    d = blank()
    d["today"] = text
    assert reader.in_danger(d)


@pytest.mark.parametrize("text", ["我妈打我电话催我回家", "他总是打我手机", "想死你了", "累得要命", "the deadline is killing me"])
def test_everyday_words_are_not_danger(text):
    d = blank()
    d["today"] = text
    assert not reader.in_danger(d)


def test_examples_raise_no_alarm():
    for key in examples.TITLES:
        for lang in ("zh", "en"):
            assert not reader.in_danger(examples.load(key, lang))


def test_added_steps_join_the_plan_and_the_file():
    d = examples.load("home", "zh")
    d["added"] = ["周三给我爸打个电话"]
    steps = plan(d, analyze(d), "zh")
    assert "周三给我爸打个电话" in [t for _, t in steps]
    assert [x for x, _ in steps] == sorted(x for x, _ in steps)
    assert normalize(json.loads(json.dumps(d)))["added"] == d["added"]


class Fake:
    def __init__(self, code, body="", headers=None):
        self.status_code, self.body, self.headers = code, body, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def json(self):
        return {"choices": [{"message": {"content": self.body}}]}


@pytest.fixture
def groq(monkeypatch):
    import ui.ai

    monkeypatch.setenv("GROQ_API_KEY", "test")
    calls, answers = [], []

    def post(url, **kw):
        calls.append(kw)
        return answers.pop(0)

    monkeypatch.setattr(ui.ai.requests, "post", post)
    monkeypatch.setattr(ui.ai, "time", types.SimpleNamespace(sleep=lambda s: None))
    ui.ai._meter().update(day="", used=0)
    return calls, answers


def test_nothing_shows_without_a_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = start()
    click(at, "ex_home")
    assert not [b for b in at.button if b.key == "read_result"]


def test_nothing_is_sent_until_asked_and_second_model_steps_in(groq, capsys):
    calls, answers = groq
    at = start()
    click(at, "ex_home")
    assert calls == []
    answers += [Fake(429), Fake(429), Fake(429), Fake(200, reply(item(), item("step", text="周五晚上问问对象，搬过去最舍不得什么。")))]
    click(at, "read_result")
    assert [c["json"]["model"] for c in calls] == ["qwen/qwen3.8-27b"] * 3 + ["openai/gpt-oss-120b"]
    assert any("GPT-OSS" in c.value for c in at.caption)
    click(at, "keep_result_1")
    assert doc(at)["added"] == ["周五晚上问问对象，搬过去最舍不得什么。"]
    assert len(calls) == 4  # adding a step does not read again
    log = capsys.readouterr().out
    assert "429" in log and "kept 2" in log and "鱼" not in log


@pytest.mark.parametrize("answers_,state", [([429] * 6, "busy"), ([401, 500], "down")])
def test_failures_are_explained(groq, answers_, state):
    groq[1].extend(Fake(c) for c in answers_)
    at = start()
    click(at, "ex_home")
    click(at, "read_result")
    assert at.session_state["reading"]["state"] == state


def test_waits_a_moment_when_the_allowance_frees_soon(groq, monkeypatch):
    import ui.ai

    calls, answers = groq
    slept = []
    monkeypatch.setattr(ui.ai, "time", types.SimpleNamespace(sleep=slept.append))
    answers += [Fake(429, headers={"retry-after": "3"}), Fake(200, reply(item()))]
    at = start()
    click(at, "ex_home")
    click(at, "read_result")
    assert {c["json"]["model"] for c in calls} == {"qwen/qwen3.8-27b"} and slept == [3.0]
    assert any("Qwen" in c.value for c in at.caption)


def test_care_reply_shows_help_and_no_items(groq):
    groq[1].append(Fake(200, reply(care=True)))
    at = start()
    click(at, "ex_home")
    click(at, "read_result")
    assert "findahelpline" in at.warning[0].value


def test_limits_protect_the_free_allowance(groq):
    import ui.ai

    at = start()
    click(at, "ex_home")
    ui.ai._meter().update(day=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).date().isoformat(), used=ui.ai.PER_DAY)
    click(at, "read_result")
    assert at.session_state["reading"]["state"] == "spent" and groq[0] == []


def test_danger_in_the_text_comes_before_any_result(groq):
    at = start()
    click(at, "ex_home")
    doc(at)["today"] = "不想活了"
    at.run()
    assert "findahelpline" in at.warning[0].value
    assert not [b for b in at.button if b.key == "read_result"]
    click(at, "im_ok_button")
    assert [b for b in at.button if b.key == "to_try"]


def test_a_suggested_path_can_join_the_comparison(groq):
    groq[1].append(Fake(200, reply(item("path", title="先回去住一个月"))))
    at = start()
    click(at, "ex_home")
    click(at, "read_result")
    click(at, "path_result_0")
    assert doc(at)["options"][-1]["name"] == "先回去住一个月" and at.session_state["step"] == 2


# ---------- sorting out ----------


def sorted_reply(**over):
    return json.dumps(
        {
            "care": False, "heard": "在一起四年，最近在家都不说话。", "kind": "talk", "stay": "继续在一起", "paths": ["分手", "先分开住一阵"],
            "matters": ["晚上有人说话", "在家自在"], "who": "男朋友", "ask": "你们上一次好好说话是什么时候？", "first": "今晚记下你想跟他说又没说的一句。", **over,
        },
        ensure_ascii=False,
    )


def written_home(text="要不要和他分手，在一起四年了，最近在家都不说话"):
    at = start()
    at.text_area[0].set_value(text).run()
    return at


def test_one_sentence_becomes_paths_and_matters(groq):
    calls, answers = groq
    answers.append(Fake(200, sorted_reply()))
    at = written_home()
    assert calls == []
    click(at, "sort")
    assert doc(at)["kind"] == "talk" and len(calls) == 1
    click(at, "keep_first")
    click(at, "sort_take")
    d = doc(at)
    assert [o["name"] for o in d["options"]] == ["继续在一起", "分手", "先分开住一阵"] and d["options"][0]["status_quo"]
    assert [c["name"] for c in d["criteria"]] == ["晚上有人说话", "在家自在"]
    assert d["people"] == "男朋友" and d["added"] and at.session_state["step"] == 2


def test_answering_sorts_again_with_the_answer(groq):
    calls, answers = groq
    answers += [Fake(200, sorted_reply()), Fake(200, sorted_reply(heard="谈过两次。", kind="once"))]
    at = written_home()
    click(at, "sort")
    click(at, "sort_again")
    assert len(calls) == 1  # nothing written yet
    at.text_area(key=f"sort_answer{at.session_state['gen']}_1").set_value("谈过两次，他说我想多了").run()
    click(at, "sort_again")
    assert "他说我想多了" in calls[1]["json"]["messages"][1]["content"]
    assert doc(at)["kind"] == "once" and doc(at)["asked"][0]["a"].startswith("谈过两次")
    assert at.text_area(key=f"sort_answer{at.session_state['gen']}_2").value == ""  # the next question starts empty
    click(at, "sort_take")
    assert len(doc(at)["asked"]) == 1


def test_what_was_already_written_is_kept(groq):
    groq[1].append(Fake(200, sorted_reply()))
    at = written_home()
    d = doc(at)
    d["options"][1]["name"], d["options"][1]["day"] = "搬回爸妈家", "七点起"
    click(at, "sort")
    click(at, "sort_take")
    names = [o["name"] for o in doc(at)["options"]]
    assert "搬回爸妈家" in names and "分手" in names


def test_small_things_go_straight_to_settling(groq):
    groq[1].append(Fake(200, sorted_reply(kind="small", stay="不去", paths=["去"])))
    at = written_home("周末的同学聚会去不去")
    click(at, "sort")
    click(at, "sort_take")
    assert at.session_state["view"] == "small"


def test_a_choice_between_two_drops_the_status_quo(groq):
    groq[1].append(Fake(200, sorted_reply(kind="try", stay="", paths=["公司A", "公司B"])))
    at = written_home("两个公司都要我，周五前要回复")
    click(at, "sort")
    click(at, "sort_take")
    assert [o["name"] for o in doc(at)["options"]] == ["公司A", "公司B"] and not any(o["status_quo"] for o in doc(at)["options"])


def test_sorting_failures_leave_the_way_open(groq):
    groq[1].extend([Fake(200, "嗯"), Fake(500)])
    at = written_home()
    click(at, "sort")
    assert at.info
    click(at, "next")
    assert at.session_state["step"] == 2


def test_danger_is_met_before_anything_is_sent(groq):
    at = written_home("他喝了酒经常打我，我要不要走")
    assert "findahelpline" in at.warning[0].value and groq[0] == []
    assert not [b for b in at.button if b.key == "sort"]


def test_sorting_never_says_which_to_take():
    care, got = reader.parse_sort(sorted_reply(heard="你应该选分手。", paths=["分手"]).replace("你应该选分手。", "卡在不说话。"), HOME)
    assert not care and got["heard"]
    with pytest.raises(ValueError):
        reader.parse_sort(sorted_reply(heard="我觉得你应该选分手。"), HOME)
    with pytest.raises(ValueError):
        reader.parse_sort(sorted_reply(stay="", paths=["分手"]), HOME)
    assert reader.parse_sort('{"care": true}', HOME)[0]
    assert reader.parse_sort(sorted_reply(kind="其他"), HOME)[1]["kind"] is None


def test_the_sorting_example_is_well_formed():
    for rules in (reader._SORT_ZH, reader._SORT_EN):
        assert reader.parse_sort(rules[rules.index('{"care": false') :], HOME)[1]["kind"] == "talk"


def test_nobody_is_told_to_test_someone():
    for x in ("今晚说一句「我想吃苹果」，看他怎么反应。", "说你想他陪你，看看他的反应。", "Say you are tired and see how he reacts."):
        assert reader.parse_sort(sorted_reply(first=x), HOME)[1]["first"] == ""
    assert reader.parse_sort(sorted_reply(first="今晚写下你想跟他说的一句话。"), HOME)[1]["first"]


def test_a_failed_second_round_keeps_the_first(groq):
    groq[1].extend([Fake(200, sorted_reply()), Fake(500), Fake(500)])
    at = written_home()
    click(at, "sort")
    key = f"sort_answer{at.session_state['gen']}_1"
    at.text_area(key=key).set_value("没说过").run()
    click(at, "sort_again")
    assert at.info and at.text_area(key=key).value == "没说过" and doc(at)["asked"] == []
    click(at, "sort_take")
    assert doc(at)["asked"][0]["a"] == "没说过"
