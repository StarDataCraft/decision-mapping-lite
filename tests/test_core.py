import json
from datetime import date

import pytest

from core import examples, playbook
from core.analysis import all_alike, analyze, missing, signal_gaps, triggers
from core.model import NONE, blank, mark, new_criterion, new_option, normalize
from core.report import suggest_signals, blocks, brief, calibration, change_lines, gut_note, tried_line, plan, stress, to_html, to_ics, to_markdown, verdict, worth_thinking


def make(marks, weights=(3, 3), **per_option):
    """Build a document from a table of marks; per_option lists override option fields."""
    doc = blank()
    doc.update(decision="测试", sleep="good", emotion="calm")
    doc["criteria"] = [new_criterion(f"c{i}", w) for i, w in enumerate(weights)]
    doc["options"] = []
    for i, row in enumerate(marks):
        o = new_option(f"路{i}", reversibility=5, severity=1, likelihood=1, confidence="firsthand")
        for k, vals in per_option.items():
            o[k] = vals[i]
        doc["options"].append(o)
        doc["scores"][o["id"]] = {c["id"]: m for c, m in zip(doc["criteria"], row)}
    return doc


CASES = {
    "go": make([[5, 5], [2, 2]]),
    "evidence": make([[5, 5], [2, 2]], reversibility=[1, 5]),
    "either": make([[4, 4], [4, 4]]),
    "test": make([[4, 4], [4, 4]], reversibility=[3, 5], confidence=["guess", "guess"]),
    "weak": make([[2, 2], [1, 1]]),
}
CASES["stay"] = make([[5, 5], [2, 2]], status_quo=[True, False])
CASES["steady"] = make([[5, 5], [2, 2]], reversibility=[1, 5])
CASES["steady"]["emotion"] = "intense"
CASES["blocked"] = make([[5, 5], [2, 2]], breaks=[["底线"], ["底线"]])
CASES["blocked"]["limits"] = "底线"


def route_case(**per_option):
    """路0 scores higher but closes the other door; 路1 is a guess with a way back to 路0."""
    doc = make([[4, 4], [4, 4]], weights=(3, 1), **{"confidence": ["firsthand", "guess"], **per_option})
    a, b = (o["id"] for o in doc["options"])
    doc["scores"][b][doc["criteria"][1]["id"]] = 3
    doc["keeps"] = {a: [NONE], b: [a]}
    return doc


CASES["route"] = route_case()


@pytest.mark.parametrize("name", CASES)
def test_every_verdict_is_reachable_and_writes_all_files(name):
    doc = CASES[name]
    r = analyze(doc)
    assert r.verdict == name
    for lang in ("zh", "en"):
        assert all(verdict(doc, r, lang))
        bs = blocks(doc, r, lang)
        assert to_markdown(bs) and to_html(bs, lang).startswith("<!DOCTYPE html>")
        assert len(playbook.pick(triggers(doc, r), lang)) >= 2


def test_when_staying_put_leads_narrowly_the_challenger_is_tested():
    doc = make([[4, 4], [4, 3]], status_quo=[True, False], controls=["", "约 2 个人聊聊"], confidence=["guess", "guess"])
    r = analyze(doc)
    assert r.lead.name == "路0" and r.target.name == "路1"
    assert r.check[0] == "路1"
    assert any("约 2 个人聊聊" in t for _, t in plan(doc, r, "zh"))


def test_all_options_take_part():
    r = analyze(make([[1, 1], [2, 2], [3, 3], [5, 5]]))
    assert len(r.rows) == 4 and r.lead.name == "路3"
    assert sum(x.win for x in r.rows) == pytest.approx(1)


def test_score_is_the_weighted_mean():
    r = analyze(make([[5, 1], [1, 1]], weights=(3, 1)))
    assert r.rows[0].score == pytest.approx(75) and r.rows[1].score == 0


def test_blocked_path_cannot_lead():
    doc = make([[5, 5], [3, 3]], breaks=[["x"], []])
    doc["limits"] = "- x"
    r = analyze(doc)
    assert r.lead.name == "路1" and r.second is None and r.rows[0].win == 0
    doc["limits"] = ""  # a limit that was deleted no longer blocks anything
    assert analyze(doc).lead.name == "路0"


@pytest.mark.parametrize("marks", [[[5, 2], [2, 4]], [[2, 4], [5, 2]], [[3, 4], [4, 2]]])
def test_flip_point_really_is_a_tie(marks):
    doc = make(marks, weights=(3, 3))
    r = analyze(doc)
    assert r.flips
    for f in r.flips:
        w = {c["name"]: c["weight"] for c in doc["criteria"]}
        w[f.criterion] = f.at
        tot = [sum(w[f"c{i}"] * m for i, m in enumerate(row)) for row in marks]
        assert tot[0] == pytest.approx(tot[1], abs=0.25)  # the point is rounded to 0.1


def test_guessing_widens_the_range():
    wide = analyze(make([[3, 3], [2, 2]], confidence=["guess", "guess"])).rows[0]
    tight = analyze(make([[3, 3], [2, 2]])).rows[0]
    assert wide.high - wide.low > 2 * (tight.high - tight.low) * 0.9
    assert wide.low <= wide.score <= wide.high


def test_results_are_repeatable():
    doc = examples.load("phd", "zh")
    assert [x.win for x in analyze(doc).rows] == [x.win for x in analyze(doc).rows]


def test_missing_points_to_the_right_step():
    assert {m[0] for m in missing(blank())} == {"decision", "options"}
    assert analyze(blank()) is None


@pytest.mark.parametrize("key", examples.TITLES)
@pytest.mark.parametrize("lang", ["zh", "en"])
def test_examples_are_complete_and_survive_a_round_trip(key, lang):
    doc = examples.load(key, lang)
    assert not missing(doc)
    again = normalize(json.loads(json.dumps(doc)), lang)
    assert again == doc


@pytest.mark.parametrize("bad", [None, [], "x", {}, {"options": 3}, {"decision": "x", "options": "y"}])
def test_foreign_files_are_refused(bad):
    with pytest.raises(ValueError):
        normalize(bad)


def test_damaged_file_is_cleaned():
    doc = normalize(
        {
            "decision": 5,
            "options": [{"id": "a", "name": "A", "reversibility": 99, "confidence": []}, {"id": "a", "name": "B"}, 7],
            "criteria": [{"name": "x", "weight": "9"}, None],
            "scores": {"a": {"zz": 3}},
            "sleep": {}, "gut": ["a"], "reviews": [1, {"date": 3}],
        }
    )
    assert doc["decision"] == "" and len(doc["options"]) == 2
    assert doc["options"][0]["id"] != doc["options"][1]["id"]
    assert doc["options"][0]["reversibility"] is None and doc["gut"] is None
    analyze(doc)


def test_files_from_the_first_version_still_open():
    doc = normalize({"decision": "d", "options": "- 路径 1：A", "a_name": "A", "a_worst": "w", "b_name": "B", "evidence_to_commit": "e"})
    assert [o["name"] for o in doc["options"]] == ["维持现状", "A", "B"]
    assert doc["options"][1]["worst"] == "w" and doc["options"][1]["commit"] == "e"


def test_signal_gaps():
    assert signal_gaps("") == ["empty"]
    assert signal_gaps("3 周内拿到 3 个面试") == []
    assert signal_gaps("感觉不错") == ["number", "time"]


def test_exports_escape_what_people_type():
    doc = examples.load("phd", "zh")
    doc["options"][0]["name"] = "<script>alert(1)</script>|*x*"
    bs = blocks(doc, analyze(doc), "zh")
    assert "<script>" not in to_html(bs, "zh")
    assert "\\<script\\>" in to_markdown(bs)


def test_calendar_file():
    doc = examples.load("phd", "zh")
    steps = plan(doc, analyze(doc), "zh", date(2027, 1, 1))
    assert [d for d, _ in steps] == sorted(d for d, _ in steps)
    ics = to_ics(steps, "逗号, 分号; 换行\n" + "长" * 80)
    assert ics == to_ics(steps, "逗号, 分号; 换行\n" + "长" * 80)
    assert all(len(x.encode()) <= 75 for x in ics.split("\r\n"))
    assert ics.count("BEGIN:VEVENT") == len(steps)


def test_gut_note_changes_with_the_choice():
    doc = examples.load("phd", "zh")
    r = analyze(doc)
    doc["gut"] = r.lead.id
    assert "选的也是" in gut_note(doc, r, "zh")


def test_an_uncertain_path_with_a_way_back_goes_first():
    r = analyze(route_case())
    assert r.lead.name == "路0" and r.route.first.name == r.target.name == "路1" and r.route.then.name == "路0"
    for row in r.rows:  # a way out can add value but never take it away
        assert r.route.values[row.id] >= row.score - 1e-6


def test_certainty_or_danger_removes_the_reason_to_go_first():
    assert analyze(route_case(confidence=["firsthand", "firsthand"])).route.holds
    assert analyze(route_case(severity=[1, 5], likelihood=[1, 5])).verdict != "route"


def test_route_ignores_blocked_paths():
    doc = route_case(breaks=[["x"], []])
    doc["limits"] = "x"
    r = analyze(doc)
    assert r.route.then is None and r.route.first.name == "路1"


def test_futures_use_the_smallest_worst_regret():
    doc = make([[5, 5], [4, 4]])
    a, b = (o["id"] for o in doc["options"])
    f = [x["id"] for x in doc["futures"]]
    doc["outcomes"] = {f[0]: {a: 5, b: 4}, f[1]: {a: 4, b: 4}, f[2]: {a: 1, b: 4}}
    t = analyze(doc).futures
    assert not t.holds and t.best.name == "路1" and t.regret == {a: 3, b: 1}
    assert t.where[a] == doc["futures"][2]["name"]
    doc["outcomes"][f[2]] = {a: 3}  # one gap left: the test must not count
    assert analyze(doc).futures is None


def test_ten_years_on_can_disagree():
    doc = make([[5, 1], [1, 4]], weights=(5, 1))
    c = [x["id"] for x in doc["criteria"]]
    doc["weights_later"] = {c[0]: 1, c[1]: 5}
    t = analyze(doc).selves
    assert not t.holds and t.later.name == "路1"
    doc["weights_later"] = {c[0]: 5, c[1]: 1}
    assert analyze(doc).selves.holds


def test_second_round_is_averaged_and_measures_drift():
    doc = make([[5, 4], [4, 4]])
    a, b = (o["id"] for o in doc["options"])
    c = [x["id"] for x in doc["criteria"]]
    before = analyze(doc)
    doc["scores_again"] = {a: {c[0]: 2, c[1]: 3}, b: {c[0]: 4}}
    assert analyze(doc).rows[0].score == before.rows[0].score  # unfinished rounds change nothing
    doc["scores_again"][b][c[1]] = 5
    r = analyze(doc)
    assert mark(doc, a, c[0]) == 3.5 and not r.again.holds
    assert r.again.first_lead == "路0" and r.lead.name == "路1"
    assert r.again.widest == ("路0", "c0", 5, 2)
    assert r.rows[0].high - r.rows[0].low > before.rows[0].high - before.rows[0].low


def test_value_of_more_thinking():
    clear, close = analyze(make([[5, 5], [1, 1]])), analyze(make([[4, 3], [3, 4]], confidence=["guess", "guess"]))
    assert clear.evpi < 0.1 and clear.check is None
    assert close.evpi > 4 and close.check
    assert worth_thinking(clear, "zh") and worth_thinking(close, "en")


def test_brief_gives_the_ai_nothing_to_agree_with():
    doc = examples.load("phd", "zh")
    text = brief(doc, "zh")
    assert all(o["name"] in text for o in doc["options"])
    doc["gut"] = doc["options"][1]["id"]
    doc["scores"] = {}
    for c in doc["criteria"]:
        c["weight"] = 1
    assert brief(doc, "zh") == text  # no trace of gut feeling, scores or weights


def test_calibration():
    assert calibration([{"chance": "", "hit": "1"}, {"decision": "stop"}]) is None
    assert calibration([{"chance": "90", "hit": "1"}, {"chance": "70", "hit": "0"}]) == (2, 80, 50)


def test_damaged_stress_data_is_dropped():
    doc = examples.load("phd", "zh")
    raw = json.loads(json.dumps(doc))
    raw.update(keeps={"zz": ["a"], doc["options"][0]["id"]: "x"}, futures=[1, 2], outcomes=[], weights_later={"q": 3}, changes_me=[{}], scores_again=5)
    raw["options"][0]["chance"] = 55
    clean = normalize(raw)
    assert clean["keeps"] == {} and clean["changes_me"] == [] and len(clean["futures"]) == 3
    assert clean["options"][0]["chance"] is None
    r = analyze(clean)
    assert r.tests == [None] * 4
    assert [x[2] for x in stress(clean, r, "zh")] == [None] * 4


def test_version_three_files_still_open():
    raw = json.loads(json.dumps(examples.load("startup", "zh")))
    for k in ("keeps", "futures", "outcomes", "weights_later", "changes_me", "scores_again"):
        del raw[k]
    raw["version"] = 3
    assert analyze(normalize(raw)).verdict == "go"


def test_changes_compare_with_life_now():
    doc = make([[3, 3, 3], [5, 1, 3]], weights=(1, 5, 2), status_quo=[True, False])
    a, b = (o["id"] for o in doc["options"])
    assert change_lines(doc, b, "zh") == [("会变好", "c0"), ("会变差", "c1")]
    assert change_lines(doc, a, "zh") == []
    doc["options"][0]["status_quo"] = False  # nothing to compare with: say what there is plenty or little of
    assert change_lines(doc, b, "zh") == [("够的", "c0"), ("不够的", "c1")]


def test_lived_days_are_weighed_against_ordinary_ones():
    doc = make([[3, 3], [4, 4]])
    b = doc["options"][1]["id"]
    assert tried_line(doc, b, "zh") == ""

    def log(path, *feels):
        doc["days"] += [{"date": "2027-01-01", "path": path, "feel": f, "note": ""} for f in feels]

    log(b, 4, 5)
    assert "再多过几天" in tried_line(doc, b, "zh")
    log(b, 4)
    assert "平常的日子" in tried_line(doc, b, "zh")
    log("", 2, 3)
    assert "更有力气" in tried_line(doc, b, "zh")
    log("", 5, 5, 5, 5, 5, 5, 5, 5)
    assert "差别不大" in tried_line(doc, b, "zh")
    log(b, 1, 1, 1, 1, 1)
    assert "更累" in tried_line(doc, b, "zh")
    assert "试着过的日子" in to_markdown(blocks(doc, analyze(doc), "zh"))


def test_damaged_diary_is_cleaned():
    raw = {"decision": "d", "options": [{"id": "a", "name": "A"}], "days": [
        {"date": "2027-01-01", "path": "a", "feel": 4, "note": "x"}, {"date": "2027-01-01", "path": "gone", "feel": 2},
        {"date": "<b>", "feel": 3}, {"date": "2027-01-02", "feel": 9}, 5]}
    assert [(d["path"], d["feel"], d["note"]) for d in normalize(raw)["days"]] == [("a", 4, "x"), ("", 2, "")]


def test_plan_speaks_to_the_people_involved():
    doc = examples.load("home", "zh")
    steps = plan(doc, analyze(doc), "zh")
    assert "爸妈和对象" in steps[0][1] and any("照「" in t for _, t in steps)


def test_verdicts_talk_about_life_not_method():
    for doc in CASES.values():
        title, body = verdict(doc, analyze(doc), "zh")
        assert not any(w in title + body for w in ("权重", "分数", "晃动", "%", "流派", "标准"))


def lives(kind, marks=((2, 2), (4, 4)), **per_option):
    doc = make(marks, status_quo=[True, False], **per_option)
    doc["kind"] = kind
    return doc


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("marks", [((2, 2), (4, 4)), ((3, 3), (3, 3)), ((3, 4), (4, 3))])
@pytest.mark.parametrize("kind", ["talk", "once"])
def test_what_cannot_be_tried_is_never_told_to_try(kind, marks, lang):
    """Nobody should be told to live a breakup for a day, or to get one small bit of it done."""
    doc = lives(kind, marks, reversibility=[3, 3])
    r = analyze(doc)
    assert r.verdict != "route"
    words = " ".join([*verdict(doc, r, lang), *(t for _, t in plan(doc, r, lang)), *suggest_signals(doc["options"][1], 14, lang, kind)])
    for bad in ("挑一天，照", "试着过", "先过一段", "别签", "today's first", "Live it", "live one day", "Do not sign"):
        assert bad not in words


def test_a_small_thing_is_settled_the_same_day():
    for sleep, emotion in (("ok", "mixed"), ("bad", "intense")):
        doc = lives("small", reversibility=[1, 1])
        doc["sleep"], doc["emotion"] = sleep, emotion
        r = analyze(doc)
        assert r.verdict == "go" and len(plan(doc, r, "zh")) == 1


def test_an_unsettled_person_is_still_slowed_down_before_something_final():
    doc = lives("once", reversibility=[3, 4])
    doc["emotion"] = "intense"
    assert analyze(doc).verdict == "steady"


def test_untouched_marks_count_as_the_middle():
    doc = lives(None)
    doc["scores"] = {}
    assert analyze(doc) and all_alike(doc)
    b = doc["options"][1]["id"]
    doc["scores"] = {b: {doc["criteria"][0]["id"]: 5}}
    assert not all_alike(doc) and analyze(doc).lead.id == b


def test_kind_and_answers_survive_a_file():
    doc = lives("talk")
    doc["asked"] = [{"q": "说过吗？", "a": "没有"}]
    again = normalize(json.loads(json.dumps(doc)))
    assert again["kind"] == "talk" and again["asked"] == doc["asked"]
    assert normalize({"decision": "x", "options": [], "kind": "<b>", "asked": [5, {"a": "x"}]})["asked"] == []


def test_talk_plan_names_the_person():
    doc = lives("talk")
    doc["people"] = "男朋友"
    assert "男朋友" in plan(doc, analyze(doc), "zh")[0][1]


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_nobody_is_told_what_they_never_said(lang):
    """One tap on “leave my job” must not come back as “go, you can turn back and it is bearable”."""
    doc = lives(None, ((3, 3), (5, 5)))
    for o in doc["options"]:
        o["reversibility"] = o["severity"] = o["likelihood"] = None
    r = analyze(doc)
    text = " ".join(verdict(doc, r, lang))
    assert r.verdict == "evidence"
    assert not any(x in text for x in ("回得来", "熬得过去", "turn back if", "bearable"))
    doc["options"][1]["reversibility"] = 4
    text = " ".join(verdict(doc, analyze(doc), lang))
    assert analyze(doc).verdict == "go" and not any(x in text for x in ("熬得过去", "bearable"))
