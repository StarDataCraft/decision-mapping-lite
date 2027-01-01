import json

import pytest

from core import examples, panel, schools
from core.analysis import analyze
from core.model import NONE, new_criterion, new_option, normalize
from core.report import bias_lines, blocks, plan, to_html, to_markdown
from tests.test_core import make


def council(doc):
    r = analyze(doc)
    return r, panel.consult(doc, r)


def votes(p):
    return {s.key: s.vote.name if s.vote else None for s in p.seats}


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("key", examples.TITLES)
def test_every_seat_has_words(key, lang):
    doc = examples.load(key, lang)
    r, p = council(doc)
    assert len(p.seats) == 17 == len(schools.SEATS) and {s.key for s in p.seats} == set(schools.SEATS)
    for s in p.seats:
        assert all(schools.seat(s, lang)) and "{" not in schools.seat(s, lang)[2]
    assert schools.headline(p, lang) and p.kind in schools.KINDS
    assert sum(p.votes.values()) == p.cast
    assert "换个角度看" in to_markdown(blocks(doc, r, "zh")) and to_html(blocks(doc, r, lang), lang)


def test_the_schools_can_disagree():
    # 路0: brilliant on the one thing that matters most, poor elsewhere. 路1: decent at everything.
    doc = make([[5, 1, 2], [3, 4, 4]], weights=(5, 2, 2))
    _, p = council(doc)
    v = votes(p)
    assert v["takebest"] == "路0" and v["utility"] == "路0"
    assert v["franklin"] == v["wald"] == v["simon"] == "路1"


def test_simon_takes_the_first_good_enough_path_in_the_order_written():
    _, p = council(make([[3, 3], [5, 5]]))
    assert votes(p)["simon"] == "路0"
    _, p = council(make([[2, 5], [5, 2]]))
    assert votes(p)["simon"] is None


def test_outranking_counts_contests_not_margins():
    _, p = council(make([[3, 3, 3], [2, 2, 5]], weights=(2, 2, 3)))
    assert votes(p)["outrank"] == "路0"


def test_ruin_is_ruled_out_before_scores_count():
    _, p = council(make([[5, 5], [3, 3]], reversibility=[1, 5], severity=[5, 1]))
    assert votes(p)["utility"] == "路0" and votes(p)["kelly"] == "路1"


def test_gut_feeling_votes_only_with_first_hand_experience():
    doc = make([[3, 3], [4, 4]], confidence=["guess", "firsthand"])
    doc["gut"] = doc["options"][0]["id"]
    assert votes(council(doc)[1])["klein"] is None
    doc["gut"] = doc["options"][1]["id"]
    assert votes(council(doc)[1])["klein"] == "路1"


def test_blocked_paths_get_no_votes():
    doc = make([[5, 5], [3, 3], [2, 2]], breaks=[["x"], [], []])
    doc["limits"] = "x"
    bad = doc["options"][0]["id"]
    doc["picks"] = {"identity": bad, "others": bad, "friend": bad}
    _, p = council(doc)
    assert bad not in p.votes and "路0" not in votes(p).values()
    assert {s.why for s in p.seats if s.key in ("identity", "others", "friend")} == {"crossed"}


def test_trusted_camps_count_twice():
    doc = examples.load("phd", "zh")
    _, before = council(doc)
    doc["trust"] = ["explore"]
    _, after = council(doc)
    assert sum(after.votes.values()) == sum(before.votes.values()) + 3 and after.cast == before.cast
    assert after.winner.name == "一年研究助理"


def test_split_names_safety_against_exploration():
    doc = examples.load("phd", "zh")
    assert "要稳还是要闯" in schools.split(council(doc)[1], "zh")


def test_problem_kinds():
    assert council(make([[5, 5], [1, 1]]))[1].kind == "clear"
    assert council(make([[4, 3], [3, 4]], confidence=["guess", "some"]))[1].kind == "complex"
    assert council(make([[4, 3], [3, 4]], confidence=["some", "some"]))[1].kind == "complicated"
    doc = make([[4, 3], [3, 4]])
    doc.update(emotion="intense", deadline="week")
    assert council(doc)[1].kind == "chaotic"


def test_loss_aversion_pulls_towards_the_status_quo():
    doc = make([[3, 3], [5, 2]], weights=(3, 4), status_quo=[True, False])
    r, p = council(doc)
    assert r.lead.name == "路1" and p.felt.name == "路0"
    assert panel.biases(doc, r, p)[0][0] == "loss"


def test_other_biases():
    doc = make([[4, 4], [3, 3]], status_quo=[True, False])
    a, b = doc["options"]
    doc["reversal"], doc["sunk"], a["outside"] = "stay", b["id"], 1
    r, p = council(doc)
    assert [k for k, _ in panel.biases(doc, r, p)] == ["sunk", "quo_lead", "outside"]
    for lang in ("zh", "en"):
        assert all("{" not in text for _, text in bias_lines(doc, r, p, lang))
    doc["reversal"], doc["sunk"], a["outside"] = "back", NONE, 7
    assert panel.biases(doc, r, p) == []


def test_premortem_becomes_a_step():
    doc = make([[5, 5], [2, 2]])
    doc["premortem"] = "太累了"
    for deadline in ("none", "month", "week"):
        doc["deadline"] = deadline
        steps = plan(doc, analyze(doc), "zh")
        assert any("太累了" in t for _, t in steps)
        assert [d for d, _ in steps] == sorted(d for d, _ in steps)


def test_no_panel_without_a_contest():
    doc = make([[5, 5], [3, 3]], breaks=[["x"], []])
    doc["limits"] = "x"
    assert council(doc)[1] is None


def test_damaged_panel_data_is_dropped():
    raw = json.loads(json.dumps(examples.load("phd", "zh")))
    raw.update(picks={"identity": "zz", "x": 1}, sunk=[1], reversal="maybe", trust=["reason", {}, 3], premortem=5)
    raw["options"][0]["outside"] = 4
    doc = normalize(raw)
    assert doc["picks"] == {} and doc["sunk"] is None and doc["reversal"] is None
    assert doc["trust"] == ["reason"] and doc["premortem"] == "" and doc["options"][0]["outside"] is None
    assert council(doc)[1]


def test_six_paths_and_eight_criteria():
    doc = make([[(i * j) % 5 + 1 for j in range(8)] for i in range(1, 7)], weights=(1, 2, 3, 4, 5, 1, 2, 3))
    assert council(doc)[1].cast >= 8
    assert new_option() and new_criterion("x")


def test_majority_and_verdict_are_reconciled():
    doc = examples.load("phd", "zh")
    r, p = council(doc)
    assert r.target.id != p.winner.id and "不矛盾" in schools.versus(r, p, "zh")
    r, p = council(examples.load("startup", "zh"))
    assert schools.versus(r, p, "zh") == ""
