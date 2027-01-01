import json
from datetime import date

import pytest

from core import examples, playbook
from core.analysis import analyze, missing, signal_gaps, triggers
from core.model import blank, new_criterion, new_option, normalize
from core.report import blocks, notes, plan, to_html, to_ics, to_markdown, verdict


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
    assert {m[0] for m in missing(blank())} == {"decision", "options", "scores"}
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
    assert "指向同一条" in notes(doc, r, "zh")[0]
