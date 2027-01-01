import os

import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def start(script="app.py"):
    at = AppTest.from_file(os.path.join(ROOT, script), default_timeout=30).run()
    assert not at.exception
    return at


def click(at, key):
    at.button(key=key).click().run()
    assert not at.exception
    return at


def doc(at):
    return at.session_state["doc"]


@pytest.mark.parametrize("script,lang", [("app.py", "zh"), ("app_en.py", "en")])
def test_every_page_opens_in_both_languages(script, lang):
    at = start(script)
    assert at.session_state["lang"] == lang
    for ex in ("ex_phd", "ex_startup"):
        at.session_state["step"] = 1
        at.run()
        click(at, ex)
        for step in range(1, 7):
            at.session_state["step"] = step
            at.run()
            assert not at.exception
    for view in ("try", "stress", "panel", "review", "how"):
        at.session_state["view"] = view
        at.run()
        assert not at.exception


def test_what_you_type_survives_moving_between_steps():
    at = start()
    at.text_area[0].set_value("换城市吗").run()
    click(at, "next")
    click(at, "back")
    assert at.text_area[0].value == "换城市吗" == doc(at)["decision"]


def test_removing_a_path_removes_that_path():
    at = start()
    click(at, "next")
    click(at, "add_opt")
    boxes = [t for t in at.text_input if t.label.startswith("第 ")]
    for t, name in zip(boxes, "ABCD"):
        t.set_value(name)
    at.run()
    second = doc(at)["options"][1]["id"]
    click(at, f"del_{second}")
    assert [o["name"] for o in doc(at)["options"]] == ["A", "C", "D"]
    assert [t.value for t in at.text_input if t.label.startswith("第 ")] == ["A", "C", "D"]


def test_starting_over_clears_everything():
    at = start()
    click(at, "ex_phd")
    click(at, "restart")
    assert doc(at)["decision"] == "" and at.session_state["step"] == 1
    assert at.text_area[0].value == ""


def test_unfinished_result_lists_what_is_missing():
    at = start()
    at.session_state["step"] = 6
    at.run()
    assert not at.exception
    click(at, "gap_0")
    assert at.session_state["step"] == 1


def test_draft_fills_only_empty_signals():
    at = start()
    click(at, "ex_phd")
    d = doc(at)
    o = d["options"][2]
    o["commit"], o["stop"] = "我自己写的", ""
    at.session_state["step"] = 5
    at.run()
    click(at, f"draft_{o['id']}")
    assert o["commit"] == "我自己写的" and o["stop"]
    assert o["stop"] in [t.value for t in at.text_area]


def test_review_is_recorded():
    at = start()
    click(at, "ex_phd")
    at.session_state["view"] = "review"
    at.run()
    g = at.session_state["gen"]
    at.session_state[f"rv_dec{g}"] = "commit"
    at.run()
    click(at, "rv_save")
    assert doc(at)["reviews"][0]["decision"] == "commit"


@pytest.mark.parametrize("test", ["route", "futures", "selves", "again"])
def test_each_stress_test_opens(test):
    at = start()
    click(at, "ex_phd")
    click(at, "to_stress")
    at.session_state["test_pick"] = test
    at.run()
    assert not at.exception


def test_stress_page_without_a_conclusion_points_back():
    at = start()
    at.session_state["view"] = "stress"
    at.run()
    click(at, "stress_fix")
    assert at.session_state["view"] == "map" and at.session_state["step"] == 6


def test_second_round_can_be_cleared():
    at = start()
    click(at, "ex_phd")
    d = doc(at)
    d["scores_again"] = {o["id"]: {c["id"]: 3 for c in d["criteria"]} for o in d["options"]}
    at.session_state["view"] = "stress"
    at.session_state["test_pick"] = "again"
    at.run()
    click(at, "clear_again")
    assert not any(doc(at)["scores_again"].values())


def test_how_page_returns_to_where_you_were():
    at = start()
    click(at, "ex_phd")
    click(at, "to_stress")
    click(at, "to_how")
    click(at, "how_back")
    assert at.session_state["view"] == "stress"


def test_coin():
    at = start()
    click(at, "ex_phd")
    d = doc(at)
    d["keeps"] = {}
    at.session_state["step"] = 6
    at.run()
    click(at, "toss")
    assert at.session_state["coin"] in {o["name"] for o in d["options"]}


def test_removing_a_path_cleans_the_stress_data():
    at = start()
    click(at, "ex_phd")
    gone = doc(at)["options"][0]["id"]
    at.session_state["step"] = 2
    at.run()
    click(at, f"del_{gone}")
    d = doc(at)
    assert gone not in d["keeps"] and gone not in d["changes_me"]
    assert all(gone not in row for row in d["outcomes"].values())
    for view in ("map", "stress"):
        at.session_state["view"] = view
        at.session_state["step"] = 6
        at.run()
        assert not at.exception


def test_panel_opens_answers_and_points_back():
    at = start()
    at.session_state["view"] = "panel"
    at.run()
    click(at, "panel_fix")
    at.session_state["step"] = 1
    at.run()
    click(at, "ex_startup")
    click(at, "to_panel")
    d = doc(at)
    d["sunk"], d["trust"] = d["options"][0]["id"], ["safety"]
    at.run()
    assert not at.exception
    click(at, "to_how")


def test_a_day_can_be_logged_and_removed():
    at = start()
    click(at, "ex_phd")
    click(at, "to_try")
    g, d = at.session_state["gen"], doc(at)
    at.session_state[f"day_path{g}"] = d["options"][2]["id"]
    at.session_state[f"day_feel{g}"] = 4
    at.session_state[f"day_note{g}"] = "跑通了"
    at.run()
    click(at, "log_day")
    assert doc(at)["days"][0]["feel"] == 4 and doc(at)["days"][0]["note"] == "跑通了"
    assert at.session_state[f"day_feel{g}"] is None
    click(at, "dd_0_1")
    assert doc(at)["days"] == []


def test_try_page_without_paths_points_back():
    at = start()
    at.session_state["view"] = "try"
    at.run()
    click(at, "try_fix")
    assert at.session_state["view"] == "map"


def test_map_and_scores_open_on_request():
    at = start()
    click(at, "ex_home")
    at.toggle(key="show_map").set_value(True).run()
    assert not at.exception


def test_schools_open_on_request():
    at = start()
    click(at, "ex_home")
    click(at, "to_panel")
    at.toggle(key="show_schools").set_value(True).run()
    assert not at.exception


def test_back_retraces_nested_pages():
    at = start()
    click(at, "ex_home")
    click(at, "to_panel")
    click(at, "to_how")
    click(at, "how_back")
    assert at.session_state["view"] == "panel"
    click(at, "how_back")
    assert at.session_state["view"] == "map"


def test_when_staying_wins_another_life_is_still_the_one_to_try():
    at = start()
    click(at, "ex_startup")
    d = doc(at)
    quo, *rest = d["options"]
    for o in d["options"]:
        d["scores"][o["id"]] = {c["id"]: 5 if o is quo else 2 for c in d["criteria"]}
    for view in ("try", "review"):
        at.session_state["view"] = view
        at.run()
        assert not at.exception
    text = " ".join(h.body for h in at.get("html")) if at.get("html") else ""
    assert quo["day"] not in text
