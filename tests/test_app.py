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
        for step in range(1, 5):
            at.session_state["step"] = step
            at.run()
            assert not at.exception
    for view in ("try", "stress", "panel", "review", "how", "signals", "small"):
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
    def boxes():
        return [t for t in at.text_input if t.key.endswith("|name|")]

    for t, name in zip(boxes(), "ABCD"):
        t.set_value(name)
    at.run()
    second = doc(at)["options"][1]["id"]
    click(at, f"del_{second}")
    assert [o["name"] for o in doc(at)["options"]] == ["A", "C", "D"]
    assert [t.value for t in boxes()] == ["A", "C", "D"]


def test_starting_over_clears_everything():
    at = start()
    click(at, "ex_phd")
    click(at, "restart")
    assert doc(at)["decision"] == "" and at.session_state["step"] == 1
    assert at.text_area[0].value == ""


def test_unfinished_result_lists_what_is_missing():
    at = start()
    at.session_state["step"] = 4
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
    at.session_state["view"] = "signals"
    at.run()
    click(at, f"draft_{o['id']}")
    assert o["commit"] == "我自己写的" and o["stop"]
    assert o["stop"] in [t.value for t in at.text_area]
    click(at, "signals_done")
    assert at.session_state["view"] == "map" and at.session_state["step"] == 4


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
    assert at.session_state["view"] == "map" and at.session_state["step"] == 4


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
    at.session_state["step"] = 4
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
        at.session_state["step"] = 4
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


def test_one_sentence_and_a_name_is_enough_for_a_result():
    at = start()
    at.text_area[0].set_value("要不要养猫").run()
    click(at, "next")
    next(t for t in at.text_input if t.key.endswith("|name|") and not t.value).set_value("养").run()
    click(at, "next")
    click(at, "next")
    assert at.session_state["step"] == 4
    click(at, "to_marks")
    assert at.session_state["step"] == 3


def test_a_small_thing_is_settled_or_tossed_or_taken_seriously():
    at = start()
    click(at, "ex_home")
    d = doc(at)
    d["gut"], d["kind"] = None, "small"
    at.session_state["view"] = "small"
    at.run()
    click(at, "toss_small")
    assert doc(at)["gut"] in {o["id"] for o in d["options"]}
    click(at, "not_small")
    assert doc(at)["kind"] is None and at.session_state["view"] == "map" and at.session_state["step"] == 2


@pytest.mark.parametrize("kind", ["talk", "once", "small"])
def test_pages_open_for_every_kind(kind):
    at = start()
    click(at, "ex_home")
    doc(at)["kind"] = kind
    for view in ("map", "try", "signals", "review", "small"):
        at.session_state["view"] = view
        at.run()
        assert not at.exception


def test_tapping_what_is_plenty_and_missing_sets_the_marks():
    at = start()
    click(at, "ex_home")
    at.session_state["step"] = 3
    at.run()
    d, g = doc(at), at.session_state["gen"]
    o, (a, b, *_) = d["options"][0]["id"], [c["id"] for c in d["criteria"]]
    fine = dict(d["scores"][o])
    have = at.pills(key=f"have{g}_{o}")
    have.set_value([*[x for x in have.value if x != b], a]).run()
    assert not at.exception
    assert d["scores"][o] == fine | {a: 5, b: 3}  # everything else keeps its finer mark
    assert a not in at.pills(key=f"lack{g}_{o}").value
    at.pills(key=f"must{g}").set_value([b]).run()
    assert [c["weight"] for c in d["criteria"]] == [3, 5, 4, 3, 3]


def test_a_talk_is_noted_without_choosing_a_path():
    at = start()
    click(at, "ex_home")
    doc(at)["kind"], doc(at)["days"] = "talk", []
    at.session_state["view"] = "try"
    at.run()
    g = at.session_state["gen"]
    at.session_state[f"day_feel{g}"] = 2
    at.run()
    click(at, "log_day")
    assert doc(at)["days"][0]["path"] == ""
    at.session_state["view"] = "review"
    at.run()
    at.session_state[f"rv_c{g}"], at.session_state[f"rv_s{g}"] = "no", "yes"
    at.run()
    assert any("老样子" in x.value for x in at.info)


# ---------- keeping what people wrote ----------


def say(at, text):
    at.text_area[0].set_value(text).run()
    return at


def words(at):
    out = [x.value for kind in (at.markdown, at.caption, at.subheader, at.info, at.success, at.title) for x in kind]
    return " ".join([*out, *(b.label for b in at.button), *(e.label for e in at.expander)])


@pytest.mark.parametrize("script", ["app.py", "app_en.py"])
def test_no_page_talks_about_files_to_people(script):
    at = start(script)
    click(at, "ex_home")
    for view, steps in (("map", 4), ("try", 1), ("review", 1), ("small", 1), ("signals", 1), ("how", 1)):
        for step in range(1, steps + 1):
            at.session_state["view"], at.session_state["step"] = view, step
            at.run()
            for bad in ("json", "JSON", "Markdown", "存档", "saved file"):
                assert bad not in words(at), (view, step, bad)
            if view != "how":
                assert not at.get("file_uploader")


def test_nothing_about_keeping_until_there_is_something_to_keep():
    at = start()
    keys = {b.key for b in at.button}
    assert not keys & {"remember_yes", "no_remember", "forget"}
    say(at, "要不要养猫")
    click(at, "no_remember")
    assert "no_remember" not in {b.key for b in at.button}
    click(at, "remember_yes")
    assert at.session_state["remember"]
    click(at, "forget")
    assert not at.session_state["remember"]


def test_an_example_does_not_replace_what_they_wrote():
    at = say(start(), "要不要养猫")
    click(at, "ex_home")
    assert [d["decision"] for d in at.session_state["past"]] == ["要不要养猫"]
    click(at, "restart")  # the example itself is not worth keeping
    assert len(at.session_state["past"]) == 1
    click(at, "past_0")
    assert doc(at)["decision"] == "要不要养猫" and at.session_state["past"] == []


def test_two_things_can_be_kept_and_switched_between():
    at = say(start(), "要不要养猫")
    at.session_state["step"] = 4
    d = doc(at)
    d["options"][1]["name"] = "养"
    at.run()
    click(at, "set_aside")
    say(at, "要不要搬家")
    at.session_state["view"] = "review"
    at.run()
    click(at, "past_0")
    assert doc(at)["decision"] == "要不要养猫" and [x["decision"] for x in at.session_state["past"]] == ["要不要搬家"]


def test_changing_language_keeps_something_opened_again():
    at = say(start(), "要不要养猫")
    click(at, "ex_home")
    click(at, "restart")
    click(at, "past_0")
    at.segmented_control(key="lang_pick").set_value("en").run()
    assert at.session_state["lang"] == "en" and doc(at)["decision"] == "要不要养猫"


def test_what_the_browser_kept_comes_back(monkeypatch):
    """Old saves had no list of earlier things; new ones do. Broken ones must not break the page."""
    import json

    from core import examples
    from ui import store

    class SS(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__

    for raw, decision, past in (
        (json.dumps(examples.load("home", "zh")), True, 0),
        (json.dumps(examples.load("home", "zh") | {"past": [examples.load("phd", "zh"), 5, None]}), True, 1),
        ("{broken", False, None),
    ):
        ss, opened = SS(lang="zh"), []
        monkeypatch.setattr(store, "ss", ss)
        monkeypatch.setattr(store, "resume", opened.append)
        store.restore(raw)
        assert bool(opened) is decision
        if past is not None:
            assert len(ss.past) == past and ss.remember
