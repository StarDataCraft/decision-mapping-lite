import sys

import fresh


def test_changed_files_replace_what_is_loaded(monkeypatch):
    import core.model

    monkeypatch.setitem(sys.__dict__, "_dml_stamp", fresh.stamp())
    assert not fresh.check() and sys.modules["core.model"] is core.model
    saved = {m: v for m, v in sys.modules.items() if m.split(".")[0] in fresh.MINE}
    monkeypatch.setitem(sys.__dict__, "_dml_stamp", ("older",))
    try:
        assert fresh.check() and "core.model" not in sys.modules
        assert not fresh.check()
    finally:
        sys.modules.update(saved)
