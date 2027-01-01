"""Makes sure a new version is really the one that runs.

The server keeps running across updates and does not always notice that imported files
have changed, so visitors could be left with the old pages. The entry file is read on
every run, so the check is made there.
"""
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).parent
MINE = ("core", "ui")
_LOCK = sys.__dict__.setdefault("_dml_lock", threading.Lock())  # kept on sys so that it outlives reloads


def stamp() -> tuple:
    return tuple(sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for d in MINE for p in (ROOT / d).glob("*.py")))


def check() -> bool:
    """Forget our modules when their files differ from the ones loaded. True if anything was dropped."""
    with _LOCK:
        now, old = stamp(), sys.__dict__.get("_dml_stamp")
        sys.__dict__["_dml_stamp"] = now
        loaded = [m for m in sys.modules if m.split(".")[0] in MINE]
        if now == old or not loaded:
            return False
        for m in loaded:
            sys.modules.pop(m, None)
        return True
