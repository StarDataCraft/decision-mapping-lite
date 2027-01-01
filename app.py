"""Decision Mapping Lite. Run with: streamlit run app.py"""
import fresh

fresh.check()

from ui.main import run  # noqa: E402

run(default_lang="zh")
