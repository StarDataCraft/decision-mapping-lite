"""The same app, opening in English. Run with: streamlit run app_en.py"""
import fresh

fresh.check()

from ui.main import run  # noqa: E402

run(default_lang="en")
