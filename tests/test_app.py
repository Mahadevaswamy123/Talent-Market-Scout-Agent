"""Drives the real Streamlit app (app.py) offline with a fake LLM and fake jobs API.

streamlit.testing runs the script without a browser, so this checks the UI wiring:
form -> clarify pause -> plan approval pause -> finished brief.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from scout import adzuna, llm
from tests.fakes import FakeChat, make_postings

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    llm.set_models_for_testing([("fake", FakeChat())])
    monkeypatch.setattr(adzuna, "search", lambda *a, **k: {
        "postings": make_postings(60), "total_count": 600, "error": None})
    yield
    llm.set_models_for_testing(None)


def test_vague_request_pauses_in_the_ui_then_shows_the_brief():
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_input[0].set_value("Engineer")           # Role
    app.text_input[1].set_value("Texas")              # Location
    app.checkbox[0].uncheck()                          # skip plan review for this test
    app.button[0].click().run()

    assert "more information" in app.info[0].value     # pause 1: clarifying question shown
    app.text_input[0].set_value("Software, Austin")
    app.button[0].click().run()

    assert not app.exception
    assert any("Talent Market Brief" in m.value for m in app.markdown)   # brief rendered


def test_plan_review_pause_is_shown_for_a_clear_request():
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_input[0].set_value("Data Analyst")
    app.text_input[1].set_value("Bangalore")
    app.button[0].click().run()                        # review box stays ticked
    assert "search I plan to run" in app.info[0].value  # pause 2: plan shown
    app.button[0].click().run()
    assert not app.exception
    assert any("Hiring outlook" in m.value for m in app.markdown)
