"""End-to-end graph tests: pause/resume, routing, retries, failures. All offline."""
import pytest

from scout import adzuna, llm
from scout.runner import ScoutRunner
from tests.fakes import FakeChat, make_postings


@pytest.fixture(autouse=True)
def reset_llm():
    yield
    llm.set_models_for_testing(None)


def use_fake_llm(**kwargs):
    llm.set_models_for_testing([("fake", FakeChat(**kwargs))])


def fake_search(pages):
    """Returns a replacement for adzuna.search that serves `pages` (list of posting lists)."""
    calls = []

    def search(what, where, country, max_days_old=30, page=1, distance_km=None, **_):
        calls.append({"what": what, "max_days_old": max_days_old, "distance_km": distance_km})
        data = pages[min(len(calls) - 1, len(pages) - 1)]
        return {"postings": data, "total_count": len(data) * 10, "error": None}
    search.calls = calls
    return search


def test_clear_request_skips_clarify_pause(monkeypatch):
    use_fake_llm()
    monkeypatch.setattr(adzuna, "search", fake_search([make_postings(60)]))
    step = ScoutRunner().start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=False)
    assert step.kind == "done"
    brief = step.payload["brief"]
    assert brief["run_notes"]["questions_and_answers"] == []
    assert brief["hiring_outlook"]["rating"] in {"Favourable", "Competitive", "Hard to fill"}
    assert "PostgreSQL" in brief["recommendations"]["top_skills"]       # Postgres merged
    assert "Postgres" not in brief["recommendations"]["top_skills"]


def test_ambiguous_request_pauses_then_resumes_on_same_thread(monkeypatch):
    use_fake_llm()
    monkeypatch.setattr(adzuna, "search", fake_search([make_postings(60)]))
    runner = ScoutRunner()
    step = runner.start({"role": "Engineer", "location": "Texas"}, review_plan=False)
    assert step.kind == "clarify" and 1 <= len(step.payload["questions"]) <= 3

    step = runner.resume(step.thread_id, ["Software engineering, Austin"])
    assert step.kind == "done"
    qa = step.payload["brief"]["run_notes"]["questions_and_answers"]
    assert qa and qa[0]["answer"] == "Software engineering, Austin"
    assert step.payload["request"]["role"] == "Software Engineer"


def test_plan_approval_pause_accepts_edits(monkeypatch):
    use_fake_llm()
    search = fake_search([make_postings(60)])
    monkeypatch.setattr(adzuna, "search", search)
    runner = ScoutRunner()
    step = runner.start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=True)
    assert step.kind == "approve_plan"
    step = runner.resume(step.thread_id, {"plan": {"max_days_old": 14}})
    assert step.kind == "done" and search.calls[0]["max_days_old"] == 14


def test_too_few_postings_broadens_at_most_twice(monkeypatch):
    use_fake_llm()
    search = fake_search([make_postings(3)])            # always only 3 postings
    monkeypatch.setattr(adzuna, "search", search)
    step = ScoutRunner().start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=False)
    assert step.kind == "done"
    assert step.payload["retries"] == 2
    notes = step.payload["brief"]["run_notes"]
    assert sum("broadening" in a for a in notes["assumptions"]) == 2
    assert any("directional" in w or "broadened" in w for w in notes["warnings"])


def test_more_than_200_postings_are_split_into_batches():
    from scout.graph import route_after_filter
    state = {"postings": make_postings(450), "retries": 0, "request": {"role": "Data Analyst"},
             "plan": {"min_postings": 25}}
    sends = route_after_filter(state)
    assert len(sends) == 12                                   # 450 / 40 -> 12 parallel batches
    assert sum(len(s.arg["batch"]) for s in sends) == 450     # nothing lost or duplicated


def test_api_failure_does_not_crash(monkeypatch):
    use_fake_llm()
    monkeypatch.setattr(adzuna, "search", lambda *a, **k: {"postings": [], "total_count": 0,
                                                           "error": "HTTP 429"})
    step = ScoutRunner().start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=False)
    assert step.kind == "done"
    brief = step.payload["brief"]
    assert brief["run_notes"]["postings_analysed"] == 0
    assert any("429" in w for w in brief["run_notes"]["warnings"])


def test_model_that_never_calls_tools_falls_back_to_direct_search(monkeypatch):
    use_fake_llm(tool_calls=False)
    monkeypatch.setattr(adzuna, "search", fake_search([make_postings(40)]))
    step = ScoutRunner().start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=False)
    assert step.payload["brief"]["run_notes"]["postings_analysed"] == 40


def test_no_llm_configured_still_returns_a_brief(monkeypatch):
    llm.set_models_for_testing([])                       # no API keys at all
    monkeypatch.setattr(adzuna, "search", fake_search([make_postings(30)]))
    step = ScoutRunner().start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=False)
    assert step.kind == "done" and step.payload["brief"]["run_notes"]["warnings"]


def test_memory_remembers_currency_across_runs(monkeypatch):
    use_fake_llm()
    monkeypatch.setattr(adzuna, "search", fake_search([make_postings(60)]))
    runner = ScoutRunner()
    runner.start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=False, user_id="u1")
    step = runner.start({"role": "Data Analyst", "location": "Bangalore"}, review_plan=False, user_id="u1")
    assert step.payload["preferences"]["currency"] == "INR"
