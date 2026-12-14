import httpx

from scout import adzuna

RESULT = {"count": 123, "results": [{
    "id": 1, "title": "Data Analyst", "company": {"display_name": "Acme"},
    "location": {"display_name": "Bangalore"}, "created": "2026-01-01T00:00:00Z",
    "salary_min": 500000, "salary_max": 700000, "salary_is_predicted": "1",
    "description": "SQL", "redirect_url": "http://x"}]}


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_parses_results_and_flags_predicted_salary(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    out = adzuna.search("Data Analyst", "Bangalore", "in",
                        client=make_client(lambda r: httpx.Response(200, json=RESULT)))
    assert out["error"] is None and out["total_count"] == 123
    assert out["postings"][0]["salary_is_predicted"] is True
    assert out["postings"][0]["currency"] == "INR"


def test_retries_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    responses = iter([httpx.Response(429), httpx.Response(200, json=RESULT)])
    out = adzuna.search("a", "b", "in", client=make_client(lambda r: next(responses)), sleep=lambda s: None)
    assert out["error"] is None and len(out["postings"]) == 1


def test_gives_up_with_error_not_exception(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")

    def boom(request):
        raise httpx.ConnectTimeout("slow")
    out = adzuna.search("a", "b", "in", client=make_client(boom), sleep=lambda s: None)
    assert out["postings"] == [] and "network error" in out["error"]


def test_missing_keys_and_bad_country_return_errors(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    assert "not set" in adzuna.search("a", "b", "in")["error"]
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    assert "does not support" in adzuna.search("a", "b", "xx")["error"]
