"""Fake LLM and fake jobs API so the whole graph can run offline in tests."""
import json
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage, ToolMessage

from scout.schemas import (BatchResult, BriefNarrative, BroadenSuggestion, ClarityCheck,
                           HiringRequest, PostingFacts, SearchPlan, UpdatedRequest)


class FakeStructured:
    def __init__(self, schema, clear=True):
        self.schema, self.clear = schema, clear

    def invoke(self, messages):
        s = self.schema
        payload = json.loads(messages[-1].content) if messages[-1].content.startswith("{") else {}
        if s is ClarityCheck:
            return ClarityCheck(is_clear=self.clear, reasoning="test",
                                questions=[] if self.clear else ["Which city?"])
        if s is UpdatedRequest:
            req = payload["current_request"]
            req["role"] = "Software Engineer"
            req["role"] = "Software Engineer"
            return UpdatedRequest(**{k: v for k, v in req.items()}, assumptions=["assumed software"])
        if s is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        if s is BroadenSuggestion:
            return BroadenSuggestion(extra_titles=["BI Analyst"])
        if s is BatchResult:
            return BatchResult(postings=[
                PostingFacts(id=p["id"], relevant=True, skills=["Postgres", "SQL", "Python"], salary_period="")
                for p in payload["postings"]])
        if s is BriefNarrative:
            return BriefNarrative(summary="Test summary.", suggested_title="Data Analyst",
                                  outlook_reason="Test reason.")
        raise AssertionError(f"unexpected schema {s}")


class FakeToolModel:
    """Calls search_jobs once per plan title on the first turn, then stops."""
    def __init__(self, tools):
        self.tools = tools

    def invoke(self, messages):
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="done")
        plan = json.loads(messages[1].content.split("Plan:\n", 1)[1])
        calls = [{"name": "search_jobs", "id": f"call{i}", "args": {
            "what": t, "where": plan["location"], "country": plan["country_code"],
            "max_days_old": plan["max_days_old"]}} for i, t in enumerate(plan["title_variants"])]
        return AIMessage(content="", tool_calls=calls)


class FakeChat:
    def __init__(self, clear=True, tool_calls=True):
        self.clear, self.tool_calls = clear, tool_calls

    def with_structured_output(self, schema):
        return FakeStructured(schema, self.clear)

    def bind_tools(self, tools):
        return FakeToolModel(tools) if self.tool_calls else _NoToolModel()


class _NoToolModel:
    def invoke(self, messages):
        return AIMessage(content="I will not search")


def make_postings(n: int, prefix="a", title="Data Analyst", salary=True) -> list[dict]:
    now = datetime.now(timezone.utc)
    return [{
        "id": f"{prefix}{i}", "title": title, "company": f"Company {i % 7}", "location": f"Bangalore {i}",
        "created": (now - timedelta(days=i % 20)).isoformat(),
        "salary_min": 600000 + i * 1000 if salary else None,
        "salary_max": 900000 + i * 1000 if salary else None,
        "salary_is_predicted": False, "description": "SQL and Postgres required",
        "url": "http://x", "contract_time": None, "currency": "INR"} for i in range(n)]
