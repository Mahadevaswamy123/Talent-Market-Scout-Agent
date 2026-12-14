"""Step 4: analyse postings in parallel batches, then merge.

`analyse_batch` is run once per batch by LangGraph's Send API (map step). The
results land in `state["batch_facts"]` through its list-append reducer, and
`merge_stats` (reduce step) turns them into statistics.
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from scout import config, prompts
from scout.llm import LLMError, invoke_structured
from scout.schemas import BatchResult
from scout.stats import compute_market_stats


def make_batches(postings: list[dict], role: str) -> list[Send]:
    """Split postings into chunks and return one Send per chunk (used by the router)."""
    size = config.BATCH_SIZE
    chunks = [postings[i:i + size] for i in range(0, len(postings), size)]
    return [Send("analyse_batch", {"batch": chunk, "role": role, "batch_no": n + 1, "total_batches": len(chunks)})
            for n, chunk in enumerate(chunks)]


def _describe(posting: dict) -> dict:
    """The compact view of a posting that we show the LLM."""
    pay = None
    if (posting.get("salary_min") or posting.get("salary_max")) and not posting.get("salary_is_predicted"):
        pay = f"{posting.get('salary_min')} - {posting.get('salary_max')} {posting.get('currency')}"
    return {"id": posting["id"], "title": posting["title"], "company": posting["company"],
            "stated_pay": pay, "text": posting["description"][:config.DESCRIPTION_CHARS]}


def analyse_batch(payload: dict) -> dict:
    """Extract relevance, skills and pay period for one batch of postings."""
    batch = payload["batch"]
    ids = {p["id"] for p in batch}
    try:
        result = invoke_structured(BatchResult, [
            SystemMessage(prompts.ANALYSE_SYSTEM),
            HumanMessage(json.dumps({"requested_role": payload.get("role"),
                                     "postings": [_describe(p) for p in batch]}))])
    except LLMError as exc:
        # Keep the postings (counts and pay still work) but we get no skills for them.
        fallback = [{"id": p["id"], "relevant": True, "skills": [], "salary_period": None,
                     "analysis_failed": True} for p in batch]
        return {"batch_facts": fallback, "warnings": [
            f"Batch {payload['batch_no']}/{payload['total_batches']}: LLM analysis failed, "
            f"{len(batch)} postings counted without skills ({str(exc)[:300]})."]}

    facts = [f.model_dump() for f in result.postings if f.id in ids]   # ignore hallucinated ids
    answered = {f["id"] for f in facts}
    missing = [p for p in batch if p["id"] not in answered]
    warnings = []
    if missing:                                    # model skipped some postings
        facts += [{"id": p["id"], "relevant": True, "skills": [], "salary_period": None,
                   "analysis_failed": True} for p in missing]
        warnings.append(f"Batch {payload['batch_no']}: LLM skipped {len(missing)} postings; "
                        "they were counted without skills.")
    return {"batch_facts": facts, "warnings": warnings}


def merge_stats(state: dict) -> dict:
    """Reduce step: compute market statistics from all batches (pure Python)."""
    stats = compute_market_stats(state["postings"], state.get("batch_facts", []),
                                 state.get("api_totals", []))
    return {"stats": stats}
