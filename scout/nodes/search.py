"""Step 3: plan the search, let the user approve it, then fetch postings.

The fetch step is a small agent loop:  fetch_agent (LLM decides which tool calls to make)
-> run_tools (we execute them) -> back to fetch_agent, until the model stops asking.
"""
import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from scout import config, prompts
from scout.llm import LLMError, get_tool_llm, invoke_structured
from scout.schemas import BroadenSuggestion, SearchPlan
from scout.tools import search_jobs

SENIORITY_WORDS = {"junior", "jr", "senior", "sr", "lead", "principal", "staff", "entry",
                   "mid", "associate", "head", "chief", "intern", "trainee"}
STOPWORDS = {"and", "the", "for", "of", "in", "at", "to", "ii", "iii", "i"}


# ---------------------------------------------------------------- planning
def plan_search(state: dict) -> dict:
    """Draft the search plan (title variants, location, country, date range)."""
    request = state["request"]
    assumptions, warnings = [], []
    try:
        plan = invoke_structured(SearchPlan, [
            SystemMessage(prompts.PLAN_SYSTEM),
            HumanMessage(json.dumps(request))])
        plan = plan.model_copy(update={"country_code": plan.country_code.lower().strip()})
    except LLMError as exc:
        # Minimal deterministic plan so the run can still proceed.
        title = " ".join(x for x in (request.get("seniority"), request["role"]) if x)
        plan = SearchPlan(title_variants=[title], location=request["location"],
                          country_code=state.get("preferences", {}).get("country", "us"))
        warnings.append(f"Used a basic search plan because the LLM was unavailable ({str(exc)[:300]}).")
        assumptions.append(f"Assumed country code '{plan.country_code}' for '{request['location']}'.")

    if plan.country_code not in config.COUNTRY_CURRENCY:
        assumptions.append(f"Country '{plan.country_code}' is not supported by Adzuna; searched 'us' instead.")
        plan = plan.model_copy(update={"country_code": "us"})

    wanted, actual = request.get("currency"), config.COUNTRY_CURRENCY[plan.country_code]
    if wanted and wanted.upper() != actual:
        assumptions.append(f"Pay is reported in {actual} (Adzuna's currency for '{plan.country_code}'); "
                           f"no conversion to {wanted.upper()} was applied.")
    return {"plan": plan.model_dump(), "assumptions": assumptions, "warnings": warnings}


def approve_plan(state: dict) -> dict:
    """Second PAUSE: the user can approve or edit the plan before we spend API calls."""
    plan = state["plan"]
    decision = (interrupt({"type": "approve_plan", "plan": plan})
                if state.get("review_plan", True) else None)

    warnings = []
    if isinstance(decision, dict) and decision.get("plan"):
        try:
            plan = SearchPlan.model_validate({**plan, **decision["plan"]}).model_dump()
        except ValidationError:
            warnings.append("Edited plan was invalid; kept the original plan.")
    return {"plan": plan, "warnings": warnings, **_start_fetch_round(plan, "Initial search")}


def _start_fetch_round(plan: dict, label: str) -> dict:
    """Reset the model<->tool conversation for a fresh fetch attempt."""
    message = HumanMessage(f"{label}. Plan:\n{json.dumps(plan)}")
    return {"fetch_messages": [message], "tool_loops": 0}


# ---------------------------------------------------------------- fetching
def fetch_agent(state: dict) -> dict:
    """The model decides which search_jobs calls to make (tool calling)."""
    messages = [SystemMessage(prompts.FETCH_SYSTEM)] + state["fetch_messages"]
    try:
        reply = get_tool_llm([search_jobs]).invoke(messages)
    except Exception as exc:                  # noqa: BLE001 - never crash the run on LLM trouble
        reply = AIMessage(content="stopped: model unavailable")
        warning = [f"Fetch agent LLM failed ({type(exc).__name__}); using a direct search instead."]
    else:
        warning = []
    return {"fetch_messages": state["fetch_messages"] + [reply],
            "tool_loops": state.get("tool_loops", 0) + 1, "warnings": warning}


def run_tools(state: dict) -> dict:
    """Execute the tool calls the model asked for and report back what happened."""
    last = state["fetch_messages"][-1]
    fetched_so_far = len(state.get("raw_postings", []))
    replies, new_postings, totals, warnings = [], [], [], []

    for call in last.tool_calls:
        if fetched_so_far + len(new_postings) >= config.MAX_POSTINGS_FETCHED:
            result = {"postings": [], "total_count": 0, "error": "posting cap reached; stop searching"}
        else:
            result = search_jobs.invoke(call["args"])
        new_postings += result["postings"]
        if result["total_count"]:
            totals.append(result["total_count"])
        if result["error"]:
            warnings.append(f"search_jobs problem for '{call['args'].get('what')}': {result['error']}")
        summary = {"returned": len(result["postings"]), "total_matches_on_adzuna": result["total_count"],
                   "error": result["error"]}
        replies.append(ToolMessage(content=json.dumps(summary), tool_call_id=call["id"], name=call["name"]))

    return {"fetch_messages": state["fetch_messages"] + replies, "raw_postings": new_postings,
            "api_totals": totals, "warnings": warnings}


def fallback_fetch(state: dict) -> dict:
    """If the model made no tool calls at all, search each title variant directly."""
    plan, new_postings, totals, warnings = state["plan"], [], [], []
    for title in plan["title_variants"]:
        result = search_jobs.invoke({
            "what": title, "where": plan["location"], "country": plan["country_code"],
            "max_days_old": plan["max_days_old"], "distance_km": plan.get("distance_km")})
        new_postings += result["postings"]
        if result["total_count"]:
            totals.append(result["total_count"])
        if result["error"]:
            warnings.append(f"search_jobs problem for '{title}': {result['error']}")
    warnings.append("The model made no search calls, so the plan's titles were searched directly.")
    return {"raw_postings": new_postings, "api_totals": totals, "warnings": warnings}


# ---------------------------------------------------------------- cleaning
def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#]+", text.lower()) if t not in STOPWORDS}


def title_matches(title: str, variants: list[str]) -> bool:
    """Cheap relevance check. Short variants must match fully; the LLM refines later."""
    title_tokens = _tokens(title)
    for variant in variants:
        core = _tokens(variant) - SENIORITY_WORDS or _tokens(variant)
        needed = len(core) if len(core) <= 2 else max(2, round(len(core) * 0.6))
        if len(core & title_tokens) >= needed:
            return True
    return False


def filter_dedupe(state: dict) -> dict:
    """Remove duplicate postings and ones whose title is clearly off-topic."""
    seen_ids, seen_keys, kept = set(), set(), []
    variants = state["plan"]["title_variants"]
    for posting in state.get("raw_postings", []):
        key = (posting["title"].lower(), posting["company"].lower(), posting["location"].lower())
        if posting["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(posting["id"])
        seen_keys.add(key)
        if title_matches(posting["title"], variants):
            kept.append(posting)
    return {"postings": kept}


# ---------------------------------------------------------------- broadening
def broaden(state: dict) -> dict:
    """Too few postings: loosen the plan (this runs at most twice) and fetch again."""
    plan, attempt = dict(state["plan"]), state.get("retries", 0) + 1

    try:
        suggestion = invoke_structured(BroadenSuggestion, [
            SystemMessage(prompts.BROADEN_SYSTEM),
            HumanMessage(json.dumps({"role": state["request"]["role"],
                                     "titles_tried": plan["title_variants"]}))])
        extra = suggestion.extra_titles
    except LLMError:
        extra = []
    known = {t.lower() for t in plan["title_variants"]}
    plan["title_variants"] = (plan["title_variants"] + [t for t in extra if t.lower() not in known])[:6]

    if attempt == 1:
        plan["max_days_old"] = max(plan["max_days_old"], 60)
        change = f"added broader titles {extra or '(none suggested)'} and widened date range to 60 days"
    else:
        plan["max_days_old"] = 90
        plan["distance_km"] = plan.get("distance_km") or 50
        stripped = [" ".join(w for w in v.split() if w.lower() not in SENIORITY_WORDS) or v
                    for v in plan["title_variants"]]
        plan["title_variants"] = list(dict.fromkeys(stripped))
        change = "dropped seniority words, widened date range to 90 days and radius to 50 km"

    note = f"Only {len(state['postings'])} relevant postings found; broadening search (attempt {attempt}): {change}."
    return {"plan": plan, "retries": attempt, "assumptions": [note],
            **_start_fetch_round(plan, f"Broadened search, attempt {attempt}")}
