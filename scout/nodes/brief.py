"""Step 5: build the structured brief and save preferences.

Division of labour:
  * Python builds every insight (so numbers are exact) and sets confidence + outlook rating.
  * The LLM writes only the summary, a job-title choice and the one-line outlook reason.
"""
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from scout import config as settings, prompts
from scout.confidence import confidence_for_count, demote, hiring_outlook, salary_spread
from scout.llm import LLMError, invoke_structured
from scout.render import render_markdown
from scout.schemas import (BriefNarrative, HiringOutlook, Insight, MarketBrief, QA,
                           Recommendations, RunNotes, SalaryBand)
from scout.stats import compute_market_stats


MIN_POSTINGS_FOR_SKILL = 3      # a skill must appear in this many postings to be recommended
MAX_SUMMARY_SENTENCES = 3       # spec: summary is 2-3 sentences
MAX_TITLE_CHARS = 40


def plural(count: int, word: str) -> str:
    """'1 posting', '2 postings'."""
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def limit_sentences(text: str, maximum: int) -> str:
    """Keep at most `maximum` sentences, so the LLM cannot ramble past the spec."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return " ".join(sentences[:maximum]).strip()


def pick_title(llm_title: str, common_titles: list[str], role: str) -> str:
    """A clean, advertisable job title: the LLM's pick if it is short and plain, else a common title."""
    for candidate in [llm_title.strip(), *common_titles]:
        if candidate and len(candidate) <= MAX_TITLE_CHARS and "," not in candidate:
            return candidate
    return role


def recommended_skills(top_skills: list[dict], limit: int = 8) -> list[str]:
    """Skills worth leading a job ad with: seen in enough postings, not a one-employer quirk."""
    strong = [s["skill"] for s in top_skills if s["postings"] >= MIN_POSTINGS_FOR_SKILL]
    return (strong or [s["skill"] for s in top_skills[:3]])[:limit]


def build_insights(stats: dict) -> list[Insight]:
    demand, comp, skills = stats["demand"], stats["compensation"], stats["skills"]
    n = demand["relevant_postings"]
    insights: list[Insight] = []

    if n == 0:
        return [Insight(statement="No relevant postings were found, so no market findings can be made.",
                        confidence="Low", postings_behind=0)]

    # Demand and recency
    text = f"{plural(n, 'relevant posting')} found"
    if demand["api_total_matches"]:
        text += f" (Adzuna reports about {demand['api_total_matches']:,} keyword matches in total)"
    if demand["postings_with_date"]:
        text += (f"; {demand['posted_last_14_days']} of {demand['postings_with_date']} dated postings "
                 f"are under 14 days old (median age {demand['median_age_days']} days)")
    insights.append(Insight(statement=text + ".", confidence=confidence_for_count(n), postings_behind=n))

    # Employers
    if demand["top_employers"]:
        top = ", ".join(f"{name} ({count})" for name, count in demand["top_employers"][:5])
        insights.append(Insight(
            statement=f"Top hiring employers: {top}, out of {demand['distinct_employers']} distinct employers.",
            confidence=confidence_for_count(n), postings_behind=n))

    # Pay disclosure
    insights.append(Insight(
        statement=(f"{comp['disclosed_share']:.0%} of relevant postings disclose employer-stated pay "
                   f"({comp['disclosed_count']} of {n}); Adzuna's own estimates were ignored."),
        confidence=confidence_for_count(n), postings_behind=n))

    # Salary level
    k = comp["disclosed_count"]
    if k:
        level = confidence_for_count(k)
        spread = salary_spread(comp)
        caveats = []
        if spread is not None and spread > 0.6:
            level = demote(level)
            caveats.append("pay varies widely")
        if comp["mixed_currencies"]:
            level = demote(level)
            caveats.append("postings mix currencies")
        if comp["excluded_inconsistent"]:
            caveats.append(f"{plural(comp['excluded_inconsistent'], 'posting')} with inconsistent pay excluded")
        text = (f"Median pay is {comp['currency']} {comp['median']:,} per year; the middle 50% earn "
                f"{comp['p25']:,} to {comp['p75']:,}")
        insights.append(Insight(statement=text + (f" ({'; '.join(caveats)})." if caveats else "."),
                                confidence=level, postings_behind=k))
    else:
        insights.append(Insight(statement="No usable employer-stated salary data, so no pay benchmark is given.",
                                confidence="Low", postings_behind=0))

    # Skills
    if skills["top"]:
        top = ", ".join(f"{s['skill']} ({s['share']:.0%})" for s in skills["top"][:6])
        insights.append(Insight(
            statement=(f"Most requested skills, as a share of the {skills['postings_with_skills']} postings "
                       f"that list skills: {top}."),
            confidence=confidence_for_count(skills["postings_with_skills"]),
            postings_behind=skills["postings_with_skills"]))
    return insights


def _fallback_narrative(role: str, location: str, stats: dict, rating: str, signals: list[str]) -> BriefNarrative:
    """Used if the LLM is down: plain, template-based text (still accurate)."""
    n, comp = stats["demand"]["relevant_postings"], stats["compensation"]
    pay = f" Median pay is {comp['currency']} {comp['median']:,} per year." if comp.get("median") else ""
    return BriefNarrative(
        summary=f"We analysed {n} relevant postings for {role} in {location}.{pay}",
        suggested_title=(stats["common_titles"] or [role])[0],
        outlook_reason=f"{rating}: " + "; ".join(signals) + ".")


def write_brief(state: dict) -> dict:
    request, plan = state["request"], state["plan"] if state.get("plan") else {}
    stats = state.get("stats") or compute_market_stats([], [])
    n = stats["demand"]["relevant_postings"]
    insights = build_insights(stats)
    rating, signals = hiring_outlook(stats)
    warnings = list(state.get("warnings", []))
    assumptions = list(state.get("assumptions", []))

    try:
        narrative = invoke_structured(BriefNarrative, [
            SystemMessage(prompts.NARRATIVE_SYSTEM),
            HumanMessage(json.dumps({
                "role": request["role"], "location": request["location"], "stats": stats,
                "hiring_outlook_rating": rating, "outlook_signals": signals,
                "common_titles": stats["common_titles"]}, default=str))])
    except LLMError as exc:
        narrative = _fallback_narrative(request["role"], request["location"], stats, rating, signals)
        warnings.append(f"Narrative written from a template because the LLM failed ({str(exc)[:300]}).")

    comp = stats["compensation"]
    band = None
    if comp["disclosed_count"] >= 5:
        band = SalaryBand(low=comp["p25"], high=comp["p75"], currency=comp["currency"] or "")
    title = pick_title(narrative.suggested_title, stats["common_titles"], request["role"])
    summary = limit_sentences(narrative.summary, MAX_SUMMARY_SENTENCES)
    outlook_reason = limit_sentences(narrative.outlook_reason, 1)        # spec: a one-line reason

    if n < settings.MEDIUM_CONFIDENCE_MIN:
        warnings.append(f"Only {n} relevant postings were found, so this brief is directional at best.")
    if state.get("retries", 0) >= settings.MAX_BROADEN_RETRIES and n < plan.get("min_postings", 0):
        warnings.append(f"Search was broadened {state['retries']} times and still found fewer than "
                        f"{plan['min_postings']} postings; continued with what was available.")

    brief = MarketBrief(
        role=request["role"], location=request["location"], summary=summary,
        insights=insights,
        recommendations=Recommendations(suggested_title=title, salary_band=band,
                                        top_skills=recommended_skills(stats["skills"]["top"])),
        hiring_outlook=HiringOutlook(rating=rating, reason=outlook_reason),
        run_notes=RunNotes(
            questions_and_answers=[QA(**qa) for qa in state.get("qa_log", [])],
            postings_fetched=len(state.get("raw_postings", [])), postings_analysed=n,
            assumptions=assumptions, warnings=warnings))
    return {"brief": brief.model_dump(), "markdown": render_markdown(brief)}


def save_memory(state: dict, config: RunnableConfig, *, store=None) -> dict:
    """Long-term memory: remember the user's currency and country for next time."""
    plan = state.get("plan")
    if store is not None and plan and state.get("stats", {}).get("demand", {}).get("relevant_postings"):
        user_id = config["configurable"].get("user_id", "default")
        store.put(("preferences", user_id), "profile", {
            "currency": settings.COUNTRY_CURRENCY.get(plan["country_code"]),
            "country": plan["country_code"]})
    return {}
