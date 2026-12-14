"""Market statistics, computed in plain Python.

Design rule: the LLM only *extracts* facts per posting; every number in the
brief (counts, medians, shares) is computed here, so it can be traced back to
specific postings and unit-tested.
"""
import statistics
from collections import Counter
from datetime import datetime, timezone

from scout.skills_norm import canonical_set

PERIOD_TO_ANNUAL = {"hourly": 2080, "daily": 260, "weekly": 52, "monthly": 12, "annual": 1}

# Rough purchasing-power scale vs USD. Used ONLY to scale sanity bounds (what counts as a
# plausible annual salary), never to convert amounts between currencies.
_CURRENCY_SCALE = {
    "USD": 1, "GBP": 0.8, "EUR": 0.9, "CHF": 0.9, "AUD": 1.5, "CAD": 1.4, "NZD": 1.6,
    "SGD": 1.4, "INR": 83, "BRL": 5, "ZAR": 18, "PLN": 4, "RUB": 90, "MXN": 17,
}
_ANNUAL_MIN_USD, _ANNUAL_MAX_USD = 8_000, 1_000_000
_HOURLY_MAX_USD = 400  # anything below this "salary" looks like an hourly rate


def annualise(salary_min, salary_max, period: str | None, currency: str | None) -> float | None:
    """Return one annual figure for a posting's pay, or None if it is unusable.

    - Uses the midpoint when both ends are given.
    - If the text stated a period (hourly, monthly...) it is converted to annual.
    - If no period is known, tiny numbers are treated as hourly; anything outside a
      plausible annual range is rejected as inconsistent data rather than guessed.
    """
    values = [v for v in (salary_min, salary_max) if isinstance(v, (int, float)) and v > 0]
    if not values:
        return None
    midpoint = sum(values) / len(values)
    scale = _CURRENCY_SCALE.get(currency or "USD", 1)

    if period in PERIOD_TO_ANNUAL:
        annual = midpoint * PERIOD_TO_ANNUAL[period]
    elif midpoint < _HOURLY_MAX_USD * scale:
        annual = midpoint * PERIOD_TO_ANNUAL["hourly"]
    else:
        annual = midpoint

    if not (_ANNUAL_MIN_USD * scale <= annual <= _ANNUAL_MAX_USD * scale):
        return None
    return annual


def _age_days(created: str | None, now: datetime) -> float | None:
    if not created:
        return None
    try:
        stamp = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return max((now - stamp).total_seconds() / 86400, 0)


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    """(p25, median, p75). Handles tiny samples without raising."""
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q2, q3


def compute_market_stats(
    postings: list[dict],
    facts: list[dict],
    api_totals: list[int] | None = None,
    now: datetime | None = None,
) -> dict:
    """Combine raw postings with the LLM's per-posting facts into market statistics."""
    now = now or datetime.now(timezone.utc)
    facts_by_id = {f["id"]: f for f in facts}

    # Postings the LLM judged irrelevant are dropped. Postings with no facts at all
    # (analysis failed for that batch) are kept, but contribute no skills or period.
    relevant = [p for p in postings if facts_by_id.get(p["id"], {}).get("relevant", True)]
    n = len(relevant)

    # ---- demand & volume ----
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]
    employers = Counter(p["company"] for p in relevant if p["company"] != "Unknown")
    demand = {
        "relevant_postings": n,
        "api_total_matches": max(api_totals) if api_totals else None,
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "posted_last_7_days": sum(a <= 7 for a in ages),
        "posted_last_14_days": sum(a <= 14 for a in ages),
        "posted_last_30_days": sum(a <= 30 for a in ages),
        "postings_with_date": len(ages),
        "top_employers": employers.most_common(8),
        "distinct_employers": len(employers),
    }

    # ---- compensation ----
    currencies = Counter(p.get("currency") for p in relevant if p.get("currency"))
    currency = currencies.most_common(1)[0][0] if currencies else None
    salaries, excluded = [], 0
    for p in relevant:
        has_pay = p.get("salary_min") or p.get("salary_max")
        if not has_pay:
            continue
        if p.get("salary_is_predicted"):
            continue                       # Adzuna's own estimate, not employer-disclosed
        period = facts_by_id.get(p["id"], {}).get("salary_period")
        annual = annualise(p.get("salary_min"), p.get("salary_max"), period, p.get("currency"))
        if annual is None:
            excluded += 1
        else:
            salaries.append(annual)
    compensation = {
        "currency": currency,
        "period": "annual",
        "disclosed_count": len(salaries),
        "disclosed_share": round(len(salaries) / n, 3) if n else 0.0,
        "excluded_inconsistent": excluded,
        "predicted_ignored": sum(1 for p in relevant if p.get("salary_is_predicted")),
        "mixed_currencies": len(currencies) > 1,
    }
    if salaries:
        q1, med, q3 = _quartiles(salaries)
        compensation.update({"p25": round(q1), "median": round(med), "p75": round(q3),
                             "min": round(min(salaries)), "max": round(max(salaries))})

    # ---- skills: counted once per posting ----
    skill_counts: Counter = Counter()
    postings_with_skills = 0
    for p in relevant:
        skills = canonical_set(facts_by_id.get(p["id"], {}).get("skills", []))
        if skills:
            postings_with_skills += 1
        skill_counts.update(skills)
    skills_block = {
        "postings_with_skills": postings_with_skills,
        "top": [
            {"skill": s, "postings": c, "share": round(c / postings_with_skills, 3)}
            for s, c in skill_counts.most_common(15)
        ] if postings_with_skills else [],
    }

    title_counts = Counter(p["title"] for p in relevant)
    return {
        "demand": demand,
        "compensation": compensation,
        "skills": skills_block,
        "common_titles": [t for t, _ in title_counts.most_common(5)],
    }
