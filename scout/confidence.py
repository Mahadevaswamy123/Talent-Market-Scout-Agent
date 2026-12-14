"""Confidence tags and hiring-outlook rules.

Both are deterministic and explainable. The LLM only writes the one-line reason
for the outlook; it does not choose the rating.

CONFIDENCE (per insight)  -- based on how many postings back the finding:
    High    >= 30 postings : enough for stable percentages/medians; safe to share
    Medium  10-29 postings : usable but a few postings could shift it; share with caveat
    Low     <  10 postings : anecdotal; directional only
  Pay insights are demoted one level when the spread is wide (IQR > 60% of the median),
  because a "typical" figure is then misleading even with many data points.

OUTLOOK  -- we have no talent-supply data, so we score demand pressure from signals
we CAN measure in postings (one point each):
    1. high volume       : >= 200 relevant postings (many employers competing)
    2. demanding profile : 5+ skills each required by >= 40% of postings
    3. active hiring     : >= 50% of dated postings are under 14 days old
    4. premium pay spread: wide salary spread (IQR > 60% of median) signals bidding up
    score 0-1 Favourable | 2 Competitive | 3-4 Hard to fill
  With fewer than 10 relevant postings we cannot judge, so we return Competitive and
  say the evidence is thin. This is a heuristic, and the write-up says so.
"""
from scout import config

WIDE_SPREAD = 0.6


def confidence_for_count(n: int) -> str:
    if n >= config.HIGH_CONFIDENCE_MIN:
        return "High"
    if n >= config.MEDIUM_CONFIDENCE_MIN:
        return "Medium"
    return "Low"


def demote(level: str) -> str:
    return {"High": "Medium", "Medium": "Low", "Low": "Low"}[level]


def salary_spread(compensation: dict) -> float | None:
    if not compensation.get("median"):
        return None
    return (compensation["p75"] - compensation["p25"]) / compensation["median"]


def hiring_outlook(stats: dict) -> tuple[str, list[str]]:
    """Return (rating, list of human-readable signals that drove it)."""
    demand, comp, skills = stats["demand"], stats["compensation"], stats["skills"]
    n = demand["relevant_postings"]
    if n < config.MEDIUM_CONFIDENCE_MIN:
        return "Competitive", [f"only {n} relevant postings, so the evidence is too thin to judge"]

    signals, score = [], 0
    if n >= 200:
        score += 1
        signals.append(f"high volume ({n} relevant postings)")
    heavy = [s for s in skills["top"] if s["share"] >= 0.4]
    if len(heavy) >= 5:
        score += 1
        signals.append(f"demanding profile ({len(heavy)} skills required by 40%+ of postings)")
    dated = demand["postings_with_date"]
    if dated and demand["posted_last_14_days"] / dated >= 0.5:
        score += 1
        signals.append("most postings are very recent, so employers are actively hiring")
    spread = salary_spread(comp)
    if spread is not None and spread > WIDE_SPREAD and comp["disclosed_count"] >= config.MEDIUM_CONFIDENCE_MIN:
        score += 1
        signals.append("wide salary spread suggests employers bid up for the right profile")

    rating = "Favourable" if score <= 1 else "Competitive" if score == 2 else "Hard to fill"
    # Lead with the score, so the one-line reason explains the RATING and not just one signal.
    signals.insert(0, f"{score} of 4 demand-pressure signals present (0-1 Favourable, 2 Competitive, 3-4 Hard to fill)")
    return rating, signals
