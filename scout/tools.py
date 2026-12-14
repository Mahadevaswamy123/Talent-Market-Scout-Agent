"""The LangChain tool the model is allowed to call."""
from langchain_core.tools import tool

from scout import adzuna


@tool
def search_jobs(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 30,
    page: int = 1,
    distance_km: int | None = None,
) -> dict:
    """Search real job postings on Adzuna.

    Args:
        what: job title or keywords, e.g. "Data Analyst".
        where: city, state or region, e.g. "Bangalore".
        country: two-letter Adzuna country code, e.g. "in", "us", "gb".
        max_days_old: only return postings newer than this many days.
        page: page number, starting at 1. Each page holds up to 50 postings.
        distance_km: optional search radius around `where`.

    Returns a dict with `postings`, `total_count` (matches on Adzuna) and `error`.
    """
    return adzuna.search(what, where, country, max_days_old, page, distance_km)
