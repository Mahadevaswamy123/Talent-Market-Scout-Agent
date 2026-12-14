"""Thin client for the Adzuna jobs API.

Kept separate from the LangChain tool so it can be tested with a mocked HTTP
transport. It never raises on network problems: it retries, then returns an
`error` string so the agent can carry on with partial data.
"""
import os
import time

import httpx

from scout import config


def _normalise(raw: dict, country: str) -> dict:
    """Turn one Adzuna result into the flat posting dict the rest of the app uses."""
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "Unknown").strip(),
        "location": ((raw.get("location") or {}).get("display_name") or "").strip(),
        "created": raw.get("created"),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        # Adzuna sends "1" when the salary is its own estimate, not the employer's.
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "description": (raw.get("description") or "").strip(),
        "url": raw.get("redirect_url"),
        "contract_time": raw.get("contract_time"),
        "currency": config.COUNTRY_CURRENCY.get(country),
    }


def search(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 30,
    page: int = 1,
    distance_km: int | None = None,
    client: httpx.Client | None = None,
    sleep=time.sleep,
) -> dict:
    """Fetch one page of postings.

    Returns {"postings": [...], "total_count": int, "error": str | None}.
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"postings": [], "total_count": 0,
                "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set"}
    country = country.lower()
    if country not in config.COUNTRY_CURRENCY:
        return {"postings": [], "total_count": 0,
                "error": f"Adzuna does not support country code '{country}'"}

    params = {
        "app_id": app_id, "app_key": app_key,
        "results_per_page": config.RESULTS_PER_PAGE,
        "what": what, "where": where,
        "max_days_old": max_days_old,
        "sort_by": "date",
        "content-type": "application/json",
    }
    if distance_km:
        params["distance"] = distance_km
    url = f"{config.ADZUNA_BASE_URL}/{country}/search/{page}"

    own_client = client is None
    client = client or httpx.Client(timeout=config.HTTP_TIMEOUT_SECONDS)
    last_error = "unknown error"
    try:
        for attempt in range(config.HTTP_MAX_ATTEMPTS):
            try:
                response = client.get(url, params=params)
            except httpx.HTTPError as exc:          # timeouts, connection resets...
                last_error = f"network error: {type(exc).__name__}"
            else:
                if response.status_code == 200:
                    data = response.json()
                    postings = [_normalise(r, country) for r in data.get("results", [])]
                    return {"postings": postings,
                            "total_count": int(data.get("count", len(postings))),
                            "error": None}
                last_error = f"HTTP {response.status_code}"
                # 4xx other than rate limiting will not get better by retrying.
                if response.status_code != 429 and response.status_code < 500:
                    break
            sleep(2 ** attempt)                      # 1s, 2s, 4s backoff
    finally:
        if own_client:
            client.close()
    return {"postings": [], "total_count": 0, "error": f"Adzuna request failed ({last_error})"}
