from scout.confidence import confidence_for_count, hiring_outlook
from scout.skills_norm import canonical, canonical_set
from scout.stats import annualise, compute_market_stats
from tests.fakes import make_postings


def test_annualise_handles_hourly_monthly_and_annual():
    assert annualise(40, 40, "hourly", "USD") == 40 * 2080
    assert annualise(5000, 7000, "monthly", "USD") == 6000 * 12
    assert annualise(90000, 110000, "annual", "USD") == 100000
    assert annualise(30, 50, None, "USD") == 40 * 2080          # tiny number, no period: hourly


def test_annualise_rejects_garbage_and_missing():
    assert annualise(None, None, None, "USD") is None
    assert annualise(5_000_000_000, None, "annual", "USD") is None
    assert annualise(0, 0, None, "USD") is None


def test_inr_amounts_are_not_mistaken_for_hourly():
    assert annualise(600000, 900000, None, "INR") == 750000


def test_skill_variants_merge_and_count_once_per_posting():
    assert canonical("Postgres") == canonical("PostgreSQL") == "PostgreSQL"
    assert canonical("Power-BI") == canonical("power bi") == "Power BI"
    assert canonical_set(["SQL", "sql", "Postgres", "PostgreSQL"]) == {"SQL", "PostgreSQL"}


def test_market_stats_core_numbers():
    postings = make_postings(10)
    facts = [{"id": p["id"], "relevant": True, "skills": ["SQL", "Postgres"]} for p in postings]
    stats = compute_market_stats(postings, facts, [500])
    assert stats["demand"]["relevant_postings"] == 10
    assert stats["compensation"]["disclosed_count"] == 10
    assert stats["compensation"]["p25"] <= stats["compensation"]["median"] <= stats["compensation"]["p75"]
    top = {s["skill"]: s["share"] for s in stats["skills"]["top"]}
    assert top == {"SQL": 1.0, "PostgreSQL": 1.0}


def test_irrelevant_and_predicted_salaries_are_excluded():
    postings = make_postings(4)
    postings[0]["salary_is_predicted"] = True
    facts = [{"id": p["id"], "relevant": i != 1, "skills": []} for i, p in enumerate(postings)]
    stats = compute_market_stats(postings, facts)
    assert stats["demand"]["relevant_postings"] == 3
    assert stats["compensation"]["disclosed_count"] == 2
    assert stats["compensation"]["predicted_ignored"] == 1


def test_no_salary_data_does_not_crash():
    postings = make_postings(5, salary=False)
    stats = compute_market_stats(postings, [])
    assert stats["compensation"]["disclosed_count"] == 0 and "median" not in stats["compensation"]


def test_confidence_thresholds():
    assert [confidence_for_count(n) for n in (5, 10, 29, 30)] == ["Low", "Medium", "Medium", "High"]


def test_outlook_thin_evidence_is_competitive_and_says_so():
    stats = compute_market_stats(make_postings(3), [])
    rating, signals = hiring_outlook(stats)
    assert rating == "Competitive" and "thin" in signals[0]
