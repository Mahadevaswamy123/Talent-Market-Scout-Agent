"""Pydantic models: every structured thing the LLM returns or the brief contains.

Using models (instead of parsing free text) means malformed output fails
loudly at the boundary, and we can retry or fall back to another model.
"""
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from scout import config

Confidence = Literal["High", "Medium", "Low"]
Period = Literal["hourly", "daily", "weekly", "monthly", "annual"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


# --- Step 1 & 2: the request and the clarity check -------------------------
class HiringRequest(BaseModel):
    role: str = Field("", description="Job title or role, e.g. 'Data Analyst'")
    location: str = Field("", description="City, state or country, e.g. 'Bangalore'")
    seniority: str | None = Field(None, description="e.g. junior, senior, lead")
    work_mode: str | None = Field(None, description="remote, on-site or hybrid")
    currency: str | None = Field(None, description="Preferred currency code, e.g. INR")
    notes: str | None = Field(None, description="Any extra detail from the user")


class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if role AND location are specific enough to search")
    reasoning: str = Field(description="One short sentence explaining the decision")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 targeted questions. Empty when is_clear is true.",
    )


class UpdatedRequest(BaseModel):
    """The request after folding in the user's answers.

    Deliberately flat (no nested model): providers handle flat schemas far more reliably.
    """
    role: str = Field(description="Specific job role, e.g. 'Software Engineer'")
    location: str = Field(description="City, state or country to search")
    seniority: str | None = None
    work_mode: str | None = Field(None, description="remote, on-site or hybrid")
    currency: str | None = None
    notes: str | None = None
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything we had to assume because an answer was vague",
    )


# --- Step 3: the search plan -----------------------------------------------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        min_length=1, max_length=5,
        description="Search titles, most specific first, e.g. ['Data Analyst', 'Business Data Analyst']",
    )
    location: str = Field(description="Location string for the jobs API")
    country_code: str = Field(description="Adzuna country code such as in, us, gb")
    max_days_old: int = Field(30, ge=1, le=120, description="Only postings newer than this")
    distance_km: int | None = Field(None, description="Search radius, only used when broadening")
    target_postings: int = Field(config.DEFAULT_TARGET_POSTINGS, ge=10, le=400)
    min_postings: int = Field(config.DEFAULT_MIN_POSTINGS, ge=1)
    rationale: str = Field("", description="One sentence on why this plan")


class BroadenSuggestion(BaseModel):
    extra_titles: list[str] = Field(max_length=3, description="Broader but still relevant job titles")


# --- Step 4: per-posting facts extracted by the LLM -------------------------
class PostingFacts(BaseModel):
    """Facts the LLM extracts from ONE posting. Only simple types, for reliable structured output."""
    id: str = Field(description="The posting id exactly as given in the input")
    relevant: bool = Field(description="True if this posting is really for the requested role")
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct technical/professional skills named in the posting, canonical spelling",
    )
    salary_period: str = Field(
        "", description="One of: hourly, daily, weekly, monthly, annual - only if the text states it. "
                        "Otherwise an empty string.")

    @field_validator("salary_period", mode="before")
    @classmethod
    def _clean_period(cls, value):
        """Accept sloppy model output: None, 'Hourly', 'per hour'... anything unknown becomes ''."""
        value = (value or "").strip().lower()
        return value if value in {"hourly", "daily", "weekly", "monthly", "annual"} else ""


class BatchResult(BaseModel):
    postings: list[PostingFacts]


# --- Step 5: the brief -------------------------------------------------------
class Insight(BaseModel):
    statement: str
    confidence: Confidence
    postings_behind: int = Field(description="Number of postings this finding is based on")


class SalaryBand(BaseModel):
    low: int
    high: int
    currency: str
    period: str = "annual"


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: SalaryBand | None = None
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class BriefNarrative(BaseModel):
    """The only free-text parts we ask the LLM to write for the brief.

    Numbers are NOT written by the LLM: they come from scout/stats.py.
    """
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    suggested_title: str = Field(description="Best job title to advertise under")
    outlook_reason: str = Field(description="One line justifying the given hiring outlook")
