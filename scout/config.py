"""Central settings and constants.

Everything that is a "magic number" in the agent lives here, so it can be
explained (and tuned) in one place.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# --- LLM providers ---------------------------------------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# --- Jobs API (Adzuna) -----------------------------------------------------
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
RESULTS_PER_PAGE = 50          # Adzuna's maximum
HTTP_TIMEOUT_SECONDS = 20
HTTP_MAX_ATTEMPTS = 3          # per request, with exponential backoff

# Adzuna country code -> currency of the salaries it returns.
COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "au": "AUD", "br": "BRL", "ca": "CAD",
    "de": "EUR", "fr": "EUR", "in": "INR", "it": "EUR", "nl": "EUR",
    "nz": "NZD", "pl": "PLN", "ru": "RUB", "sg": "SGD", "za": "ZAR",
    "at": "EUR", "ch": "CHF", "mx": "MXN",
}

# --- Agent behaviour -------------------------------------------------------
MAX_CLARIFY_ROUNDS = 2         # stop asking after this many pauses (vague answers)
MAX_BROADEN_RETRIES = 2        # spec: broaden at most twice
MAX_TOOL_LOOPS = 6             # model <-> tool round trips per fetch attempt
MAX_POSTINGS_FETCHED = 400     # hard cap so one run cannot burn the API quota
DEFAULT_TARGET_POSTINGS = 100  # what the plan asks for
DEFAULT_MIN_POSTINGS = 25      # below this we call it "too few" and broaden
BATCH_SIZE = 40                # postings per LLM analysis call (always batched, so 200+ is safe)
MAX_PARALLEL_BATCHES = 3       # keeps us under free-tier rate limits
DESCRIPTION_CHARS = 500        # snippet length sent to the LLM per posting

# --- Confidence thresholds (see scout/confidence.py for the reasoning) ------
HIGH_CONFIDENCE_MIN = 30
MEDIUM_CONFIDENCE_MIN = 10
