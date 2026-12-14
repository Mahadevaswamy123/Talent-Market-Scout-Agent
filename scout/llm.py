"""LLM access: Gemini first, Groq as the fallback.

All structured calls go through `invoke_structured`, which:
  1. asks the model for output matching a Pydantic schema,
  2. retries once if the output is malformed or the API errors,
  3. then moves on to the next provider.
If every provider fails it raises LLMError, and the calling node decides how to
degrade (nodes never let the whole run crash on an LLM failure).
"""
import logging
import os
import time

from scout import config

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when no configured model could produce a valid answer."""


def _build_models() -> list[tuple[str, object]]:
    """Chat models for every provider that has an API key, in priority order."""
    models: list[tuple[str, object]] = []
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        models.append(("gemini", ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL, temperature=0, max_retries=1)))
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        models.append(("groq", ChatGroq(
            model=config.GROQ_MODEL, temperature=0, max_retries=1)))
    return models


_cache: list[tuple[str, object]] | None = None


def get_models() -> list[tuple[str, object]]:
    global _cache
    if _cache is None:
        _cache = _build_models()
    return _cache


def set_models_for_testing(models: list[tuple[str, object]] | None) -> None:
    """Tests inject fake chat models here so no network or keys are needed."""
    global _cache
    _cache = models


def invoke_structured(schema, messages, attempts_per_model: int = 2):
    """Call the LLM and return an instance of `schema`, or raise LLMError."""
    models = get_models()
    if not models:
        raise LLMError("No LLM configured: set GOOGLE_API_KEY and/or GROQ_API_KEY in .env")
    errors: list[str] = []
    for name, model in models:
        structured = model.with_structured_output(schema)
        for attempt in range(attempts_per_model):
            try:
                result = structured.invoke(messages)
                if result is None:                   # some providers return None on bad JSON
                    raise ValueError("empty structured output")
                return result
            except Exception as exc:                 # noqa: BLE001 - provider errors vary widely
                errors.append(f"{name} attempt {attempt + 1}: {type(exc).__name__}: {str(exc)[:300]}")
                log.warning("LLM call failed (%s)", errors[-1])
                time.sleep(1.5 * (attempt + 1))      # short backoff, helps with 429s
    raise LLMError("; ".join(errors))


def get_tool_llm(tools: list):
    """Primary model with tools bound; the next provider is attached as a fallback."""
    models = get_models()
    if not models:
        raise LLMError("No LLM configured: set GOOGLE_API_KEY and/or GROQ_API_KEY in .env")
    bound = [m.bind_tools(tools) for _, m in models]
    return bound[0].with_fallbacks(bound[1:]) if len(bound) > 1 else bound[0]
