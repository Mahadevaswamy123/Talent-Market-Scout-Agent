# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain**. Give it a hiring request such as
"Data Analyst, Bangalore" and it produces an evidence-backed market brief: how many jobs are open, what they
pay, which skills employers want, and how hard the role will be to hire. Job data comes from the
[Adzuna](https://developer.adzuna.com) API.

## How it works

Full diagrams (graph, pause/resume sequence, parallel batches) are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
intake -> assess_clarity --unclear--> ask_user (PAUSE) --+
              ^                                          |
              +------------------------------------------+
          --clear--> plan_search -> approve_plan (PAUSE, optional)
  -> fetch_agent <-> run_tools        (the model decides the search_jobs tool calls)
  -> filter_dedupe --too few, retries < 2--> broaden -> fetch_agent
                   --enough--> analyse_batch (parallel, via Send) -> merge_stats
  -> write_brief -> save_memory
```

- **Typed state** (`scout/state.py`): one `TypedDict`; list fields use reducers so parallel batches can append safely.
- **Two pauses** use `interrupt()` and resume with `Command(resume=...)` on the same `thread_id` (`MemorySaver`).
- **Two routing decisions** are conditional edges in `scout/graph.py`: clarify or skip, enough postings or broaden (max 2).
- **Tool calling**: `search_jobs` is a `@tool` bound to the model, which decides which searches to run.
- **LLM extracts, Python computes**: the LLM reads each posting (relevance, skills, pay period); medians, shares and
  counts are calculated in `scout/stats.py`, so every number traces back to real postings.
- **Structured output**: all LLM results and the final brief are Pydantic models (`scout/schemas.py`).
- **Reliability**: Gemini is the primary model with Groq as fallback, with retries on malformed output.
- **Long-term memory**: a LangGraph `Store` remembers your currency/country between runs.

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                                  # then fill in your keys
```
You need: a Gemini key (`GOOGLE_API_KEY`), a Groq key (`GROQ_API_KEY`) and a free Adzuna key
(`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`). Never commit `.env`.

## Run

```bash
streamlit run app.py        # opens the web UI in your browser
pytest                      # optional: offline self-checks, no API keys needed
```
In the UI: enter a role and location, answer the clarifying questions if the agent pauses, approve or edit the
search plan, then read the brief. Use "Save this run as a sample" to write `brief.json`, `brief.md` and
`questions.json` into `samples/`.

## Project layout
```
app.py            Streamlit UI (handles both pauses)
scout/            the agent: graph.py (wiring), state.py, schemas.py, nodes/, stats.py, confidence.py, ...
tests/            offline self-checks (pytest)
samples/          two sample runs: one clear request, one ambiguous request
WRITEUP.md        one-page write-up
```

## Output
A `MarketBrief` as JSON and Markdown: summary, insights (each with a High/Medium/Low confidence tag and the number of
postings behind it), recommendations (job title, salary band, top skills), hiring outlook
(Favourable / Competitive / Hard to fill, with a reason) and run notes. Confidence thresholds and outlook rules are
documented at the top of `scout/confidence.py`.

## Edge cases handled
More than 200 postings (batched), niche roles (broaden twice, then say so), vague requests or answers (max 2 pauses,
then proceed with recorded assumptions), missing or mixed salary data (normalised to annual, excluded if implausible),
and API/LLM failures (backoff, fallback model, warnings in the brief instead of crashes).

## Known limitations
- Only Adzuna's coverage and truncated description snippets are seen, so skill counts are likely undercounted.
- The hiring outlook is a transparent heuristic over posting signals, not real talent-supply data.
- No currency conversion: pay is reported in the currency of the searched country.
- The checkpointer and memory store are in-process, so they reset when the app restarts.
- Samples in `samples/` come from live runs and will differ on a different day.
