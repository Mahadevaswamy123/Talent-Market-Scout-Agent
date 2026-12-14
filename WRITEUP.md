# Talent Market Scout Agent: Write-up

## Architecture
A LangGraph `StateGraph` over one typed state (`ScoutState`) holding the request, Q&A, search plan, postings, per-posting
facts, statistics and the brief. List fields use reducers so parallel batch workers append instead of overwrite.

`intake -> assess_clarity -> (ask_user) -> plan_search -> approve_plan -> fetch_agent <-> run_tools -> filter_dedupe ->
(broaden) -> analyse_batch x N -> merge_stats -> write_brief`

- **Routing is in the graph:** `route_after_clarity` (ask or skip) and `route_after_filter` (broaden at most twice, or
  analyse) are small pure functions of the state, so they are easy to test and explain.
- **The model does the tool calling:** `search_jobs` is a `@tool` bound to the model, which picks titles and pages. If it
  makes no calls, a direct search runs so the pipeline never stalls.
- **LLM extracts, Python computes:** the LLM only reads each posting (relevance, skills, pay period). Medians, quartiles,
  shares and counts come from plain Python (`stats.py`), so every number traces to real postings.
- **Confidence and outlook are rules:** High >= 30 postings, Medium 10-29, Low < 10 (pay drops a level if the spread is
  wide). The outlook scores demand signals; the LLM only writes the reason.
- **Reliability:** every LLM result is a Pydantic model; malformed output is retried, then sent to Groq after Gemini, then
  to template text, with a warning in the brief. Analysis runs in parallel batches of 40 using `Send`.

## Human-in-the-loop
The agent pauses twice with `interrupt()`:
1. **Clarify (`ask_user`)**: a rule catches bare roles like "Engineer" and an LLM check catches other vague requests. It
   shows 1-3 questions, then re-checks. After two rounds it proceeds and records assumptions, so it cannot loop forever.
2. **Approve the plan (`approve_plan`)**: the user can edit titles, location and date range before any API call.

`MemorySaver` stores the state under a `thread_id`; the UI resumes with `Command(resume=answers)` on the same thread and
`interrupt()` returns the answers. The paused node restarts from its first line on resume, so `ask_user` does only cheap
work before the `interrupt()` and calls the LLM after it.

## Failure modes
- **Coverage:** only Adzuna is searched, and it returns short description snippets, so skill counts are undercounted.
- **Sparse pay:** many postings disclose no pay and Adzuna's estimates are ignored on purpose, so salary samples can be
  small. There is no currency conversion.
- **Outlook is a heuristic:** there is no talent-supply data, so "Hard to fill" reflects demand signals, not a measured
  shortage. With under 10 relevant postings it says the evidence is thin.
- **Relevance and location:** a title filter then an LLM judge relevance, and either can misjudge borderline postings. The
  country comes from an LLM guess ("Bangalore" -> India); the plan-approval pause is there to catch mistakes.
- **In-memory state** resets on restart, and free-tier LLM limits slow large runs.
- *(Add anything you observe in your own sample runs.)*

## What's next
- A second jobs source with cross-source de-duplication, and full descriptions for better skill coverage.
- Real talent-supply data so the outlook is evidence-based.
- A persistent checkpointer and store (SQLite/Postgres) so runs and preferences survive restarts.
- A hand-checked evaluation set of roles to measure relevance and skill-extraction accuracy.
