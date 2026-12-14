# Architecture

Diagrams are Mermaid, so GitHub renders them. Every node and edge below matches `scout/graph.py`.

## 1\. The graph

Legend: **orange** = pause for the human, **blue diamond** = routing decision made in the graph,
**green** = LLM call, **grey** = pure Python, **purple** = jobs API tool.

```mermaid
flowchart TD
    START([START]) --> intake["intake<br/>validate request, load memory"]
    intake --> assess["assess_clarity<br/>rules + LLM: is it clear?"]
    assess --> D1{"route_after_clarity<br/>questions to ask?"}
    D1 -- "yes" --> ask["ask_user<br/>interrupt: show 1-3 questions"]
    ask -- "Command(resume=answers)" --> assess
    D1 -- "no, clear" --> plan["plan_search<br/>titles, location, country, dates"]
    plan --> approve["approve_plan<br/>interrupt: approve or edit plan"]
    approve -- "Command(resume=plan)" --> fetch["fetch_agent<br/>LLM decides search_jobs calls"]
    fetch --> D2{"route_after_fetch_agent"}
    D2 -- "model asked for tools" --> tools["run_tools<br/>executes search_jobs (Adzuna)"]
    tools --> fetch
    D2 -- "model never searched" --> fallback["fallback_fetch<br/>search plan titles directly"]
    D2 -- "done / limits reached" --> filter["filter_dedupe<br/>remove duplicates + off-topic titles"]
    fallback --> filter
    filter --> D3{"route_after_filter<br/>enough postings?"}
    D3 -- "too few and retries < 2" --> broaden["broaden<br/>more titles, wider dates / radius"]
    broaden --> fetch
    D3 -- "enough, or retries used up" --> batch["analyse_batch x N<br/>parallel via Send, 40 postings each"]
    D3 -- "zero postings" --> brief
    batch --> merge["merge_stats<br/>median, quartiles, shares, skills"]
    merge --> brief["write_brief<br/>insights, outlook, narrative"]
    brief --> mem["save_memory<br/>remember currency, country"]
    mem --> END([END])

    classDef pause fill:#ffe0b2,stroke:#e65100,stroke-width:2px;
    classDef llm fill:#c8e6c9,stroke:#2e7d32;
    classDef py fill:#eceff1,stroke:#546e7a;
    classDef tool fill:#e1bee7,stroke:#6a1b9a;
    classDef decision fill:#bbdefb,stroke:#1565c0,stroke-width:2px;
    class ask,approve pause;
    class assess,plan,fetch,batch,brief llm;
    class intake,filter,broaden,merge,mem,fallback py;
    class tools tool;
    class D1,D2,D3 decision;
```

The two routing decisions the assignment asks for are **D1** (clarify or skip) and **D3** (enough postings, or broaden and
fetch again at most twice). **D2** is a loop guard for the tool-calling loop.

## 2\. How the pause and resume work

```mermaid
sequenceDiagram
    actor U as User (Streamlit UI)
    participant R as ScoutRunner
    participant G as LangGraph graph
    participant C as MemorySaver (checkpointer)
    U->>R: start({role: "Engineer", location: "Texas"})
    R->>G: invoke(input, thread_id = T1)
    G->>G: intake, assess_clarity (vague role)
    G->>C: save state under T1
    G-->>R: paused at interrupt(questions)
    R-->>U: Step(kind="clarify", questions)
    U->>R: resume(T1, ["Software, Austin"])
    R->>G: invoke(Command(resume=answers), thread_id = T1)
    G->>C: load state for T1
    G->>G: ask_user restarts, interrupt() now RETURNS the answers
    G->>G: merge answers, assess_clarity (clear), plan_search
    G->>C: save state, paused at approve_plan
    G-->>R: paused at interrupt(plan)
    R-->>U: Step(kind="approve_plan", plan)
    U->>R: resume(T1, {approved, edits})
    R->>G: invoke(Command(resume=...), thread_id = T1)
    G->>G: fetch, analyse in parallel, write_brief
    G-->>R: finished
    R-->>U: Step(kind="done", brief + markdown)
```

Key point to remember: on resume the paused node runs again **from its first line**, so nothing expensive or
side-effecting may happen before `interrupt()`.

## 3\. Parallel analysis \(map\-reduce with Send\)

```mermaid
flowchart LR
    F["filter_dedupe<br/>450 postings"] --> S{{"make_batches<br/>Send x 12"}}
    S --> B1["analyse_batch 1<br/>40 postings"]
    S --> B2["analyse_batch 2<br/>40 postings"]
    S --> B3["... up to 12"]
    B1 --> R["batch_facts<br/>reducer: append"]
    B2 --> R
    B3 --> R
    R --> M["merge_stats<br/>Python statistics"]
```

At most 3 batches run at once (`max_concurrency`), to stay inside free-tier rate limits.

## 4\. Who does what: LLM vs Python

```mermaid
flowchart LR
    subgraph LLM["LLM (Gemini, Groq fallback) - judges and writes"]
      a1["Is the request clear?"]
      a2["Search plan"]
      a3["Which tool calls to make"]
      a4["Per posting: relevant? skills? pay period?"]
      a5["Summary, job title, outlook reason"]
    end
    subgraph PY["Plain Python - counts and decides"]
      b1["Dedupe, title filter"]
      b2["Annualise pay, median, quartiles"]
      b3["Skill counts, once per posting, variants merged"]
      b4["Confidence tags (High / Medium / Low)"]
      b5["Hiring outlook rating"]
    end
    LLM --> PY
    PY --> OUT["MarketBrief (Pydantic) -> JSON + Markdown"]
```

This split is why every number in the brief traces back to real postings.

## 5\. State fields \(the `ScoutState` TypedDict)

| Group | Fields | Notes |
| ----- | ------ | ----- |
| Input | `request`, `preferences`, `review_plan` | `preferences` comes from the long-term Store |
| Clarify | `clarify_rounds`, `questions`, `qa_log`*, `assumptions`* | pause count is capped at 2 |
| Plan and fetch | `plan`, `retries`, `fetch_messages`, `tool_loops`, `raw_postings`*, `api_totals`*, `postings` | `retries` max 2 |
| Analysis | `batch_facts`\*, `stats` | `batch_facts` is written by parallel workers |
| Output | `brief`, `markdown`, `warnings`\* |  |

`*` = reducer field (`operator.add`): updates are appended, never overwritten.

## 6\. Failure handling at a glance

| What fails | What happens |
| ---------- | ------------ |
| Jobs API 429 / timeout / 5xx | retry with 1s, 2s, 4s backoff; then an `error` string, never an exception |
| LLM returns malformed output | retry, then the Groq fallback, then rules or template text, plus a warning in the brief |
| Model never calls the tool | `fallback_fetch` searches the plan's titles directly |
| Too few postings | broaden (max 2), then continue and say so in the brief |
| Vague request or answer | at most 2 pauses, then proceed with recorded assumptions |
| No usable pay data | "no benchmark" insight; no salary band is invented |
