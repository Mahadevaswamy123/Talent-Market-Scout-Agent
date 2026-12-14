# Talent Market Scout Agent: Write-up

You type a role and a location. The agent asks about anything unclear, pulls real job postings from Adzuna, and returns a
short brief on demand, pay, skills and how hard the role is to hire. It uses LangGraph, LangChain, Gemini (Groq as
backup) and a small Streamlit page. I used AI coding tools to build it and went through each part so I can explain it.

## Architecture
I built the agent as a map of small steps instead of one big prompt. Each step is a node in a LangGraph graph, and all
steps share one typed state: the request, the questions and answers, the search plan, the postings, the statistics and the
brief. Fields that several steps write to (like warnings) append instead of overwrite, so parallel batches don't lose data.

```mermaid
graph TD
    begin([start]) --> intake
    intake --> assess_clarity
    assess_clarity -. "unclear" .-> ask_user
    ask_user --> assess_clarity
    assess_clarity -. "clear" .-> plan_search
    plan_search --> approve_plan
    approve_plan --> fetch_agent
    fetch_agent -. "tool calls" .-> run_tools
    run_tools --> fetch_agent
    fetch_agent -. "no search made" .-> fallback_fetch
    fetch_agent -. "done" .-> filter_dedupe
    fallback_fetch --> filter_dedupe
    filter_dedupe -. "too few, max 2 times" .-> broaden
    broaden --> fetch_agent
    filter_dedupe -. "enough" .-> analyse_batch
    filter_dedupe -. "no postings" .-> write_brief
    analyse_batch --> merge_stats
    merge_stats --> write_brief
    write_brief --> save_memory
    save_memory --> finish([end])
    classDef pause fill:#ffe0b2,stroke:#e65100,stroke-width:2px
    class ask_user,approve_plan pause
```

*The graph as built in the code. Solid arrows are fixed steps, dotted arrows are routing decisions made in the graph.
The orange steps `ask_user` and `approve_plan` are the two pauses, and `analyse_batch` runs in parallel, once per batch of 40 postings.*

Flow: intake, check clarity, plan the search, fetch postings, check there are enough, analyse, write the brief. The graph
itself makes the two key decisions:
1. **Is the request clear?** If not, ask the user; if yes, skip to planning.
2. **Are there enough postings?** If not, broaden the search and fetch again, at most twice, then continue and say so.

The jobs API is a LangChain tool and the model chooses which titles to search. The main design choice is the split of
work: **the AI reads and judges, plain Python counts.** The AI marks each posting relevant or not and extracts its skills.
Medians, shares and counts are computed in code, so every number traces back to real postings. Confidence follows a
simple rule: 30+ postings is High, 10 to 29 Medium, fewer Low, and pay drops a level when salaries vary widely.

## Human-in-the-loop
The agent pauses twice. If the request is vague (a bare "Engineer", or no location) it shows one to three questions and
waits. It also shows the search plan so the user can approve or edit it before any search runs. After the user answers,
the run continues from where it stopped, because the graph saves its state under a thread id and the answer is sent back
on the same thread. A paused step re-runs from its first line on resume, so I keep that step cheap before the pause. If an answer is still vague
after two rounds, the agent stops asking and records its assumptions.

## Failure modes
- **Pay data is thin.** In my Bangalore test only 2 of 37 postings stated a salary, so the pay figure rests on very
  little. It is tagged Low confidence, but it is still weak. Adzuna's own estimates are ignored on purpose.
- **Skills can be missed.** Adzuna returns only a short snippet of each posting, so skills are undercounted. In my first
  real run the skills step also failed because of how I defined its output format; I simplified it and made errors fully
  visible in the run notes.
- **The outlook is a rule of thumb.** I have no data on how many candidates exist, so "Hard to fill" comes from posting
  signals (volume, skills demanded, freshness, pay spread).
- **Judgement errors.** The AI can mislabel a borderline posting, and the country is guessed from the location text; the
  plan approval step helps catch that.
- State is kept in memory, so a restart clears paused runs and saved preferences.

## What's next
- A second jobs source with de-duplication, plus full job descriptions for better skill counts.
- Real talent-supply data so the outlook rests on evidence.
- A database for runs and preferences so they survive restarts.
- A small set of hand-checked roles to measure how accurate relevance and skill extraction really are.
- Deploy the app to a public link.
