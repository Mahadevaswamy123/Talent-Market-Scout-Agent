"""The graph state: the one shared object every node reads from and writes to.

Plain dicts are used for nested data (request, plan, postings) because they
serialise cleanly into the checkpointer; Pydantic models validate them at the
edges (see schemas.py).

Fields with `Annotated[..., operator.add]` are *reducers*: when several nodes
(or parallel batches) write the field, results are appended rather than
overwritten.
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage


class ScoutState(TypedDict, total=False):
    # --- Step 1: intake ---
    request: dict                     # HiringRequest as dict: role, location, seniority, ...
    preferences: dict                 # long-term memory: e.g. {"currency": "INR"}
    review_plan: bool                 # True = pause so the user can approve/edit the search plan

    # --- Step 2: clarify (human-in-the-loop) ---
    clarify_rounds: int               # how many times we have paused to ask
    questions: list[str]              # questions currently shown to the user
    qa_log: Annotated[list[dict], operator.add]   # every question + answer, for run notes
    assumptions: Annotated[list[str], operator.add]  # things we assumed

    # --- Step 3: plan and fetch ---
    plan: dict                        # SearchPlan as dict
    retries: int                      # broaden attempts used (max 2)
    fetch_messages: list[AnyMessage]  # model <-> tool conversation for the current fetch round
    tool_loops: int                   # model/tool round trips used in this round
    raw_postings: Annotated[list[dict], operator.add]  # everything fetched, with duplicates
    api_totals: Annotated[list[int], operator.add]     # "total matches" the API reported per query
    postings: list[dict]              # deduped + title-filtered postings used for analysis

    # --- Step 4: analysis (parallel batches write here) ---
    batch_facts: Annotated[list[dict], operator.add]   # per-posting facts from the LLM
    stats: dict                       # computed market statistics (pure Python)

    # --- Step 5: output ---
    brief: dict                       # MarketBrief as dict
    markdown: str                     # readable version of the brief
    warnings: Annotated[list[str], operator.add]       # failures we survived
