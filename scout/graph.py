"""Wires the nodes into a LangGraph StateGraph.

Flow:
  START -> intake -> assess_clarity --unclear--> ask_user (PAUSE) -> assess_clarity
                                    --clear----> plan_search -> approve_plan (PAUSE, optional)
  -> fetch_agent <-> run_tools      (model-driven tool calling loop)
  -> filter_dedupe --too few (<2 retries)--> broaden -> fetch_agent
                   --enough / retries used--> analyse_batch x N (parallel, Send) -> merge_stats
  -> write_brief -> save_memory -> END

The two routing decisions the assessment asks for live in `route_after_clarity`
and `route_after_filter`; both are small, pure functions of the state.
"""
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from scout import config
from scout.nodes.analysis import analyse_batch, make_batches, merge_stats
from scout.nodes.brief import save_memory, write_brief
from scout.nodes.clarify import ask_user, assess_clarity, intake
from scout.nodes.search import (approve_plan, broaden, fallback_fetch, fetch_agent,
                                filter_dedupe, plan_search, run_tools)
from scout.state import ScoutState


# ------------------------------------------------------------------ routing
def route_after_clarity(state: ScoutState) -> str:
    """Decision 1: is the request clear? Ask the user, or go plan the search."""
    return "ask_user" if state.get("questions") else "plan_search"


def route_after_fetch_agent(state: ScoutState) -> str:
    """Keep calling tools while the model asks for them (within safe limits)."""
    last = state["fetch_messages"][-1]
    wants_tools = bool(getattr(last, "tool_calls", None))
    within_limits = (state.get("tool_loops", 0) < config.MAX_TOOL_LOOPS
                     and len(state.get("raw_postings", [])) < config.MAX_POSTINGS_FETCHED)
    if wants_tools and within_limits:
        return "run_tools"
    made_any_call = any(isinstance(m, ToolMessage) for m in state["fetch_messages"])
    if not wants_tools and not made_any_call:
        return "fallback_fetch"          # the model never searched: do it directly
    return "filter_dedupe"


def route_after_filter(state: ScoutState):
    """Decision 2: enough postings? Broaden and refetch (max twice), or analyse."""
    postings = state.get("postings", [])
    retries = state.get("retries", 0)
    if len(postings) < state["plan"]["min_postings"] and retries < config.MAX_BROADEN_RETRIES:
        return "broaden"
    if not postings:
        return "write_brief"             # nothing to analyse: brief will say so
    return make_batches(postings, state["request"]["role"])   # list of Send -> parallel map step


# ------------------------------------------------------------------ build
def build_graph(checkpointer=None, store=None):
    builder = StateGraph(ScoutState)
    for name, fn in [("intake", intake), ("assess_clarity", assess_clarity), ("ask_user", ask_user),
                     ("plan_search", plan_search), ("approve_plan", approve_plan),
                     ("fetch_agent", fetch_agent), ("run_tools", run_tools),
                     ("fallback_fetch", fallback_fetch), ("filter_dedupe", filter_dedupe),
                     ("broaden", broaden), ("analyse_batch", analyse_batch),
                     ("merge_stats", merge_stats), ("write_brief", write_brief),
                     ("save_memory", save_memory)]:
        builder.add_node(name, fn)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")
    builder.add_conditional_edges("assess_clarity", route_after_clarity,
                                  {"ask_user": "ask_user", "plan_search": "plan_search"})
    builder.add_edge("ask_user", "assess_clarity")          # re-check after the answers
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_agent")
    builder.add_conditional_edges("fetch_agent", route_after_fetch_agent,
                                  {"run_tools": "run_tools", "fallback_fetch": "fallback_fetch",
                                   "filter_dedupe": "filter_dedupe"})
    builder.add_edge("run_tools", "fetch_agent")
    builder.add_edge("fallback_fetch", "filter_dedupe")
    # route_after_filter returns a node name ("broaden"/"write_brief") or a list of Send objects
    # that fan out to analyse_batch. The map below documents (and draws) all three destinations.
    builder.add_conditional_edges("filter_dedupe", route_after_filter, {
        "broaden": "broaden", "write_brief": "write_brief", "analyse_batch": "analyse_batch"})
    builder.add_edge("broaden", "fetch_agent")
    builder.add_edge("analyse_batch", "merge_stats")
    builder.add_edge("merge_stats", "write_brief")
    builder.add_edge("write_brief", "save_memory")
    builder.add_edge("save_memory", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver(),
                           store=store or InMemoryStore())
