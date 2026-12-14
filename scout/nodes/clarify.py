"""Steps 1-2: intake the request and, when needed, pause to ask the user.

Important LangGraph detail: when a run is resumed after `interrupt()`, the
node that called it is re-executed FROM ITS FIRST LINE. So everything before the
`interrupt()` call must be cheap and free of side effects. In `ask_user` the
only thing before the interrupt is reading state; the LLM call comes after.
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from scout import config as settings, prompts
from scout.llm import LLMError, invoke_structured
from scout.schemas import ClarityCheck, HiringRequest, UpdatedRequest

# A bare word like "Engineer" spans many professions. We do not trust the LLM alone
# to catch these, so a cheap rule guarantees the clarifying pause for them.
GENERIC_ROLES = {"engineer", "developer", "manager", "analyst", "consultant", "specialist",
                 "executive", "officer", "associate", "scientist", "designer", "technician"}


def intake(state: dict, config: RunnableConfig, *, store=None) -> dict:
    """Validate the incoming request and load remembered preferences (long-term memory)."""
    request = HiringRequest.model_validate(state["request"]).model_dump()
    request["role"], request["location"] = request["role"].strip(), request["location"].strip()

    user_id = config["configurable"].get("user_id", "default")
    preferences = {}
    if store is not None:
        saved = store.get(("preferences", user_id), "profile")
        preferences = saved.value if saved else {}

    assumptions = []
    if not request.get("currency") and preferences.get("currency"):
        request["currency"] = preferences["currency"]
        assumptions.append(f"Used remembered currency preference: {preferences['currency']}.")
    return {"request": request, "preferences": preferences, "clarify_rounds": 0,
            "retries": 0, "assumptions": assumptions}


def assess_clarity(state: dict) -> dict:
    """Decide whether we can search now, or must ask the user. Fills `questions`."""
    request = state["request"]
    rounds = state.get("clarify_rounds", 0)

    # Rule-based guards first: they are free, instant and predictable.
    missing = []
    if not request["role"]:
        missing.append("Which job role should we research (for example: Data Analyst, Registered Nurse)?")
    if not request["location"]:
        missing.append("Which city, state or country should we look in?")
    if missing:
        return {"questions": missing[:3]}

    if rounds >= settings.MAX_CLARIFY_ROUNDS:
        # The user has been asked enough. Stop pausing and carry on with stated assumptions.
        return {"questions": [], "assumptions": [
            f"Proceeded after {rounds} clarification round(s) with the request as understood."]}

    if request["role"].lower() in GENERIC_ROLES and rounds == 0:
        return {"questions": [
            f"'{request['role']}' covers many professions. Which kind do you mean "
            "(for example software, civil, mechanical, electrical, data)?"]}

    try:
        check = invoke_structured(ClarityCheck, [
            SystemMessage(prompts.CLARITY_SYSTEM),
            HumanMessage(json.dumps({
                "request": request,
                "answers_so_far": state.get("qa_log", []),
                "remembered_preferences": state.get("preferences", {}),
                "pauses_used": rounds}))])
    except LLMError as exc:
        # Degrade gracefully: role and location are both present, so treat as clear.
        return {"questions": [], "warnings": [f"Clarity check skipped, LLM unavailable: {exc}"[:200]]}

    questions = [] if check.is_clear else (check.questions[:3] or
                                           ["Can you tell us more about the role and exact location?"])
    return {"questions": questions}


def ask_user(state: dict) -> dict:
    """PAUSE the graph, show the questions, and resume with the user's answers."""
    questions = state["questions"]

    # --- the graph stops here until the caller sends Command(resume=answers) ---
    answers = interrupt({"type": "clarify", "questions": questions})

    if isinstance(answers, dict):                        # tolerate {question: answer}
        answers = [answers.get(q, "") for q in questions]
    answers = [str(a).strip() or "(no answer)" for a in answers]
    answers += ["(no answer)"] * (len(questions) - len(answers))
    qa = [{"question": q, "answer": a} for q, a in zip(questions, answers)]

    try:
        merged = invoke_structured(UpdatedRequest, [
            SystemMessage(prompts.MERGE_ANSWERS_SYSTEM),
            HumanMessage(json.dumps({"current_request": state["request"], "qa": qa}))])
        request = HiringRequest(**merged.model_dump(exclude={"assumptions"})).model_dump()
        assumptions, warnings = merged.assumptions, []
    except LLMError as exc:
        # Fallback: keep the request and attach the raw answers as notes for the planner.
        request = dict(state["request"])
        request["notes"] = ((request.get("notes") or "") + " | " +
                            "; ".join(f"{x['question']} -> {x['answer']}" for x in qa)).strip(" |")
        assumptions, warnings = [], [f"Could not merge answers with the LLM ({str(exc)[:300]})"]

    return {"request": request, "qa_log": qa, "assumptions": assumptions, "warnings": warnings,
            "clarify_rounds": state.get("clarify_rounds", 0) + 1, "questions": []}
