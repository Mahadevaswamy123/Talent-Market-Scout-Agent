"""A small driver around the graph, shared by the Streamlit app.

It hides the LangGraph pause/resume mechanics behind two calls:
    step = runner.start(request)            # runs until it finishes or pauses
    step = runner.resume(thread_id, value)  # continue the SAME thread after a pause
"""
import uuid
from dataclasses import dataclass, field

from langgraph.types import Command

from scout import config
from scout.graph import build_graph


@dataclass
class Step:
    """What the caller should do next."""
    kind: str                       # "clarify" | "approve_plan" | "done"
    thread_id: str
    payload: dict = field(default_factory=dict)   # questions / plan / final state values


class ScoutRunner:
    def __init__(self, graph=None):
        self.graph = graph or build_graph()

    @staticmethod
    def _config(thread_id: str, user_id: str = "default") -> dict:
        return {"configurable": {"thread_id": thread_id, "user_id": user_id},
                "max_concurrency": config.MAX_PARALLEL_BATCHES, "recursion_limit": 100}

    def start(self, request: dict, review_plan: bool = True,
              user_id: str = "default", thread_id: str | None = None) -> Step:
        thread_id = thread_id or str(uuid.uuid4())
        self.graph.invoke({"request": request, "review_plan": review_plan},
                          self._config(thread_id, user_id))
        return self._next_step(thread_id, user_id)

    def resume(self, thread_id: str, value, user_id: str = "default") -> Step:
        self.graph.invoke(Command(resume=value), self._config(thread_id, user_id))
        return self._next_step(thread_id, user_id)

    def _next_step(self, thread_id: str, user_id: str) -> Step:
        snapshot = self.graph.get_state(self._config(thread_id, user_id))
        for task in snapshot.tasks:
            if task.interrupts:                       # the graph is paused, waiting for a human
                payload = task.interrupts[0].value
                return Step(kind=payload["type"], thread_id=thread_id, payload=payload)
        return Step(kind="done", thread_id=thread_id, payload=snapshot.values)
