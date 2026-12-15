"""LangGraph orchestrator for Ask-My-Shop.

Same four agents (Router, Retriever, Answerer, Verifier), same decisions as `pipeline.AskMyShop.ask`; only the control flow
changes: a hand-written if/else chain becomes an explicit state graph.

    route --(out_of_scope)--> finish_out_of_scope
      |
      +--> retrieve --(no hits)--> finish_no_retrieval
                |
                +--> answer --> verify --(ok)--> finish_answered
                                   |
                                   +--(failed)--> finish_abstained
    Every finish_* node -> [human_review, optional] -> END

Why a graph at all: each stage is a named node with a typed state, so routing decisions are inspectable, a stage can be
swapped or retried alone, and a human-review pause (`interrupt`) can sit on the escalation path with a checkpointer.
What it does NOT change: the verifier still decides, model output is still untrusted input, and `parity` tests assert this
graph returns the same Result as the plain pipeline on every scenario."""
import time
import uuid
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from .pipeline import ABSTAIN_MSG, OOS_MSG, AskMyShop, Result
from .retrieval import AUTHORITY


ALLOWED_TYPES = [("askshop.agents", "Route"), ("askshop.agents", "Answer"), ("askshop.agents", "Verdict"),
                 ("askshop.store", "Hit"), ("askshop.pipeline", "Result")]


def durable_checkpointer(path):
    """SQLite checkpointer so a run paused for human review survives a restart. The serializer allowlist names exactly the
    types that may be rebuilt from the file: without it LangGraph warns that unregistered types "will be blocked in a future
    version", i.e. a library upgrade would silently strand every waiting review."""
    import sqlite3

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False), serde=JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_TYPES))


class GraphState(TypedDict, total=False):
    question: str
    route: Any            # agents.Route
    hits: list            # store.Hit
    answer: Any           # agents.Answer
    verdict: Any          # agents.Verdict
    lat: dict             # per-stage seconds
    tok: dict             # {"in": int, "out": int}
    result: Result
    escalated: bool       # did this run land on the escalation queue
    review: dict          # human decision, only when human_review is on


class GraphAskMyShop:
    """Drop-in for AskMyShop: same constructor arguments (pass an existing AskMyShop as `core`), same `.ask()` return type."""

    def __init__(self, core: AskMyShop, human_review: bool = False, checkpointer=None):
        self.core = core
        self.human_review = human_review
        if human_review and checkpointer is None:
            checkpointer = MemorySaver()  # an interrupt needs somewhere to park the state
        self.graph = self._build().compile(checkpointer=checkpointer)

    # ---- nodes -------------------------------------------------------------------------------------------------------
    @staticmethod
    def _tick(state, name, t0):
        return {**state.get("lat", {}), name: round(time.time() - t0, 3)}

    @staticmethod
    def _tokens(state, usage):
        tok = dict(state.get("tok", {"in": 0, "out": 0}))
        if usage is not None:
            tok["in"] += usage.in_tokens
            tok["out"] += usage.out_tokens
        return tok

    def _route(self, state: GraphState):
        c, q = self.core, state["question"]
        t0 = time.time()
        route, usage = c.router.route(q)
        if route.intent == "out_of_scope" and c.oos_override is not None:
            # same safety net as the plain pipeline: the router sometimes over-refuses; a clearly on-topic best chunk overrides it
            if c.retriever.top_score(route.query or q) >= c.oos_override:
                route.intent = "product"
        return {"route": route, "lat": self._tick(state, "route", t0), "tok": self._tokens(state, usage)}

    def _retrieve(self, state: GraphState):
        c, route, q = self.core, state["route"], state["question"]
        t0 = time.time()
        soft = {"product": route.product} if route.product else None  # a hint, never an exclusion
        k = c.k_cross if route.intent == "cross" else c.k
        hits = c.retriever.search(route.query or q, k, None, authority=AUTHORITY if route.intent == "rules" else {}, soft=soft)
        return {"hits": hits, "lat": self._tick(state, "retrieve", t0)}

    def _answer(self, state: GraphState):
        t0 = time.time()
        ans, usage = self.core.answerer.answer(state["question"], state["hits"])
        return {"answer": ans, "lat": self._tick(state, "answer", t0), "tok": self._tokens(state, usage)}

    def _verify(self, state: GraphState):
        t0 = time.time()
        verdict, usage = self.core.verifier.verify(state["answer"], state["hits"], self.core.use_judge, state["question"])
        return {"verdict": verdict, "lat": self._tick(state, "verify", t0), "tok": self._tokens(state, usage)}

    def _finish(self, state, res: Result, escalate: bool, ans=None):
        out = self.core._finish(state["question"], state["route"], res, state.get("lat", {}), state.get("tok", {"in": 0, "out": 0}), escalate, ans)
        return {"result": out, "escalated": escalate}

    def _finish_oos(self, state):
        return self._finish(state, Result("out_of_scope", OOS_MSG, reasons=["out_of_scope"]), escalate=False)

    def _finish_no_retrieval(self, state):
        return self._finish(state, Result("abstained", ABSTAIN_MSG, reasons=["no_retrieval"]), escalate=True)

    def _finish_abstained(self, state):
        retrieved = [{"chunk_id": h.chunk_id, "ranks": h.ranks, "type": h.doc_type} for h in state["hits"]]
        res = Result("abstained", ABSTAIN_MSG, reasons=state["verdict"].reasons, retrieved=retrieved)
        return self._finish(state, res, escalate=True, ans=state["answer"])

    def _finish_answered(self, state):
        hits, ans = state["hits"], state["answer"]
        by_id = {f"S{i}": h for i, h in enumerate(hits, 1)}
        cites = [{"id": c["id"], "chunk_id": by_id[c["id"]].chunk_id, "doc_id": by_id[c["id"]].doc_id, "heading": by_id[c["id"]].heading,
                  "quote": c.get("quote", "")} for c in ans.citations if c.get("id") in by_id]
        retrieved = [{"chunk_id": h.chunk_id, "ranks": h.ranks, "type": h.doc_type} for h in hits]
        status = "conflict" if ans.conflicts else "answered"
        res = Result(status, ans.text, cites, ans.conflicts, [], retrieved=retrieved)
        return self._finish(state, res, escalate=status == "conflict", ans=ans)

    def _human_review(self, state: GraphState):
        """Pause the run on the escalation path. The reviewer's decision is recorded; it never rewrites the answer the user saw."""
        res = state["result"]
        decision = interrupt({"question": state["question"], "status": res.status, "reasons": res.reasons, "conflicts": res.conflicts})
        if self.core.audit:
            self.core.audit.write({"question": state["question"], "review": decision})
        return {"review": decision}

    # ---- edges -------------------------------------------------------------------------------------------------------
    @staticmethod
    def _after_route(state):
        return "finish_out_of_scope" if state["route"].intent == "out_of_scope" else "retrieve"

    @staticmethod
    def _after_retrieve(state):
        return "answer" if state["hits"] else "finish_no_retrieval"

    @staticmethod
    def _after_verify(state):
        return "finish_answered" if state["verdict"].ok else "finish_abstained"

    def _after_finish(self, state):
        return "human_review" if (self.human_review and state.get("escalated")) else END

    def _build(self) -> StateGraph:
        g = StateGraph(GraphState)
        for name, fn in [("route", self._route), ("retrieve", self._retrieve), ("answer", self._answer), ("verify", self._verify),
                         ("finish_out_of_scope", self._finish_oos), ("finish_no_retrieval", self._finish_no_retrieval),
                         ("finish_abstained", self._finish_abstained), ("finish_answered", self._finish_answered)]:
            g.add_node(name, fn)
        g.set_entry_point("route")
        g.add_conditional_edges("route", self._after_route, {"finish_out_of_scope": "finish_out_of_scope", "retrieve": "retrieve"})
        g.add_conditional_edges("retrieve", self._after_retrieve, {"answer": "answer", "finish_no_retrieval": "finish_no_retrieval"})
        g.add_edge("answer", "verify")
        g.add_conditional_edges("verify", self._after_verify, {"finish_answered": "finish_answered", "finish_abstained": "finish_abstained"})
        finishes = ["finish_out_of_scope", "finish_no_retrieval", "finish_abstained", "finish_answered"]
        if self.human_review:
            g.add_node("human_review", self._human_review)
            g.add_edge("human_review", END)
            for f in finishes:
                g.add_conditional_edges(f, self._after_finish, {"human_review": "human_review", END: END})
        else:
            for f in finishes:
                g.add_edge(f, END)
        return g

    # ---- public API --------------------------------------------------------------------------------------------------
    def ask(self, question: str, thread_id: str | None = None) -> Result:
        """Answer one question. With human review on, every run gets its own thread (returned on `Result.thread_id`); passing an
        id that is still waiting for a reviewer is refused, because starting over on it would silently discard that review."""
        cfg = None
        if self.human_review:
            thread_id = thread_id or uuid.uuid4().hex
            if self.pending_review(thread_id) is not None:
                raise RuntimeError(f"thread {thread_id} is waiting for a human reviewer; resume it or use a new thread")
            cfg = {"configurable": {"thread_id": thread_id}}
        out = self.graph.invoke({"question": question, "lat": {}, "tok": {"in": 0, "out": 0}}, cfg)
        res = out["result"]
        if self.human_review:
            res.thread_id = thread_id
        return res

    def pending_review(self, thread_id: str):
        """The payload a human reviewer would see, or None if the run is not paused."""
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return snap.tasks[0].interrupts[0].value if snap.tasks and snap.tasks[0].interrupts else None

    def resume(self, thread_id: str, decision: dict) -> dict:
        out = self.graph.invoke(Command(resume=decision), {"configurable": {"thread_id": thread_id}})
        return out["review"]

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
