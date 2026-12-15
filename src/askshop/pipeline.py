"""Orchestrator: route -> retrieve -> answer -> verify -> (answer | abstain | conflict | out_of_scope), with a per-stage latency
and token record, an append-only audit log of every decision, and an escalation queue for anything a human should see."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .retrieval import AUTHORITY

ABSTAIN_MSG = "I could not find a verified answer in the knowledge base. This has been queued for a human to review."
OOS_MSG = "That question is outside what this knowledge base covers."


@dataclass
class Result:
    status: str                      # answered | conflict | abstained | out_of_scope
    answer: str = ""
    citations: list = field(default_factory=list)   # [{id, doc_id, heading, quote}]
    conflicts: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    latency: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)
    retrieved: list = field(default_factory=list)
    thread_id: str = ""              # graph runs with human review only: the handle a reviewer resumes


class JsonlLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, rec: dict):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}, ensure_ascii=False) + "\n")


class AskMyShop:
    def __init__(self, router, retriever, answerer, verifier, audit: JsonlLog | None = None, escalations: JsonlLog | None = None,
                 k: int = 10, k_cross: int = 14, use_judge: bool = True, oos_override: float | None = 0.66):
        self.router, self.retriever, self.answerer, self.verifier = router, retriever, answerer, verifier
        self.audit, self.escalations, self.k, self.k_cross, self.use_judge = audit, escalations, k, k_cross, use_judge
        self.oos_override = oos_override

    def ask(self, question: str) -> Result:
        lat, tok = {}, {"in": 0, "out": 0}

        def timed(name, fn):
            t = time.time()
            out = fn()
            lat[name] = round(time.time() - t, 3)
            return out

        def add(u):
            if u is not None:
                tok["in"] += u.in_tokens
                tok["out"] += u.out_tokens

        route, u = timed("route", lambda: self.router.route(question))
        add(u)
        if route.intent == "out_of_scope" and self.oos_override is not None:
            # Safety net for router over-refusal: if the best chunk is clearly on-topic, retrieve anyway. Measured gap: the highest
            # off-topic question scored 0.636 and the lowest answerable 0.660 (9 off-topic samples, so the margin is thin). A wrong
            # override is harmless because the verifier still abstains when the sources do not contain an answer.
            top = self.retriever.top_score(route.query or question)
            if top >= self.oos_override:
                route.intent = "product"
        if route.intent == "out_of_scope":
            return self._finish(question, route, Result("out_of_scope", OOS_MSG, reasons=["out_of_scope"]), lat, tok, escalate=False)
        soft = {"product": route.product} if route.product else None  # a hint, never an exclusion (see Retriever.search)
        k = self.k_cross if route.intent == "cross" else self.k
        hits = timed("retrieve", lambda: self.retriever.search(route.query or question, k, None, authority=AUTHORITY if route.intent == "rules" else {}, soft=soft))
        if not hits:
            return self._finish(question, route, Result("abstained", ABSTAIN_MSG, reasons=["no_retrieval"]), lat, tok, True)
        ans, u = timed("answer", lambda: self.answerer.answer(question, hits))
        add(u)
        verdict, u = timed("verify", lambda: self.verifier.verify(ans, hits, self.use_judge, question))
        add(u)
        retrieved = [{"chunk_id": h.chunk_id, "ranks": h.ranks, "type": h.doc_type} for h in hits]
        if not verdict.ok:
            return self._finish(question, route, Result("abstained", ABSTAIN_MSG, reasons=verdict.reasons, retrieved=retrieved), lat, tok, True, ans)
        by_id = {f"S{i}": h for i, h in enumerate(hits, 1)}
        cites = [{"id": c["id"], "chunk_id": by_id[c["id"]].chunk_id, "doc_id": by_id[c["id"]].doc_id, "heading": by_id[c["id"]].heading, "quote": c.get("quote", "")}
                 for c in ans.citations if c.get("id") in by_id]
        status = "conflict" if ans.conflicts else "answered"
        return self._finish(question, route, Result(status, ans.text, cites, ans.conflicts, [], retrieved=retrieved), lat, tok, status == "conflict", ans)

    def _finish(self, question, route, res: Result, lat, tok, escalate, ans=None) -> Result:
        res.latency, res.tokens = {**lat, "total": round(sum(lat.values()), 3)}, tok
        rec = {"question": question, "route": {"intent": route.intent, "product": route.product, "query": route.query, "fallback": route.fallback},
               "status": res.status, "reasons": res.reasons, "retrieved": res.retrieved, "latency": res.latency, "tokens": tok,
               "answer": res.answer if res.status in ("answered", "conflict") else "", "conflicts": res.conflicts,
               "cited": [c["id"] for c in res.citations]}
        if self.audit:
            self.audit.write(rec)
        if escalate and self.escalations:
            self.escalations.write({"question": question, "status": res.status, "reasons": res.reasons,
                                    "draft": (ans.text if ans else "")[:600], "conflicts": res.conflicts})
        return res
