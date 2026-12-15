# Ask-My-Shop, LangGraph orchestrator

The Ask-My-Shop pipeline (route, retrieve, answer, verify, with abstain / conflict / out-of-scope outcomes) re-expressed as a
LangGraph state machine. The four agents, the retriever and the verifier are reused unchanged from [`ask-my-shop`](https://github.com/nishanth-salomon/ask-my-shop);
only the control flow is new (`src/askshop/graph.py`).

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	route(route)
	retrieve(retrieve)
	answer(answer)
	verify(verify)
	finish_out_of_scope(finish_out_of_scope)
	finish_no_retrieval(finish_no_retrieval)
	finish_abstained(finish_abstained)
	finish_answered(finish_answered)
	__end__([<p>__end__</p>]):::last
	__start__ --> route;
	answer --> verify;
	retrieve -.-> answer;
	retrieve -.-> finish_no_retrieval;
	route -.-> finish_out_of_scope;
	route -.-> retrieve;
	verify -.-> finish_abstained;
	verify -.-> finish_answered;
	finish_abstained --> __end__;
	finish_answered --> __end__;
	finish_no_retrieval --> __end__;
	finish_out_of_scope --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
Dotted arrows are conditional edges. With `human_review=True`, every escalating `finish_*` node also routes through a
`human_review` node that pauses the run (`interrupt`) until a person resumes it.

## What was verified (all offline, scripted fake LLM, no API cost)
- **Parity:** 16 scenarios run through both the plain pipeline and the graph with identical fakes: happy path, fabricated quote,
  number not in source, unknown source, tag without quote, insufficient context, judge veto, judge unparseable, conflict,
  out of scope, bad router output, out-of-scope override on and off, soft product hint, cross intent, judge off.
  For each, the Result (status, answer, citations, reasons, conflicts, retrieved), the order of LLM calls and the audit and
  escalation log records are equal.
- **The parity tests can fail:** three deliberate bugs in the graph (verifier failure treated as OK; out-of-scope override
  removed; judge flag ignored) were each caught (8, 1 and 8 failing tests); the restored graph passes.
- **Human review:** an escalated run pauses, shows the reviewer the reasons, resumes with a decision, and the decision is
  written to the audit log. Clean answers do not pause.
- **Durability (added after an architecture review):** pause and resume across two real processes under `LANGGRAPH_STRICT_MSGPACK=true`, with an explicit
  serializer allowlist (`durable_checkpointer`). Removing the allowlist makes the test fail. Each human-review run now gets its own thread id
  (`Result.thread_id`), and a thread that is still waiting for a reviewer is refused instead of silently overwritten (that was a real defect).
- Full suite: 69 passed, 6 skipped (the Postgres store tests skip when the pgvector container is not running).
- See `freelance/invoice-extractor-langgraph/ARCHITECTURE-REVIEW.md` for the review of this build and its sibling.

## What was NOT verified
- **No live run.** Parity is proven on scripted fakes, not on the 77-question live evaluation. Live Claude output is
  non-deterministic, so a live comparison would measure noise as well as the port; it would cost roughly 77 questions x about
  6,000 input tokens per pipeline.
- Postgres/pgvector path not exercised in this folder (container not running).
- Default human-review checkpointer is in-memory (tests); `durable_checkpointer(path)` gives SQLite. A Postgres checkpointer is not wired.

## Honest trade-offs (measured here)
| | Plain pipeline | LangGraph |
|---|---|---|
| Orchestration code | about 58 lines (`ask` + `_finish`) | 181 lines (`graph.py`) |
| Overhead per question, fake LLM | 0.16 ms (p50) | 2.62 ms (p50), about 2.5 ms more |
| Against a live model call | about 5,000-6,000 ms per question (README of the original) | overhead is under 0.1% |
| Stage visibility | read the code | named nodes, rendered diagram, per-node state |
| Pause for a human mid-run | would need hand-built persistence | `interrupt` + checkpointer |

**When I would use the graph:** long-running or branching flows, a human approval step that must survive a restart, several
people editing the flow, or needing replay and tracing of each step. **When I would not:** a short linear flow with no
persistence need (this one, without the review step, is about 35 lines of plain Python that anyone can read top to bottom).
The port earned its place only through the review pause; for routing alone it is more code for the same decisions.

## Run
```
pip install -r requirements.txt
python -m pytest tests -q
```
Use: `GraphAskMyShop(existing_AskMyShop)` is a drop-in with the same `.ask(question)` result; pass `human_review=True` for the pause.
