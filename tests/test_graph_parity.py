"""Parity: the LangGraph orchestrator must make exactly the same decisions as the hand-written pipeline.

Each scenario builds the SAME scripted fake LLM twice, runs one question through each orchestrator, and compares:
the Result (status, answer, citations, reasons, conflicts, retrieved), the order of LLM calls (no extra or missing calls),
and the audit / escalation log records (timestamps and latencies removed). No network, no cost."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("langgraph")
from test_agents_pipeline import EMB, OK_JUDGE, answer_for, build, j, kb, route  # noqa: E402,F401
from askshop.graph import GraphAskMyShop  # noqa: E402
from askshop.llm import FakeLLM  # noqa: E402

ANS13 = answer_for("exactly 13 tags", "Use exactly 13 tags per listing [{S}].", "exactly 13 tags and each tag is at most 20 characters")


def conflict_llm():
    import re

    def both(system, user):
        a = re.search(r'<source id="(S\d+)"[^>]*>\n[^<]*exactly 13 tags', user).group(1)
        b = re.search(r'<source id="(S\d+)"[^>]*>\n[^<]*less than 15 words', user).group(1)
        return j(answer=f"Tags: 13 [{a}]. Title advice: less than 15 words [{b}].",
                 citations=[{"id": a, "quote": "exactly 13 tags"}, {"id": b, "quote": "less than 15 words"}],
                 conflicts=[f"{a} and {b} give different guidance"], insufficient=False)
    return FakeLLM(router=route(), judge=OK_JUDGE, answerer=both)


def tag_without_quote_llm():
    import re

    def f(system, user):
        real = re.search(r'<source id="(S\d+)"[^>]*>\n[^<]*exactly 13 tags', user).group(1)
        other = next(i for i in ("S1", "S2", "S3") if i != real)
        return j(answer=f"Use 13 tags [{real}]. Also something else [{other}].", citations=[{"id": real, "quote": "exactly 13 tags and each tag"}],
                 conflicts=[], insufficient=False)
    return FakeLLM(router=route(), judge=OK_JUDGE, answerer=f)


# name -> (llm factory, question, oos_override)
SCENARIOS = {
    "happy_path": (lambda: FakeLLM(router=route(), judge=OK_JUDGE, answerer=ANS13), "how many tags per etsy listing", 0.66),
    "fabricated_quote": (lambda: FakeLLM(router=route(), judge=OK_JUDGE, answerer=answer_for("exactly 13 tags", "Use exactly 13 tags [{S}].", "tags are always exactly seventeen")), "how many tags", 0.66),
    "number_not_in_source": (lambda: FakeLLM(router=route(), judge=OK_JUDGE, answerer=answer_for("exactly 13 tags", "Use exactly 15 tags per listing [{S}].", "exactly 13 tags and each tag")), "how many tags", 0.66),
    "unknown_source": (lambda: FakeLLM(router=route(), judge=OK_JUDGE, answerer=j(answer="Thirteen tags [S9].", citations=[{"id": "S9", "quote": "thirteen tags exactly"}], conflicts=[], insufficient=False)), "how many tags", 0.66),
    "tag_without_quote": (tag_without_quote_llm, "how many tags", 0.66),
    "insufficient_context": (lambda: FakeLLM(router=route(), judge=OK_JUDGE, answerer=j(answer="", citations=[], conflicts=[], insufficient=True)), "what is the warranty on the moon base", 0.66),
    "judge_veto": (lambda: FakeLLM(router=route(), judge=j(claims=[{"claim": "13 tags", "verdict": "supported", "source": "S1"}, {"claim": "works offline", "verdict": "unsupported", "source": "S1"}]),
                                   answerer=answer_for("exactly 13 tags", "Use exactly 13 tags and it works offline [{S}].", "exactly 13 tags and each tag is at most 20")), "tags", 0.66),
    "judge_unparseable": (lambda: FakeLLM(router=route(), judge="not json at all", answerer=answer_for("exactly 13 tags", "Use exactly 13 tags [{S}].", "exactly 13 tags and each tag")), "tags", 0.66),
    "conflict": (conflict_llm, "etsy tags and title words rule", 0.66),
    "out_of_scope": (lambda: FakeLLM(router=j(intent="out_of_scope", product_mention=None, query="capital of france")), "capital of france?", 0.99),
    "bad_router_falls_back": (lambda: FakeLLM(router="sorry I cannot", judge=OK_JUDGE, answerer=ANS13), "how many tags", 0.66),
    "oos_overridden": (lambda: FakeLLM(router=j(intent="out_of_scope", product_mention=None, query="exactly 13 tags per listing"), judge=OK_JUDGE, answerer=ANS13), "exactly 13 tags per listing", 0.2),
    "oos_not_overridden": (lambda: FakeLLM(router=j(intent="out_of_scope", product_mention=None, query="exactly 13 tags per listing")), "exactly 13 tags per listing", None),
    "product_hint_soft": (lambda: FakeLLM(router=route("product", "Budget Planner", "tags rule"), judge=OK_JUDGE, answerer=ANS13), "how many tags per listing", 0.66),
    "cross_intent": (lambda: FakeLLM(router=route("cross"), judge=OK_JUDGE, answerer=ANS13), "compare tags and titles", 0.66),
    "judge_off_not_used": (lambda: FakeLLM(router=route(), answerer=ANS13), "how many tags", 0.66),
}


def _strip(rec):
    rec = {k: v for k, v in rec.items() if k not in ("ts", "latency", "tokens")}
    return rec


def _logs(tmp_path):
    out = {}
    for name in ("audit.jsonl", "esc.jsonl"):
        p = tmp_path / name
        out[name] = [_strip(json.loads(line)) for line in p.read_text().splitlines()] if p.exists() else []
    return out


def _result(r):
    return {"status": r.status, "answer": r.answer, "citations": r.citations, "conflicts": r.conflicts, "reasons": r.reasons, "retrieved": r.retrieved}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_graph_matches_plain_pipeline(name, kb, tmp_path):
    make_llm, question, oos = SCENARIOS[name]
    judge = name != "judge_off_not_used"

    plain_dir, graph_dir = tmp_path / "plain", tmp_path / "graph"
    plain_dir.mkdir(), graph_dir.mkdir()
    llm_a, llm_b = make_llm(), make_llm()
    plain = build(kb, llm_a, plain_dir, judge=judge)
    plain.oos_override = oos
    graph = GraphAskMyShop(build(kb, llm_b, graph_dir, judge=judge))
    graph.core.oos_override = oos

    ra, rb = plain.ask(question), graph.ask(question)
    assert _result(rb) == _result(ra)
    assert [c[0] for c in llm_b.calls] == [c[0] for c in llm_a.calls]  # same LLM calls, same order, none extra
    assert _logs(graph_dir) == _logs(plain_dir)
    assert set(rb.latency) == set(ra.latency) and rb.tokens == ra.tokens


def test_out_of_scope_never_touches_retrieval_in_the_graph(kb):
    from askshop.agents import Answerer, Router, Verifier
    from askshop.pipeline import AskMyShop
    from askshop.retrieval import Retriever

    class Boom(Retriever):
        def search(self, *a, **k):
            raise AssertionError("retrieval must not run for out_of_scope")
    llm = FakeLLM(router=j(intent="out_of_scope", product_mention=None, query="capital of france"))
    app = GraphAskMyShop(AskMyShop(Router(llm, kb.products()), Boom(EMB, kb), Answerer(llm), Verifier(llm), oos_override=None))
    assert app.ask("capital of france?").status == "out_of_scope"


def test_graph_has_the_expected_nodes_and_renders():
    from askshop.agents import Answerer, Router, Verifier
    from askshop.pipeline import AskMyShop
    app = GraphAskMyShop(AskMyShop(None, None, None, None))
    nodes = set(app.graph.get_graph().nodes)
    assert {"route", "retrieve", "answer", "verify", "finish_answered", "finish_abstained", "finish_no_retrieval", "finish_out_of_scope"} <= nodes
    assert "route" in app.mermaid()


# ---- human review: LangGraph-only capability -------------------------------------------------------------------------
def test_escalation_pauses_for_a_human_and_resumes_with_the_decision(kb, tmp_path):
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=j(answer="", citations=[], conflicts=[], insufficient=True))
    app = GraphAskMyShop(build(kb, llm, tmp_path), human_review=True)
    res = app.ask("what is the warranty on the moon base", thread_id="t1")
    assert res.status == "abstained"                                    # the user already got the safe refusal
    pending = app.pending_review("t1")
    assert pending and pending["reasons"] == ["insufficient_context"]  # the run is parked, waiting for a person
    decision = app.resume("t1", {"action": "add_to_kb", "note": "moon base is not a product"})
    assert decision["action"] == "add_to_kb"
    assert app.pending_review("t1") is None
    recs = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert recs[-1]["review"]["note"] == "moon base is not a product"   # the human decision is audit-logged


def test_clean_answers_do_not_pause_for_review(kb, tmp_path):
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=ANS13)
    app = GraphAskMyShop(build(kb, llm, tmp_path), human_review=True)
    assert app.ask("how many tags per etsy listing", thread_id="t2").status == "answered"
    assert app.pending_review("t2") is None


# ---- architecture-review fixes: durability and thread safety ---------------------------------------------------------------
def test_each_human_review_run_gets_its_own_thread_and_a_pending_one_cannot_be_overwritten(kb, tmp_path):
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=j(answer="", citations=[], conflicts=[], insufficient=True))
    app = GraphAskMyShop(build(kb, llm, tmp_path), human_review=True)
    a, b = app.ask("first question"), app.ask("second question")
    assert a.thread_id and b.thread_id and a.thread_id != b.thread_id
    assert app.pending_review(a.thread_id)["question"] == "first question"      # not clobbered by the second run
    with pytest.raises(RuntimeError, match="waiting for a human reviewer"):
        app.ask("third question", thread_id=a.thread_id)
    assert app.pending_review(a.thread_id)["question"] == "first question"


def test_a_paused_review_survives_a_real_restart_even_under_strict_deserialization(tmp_path):
    """Two separate processes, the second with LANGGRAPH_STRICT_MSGPACK=true (what a future LangGraph does by default)."""
    import os
    import subprocess
    helper = str(Path(__file__).with_name("_restart_strict.py"))
    env = {**os.environ, "LANGGRAPH_STRICT_MSGPACK": "true"}
    first = subprocess.run([sys.executable, helper, "pause", str(tmp_path)], capture_output=True, text=True, env=env, timeout=60)
    assert first.returncode == 0, first.stderr[-600:]
    tid = first.stdout.strip().splitlines()[-1]
    second = subprocess.run([sys.executable, helper, "resume", str(tmp_path), tid], capture_output=True, text=True, env=env, timeout=60)
    assert second.returncode == 0, second.stderr[-600:]
    for out in (first.stderr, second.stderr):
        assert "Blocked deserialization" not in out and "unregistered type" not in out, out[-600:]
    assert second.stdout.strip().splitlines()[-1] == "add_to_kb"
