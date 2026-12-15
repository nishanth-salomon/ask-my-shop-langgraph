import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from askshop.agents import Answerer, Router, Verifier, resolve_product  # noqa: E402
from askshop.chunker import Chunk  # noqa: E402
from askshop.embedder import HashEmbedder  # noqa: E402
from askshop.llm import FakeLLM, parse_json  # noqa: E402
from askshop.pipeline import AskMyShop, JsonlLog  # noqa: E402
from askshop.retrieval import Retriever  # noqa: E402
from askshop.store import MemoryStore  # noqa: E402

EMB = HashEmbedder()
RULE = "Etsy listing rule: every listing uses exactly 13 tags and each tag is at most 20 characters long."
PRICE = "The Budget Planner dashboard costs 9 dollars and runs in the browser with no install."
TITLE = "Etsy advice says titles should be less than 15 words for best search results."


@pytest.fixture
def kb():
    s = MemoryStore()
    for i, (dt, prod, text) in enumerate([("project_doc", "Master Context", RULE), ("listing_copy", "Budget Planner", PRICE),
                                          ("notes", "SEO Research", TITLE)]):
        c = [Chunk(f"d{i}#0", f"d{i}.md", 0, "H", text, dt, prod, "h")]
        s.upsert_doc(f"d{i}.md", "h", c, EMB.embed([c[0].embed_text]))
    return s


def j(**kw):
    return json.dumps(kw)


def route(intent="rules", mention=None, q="tags"):
    return j(intent=intent, product_mention=mention, query=q)


def answer_for(phrase, text, quote, **extra):
    """Answerer fake: finds whichever source id contains `phrase` and cites it, so tests do not depend on rank order."""
    def f(system, user):
        sid = re.search(r'<source id="(S\d+)"[^>]*>\n[^<]*' + re.escape(phrase), user).group(1)
        return j(answer=text.replace("{S}", sid), citations=[{"id": sid, "quote": quote}], conflicts=extra.get("conflicts", []),
                 insufficient=extra.get("insufficient", False))
    return f


def build(kb, llm, tmp_path=None, judge=True, audit=True):
    r = Retriever(EMB, kb)
    log = JsonlLog(tmp_path / "audit.jsonl") if tmp_path and audit else None
    esc = JsonlLog(tmp_path / "esc.jsonl") if tmp_path and audit else None
    return AskMyShop(Router(llm, kb.products()), r, Answerer(llm), Verifier(llm), log, esc, use_judge=judge)


OK_JUDGE = j(claims=[{"claim": "13 tags", "verdict": "supported", "source": "S1"}])


def test_happy_path_answers_with_resolved_citation_and_logs(kb, tmp_path):
    llm = FakeLLM(router=route(), judge=OK_JUDGE,
                  answerer=answer_for("exactly 13 tags", "Use exactly 13 tags per listing [{S}].", "exactly 13 tags and each tag is at most 20 characters"))
    res = build(kb, llm, tmp_path).ask("how many tags per etsy listing")
    assert res.status == "answered" and "13 tags" in res.answer
    assert res.citations[0]["doc_id"] == "d0.md" and res.tokens["in"] > 0
    rec = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[0])
    assert rec["status"] == "answered" and rec["cited"] and "latency" in rec
    assert not (tmp_path / "esc.jsonl").exists()  # a clean answer is not escalated


def test_fabricated_quote_is_caught_and_never_shown(kb, tmp_path):
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=answer_for("exactly 13 tags", "Use exactly 13 tags [{S}].", "tags are always exactly seventeen"))
    res = build(kb, llm, tmp_path).ask("how many tags")
    assert res.status == "abstained" and res.answer.startswith("I could not find") and any(r.startswith("quote_not_found") for r in res.reasons)
    assert (tmp_path / "esc.jsonl").exists()


def test_number_not_in_cited_source_fails_even_with_a_real_quote(kb):
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=answer_for("exactly 13 tags", "Use exactly 15 tags per listing [{S}].", "exactly 13 tags and each tag"))
    res = build(kb, llm).ask("how many tags")
    assert res.status == "abstained" and "number_not_in_cited_sources:15" in res.reasons


def test_citing_a_source_that_was_not_provided_fails(kb):
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=j(answer="Thirteen tags [S9].", citations=[{"id": "S9", "quote": "thirteen tags exactly"}], conflicts=[], insufficient=False))
    res = build(kb, llm).ask("how many tags")
    assert res.status == "abstained" and "unknown_source:S9" in res.reasons


def test_tag_without_a_quote_record_fails(kb):
    def f(system, user):
        real = re.search(r'<source id="(S\d+)"[^>]*>\n[^<]*exactly 13 tags', user).group(1)
        other = next(i for i in ("S1", "S2", "S3") if i != real)  # a valid source id that has NO quote record
        return j(answer=f"Use 13 tags [{real}]. Also something else [{other}].", citations=[{"id": real, "quote": "exactly 13 tags and each tag"}],
                 conflicts=[], insufficient=False)
    res = build(kb, FakeLLM(router=route(), judge=OK_JUDGE, answerer=f)).ask("how many tags")
    assert res.status == "abstained" and any(r.startswith("tag_without_quote") for r in res.reasons)


def test_insufficient_context_abstains_and_escalates(kb, tmp_path):
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=j(answer="", citations=[], conflicts=[], insufficient=True))
    res = build(kb, llm, tmp_path).ask("what is the warranty on the moon base")
    assert res.status == "abstained" and res.reasons == ["insufficient_context"]
    assert json.loads((tmp_path / "esc.jsonl").read_text())["reasons"] == ["insufficient_context"]


def test_judge_can_veto_an_answer_the_deterministic_checks_passed(kb):
    llm = FakeLLM(router=route(), judge=j(claims=[{"claim": "13 tags", "verdict": "supported", "source": "S1"}, {"claim": "works offline", "verdict": "unsupported", "source": "S1"}]),
                  answerer=answer_for("exactly 13 tags", "Use exactly 13 tags and it works offline [{S}].", "exactly 13 tags and each tag is at most 20"))
    res = build(kb, llm).ask("tags")
    assert res.status == "abstained" and "judge_unsupported" in res.reasons


def test_judge_unparseable_fails_closed(kb):
    llm = FakeLLM(router=route(), judge="not json at all", answerer=answer_for("exactly 13 tags", "Use exactly 13 tags [{S}].", "exactly 13 tags and each tag"))
    assert build(kb, llm).ask("tags").status == "abstained"


def test_conflict_is_flagged_and_escalated_not_silently_resolved(kb, tmp_path):
    def both(system, user):
        a = re.search(r'<source id="(S\d+)"[^>]*>\n[^<]*exactly 13 tags', user).group(1)
        b = re.search(r'<source id="(S\d+)"[^>]*>\n[^<]*less than 15 words', user).group(1)
        return j(answer=f"Tags: 13 [{a}]. Title advice: less than 15 words [{b}].",
                 citations=[{"id": a, "quote": "exactly 13 tags"}, {"id": b, "quote": "less than 15 words"}], conflicts=[f"{a} and {b} give different guidance"], insufficient=False)
    res = build(kb, FakeLLM(router=route(), judge=OK_JUDGE, answerer=both), tmp_path).ask("etsy tags and title words rule")
    assert res.status == "conflict" and res.conflicts and len(res.citations) == 2
    assert (tmp_path / "esc.jsonl").exists()


def test_out_of_scope_never_touches_retrieval(kb):
    class Boom(Retriever):
        def search(self, *a, **k):
            raise AssertionError("retrieval must not run for out_of_scope")
    llm = FakeLLM(router=j(intent="out_of_scope", product_mention=None, query="capital of france"))
    app = AskMyShop(Router(llm, kb.products()), Boom(EMB, kb), Answerer(llm), Verifier(llm))
    assert app.ask("capital of france?").status == "out_of_scope"


def test_bad_router_output_falls_back_to_unfiltered_search(kb):
    llm = FakeLLM(router="sorry I cannot", judge=OK_JUDGE, answerer=answer_for("exactly 13 tags", "Use exactly 13 tags [{S}].", "exactly 13 tags and each tag"))
    res = build(kb, llm).ask("how many tags")
    assert res.status == "answered"


def test_product_filter_only_used_when_unambiguous(kb):
    known = ["Budget Planner", "Budget Tracker", "Pregnancy Command Centre"]
    assert resolve_product("pregnancy command centre", known) == "Pregnancy Command Centre"
    assert resolve_product("budget", known) is None  # ambiguous: two products contain it
    assert resolve_product("Budget Planner dashboard", known) == "Budget Planner"
    assert resolve_product("unknown thing", known) is None


def test_product_hint_is_soft_it_adds_candidates_but_never_excludes_the_answer(kb):
    # regression (found by the live eval): a HARD product filter removed the answer in 6 of 15 failures because `product` is derived
    # differently per file type. The router's product must only boost, so a mismatched hint still finds the real source.
    llm = FakeLLM(router=route("product", "Budget Planner", "tags rule"), judge=OK_JUDGE,
                  answerer=answer_for("exactly 13 tags", "Use exactly 13 tags [{S}].", "exactly 13 tags and each tag"))
    res = build(kb, llm).ask("how many tags per listing")  # hint = Budget Planner, but the answer lives in the Master Context doc
    assert res.status == "answered" and res.citations[0]["doc_id"] == "d0.md"


def test_authority_weighting_ranks_the_rules_doc_above_loose_notes(kb):
    from askshop.retrieval import AUTHORITY
    hits = Retriever(EMB, kb).search("etsy tags and titles rule", k=3, authority=AUTHORITY)
    types = [h.doc_type for h in hits]
    assert types.index("project_doc") < types.index("notes")


def test_parse_json_handles_fences_and_garbage():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("no json here") is None and parse_json("{broken") is None


def test_judge_overall_boolean_is_ignored_only_per_claim_verdicts_count(kb):
    # the live judge once said supported=false while marking every claim supported (over-abstaining); the code must decide from claims
    noisy = j(supported=False, claims=[{"claim": "13 tags", "verdict": "supported", "source": "S1"}])
    llm = FakeLLM(router=route(), judge=noisy, answerer=answer_for("exactly 13 tags", "Use exactly 13 tags [{S}].", "exactly 13 tags and each tag"))
    assert build(kb, llm).ask("tags").status == "answered"


def test_citation_tags_are_not_mistaken_for_numbers_in_the_number_check(kb):
    # regression (found by the live eval): "pin 04 ... [S3]" was rejected as number_not_in_cited_sources:3
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=answer_for("exactly 13 tags", "Exactly 13 tags are required [{S}].", "exactly 13 tags and each tag"))
    assert build(kb, llm).ask("how many tags").status == "answered"


def test_product_resolution_treats_hyphens_as_spaces():
    known = ["wedding-command-centre", "pet-care-command-centre", "the-mother-compass"]
    assert resolve_product("Wedding Command Centre", known) == "wedding-command-centre"
    assert resolve_product("the mother compass", known) == "the-mother-compass"
    assert resolve_product("Pet Care Command Centre", known) == "pet-care-command-centre"


def test_numbers_from_the_question_headings_and_list_markers_are_not_flagged(kb):
    # regressions from the held-out eval: "13-tag strategy" echoed from the question, "pin 02" vs "02", and list markers "1."
    def f(system, user):
        sid = re.search(r'<source id="(S\d+)"[^>]*>\n[^<]*exactly 13 tags', user).group(1)
        return j(answer=f"1. In the 13 tag rule you use exactly 13 tags [{sid}].", citations=[{"id": sid, "quote": "exactly 13 tags and each tag"}], conflicts=[], insufficient=False)
    app = build(kb, FakeLLM(router=route(), judge=OK_JUDGE, answerer=f))
    assert app.ask("explain the 13 tag rule").status == "answered"


def test_a_number_that_is_in_neither_sources_nor_question_still_fails(kb):
    llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=answer_for("exactly 13 tags", "Use exactly 17 tags [{S}].", "exactly 13 tags and each tag"))
    res = build(kb, llm).ask("how many tags")
    assert res.status == "abstained" and "number_not_in_cited_sources:17" in res.reasons


def test_router_refusal_is_overridden_when_the_best_chunk_is_clearly_on_topic(kb):
    llm = FakeLLM(router=j(intent="out_of_scope", product_mention=None, query="exactly 13 tags per listing"), judge=OK_JUDGE,
                  answerer=answer_for("exactly 13 tags", "Use exactly 13 tags [{S}].", "exactly 13 tags and each tag"))
    class Emb(HashEmbedder):
        pass
    app = build(kb, llm)
    app.oos_override = 0.2  # HashEmbedder similarities are lower than bge's, so use a test-scale threshold
    assert app.ask("exactly 13 tags per listing").status == "answered"
    app.oos_override = None
    assert app.ask("exactly 13 tags per listing").status == "out_of_scope"
