"""Contract tests: MemoryStore and PgStore must behave identically. Pg runs only if the local container is reachable."""
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from askshop.chunker import Chunk  # noqa: E402
from askshop.embedder import HashEmbedder  # noqa: E402
from askshop.ingest import ingest  # noqa: E402
from askshop.retrieval import Retriever, cap_per_doc, rrf  # noqa: E402
from askshop.store import Hit, MemoryStore, PgStore  # noqa: E402

DSN = "postgresql://askshop:askshop_dev@127.0.0.1:5433/askshop"
EMB = HashEmbedder()


def pg_available():
    try:
        import psycopg
        psycopg.connect(DSN, connect_timeout=2).close()
        return True
    except Exception:
        return False


@pytest.fixture(params=["memory", "pg"])
def store(request):
    if request.param == "memory":
        yield MemoryStore()
        return
    if not pg_available():
        pytest.skip("local pgvector container not running")
    s = PgStore(DSN, schema="t_" + uuid.uuid4().hex[:8])
    yield s
    s.drop_schema()
    s.close()


def mk(doc_id, texts, dtype="ebook", product="p", heading="H"):
    cs = [Chunk(f"{doc_id}#{i}", doc_id, i, heading, t, dtype, product, "h") for i, t in enumerate(texts)]
    return cs, EMB.embed([c.embed_text for c in cs])


def put(store, doc_id, texts, h="h1", **kw):
    cs, v = mk(doc_id, texts, **kw)
    store.upsert_doc(doc_id, h, cs, v)


def test_keyword_finds_exact_token_and_vector_ranks_similar_text(store):
    put(store, "a.md", ["Etsy allows exactly thirteen tags per listing", "Planner bundle pricing and discount rules"])
    kw = store.search_keyword("thirteen tags", 5)
    assert kw and kw[0].chunk_id == "a.md#0"
    vs = store.search_vector(EMB.embed(["planner bundle pricing discount"])[0], 5)
    assert vs[0].chunk_id == "a.md#1"


def test_filters_by_doc_type_and_product(store):
    put(store, "a.md", ["refund policy for digital goods"], dtype="ebook", product="alpha")
    put(store, "b.txt", ["refund policy for digital goods"], dtype="listing_copy", product="beta")
    q = EMB.embed(["refund policy"])[0]
    assert {h.product for h in store.search_vector(q, 5, {"doc_type": ["listing_copy"]})} == {"beta"}
    assert {h.product for h in store.search_keyword("refund policy", 5, {"product": "alpha"})} == {"alpha"}


def test_reupsert_replaces_and_delete_removes_so_nothing_stale_is_served(store):
    put(store, "a.md", ["old price is 5 dollars"], h="v1")
    put(store, "a.md", ["new price is 9 dollars"], h="v2")
    assert store.doc_hashes() == {"a.md": "v2"}
    assert [h.text for h in store.search_keyword("price dollars", 5)] == ["new price is 9 dollars"]
    store.delete_doc("a.md")
    assert store.search_keyword("price", 5) == [] and store.stats()["chunks"] == 0


def test_hybrid_recovers_an_exact_identifier_that_vectors_miss(store):
    put(store, "x.md", ["ZX-9981 firmware reset procedure", "general troubleshooting steps for planners and printing"])
    put(store, "y.md", [f"filler paragraph number {i} about planners and printing" for i in range(10)])
    r = Retriever(EMB, store)
    assert r.search("ZX-9981", k=3, mode="hybrid")[0].chunk_id == "x.md#0"


def test_rrf_fuses_ranks_and_records_provenance():
    h = lambda i: Hit(i, "d", "", "t", "ebook", "p")  # noqa: E731
    out = rrf({"vector": [h("a"), h("b")], "keyword": [h("b"), h("c")]})
    assert out[0].chunk_id == "b" and out[0].ranks == {"vector": 2, "keyword": 1}


def test_cap_per_doc_limits_one_document_dominating_the_context():
    hits = [Hit(f"d#{i}", "d", "", "t", "ebook", "p") for i in range(5)] + [Hit("e#0", "e", "", "t", "ebook", "p")]
    assert [h.chunk_id for h in cap_per_doc(hits, 2)] == ["d#0", "d#1", "e#0"]


def test_ingest_is_incremental_and_removes_deleted_docs(store, tmp_path):
    calls = {"n": 0}

    class Counting(HashEmbedder):
        def embed(self, texts):
            calls["n"] += len(texts)
            return super().embed(texts)

    emb = Counting()
    body = lambda s: f"# Title\n\n## Section\n" + (s + " ") * 30  # noqa: E731
    for n in "abc":
        (tmp_path / f"{n}.md").write_text(body(f"content about {n}"))
    r1 = ingest(tmp_path, emb, store, log=lambda *_: None)
    assert (r1["new"], r1["unchanged"]) == (3, 0) and r1["store_docs"] == 3
    before = calls["n"]
    r2 = ingest(tmp_path, emb, store, log=lambda *_: None)
    assert (r2["new"], r2["updated"], r2["unchanged"]) == (0, 0, 3) and calls["n"] == before  # zero re-embedding
    (tmp_path / "a.md").write_text(body("changed text about a"))
    (tmp_path / "c.md").unlink()
    r3 = ingest(tmp_path, emb, store, log=lambda *_: None)
    assert (r3["updated"], r3["removed"], r3["unchanged"]) == (1, 1, 1) and r3["store_docs"] == 2
    assert all(h.doc_id != "c.md" for h in store.search_keyword("content about c", 10))  # the deleted doc is gone from the index


def test_pg_upsert_is_atomic(tmp_path):
    if not pg_available():
        pytest.skip("local pgvector container not running")
    s = PgStore(DSN, schema="t_" + uuid.uuid4().hex[:8])
    try:
        cs, v = mk("a.md", ["good chunk of text about planners", "second chunk of text about budgets"])
        s.upsert_doc("a.md", "h1", cs, v)
        with pytest.raises(Exception):
            s.upsert_doc("a.md", "h2", cs, [v[0], np.zeros(5, dtype=np.float32)])  # wrong dimension on the 2nd chunk
        assert s.doc_hashes() == {"a.md": "h1"} and s.stats()["chunks"] == 2  # old version intact, nothing half-written
    finally:
        s.drop_schema()
        s.close()
