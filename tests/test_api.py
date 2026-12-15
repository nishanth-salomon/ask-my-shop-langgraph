"""API tests: in-memory store + hash embedder + a stub pipeline. No Postgres, no network, no API key."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fastapi.testclient import TestClient  # noqa: E402

from askshop.api import create_app  # noqa: E402
from askshop.chunker import Chunk  # noqa: E402
from askshop.embedder import HashEmbedder  # noqa: E402
from askshop.pipeline import Result  # noqa: E402
from askshop.retrieval import Retriever  # noqa: E402
from askshop.store import MemoryStore  # noqa: E402

EMB = HashEmbedder()
RULE = "Every listing uses exactly 13 tags and each tag is at most 20 characters long."


@pytest.fixture
def retriever():
    s = MemoryStore()
    c = [Chunk("d0#0", "rules.md", 0, "Tags", RULE, "project_doc", "Rules", "h")]
    s.upsert_doc("rules.md", "h", c, EMB.embed([c[0].embed_text]))
    return Retriever(EMB, s)


class StubPipe:
    def ask(self, q):
        return Result(status="answered", answer="13 tags [S1]", citations=[{"id": "S1", "doc_id": "rules.md", "heading": "Tags", "quote": "13 tags"}])


def test_health_open_and_ask_state_is_honest(retriever):
    c = TestClient(create_app(retriever, StubPipe))
    assert c.get("/health").json() == {"status": "ok", "ask": "untested"}  # not claimed ready before it has been tried
    c.post("/ask", json={"question": "tags?"})
    assert c.get("/health").json()["ask"] == "ready"
    assert TestClient(create_app(retriever)).get("/health").json()["ask"] == "unavailable"


def test_search_returns_source_and_section(retriever):
    c = TestClient(create_app(retriever))
    r = c.post("/search", json={"query": "how many tags per listing", "k": 3})
    assert r.status_code == 200
    top = r.json()["results"][0]
    assert top["doc_id"] == "rules.md" and top["section"] == "Tags" and "13 tags" in top["text"]


def test_search_validates_input(retriever):
    c = TestClient(create_app(retriever))
    assert c.post("/search", json={"query": ""}).status_code == 422
    assert c.post("/search", json={"query": "x", "k": 99}).status_code == 422
    assert c.post("/search", json={"query": "x", "mode": "magic"}).status_code == 422


def test_ask_without_llm_is_503_and_search_still_works(retriever):
    def no_key():
        raise RuntimeError("No Anthropic key")
    c = TestClient(create_app(retriever, no_key))
    r = c.post("/ask", json={"question": "tags?"})
    assert r.status_code == 503 and "No Anthropic key" in r.json()["detail"]
    assert c.post("/search", json={"query": "tags"}).status_code == 200
    assert c.get("/health").json()["ask"] == "unavailable"


def test_ask_returns_structured_result(retriever):
    c = TestClient(create_app(retriever, StubPipe))
    j = c.post("/ask", json={"question": "tags?"}).json()
    assert j["status"] == "answered" and j["citations"][0]["doc_id"] == "rules.md"


def test_pipeline_built_once(retriever):
    calls = []
    def factory():
        calls.append(1)
        return StubPipe()
    c = TestClient(create_app(retriever, factory))
    for _ in range(3):
        c.post("/ask", json={"question": "tags?"})
    assert len(calls) == 1


def test_bearer_token_guards_search_and_ask_but_not_health(retriever):
    c = TestClient(create_app(retriever, StubPipe, token="s3cret"))
    assert c.get("/health").status_code == 200
    assert c.post("/search", json={"query": "tags"}).status_code == 401
    assert c.post("/ask", json={"question": "tags?"}).status_code == 401
    assert c.post("/search", json={"query": "tags"}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = {"Authorization": "Bearer s3cret"}
    assert c.post("/search", json={"query": "tags"}, headers=ok).status_code == 200
    assert c.post("/ask", json={"question": "tags?"}, headers=ok).status_code == 200
