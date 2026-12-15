"""GPT adapter and LangChain retriever: both tested with no network and no API key."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from askshop.embedder import HashEmbedder  # noqa: E402
from askshop.ingest import ingest  # noqa: E402
from askshop.llm import AnthropicLLM, OpenAILLM, make_llm  # noqa: E402
from askshop.retrieval import Retriever  # noqa: E402
from askshop.store import MemoryStore  # noqa: E402


class FakeOpenAI:
    def __init__(self):
        self.seen = None
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.seen = kw
        return NS(choices=[NS(message=NS(content='{"ok": true}'), finish_reason="stop")], usage=NS(prompt_tokens=11, completion_tokens=7))


def test_openai_adapter_maps_request_and_result():
    fake = FakeOpenAI()
    r = OpenAILLM(client=fake).complete("answer", "SYS", "USER", "gpt-x", max_tokens=300)
    assert fake.seen["model"] == "gpt-x" and fake.seen["max_completion_tokens"] == 300
    assert fake.seen["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    assert (r.text, r.in_tokens, r.out_tokens, r.stop_reason) == ('{"ok": true}', 11, 7, "stop")


def test_openai_adapter_handles_empty_content_and_missing_usage():
    fake = FakeOpenAI()
    fake._create = lambda **kw: NS(choices=[NS(message=NS(content=None), finish_reason=None)])
    fake.chat.completions.create = fake._create
    r = OpenAILLM(client=fake).complete("route", "s", "u", "m")
    assert r.text == "" and r.in_tokens == 0 and r.stop_reason == ""


def test_make_llm_selects_provider_and_rejects_unknown(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test-not-real")
    assert isinstance(make_llm("openai"), OpenAILLM)
    assert isinstance(make_llm("anthropic"), AnthropicLLM)
    with pytest.raises(ValueError):
        make_llm("nope")


def test_openai_key_missing_gives_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ASKSHOP_ENV_FILE", raising=False)
    with pytest.raises(RuntimeError, match="No OpenAI key"):
        OpenAILLM()


def test_langchain_retriever_returns_cited_documents(tmp_path):
    pytest.importorskip("langchain_core")
    from askshop.lc import AskShopRetriever

    (tmp_path / "refunds.md").write_text("# Refunds\n\nDigital downloads are not refundable. A replacement is sent within 24 hours.\n", encoding="utf-8")
    (tmp_path / "tags.md").write_text("# Tags\n\nEvery listing uses exactly 13 tags of at most 20 characters.\n", encoding="utf-8")
    emb, store = HashEmbedder(), MemoryStore()
    ingest(tmp_path, emb, store, log=lambda *_: None)
    docs = AskShopRetriever(retriever=Retriever(emb, store), k=2).invoke("are digital downloads refundable")
    assert docs and "not refundable" in docs[0].page_content
    assert docs[0].metadata["source"].startswith("refunds") and "score" in docs[0].metadata
