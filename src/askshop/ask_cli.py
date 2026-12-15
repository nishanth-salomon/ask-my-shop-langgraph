"""python -m askshop.ask_cli "question" ["question 2" ...]   (needs the Postgres container + an Anthropic key via env or ASKSHOP_ENV_FILE)"""
import sys

from .agents import Answerer, Router, Verifier
from .config import MODELS_DIR, PG_DSN, SCHEMA
from .embedder import FastEmbedder
from .llm import make_llm
from .pipeline import AskMyShop, JsonlLog
from .retrieval import Retriever
from .store import PgStore


def build(log_dir="logs"):
    store, llm = PgStore(PG_DSN, schema=SCHEMA), make_llm()
    return AskMyShop(Router(llm, store.products()), Retriever(FastEmbedder(cache_dir=MODELS_DIR), store), Answerer(llm), Verifier(llm),
                     JsonlLog(f"{log_dir}/audit.jsonl"), JsonlLog(f"{log_dir}/escalations.jsonl"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    app = build()
    for q in sys.argv[1:]:
        r = app.ask(q)
        print(f"\nQ: {q}\n[{r.status}] {r.answer}")
        for c in r.citations:
            print(f"   {c['id']} {c['doc_id']} | {c['heading'][:70]}\n      \"{c['quote'][:110]}\"")
        if r.conflicts:
            print("   CONFLICTS:", r.conflicts)
        if r.reasons:
            print("   reasons:", r.reasons)
        print(f"   latency {r.latency} tokens {r.tokens}")
