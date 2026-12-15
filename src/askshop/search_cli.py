"""python -m askshop.search_cli "your question" [--mode hybrid|vector|keyword] [--k 6] [--type listing_copy]"""
import argparse
import sys
from pathlib import Path

from .config import SCHEMA
from .embedder import FastEmbedder
from .retrieval import Retriever
from .store import PgStore

from .config import PG_DSN as DSN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--type", action="append", default=None)
    a = ap.parse_args()
    cache = Path(__file__).resolve().parents[2] / "data" / "models"
    r = Retriever(FastEmbedder(cache_dir=cache), PgStore(DSN, schema=SCHEMA))
    for h in r.search(a.query, a.k, {"doc_type": a.type} if a.type else None, a.mode):
        snippet = " ".join(h.text.split())[:150]
        print(f"{h.score:.4f} {h.ranks} [{h.doc_type}] {h.doc_id} | {h.heading}\n    {snippet}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
