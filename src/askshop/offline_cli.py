"""python -m askshop.offline_cli "question" [--k 3]      NO API key, NO cost, no generated answer.
Returns the closest passages with their source and section, verbatim, and says so when the question looks off-topic. It makes no
claim of its own, so it cannot hallucinate; you (or a Claude Code session, see claude-skill/) read the passages.
Why not an extractive 'answer'? Measured: the best single sentence contained the expected answer for only ~13% of questions, and
similarity cannot separate answerable from unanswerable ones, so an automatic answer would be confidently wrong (see README)."""
import argparse
import sys

from .config import MODELS_DIR, PG_DSN, SCHEMA
from .embedder import FastEmbedder
from .retrieval import Retriever
from .store import PgStore

OFF_TOPIC_BELOW = 0.66  # measured on the real corpus: off-topic max 0.636, answerable min 0.660 (thin margin, 9 samples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    r = Retriever(FastEmbedder(cache_dir=MODELS_DIR), PgStore(PG_DSN, schema=SCHEMA))
    top = r.top_score(a.query)
    if top < OFF_TOPIC_BELOW:
        print(f"This looks outside the knowledge base (best similarity {top:.2f} < {OFF_TOPIC_BELOW}). Closest passages anyway:")
    for i, h in enumerate(r.search(a.query, a.k), 1):
        print(f"\n[{i}] {h.doc_id}\n    section: {h.heading}\n    " + " ".join(h.text.split())[:700])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
