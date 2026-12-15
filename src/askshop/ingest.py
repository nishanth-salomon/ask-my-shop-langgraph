"""Incremental ingest: only changed documents are re-chunked and re-embedded; documents removed from disk are removed from
the index (otherwise the bot would keep answering from deleted text). Reports exactly what it did."""
import sys
import time
from pathlib import Path

from .chunker import chunk_document
from .corpus import iter_documents


def ingest(root, embedder, store, batch_docs: int = 8, log=print) -> dict:
    t0 = time.time()
    skipped: list = []
    known = store.doc_hashes()
    seen, new, updated, unchanged, n_chunks = set(), 0, 0, 0, 0
    pending = []

    def flush():
        nonlocal n_chunks
        if not pending:
            return
        all_chunks = [c for _, ch in pending for c in ch]
        vecs = embedder.embed([c.embed_text for c in all_chunks]) if all_chunks else []
        i = 0
        for doc, ch in pending:
            store.upsert_doc(doc.doc_id, doc.content_hash, ch, vecs[i:i + len(ch)])
            i += len(ch)
            n_chunks += len(ch)
        pending.clear()

    for doc in iter_documents(root, skipped):
        seen.add(doc.doc_id)
        if known.get(doc.doc_id) == doc.content_hash:
            unchanged += 1
            continue
        new, updated = (new + 1, updated) if doc.doc_id not in known else (new, updated + 1)
        pending.append((doc, chunk_document(doc)))
        if len(pending) >= batch_docs:
            flush()
            log(f"  indexed {new + updated} docs, {n_chunks} chunks, {time.time() - t0:.0f}s")
    flush()
    removed = [d for d in known if d not in seen]
    for d in removed:
        store.delete_doc(d)
    return {"new": new, "updated": updated, "unchanged": unchanged, "removed": len(removed), "chunks_written": n_chunks,
            "skipped": len(skipped), "seconds": round(time.time() - t0, 1), **{f"store_{k}": v for k, v in store.stats().items()}}


if __name__ == "__main__":
    import argparse

    from .config import MODELS_DIR, PG_DSN, SCHEMA
    from .embedder import FastEmbedder
    from .store import PgStore

    ap = argparse.ArgumentParser(description="Incrementally index a folder of .md/.txt files into Postgres + pgvector")
    ap.add_argument("root", help="folder to index")
    ap.add_argument("--schema", default=SCHEMA, help="Postgres schema (one index per schema)")
    a = ap.parse_args()
    print(ingest(a.root, FastEmbedder(cache_dir=MODELS_DIR), PgStore(PG_DSN, schema=a.schema)))
