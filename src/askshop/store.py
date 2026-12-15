"""VectorStore port with two adapters that must behave identically (enforced by the shared contract tests):
MemoryStore (numpy + BM25, offline/tests) and PgStore (Postgres + pgvector HNSW + tsvector GIN, production)."""
import math
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .chunker import Chunk

TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an the and or of to in on for is are was were be it this that with as at by from how do does what which i my you your can".split())


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    heading: str
    text: str
    doc_type: str
    product: str
    score: float = 0.0
    ranks: dict | None = None  # filled by the retriever: {"vector": rank, "keyword": rank}


class VectorStore(Protocol):
    def doc_hashes(self) -> dict[str, str]: ...
    def upsert_doc(self, doc_id: str, content_hash: str, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def delete_doc(self, doc_id: str) -> None: ...
    def search_vector(self, qvec: np.ndarray, k: int, filters: dict | None = None) -> list[Hit]: ...
    def search_keyword(self, query: str, k: int, filters: dict | None = None, max_df: float | None = None) -> list[Hit]: ...
    def stats(self) -> dict: ...
    def products(self) -> list[str]: ...


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


def _match(c: Chunk, filters: dict | None) -> bool:
    if not filters:
        return True
    if filters.get("doc_type") and c.doc_type not in set(filters["doc_type"]):
        return False
    if filters.get("product") and c.product != filters["product"]:
        return False
    return True


def _hit(c: Chunk, score: float) -> Hit:
    return Hit(c.chunk_id, c.doc_id, c.heading, c.text, c.doc_type, c.product, score)


class MemoryStore:
    def __init__(self):
        self._docs: dict[str, str] = {}
        self._chunks: dict[str, Chunk] = {}
        self._vecs: dict[str, np.ndarray] = {}
        self._tf: dict[str, dict[str, int]] = {}
        self._df: dict[str, int] = {}
        self._len_total = 0

    def doc_hashes(self):
        return dict(self._docs)

    def upsert_doc(self, doc_id, content_hash, chunks, vectors):
        self.delete_doc(doc_id)
        self._docs[doc_id] = content_hash
        for c, v in zip(chunks, vectors):
            self._chunks[c.chunk_id], self._vecs[c.chunk_id] = c, np.asarray(v, dtype=np.float32)
            toks = tokens(c.embed_text)
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._tf[c.chunk_id] = tf
            self._len_total += len(toks)
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1

    def delete_doc(self, doc_id):
        if doc_id not in self._docs:
            return
        del self._docs[doc_id]
        for cid in [i for i, c in self._chunks.items() if c.doc_id == doc_id]:
            for t in self._tf[cid]:
                self._df[t] -= 1
            self._len_total -= sum(self._tf[cid].values())
            del self._chunks[cid], self._vecs[cid], self._tf[cid]

    def search_vector(self, qvec, k, filters=None):
        ids = [i for i, c in self._chunks.items() if _match(c, filters)]
        if not ids:
            return []
        sims = np.stack([self._vecs[i] for i in ids]) @ np.asarray(qvec, dtype=np.float32)
        order = np.argsort(-sims)[:k]
        return [_hit(self._chunks[ids[j]], float(sims[j])) for j in order]

    def search_keyword(self, query, k, filters=None, max_df=None):
        q = tokens(query)
        n = max(len(self._chunks), 1)
        if max_df is not None:  # IDF gate: the keyword leg is for rare identifiers, so drop terms found in > max_df of all chunks
            rare = [t for t in q if self._df.get(t, 0) / n <= max_df]
            q = rare or q
        avg = self._len_total / n
        scored = []
        for cid, c in self._chunks.items():
            if not _match(c, filters):
                continue
            tf, dl, s = self._tf[cid], sum(self._tf[cid].values()), 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                    s += idf * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * dl / max(avg, 1)))
            if s > 0:
                scored.append((s, cid))
        scored.sort(reverse=True)
        return [_hit(self._chunks[cid], s) for s, cid in scored[:k]]

    def stats(self):
        return {"docs": len(self._docs), "chunks": len(self._chunks)}

    def products(self):
        return sorted({c.product for c in self._chunks.values()})


class PgStore:
    """Postgres + pgvector. Vectors: HNSW (cosine). Keywords: stored generated tsvector + GIN. One transaction per document,
    so a failed ingest never leaves a half-indexed document."""

    def __init__(self, dsn: str, schema: str = "askshop", dim: int = 384):
        import psycopg
        from pgvector.psycopg import register_vector

        self.schema, self.dim = schema, dim
        self._df_cache: dict[str, float] = {}
        self._n_chunks = None
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._migrate()

    def _migrate(self):
        s, d = self.schema, self.dim
        self._conn.execute(f"CREATE SCHEMA IF NOT EXISTS {s}")
        self._conn.execute(f"""CREATE TABLE IF NOT EXISTS {s}.docs (
            doc_id text PRIMARY KEY, content_hash text NOT NULL, ingested_at timestamptz NOT NULL DEFAULT now())""")
        self._conn.execute(f"""CREATE TABLE IF NOT EXISTS {s}.chunks (
            chunk_id text PRIMARY KEY, doc_id text NOT NULL REFERENCES {s}.docs(doc_id) ON DELETE CASCADE,
            ordinal int NOT NULL, heading text NOT NULL DEFAULT '', text text NOT NULL,
            doc_type text NOT NULL, product text NOT NULL, embedding vector({d}) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', product || ' ' || heading || ' ' || text)) STORED)""")
        self._conn.execute(f"CREATE INDEX IF NOT EXISTS chunks_emb_hnsw ON {s}.chunks USING hnsw (embedding vector_cosine_ops)")
        self._conn.execute(f"CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON {s}.chunks USING gin (tsv)")
        self._conn.execute(f"CREATE INDEX IF NOT EXISTS chunks_product ON {s}.chunks (product)")
        self._conn.execute(f"CREATE INDEX IF NOT EXISTS chunks_doc_type ON {s}.chunks (doc_type)")

    def close(self):
        self._conn.close()

    def drop_schema(self):
        self._conn.execute(f"DROP SCHEMA IF EXISTS {self.schema} CASCADE")

    def doc_hashes(self):
        return dict(self._conn.execute(f"SELECT doc_id, content_hash FROM {self.schema}.docs").fetchall())

    def upsert_doc(self, doc_id, content_hash, chunks, vectors):
        s = self.schema
        self._df_cache.clear()
        self._n_chunks = None
        with self._conn.transaction():
            self._conn.execute(f"DELETE FROM {s}.docs WHERE doc_id = %s", (doc_id,))  # cascades to chunks
            self._conn.execute(f"INSERT INTO {s}.docs (doc_id, content_hash) VALUES (%s, %s)", (doc_id, content_hash))
            with self._conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {s}.chunks (chunk_id, doc_id, ordinal, heading, text, doc_type, product, embedding)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(c.chunk_id, c.doc_id, c.ordinal, c.heading, c.text, c.doc_type, c.product, np.asarray(v, dtype=np.float32))
                     for c, v in zip(chunks, vectors)])

    def delete_doc(self, doc_id):
        self._df_cache.clear()
        self._n_chunks = None
        self._conn.execute(f"DELETE FROM {self.schema}.docs WHERE doc_id = %s", (doc_id,))

    def _where(self, filters):
        sql, args = [], []
        if filters and filters.get("doc_type"):
            sql.append("doc_type = ANY(%s)")
            args.append(list(filters["doc_type"]))
        if filters and filters.get("product"):
            sql.append("product = %s")
            args.append(filters["product"])
        return (" AND " + " AND ".join(sql) if sql else ""), args

    def search_vector(self, qvec, k, filters=None):
        w, a = self._where(filters)
        q = np.asarray(qvec, dtype=np.float32)
        rows = self._conn.execute(
            f"SELECT chunk_id, doc_id, heading, text, doc_type, product, 1 - (embedding <=> %s) AS score "
            f"FROM {self.schema}.chunks WHERE true{w} ORDER BY embedding <=> %s LIMIT %s", [q, *a, q, k]).fetchall()
        return [Hit(*r[:6], float(r[6])) for r in rows]

    def _df_ratio(self, term):
        if term not in self._df_cache:
            n = self._conn.execute(f"SELECT count(*) FROM {self.schema}.chunks WHERE tsv @@ plainto_tsquery('english', %s)", (term,)).fetchone()[0]
            self._df_cache[term] = n / max(self._total(), 1)
        return self._df_cache[term]

    def _total(self):
        if self._n_chunks is None:
            self._n_chunks = self._conn.execute(f"SELECT count(*) FROM {self.schema}.chunks").fetchone()[0]
        return self._n_chunks

    def search_keyword(self, query, k, filters=None, max_df=None):
        toks = list(dict.fromkeys(tokens(query)))
        if not toks:
            return []
        if max_df is not None:
            toks = [t for t in toks if self._df_ratio(t) <= max_df] or toks
        w, a = self._where(filters)
        tsq = " | ".join(toks)  # OR semantics for recall; ts_rank_cd then orders by how many terms match and how close
        rows = self._conn.execute(
            f"SELECT chunk_id, doc_id, heading, text, doc_type, product, ts_rank_cd(tsv, q) AS score "
            f"FROM {self.schema}.chunks, to_tsquery('english', %s) q WHERE tsv @@ q{w} ORDER BY score DESC LIMIT %s",
            [tsq, *a, k]).fetchall()
        return [Hit(*r[:6], float(r[6])) for r in rows]

    def products(self):
        return [r[0] for r in self._conn.execute(f"SELECT DISTINCT product FROM {self.schema}.chunks ORDER BY 1").fetchall()]

    def stats(self):
        d = self._conn.execute(f"SELECT count(*) FROM {self.schema}.docs").fetchone()[0]
        c = self._conn.execute(f"SELECT count(*) FROM {self.schema}.chunks").fetchone()[0]
        return {"docs": d, "chunks": c}
