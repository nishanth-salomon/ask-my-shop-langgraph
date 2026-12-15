"""Hybrid retrieval: run keyword and vector search separately, fuse by Reciprocal Rank Fusion.

Why RRF: BM25/ts_rank scores and cosine similarities live on different scales, so adding them is meaningless; ranks are
comparable. Keyword search rescues exact tokens (SKUs, tag limits, product names) that embeddings blur; vectors rescue
paraphrases that share no words with the question."""
import re

from .store import Hit

RRF_K = 60
SKU = re.compile(r"\b(?:[A-Z]{2,}[-_ ]?\d+|\d+[A-Za-z]+)\b")


def rrf(rank_lists: dict[str, list[Hit]], k: int = RRF_K, weights: dict[str, float] | None = None) -> list[Hit]:
    fused: dict[str, Hit] = {}
    for name, hits in rank_lists.items():
        w = (weights or {}).get(name, 1.0)
        for rank, h in enumerate(hits, start=1):
            cur = fused.get(h.chunk_id)
            if cur is None:
                cur = fused[h.chunk_id] = Hit(h.chunk_id, h.doc_id, h.heading, h.text, h.doc_type, h.product, 0.0, {})
            cur.score += w / (k + rank)
            cur.ranks[name] = rank
    return sorted(fused.values(), key=lambda h: -h.score)


def cap_per_doc(hits: list[Hit], max_per_doc: int) -> list[Hit]:
    """Diversity guard: one long e-book must not fill every slot of the context window."""
    seen: dict[str, int] = {}
    out = []
    for h in hits:
        seen[h.doc_id] = seen.get(h.doc_id, 0) + 1
        if seen[h.doc_id] <= max_per_doc:
            out.append(h)
    return out


# Source authority: the hard-rules docs and specs outrank loose notes when they are equally relevant. Found necessary by a real
# query (the canonical "exactly 13 tags" rule chunk fell out of the top-k behind research notes). Tuned/ablated in the eval phase.
AUTHORITY = {"project_doc": 1.35, "spec_brief": 1.15, "listing_copy": 1.0, "product_asset": 1.0, "ebook": 0.9, "notes": 0.9}


class Retriever:
    def __init__(self, embedder, store, fetch: int = 40, max_per_doc: int = 3, authority: dict | None = None,
                 kw_weight: float = 0.25, kw_max_df: float | None = 0.01, reranker=None, rerank_top: int = 30):
        self.embedder, self.store, self.fetch, self.max_per_doc = embedder, store, fetch, max_per_doc
        self.authority = {} if authority is None else authority  # off by default: it hurt overall hit@1 on the golden set (see eval)
        self.reranker, self.rerank_top = reranker, rerank_top
        self.kw_weight, self.kw_max_df = kw_weight, kw_max_df

    def _qvec(self, query: str):
        return self.embedder.embed_query(query) if hasattr(self.embedder, "embed_query") else self.embedder.embed([query])[0]

    def top_score(self, query: str) -> float:
        hits = self.store.search_vector(self._qvec(query), 1)
        return hits[0].score if hits else 0.0

    def search(self, query: str, k: int = 6, filters: dict | None = None, mode: str = "hybrid", authority: dict | None = None,
               soft: dict | None = None) -> list[Hit]:
        """filters = HARD (excludes everything else). soft = a metadata hint that only ADDS candidates: the same search is run with
        and without it and the ranked lists are fused. Hard product filters proved harmful because `product` is derived per file type
        (a spec's product is its file name, its listing copy's is a folder), so filtering to one removes the other's answer."""
        authority = self.authority if authority is None else authority
        lists: dict[str, list[Hit]] = {}
        scopes = [("", filters)] + ([("soft_", {**(filters or {}), **soft})] if soft else [])
        for tag, flt in scopes:
            if mode in ("hybrid", "vector"):
                lists[tag + "vector"] = self.store.search_vector(self._qvec(query), self.fetch, flt)
            if mode in ("hybrid", "keyword"):
                lists[tag + "keyword"] = self.store.search_keyword(query, self.fetch, flt, self.kw_max_df)
        fused = rrf(lists, weights={"keyword": self.kw_weight, "soft_keyword": self.kw_weight})
        for h in fused:
            h.score *= authority.get(h.doc_type, 1.0)
        fused.sort(key=lambda h: -h.score)
        if self.reranker is not None and fused:
            top = cap_per_doc(fused, self.max_per_doc)[: self.rerank_top]
            scores = self.reranker.score(query, [h.heading + " . " + h.text for h in top])
            for h, sc in zip(top, scores):
                h.score = float(sc)
            top.sort(key=lambda h: -h.score)
            return top[:k]
        return cap_per_doc(fused, self.max_per_doc)[:k]


class CrossEncoderReranker:
    """Local ONNX cross-encoder (fastembed). A cross-encoder reads question and passage TOGETHER, so it is slower but far
    sharper than the bi-encoder used for first-stage retrieval; it is only run on the ~30 fused candidates."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model
        self._m = TextCrossEncoder(model_name=model, cache_dir=str(cache_dir) if cache_dir else None)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return list(self._m.rerank(query, passages))
