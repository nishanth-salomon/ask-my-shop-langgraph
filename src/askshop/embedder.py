"""Embedder port + adapters. All vectors are unit-normalised so cosine similarity == dot product."""
import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. NOT semantic: it is the offline test double, so tests need no model
    download. Texts that share tokens get similar vectors, which is enough to test retrieval plumbing and ranking."""

    name = "hash-384"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in TOKEN.findall(t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
        return _normalise(out)


class FastEmbedder:
    """Local ONNX embeddings via fastembed (no PyTorch, no API cost). bge-small-en-v1.5 = 384 dims."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_dir: str | Path | None = None, batch_size: int = 64):
        from fastembed import TextEmbedding  # imported lazily so tests that use HashEmbedder never load it

        self.name, self.dim, self._bs = f"fastembed:{model}", 384, batch_size
        self._model = TextEmbedding(model, cache_dir=str(cache_dir) if cache_dir else None)

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.asarray(list(self._model.embed(texts, batch_size=self._bs)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        # bge models are trained with an instruction prefix on the QUERY side only
        return self.embed(["Represent this sentence for searching relevant passages: " + text])[0]
