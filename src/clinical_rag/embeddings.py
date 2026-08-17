"""Embedding backends.

- "st":   sentence-transformers (default; real semantic embeddings, runs locally)
- "hash": deterministic hashed bag-of-words — dependency-free, used in tests/CI
          so the pipeline is verifiable without downloading a model.

Both produce unit-length vectors of the same dimensionality, so the rest of
the pipeline is backend-agnostic.
"""

from __future__ import annotations

import hashlib
import math

from .config import settings


def _hash_embed(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    for token in text.lower().split():
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class Embedder:
    def __init__(self, backend: str | None = None, dim: int | None = None) -> None:
        self.backend = backend or settings.embedding_backend
        self.dim = dim or settings.embedding_dim
        self._model = None
        if self.backend == "st":
            from sentence_transformers import SentenceTransformer  # lazy import

            self._model = SentenceTransformer(settings.embedding_model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.backend == "hash":
            return [_hash_embed(t, self.dim) for t in texts]
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
