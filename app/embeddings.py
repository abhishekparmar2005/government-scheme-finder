"""Embedding backends.

* ``sentence-transformers`` (default): a multilingual model, so a Hindi question can retrieve
  English passages and vice versa.
* ``hashing``: a tiny deterministic bag-of-words embedder with no downloads. It is lexical only
  (no cross-language matching) and exists for offline development and automated tests.
"""
from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from .config import Settings, get_settings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # imported lazily (heavy)

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()


_STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "or", "what", "who", "how", "do", "i"}


class HashingEmbedder:
    """Deterministic hashed bag-of-words vectors (L2-normalised). Dev/test only."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"\w+", text.lower()):
            if token in _STOPWORDS:
                continue
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


@lru_cache(maxsize=2)
def _build(backend: str, model: str) -> Embedder:
    if backend == "hashing":
        return HashingEmbedder()
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model)
    raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend!r}")


def get_embedder(settings: Settings | None = None) -> Embedder:
    settings = settings or get_settings()
    return _build(settings.embedding_backend, settings.embedding_model)
