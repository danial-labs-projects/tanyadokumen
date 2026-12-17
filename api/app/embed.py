"""Text embeddings. Runs on the server's CPU, so search costs nothing per query."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

DIM = 384
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class FastEmbedder:
    """Multilingual MiniLM through ONNX Runtime. Malay and English share one space,
    so an English question finds a Malay passage and the other way round."""

    dim = DIM

    def __init__(self, model: str = MODEL, cache_dir: str | None = None, threads: int | None = None):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model, cache_dir=cache_dir, threads=threads)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.array(list(self._model.embed(texts, batch_size=32)), dtype=np.float32))


_WORD = re.compile(r"\w+")


class HashEmbedder:
    """Deterministic bag-of-words vectors for tests. No model download."""

    dim = DIM

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in _WORD.findall(text.lower()):
                h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "little")
                out[row, h % self.dim] += 1.0
        return _normalize(out)
