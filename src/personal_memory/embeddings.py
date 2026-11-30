"""Lazy singleton CPU ONNX embedding provider using fastembed."""

from __future__ import annotations

import math
import threading
from typing import Protocol, Sequence

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIM = 384


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_document(self, text: str) -> list[float]: ...

    def embed_query(self, text: str) -> list[float]: ...


def normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


class FastEmbedProvider:
    """Process-wide singleton wrapper around fastembed.TextEmbedding."""

    _lock = threading.Lock()
    _instances: dict[str, object] = {}

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        self.model_name = model_name
        self.dim = dim

    def _model(self):
        with self._lock:
            inst = self._instances.get(self.model_name)
            if inst is None:
                from fastembed import TextEmbedding

                inst = TextEmbedding(model_name=self.model_name)
                self._instances[self.model_name] = inst
            return inst

    def embed_document(self, text: str) -> list[float]:
        model = self._model()
        vec = next(iter(model.embed([text])))
        return normalize(vec.tolist())

    def embed_query(self, text: str) -> list[float]:
        model = self._model()
        if hasattr(model, "query_embed"):
            vec = next(iter(model.query_embed([text])))
        else:
            vec = next(iter(model.embed([text])))
        return normalize(vec.tolist())
