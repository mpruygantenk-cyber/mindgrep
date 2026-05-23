"""Embedding abstraction for turning text chunks into dense vectors.

Why: Keep embedding logic separate from storage and retrieval so the
model can be swapped without touching the index format. Default is a
local sentence-transformer so indexing works offline with no API cost.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional


class EmbedderError(Exception):
    """Raised when embedding generation fails."""


class Embedder(ABC):
    """Common interface for text-embedding backends."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Encode a batch of texts into embedding vectors."""
        ...

    @abstractmethod
    def dim(self) -> int:
        """Return the dimensionality of produced embeddings."""
        ...


class SentenceTransformersEmbedder(Embedder):
    """Local embedding via sentence-transformers (default).

    Uses all-MiniLM-L6-v2: 384-dim, ~80 MB download, runs on CPU.
    Good enough for semantic search over personal notes.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model: Optional[object] = None

    def _get_model(self) -> object:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            model = self._get_model()
            embeddings = model.encode(texts, show_progress_bar=False)
            return embeddings.tolist()
        except Exception as exc:
            raise EmbedderError(f"Embedding failed: {exc}") from exc

    def dim(self) -> int:
        model = self._get_model()
        return model.get_sentence_embedding_dimension()
