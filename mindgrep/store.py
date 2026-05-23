"""Persistent vector store backed by JSON metadata + numpy embeddings.

Why: Avoid external vector-DB dependencies for a personal tool. JSON is
portable and human-readable; numpy provides fast cosine-similarity
search. This combination handles 10k-50k chunks comfortably on a laptop.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ChunkMeta:
    """Lightweight metadata for one indexed chunk."""

    chunk_id: str
    file_path: str
    headings: List[str] = field(default_factory=list)
    content: str = ""
    start_line: int = 0
    end_line: int = 0


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class VectorStore:
    """JSON + numpy backed vector store for chunk embeddings."""

    def __init__(self, index_dir: str) -> None:
        self.index_dir = index_dir
        self.chunks: List[ChunkMeta] = []
        self._embeddings: Optional[np.ndarray] = None
        self._dirty = False

    # ------------------------------------------------------------------
    # mutation
    # ------------------------------------------------------------------

    def add(self, metas: List[ChunkMeta], embeddings: List[List[float]]) -> None:
        """Insert chunk metadata and their embedding vectors."""
        if len(metas) != len(embeddings):
            raise ValueError(
                f"Length mismatch: {len(metas)} metas vs {len(embeddings)} embeddings"
            )
        if not metas:
            return

        self.chunks.extend(metas)
        new_embs = np.array(embeddings, dtype=np.float32)
        if self._embeddings is None:
            self._embeddings = new_embs
        else:
            self._embeddings = np.vstack([self._embeddings, new_embs])
        self._dirty = True

    def clear(self) -> None:
        """Remove all indexed data (in-memory only; call save() to persist)."""
        self.chunks = []
        self._embeddings = None
        self._dirty = True

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> List[Tuple[ChunkMeta, float]]:
        """Return the top_k most similar chunks to the query embedding."""
        if self._embeddings is None or len(self.chunks) == 0:
            return []

        query_vec = np.array(query_embedding, dtype=np.float32)
        # cosine similarity
        dots = np.dot(self._embeddings, query_vec)
        norms = np.linalg.norm(self._embeddings, axis=1) * np.linalg.norm(query_vec)
        similarities = dots / (norms + 1e-10)

        # top-k indices sorted descending
        if top_k >= len(similarities):
            top_indices = np.argsort(similarities)[::-1]
        else:
            top_indices = np.argpartition(similarities, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]

        results: List[Tuple[ChunkMeta, float]] = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score >= min_similarity:
                results.append((self.chunks[idx], score))
        return results

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist index to disk (index.json + embeddings.npy)."""
        os.makedirs(self.index_dir, exist_ok=True)
        meta_path = os.path.join(self.index_dir, "index.json")
        emb_path = os.path.join(self.index_dir, "embeddings.npy")

        payload: Dict = {
            "meta_version": 1,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "file_path": c.file_path,
                    "headings": c.headings,
                    "content": c.content,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                }
                for c in self.chunks
            ],
        }
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

        if self._embeddings is not None:
            np.save(emb_path, self._embeddings)

        self._dirty = False

    def load(self) -> bool:
        """Load index from disk.  Returns False when no index exists yet."""
        meta_path = os.path.join(self.index_dir, "index.json")
        emb_path = os.path.join(self.index_dir, "embeddings.npy")

        if not os.path.exists(meta_path):
            return False

        with open(meta_path, encoding="utf-8") as fh:
            payload = json.load(fh)

        self.chunks = [
            ChunkMeta(
                chunk_id=c["chunk_id"],
                file_path=c["file_path"],
                headings=c.get("headings", []),
                content=c.get("content", ""),
                start_line=c.get("start_line", 0),
                end_line=c.get("end_line", 0),
            )
            for c in payload["chunks"]
        ]

        if os.path.exists(emb_path):
            self._embeddings = np.load(emb_path)
            if len(self._embeddings) != len(self.chunks):
                # tolerate mismatch: drop embeddings that don't match
                self._embeddings = self._embeddings[: len(self.chunks)]

        self._dirty = False
        return True

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, int]:
        """Return a summary dict suitable for display."""
        unique_files = len({c.file_path for c in self.chunks})
        return {
            "num_chunks": len(self.chunks),
            "num_files": unique_files,
            "embedding_dim": (
                self._embeddings.shape[1] if self._embeddings is not None else 0
            ),
        }
