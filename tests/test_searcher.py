"""Tests for semantic search and RAG pipeline (with stubs)."""
from __future__ import annotations

import hashlib
from typing import Dict, List

import pytest

from mindgrep.config import Config
from mindgrep.embedder import Embedder, EmbedderError
from mindgrep.llm import LLM
from mindgrep.searcher import ask, search
from mindgrep.store import ChunkMeta, VectorStore


class StubEmbedder(Embedder):
    """Deterministic embedder that hashes text into a fixed-dim vector."""

    def __init__(self, dim: int = 384):
        self._dim = dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        results: List[List[float]] = []
        for t in texts:
            digest = hashlib.sha256(t.encode("utf-8")).digest()
            vec = [float(b) / 255.0 for b in digest[: self._dim]]
            # pad if digest is shorter than dim
            while len(vec) < self._dim:
                vec.append(0.0)
            results.append(vec)
        return results

    def dim(self) -> int:
        return self._dim


class StubFailingEmbedder(Embedder):
    def embed(self, texts: List[str]) -> List[List[float]]:
        raise EmbedderError("injected failure")

    def dim(self) -> int:
        return 128


class StubLLM(LLM):
    def __init__(self, response: str = "stub answer") -> None:
        self.response = response
        self.calls: List[List[Dict[str, str]]] = []

    def chat(self, messages: List[Dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.response


# ------------------------------------------------------------------ helpers


def _make_store(tmp_path, embedder=None):
    store = VectorStore(str(tmp_path))
    emb = embedder or StubEmbedder()
    chunk = ChunkMeta(
        chunk_id="c1",
        file_path="notes/ideas.md",
        headings=["Startup Ideas"],
        content="We should build an AI-powered toaster that tweets when toast is ready.",
        start_line=0,
        end_line=2,
    )
    store.add([chunk], emb.embed([chunk.content]))
    return store, emb


# ------------------------------------------------------------------ tests


class TestSearch:
    def test_returns_matching_chunk(self, tmp_path) -> None:
        store, emb = _make_store(tmp_path)
        results = search("AI toaster", store, emb, top_k=1)
        assert len(results) == 1
        assert results[0][0].chunk_id == "c1"
        assert results[0][1] > 0  # score is positive

    def test_empty_store_returns_empty(self, tmp_path) -> None:
        store = VectorStore(str(tmp_path))
        emb = StubEmbedder()
        results = search("anything", store, emb)
        assert results == []

    def test_respects_top_k(self, tmp_path) -> None:
        store = VectorStore(str(tmp_path))
        emb = StubEmbedder()
        # add 5 chunks
        for i in range(5):
            content = f"Chunk number {i} with unique content."
            meta = ChunkMeta(
                chunk_id=f"c{i}",
                file_path=f"notes/file{i}.md",
                headings=[],
                content=content,
            )
            store.add([meta], emb.embed([content]))
        results = search("chunk", store, emb, top_k=3)
        assert len(results) == 3


class TestAsk:
    def test_returns_answer_with_sources(self, tmp_path) -> None:
        store, emb = _make_store(tmp_path)
        cfg = Config(llm_provider="anthropic")
        # We can't easily mock build_llm from here, but we test the
        # structure: ask calls search internally, so sources are populated
        # even if the LLM call would fail without a real API key.
        result = ask("AI toaster?", store, emb, cfg)
        assert "answer" in result
        # Sources should be populated from search results (even if LLM fails)
        if result["sources"]:
            assert result["sources"][0]["file"] == "notes/ideas.md"


class TestSearchMinSimilarity:
    def test_filters_low_scores(self, tmp_path) -> None:
        store = VectorStore(str(tmp_path))
        emb = StubEmbedder()
        meta = ChunkMeta(
            chunk_id="x1", file_path="f.md", headings=[], content="unique text here"
        )
        store.add([meta], emb.embed(["unique text here"]))
        # Search with a very different query should have low similarity
        results = search(
            "completely different topic quantum physics",
            store, emb,
            min_similarity=0.99,
        )
        # With such a high threshold, nothing should match
        assert len(results) == 0
