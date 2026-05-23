"""Semantic search and RAG question-answering over indexed notes.

Why: Search returns ranked chunks with similarity scores; ask runs the
full RAG pipeline (retrieve → augment → generate) so the LLM answers
from your notes with inline citations.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .config import Config
from .embedder import Embedder
from .llm import LLM, LLMError, build_llm
from .store import ChunkMeta, VectorStore

_RAG_PROMPT = """\
You are a research assistant. Answer the question using ONLY the notes below.
If the notes do not contain enough information, say so clearly.
Cite the file path and heading for every fact you use.

--- NOTES ---
{context}
--- END NOTES ---

Question: {question}
Answer:"""


def search(
    query: str,
    store: VectorStore,
    embedder: Embedder,
    top_k: int = 5,
    min_similarity: float = 0.0,
) -> List[Tuple[ChunkMeta, float]]:
    """Return chunks ranked by semantic similarity to *query*."""
    query_emb = embedder.embed([query])[0]
    return store.search(query_emb, top_k=top_k, min_similarity=min_similarity)


def ask(
    question: str,
    store: VectorStore,
    embedder: Embedder,
    cfg: Config,
) -> Dict:
    """Run RAG: retrieve relevant chunks, then ask the LLM to answer.

    Returns a dict with ``answer`` (str) and ``sources`` (list of dicts).
    """
    results = search(
        question, store, embedder,
        top_k=cfg.top_k, min_similarity=cfg.min_similarity,
    )

    if not results:
        return {
            "answer": (
                "No relevant notes found for your question. "
                "Try indexing your notes first with: mindgrep index <directory>"
            ),
            "sources": [],
        }

    # Build context block for the prompt
    parts: List[str] = []
    for chunk, score in results:
        header = f"File: {chunk.file_path}"
        if chunk.headings:
            header += f"  |  Section: {' > '.join(chunk.headings)}"
        header += f"  |  Lines {chunk.start_line}-{chunk.end_line}"
        parts.append(f"[{header}]\n{chunk.content}")

    context = "\n\n---\n\n".join(parts)
    prompt = _RAG_PROMPT.format(context=context, question=question)

    llm: LLM
    try:
        llm = build_llm(cfg)
    except ValueError as exc:
        return {
            "answer": f"LLM configuration error: {exc}",
            "sources": [
                {"file": r.file_path, "headings": r.headings, "score": s}
                for r, s in results
            ],
        }

    try:
        answer = llm.chat([{"role": "user", "content": prompt}])
    except LLMError as exc:
        return {
            "answer": f"LLM call failed: {exc}",
            "sources": [
                {"file": r.file_path, "headings": r.headings, "score": s}
                for r, s in results
            ],
        }

    return {
        "answer": answer,
        "sources": [
            {"file": r.file_path, "headings": r.headings, "score": s}
            for r, s in results
        ],
    }
