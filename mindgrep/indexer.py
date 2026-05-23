"""Walk directories and build the search index from markdown files.

Why: Decouple filesystem traversal from chunking and embedding so each
stage can be tested and tuned independently.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional

from .chunker import chunk_markdown
from .config import Config
from .embedder import Embedder
from .store import ChunkMeta, VectorStore, _hash_text


def _find_markdown_files(root_dir: str) -> List[str]:
    """Return absolute paths to every .md / .markdown file under root_dir."""
    found: List[str] = []
    for dirpath, _dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.endswith(".md") or fname.endswith(".markdown"):
                found.append(os.path.join(dirpath, fname))
    return sorted(found)


def index_directory(
    root_dir: str,
    store: VectorStore,
    embedder: Embedder,
    cfg: Config,
    on_progress: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, int]:
    """Index every markdown file under *root_dir* into *store*.

    Returns a ``{"files": N, "chunks": M}`` summary.
    """
    files = _find_markdown_files(root_dir)
    total_files = 0
    total_chunks = 0

    for filepath in files:
        try:
            with open(filepath, encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            continue

        if not text.strip():
            continue

        chunks = chunk_markdown(text, cfg.chunk_max_chars, cfg.chunk_overlap)
        if not chunks:
            continue

        metas: List[ChunkMeta] = []
        texts: List[str] = []
        for c in chunks:
            metas.append(
                ChunkMeta(
                    chunk_id=_hash_text(filepath + c.content),
                    file_path=filepath,
                    headings=c.headings,
                    content=c.content,
                    start_line=c.start_line,
                    end_line=c.end_line,
                )
            )
            texts.append(c.content)

        embeddings = embedder.embed(texts)
        store.add(metas, embeddings)

        total_files += 1
        total_chunks += len(chunks)

        if on_progress:
            on_progress(filepath, len(chunks))

    store.save()
    return {"files": total_files, "chunks": total_chunks}
