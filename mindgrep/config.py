"""Configuration from environment variables with sensible defaults.

Why: Centralise all knobs in one place so every module reads config
the same way and users control behaviour through env vars instead of
scattered CLI flags or magic constants.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Config:
    """All user-facing settings, sourced from env vars with fallbacks."""

    llm_provider: str = field(
        default_factory=lambda: os.getenv("MINDGREP_LLM_PROVIDER", "anthropic")
    )

    # Anthropic
    anthropic_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY")
    )
    anthropic_model: str = field(
        default_factory=lambda: os.getenv(
            "MINDGREP_ANTHROPIC_MODEL", "claude-sonnet-4-6"
        )
    )

    # OpenAI
    openai_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("MINDGREP_OPENAI_MODEL", "gpt-4o")
    )

    # MiMo (Xiaomi giveaway endpoint)
    mimo_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("MIMO_API_KEY")
    )
    mimo_base_url: str = field(
        default_factory=lambda: os.getenv(
            "MIMO_BASE_URL", "https://100t.xiaomimimo.com/v1"
        )
    )
    mimo_model: str = field(
        default_factory=lambda: os.getenv("MIMO_MODEL", "mimo")
    )

    # Embedding
    embed_model: str = field(
        default_factory=lambda: os.getenv(
            "MINDGREP_EMBED_MODEL", "all-MiniLM-L6-v2"
        )
    )

    # Index storage
    index_dir: str = field(
        default_factory=lambda: os.getenv(
            "MINDGREP_INDEX_DIR",
            os.path.join(os.path.expanduser("~"), ".mindgrep"),
        )
    )

    # Chunking
    chunk_max_chars: int = field(
        default_factory=lambda: int(os.getenv("MINDGREP_CHUNK_MAX", "2000"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("MINDGREP_CHUNK_OVERLAP", "200"))
    )

    # Retrieval
    top_k: int = field(
        default_factory=lambda: int(os.getenv("MINDGREP_TOP_K", "5"))
    )
    min_similarity: float = field(
        default_factory=lambda: float(os.getenv("MINDGREP_MIN_SIMILARITY", "0.3"))
    )

    def warnings(self) -> List[str]:
        """Return configuration issues that may cause runtime failures."""
        issues: List[str] = []
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            issues.append("ANTHROPIC_API_KEY is not set — 'ask' command will fail")
        if self.llm_provider == "openai" and not self.openai_api_key:
            issues.append("OPENAI_API_KEY is not set — 'ask' command will fail")
        return issues
