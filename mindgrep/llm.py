"""LLM provider abstraction: Anthropic, OpenAI, and MiMo backends.

Why: Decouple the RAG pipeline from any single vendor so users can
switch providers via config without changing application code. Each
backend normalises its vendor-specific API into the common chat()
interface the rest of the app depends on.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from .config import Config


class LLMError(Exception):
    """Raised when an LLM provider fails to return a response."""


class LLM(ABC):
    """Common interface for every language-model backend."""

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]]) -> str:
        """Send a conversation and return the model's text response."""
        ...


class AnthropicLLM(LLM):
    """Anthropic Claude backend via the official SDK."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._client: Optional[object] = None

    def _get_client(self) -> object:
        if self._client is None:
            from anthropic import Anthropic

            self._client = Anthropic(api_key=self._cfg.anthropic_api_key)
        return self._client

    def chat(self, messages: List[Dict[str, str]]) -> str:
        system: Optional[str] = None
        api_messages: List[Dict[str, str]] = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                api_messages.append(m)

        try:
            kwargs: Dict = {
                "model": self._cfg.anthropic_model,
                "max_tokens": 4096,
                "messages": api_messages,
            }
            if system:
                kwargs["system"] = system
            resp = self._get_client().messages.create(**kwargs)
            content = resp.content
            if content and len(content) > 0:
                return content[0].text
            return ""
        except Exception as exc:
            raise LLMError(f"Anthropic API call failed: {exc}") from exc


class OpenAILLM(LLM):
    """OpenAI backend via the official SDK."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._client: Optional[object] = None

    def _get_client(self) -> object:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._cfg.openai_api_key)
        return self._client

    def chat(self, messages: List[Dict[str, str]]) -> str:
        try:
            resp = self._get_client().chat.completions.create(
                model=self._cfg.openai_model,
                messages=messages,
            )
            choice = resp.choices[0]
            return choice.message.content or ""
        except Exception as exc:
            raise LLMError(f"OpenAI API call failed: {exc}") from exc


class MiMoLLM(LLM):
    """Xiaomi MiMo backend — OpenAI-compatible endpoint with custom base URL.

    Why: MiMo exposes an OpenAI-compatible chat API so we reuse the
    OpenAI SDK and only swap the base URL and model name.
    """

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._client: Optional[object] = None

    def _get_client(self) -> object:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self._cfg.mimo_api_key or "mimo",
                base_url=self._cfg.mimo_base_url,
            )
        return self._client

    def chat(self, messages: List[Dict[str, str]]) -> str:
        try:
            resp = self._get_client().chat.completions.create(
                model=self._cfg.mimo_model,
                messages=messages,
            )
            choice = resp.choices[0]
            return choice.message.content or ""
        except Exception as exc:
            raise LLMError(f"MiMo API call failed: {exc}") from exc


def build_llm(cfg: Config) -> LLM:
    """Factory: return the LLM backend named in config."""
    provider = cfg.llm_provider.lower()
    if provider == "anthropic":
        return AnthropicLLM(cfg)
    if provider == "openai":
        return OpenAILLM(cfg)
    if provider == "mimo":
        return MiMoLLM(cfg)
    raise ValueError(
        f"Unknown LLM provider '{provider}'. "
        "Valid options: anthropic, openai, mimo."
    )
