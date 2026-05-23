"""Tests for LLM provider abstraction and StubLLM."""
from __future__ import annotations

from typing import Dict, List, Optional

import pytest

from mindgrep.config import Config
from mindgrep.llm import (
    AnthropicLLM,
    LLM,
    LLMError,
    MiMoLLM,
    OpenAILLM,
    build_llm,
)


class StubLLM(LLM):
    """Deterministic stub that returns canned responses or a default."""

    def __init__(self, responses: Optional[List[str]] = None):
        self.responses = responses or []
        self.calls: List[List[Dict[str, str]]] = []

    def chat(self, messages: List[Dict[str, str]]) -> str:
        self.calls.append(messages)
        if self.responses:
            return self.responses.pop(0)
        return "stub response"


class TestBuildLLM:
    def test_anthropic(self) -> None:
        cfg = Config(llm_provider="anthropic", anthropic_api_key="sk-test")
        llm = build_llm(cfg)
        assert isinstance(llm, AnthropicLLM)

    def test_openai(self) -> None:
        cfg = Config(llm_provider="openai", openai_api_key="sk-test")
        llm = build_llm(cfg)
        assert isinstance(llm, OpenAILLM)

    def test_mimo(self) -> None:
        cfg = Config(llm_provider="mimo")
        llm = build_llm(cfg)
        assert isinstance(llm, MiMoLLM)

    def test_unknown_provider_raises(self) -> None:
        cfg = Config(llm_provider="unknown")
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            build_llm(cfg)

    def test_provider_case_insensitive(self) -> None:
        cfg = Config(llm_provider="OPENAI", openai_api_key="sk-test")
        llm = build_llm(cfg)
        assert isinstance(llm, OpenAILLM)


class TestStubLLM:
    def test_returns_canned_response(self) -> None:
        stub = StubLLM(responses=["hello world"])
        assert stub.chat([{"role": "user", "content": "hi"}]) == "hello world"

    def test_returns_default_when_empty(self) -> None:
        stub = StubLLM()
        assert stub.chat([{"role": "user", "content": "hi"}]) == "stub response"

    def test_records_all_calls(self) -> None:
        stub = StubLLM(responses=["a", "b"])
        stub.chat([{"role": "user", "content": "one"}])
        stub.chat([{"role": "user", "content": "two"}])
        assert len(stub.calls) == 2
        assert stub.calls[0][0]["content"] == "one"
        assert stub.calls[1][0]["content"] == "two"

    def test_consumes_responses_in_order(self) -> None:
        stub = StubLLM(responses=["first", "second"])
        assert stub.chat([]) == "first"
        assert stub.chat([]) == "second"
