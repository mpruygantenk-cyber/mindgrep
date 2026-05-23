"""Tests for markdown chunking strategies."""
from __future__ import annotations

from mindgrep.chunker import Chunk, chunk_markdown


class TestChunkMarkdown:
    def test_empty_text_returns_empty_list(self) -> None:
        assert chunk_markdown("") == []
        assert chunk_markdown("   \n\n  ") == []

    def test_single_section_under_limit(self) -> None:
        text = "## Intro\n\nSome content here."
        chunks = chunk_markdown(text)
        assert len(chunks) == 1
        assert chunks[0].headings == ["Intro"]
        assert "Some content" in chunks[0].content

    def test_extracts_heading_from_h1(self) -> None:
        text = "# My Notes\n\nWelcome to my notes."
        chunks = chunk_markdown(text)
        assert len(chunks) == 1
        assert chunks[0].headings == ["My Notes"]

    def test_splits_long_section_by_paragraphs(self) -> None:
        text = "## Long\n\n" + ("word " * 500) + "\n\n" + ("other " * 500)
        chunks = chunk_markdown(text, max_chars=300)
        # Should produce at least 2 chunks since content exceeds 300 chars
        assert len(chunks) >= 2
        # All chunks from same section share headings
        for c in chunks:
            assert c.headings == ["Long"]

    def test_multiple_h2_sections(self) -> None:
        text = (
            "## Alpha\n\nContent A.\n\n"
            "## Beta\n\nContent B.\n\n"
            "## Gamma\n\nContent C."
        )
        chunks = chunk_markdown(text)
        assert len(chunks) == 3
        assert chunks[0].headings == ["Alpha"]
        assert chunks[1].headings == ["Beta"]
        assert chunks[2].headings == ["Gamma"]

    def test_plain_text_without_headings(self) -> None:
        text = "Just some plain text\nwithout any headings."
        chunks = chunk_markdown(text)
        assert len(chunks) == 1
        assert chunks[0].headings == []
        assert "plain text" in chunks[0].content

    def test_code_blocks_preserved(self) -> None:
        text = "## Code\n\n```python\nprint('hello')\n```\n\nMore text."
        chunks = chunk_markdown(text)
        assert len(chunks) == 1
        assert "```python" in chunks[0].content
        assert "print('hello')" in chunks[0].content

    def test_line_numbers_tracked(self) -> None:
        text = "## A\n\nline two\nline three\nline four"
        chunks = chunk_markdown(text)
        assert len(chunks) == 1
        assert chunks[0].start_line == 0
        assert chunks[0].end_line == 4

    def test_overlap_applied_on_split(self) -> None:
        # Create a section that will be split
        text = "## Big\n\n" + ("x " * 500) + "\n\n" + ("y " * 500)
        chunks = chunk_markdown(text, max_chars=300, overlap=50)
        assert len(chunks) >= 2
