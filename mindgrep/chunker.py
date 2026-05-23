"""Split markdown into semantic chunks at heading boundaries.

Why: Character-window chunking destroys markdown structure and produces
fragments that lack section context. Heading-aware chunking keeps
logical sections together so retrieved chunks are self-contained and
traceable to their source heading.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class Chunk:
    """A semantic slice of a markdown document."""

    content: str
    headings: List[str] = field(default_factory=list)
    start_line: int = 0
    end_line: int = 0


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_H2_SPLIT_RE = re.compile(r"\n(?=##?\s)")


def chunk_markdown(
    text: str,
    max_chars: int = 2000,
    overlap: int = 200,
) -> List[Chunk]:
    """Split markdown text into semantic chunks.

    Strategy:
    1. Split the document at H1/H2 headings to preserve section integrity.
    2. Extract the heading title as context metadata for each section.
    3. If a section exceeds max_chars, split it further at paragraph gaps.
    4. Apply character overlap between consecutive chunks from the same section.
    """
    if not text.strip():
        return []

    chunks: List[Chunk] = []
    sections = _H2_SPLIT_RE.split(text)
    line_offset = 0

    for section in sections:
        section_lines = section.split("\n")
        section_start = line_offset
        section_text = section.strip()

        if not section_text:
            line_offset += len(section_lines)
            continue

        headings: List[str] = []
        if section_lines:
            m = _HEADING_RE.match(section_lines[0])
            if m:
                headings.append(m.group(2).strip())

        section_end = section_start + len(section_lines) - 1

        if len(section_text) <= max_chars:
            chunks.append(
                Chunk(
                    content=section_text,
                    headings=headings,
                    start_line=section_start,
                    end_line=section_end,
                )
            )
        else:
            # Split long sections at paragraph boundaries
            paragraphs = section_text.split("\n\n")
            buffer = ""
            buf_start = section_start

            for para in paragraphs:
                if len(buffer) + len(para) > max_chars and buffer:
                    buf_end = buf_start + buffer.count("\n")
                    chunks.append(
                        Chunk(
                            content=buffer.strip(),
                            headings=headings,
                            start_line=buf_start,
                            end_line=buf_end,
                        )
                    )
                    if overlap > 0 and len(buffer) > overlap:
                        buffer = buffer[-overlap:] + "\n\n" + para
                    else:
                        buffer = para
                    buf_start = buf_end + 1
                else:
                    buffer = buffer + "\n\n" + para if buffer else para

            if buffer.strip():
                chunks.append(
                    Chunk(
                        content=buffer.strip(),
                        headings=headings,
                        start_line=buf_start,
                        end_line=section_end,
                    )
                )

        line_offset += len(section_lines)

    return chunks
