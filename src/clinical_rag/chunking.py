"""Deterministic text chunking with overlap.

Sentence-aware sliding window: chunks break on sentence boundaries where
possible, with configurable overlap so answers spanning a boundary are never
lost. Pure Python — trivially unit-testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    text: str


def chunk_text(doc_id: str, text: str, chunk_size: int = 700, overlap: int = 120) -> list[Chunk]:
    """Split text into overlapping chunks of ~chunk_size characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        if current_len + len(sentence) > chunk_size and current:
            chunks.append(Chunk(doc_id, len(chunks), " ".join(current)))
            # carry overlap: keep trailing sentences up to `overlap` chars
            carried: list[str] = []
            carried_len = 0
            for s in reversed(current):
                if carried_len + len(s) > overlap:
                    break
                carried.insert(0, s)
                carried_len += len(s)
            current = carried
            current_len = carried_len
        current.append(sentence)
        current_len += len(sentence)

    if current:
        chunks.append(Chunk(doc_id, len(chunks), " ".join(current)))
    return chunks
