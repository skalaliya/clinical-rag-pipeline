from itertools import pairwise

import pytest

from clinical_rag.chunking import chunk_text


def test_short_text_single_chunk():
    chunks = chunk_text("D1", "One short sentence.")
    assert len(chunks) == 1
    assert chunks[0].doc_id == "D1"
    assert chunks[0].chunk_index == 0


def test_long_text_multiple_chunks_with_overlap():
    text = " ".join(f"Sentence number {i} contains some words for padding." for i in range(60))
    chunks = chunk_text("D1", text, chunk_size=300, overlap=80)
    assert len(chunks) > 3
    # overlap: consecutive chunks share at least one sentence
    def sentences(text: str) -> set[str]:
        return {s.strip(" .") for s in text.split(".") if s.strip()}

    for a, b in pairwise(chunks):
        shared = sentences(a.text) & sentences(b.text)
        assert shared, "expected overlapping content between consecutive chunks"


def test_chunk_indices_sequential():
    text = " ".join(f"Sentence {i} here." for i in range(100))
    chunks = chunk_text("D1", text, chunk_size=200, overlap=40)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_invalid_params_raise():
    with pytest.raises(ValueError):
        chunk_text("D1", "text", chunk_size=100, overlap=100)
