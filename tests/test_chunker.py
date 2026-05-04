"""Unit tests for the hand-written chunker."""
from src.chunker import build_chunks, chunk_text


def test_empty_input_returns_empty_list():
    assert chunk_text("") == []
    assert chunk_text("   \n  \t ") == []


def test_short_text_returns_single_chunk():
    short = "Just a short sentence."
    assert chunk_text(short, chunk_size=700, overlap=100) == [short]


def test_exact_chunk_size_returns_single_chunk():
    text = "a" * 700
    chunks = chunk_text(text, chunk_size=700, overlap=100)
    assert chunks == [text]


def test_long_text_produces_multiple_chunks_with_overlap():
    # Build a long sentence-rich text.
    sentence = "This is sentence number {n}. "
    text = "".join(sentence.format(n=i) for i in range(200))
    chunks = chunk_text(text, chunk_size=700, overlap=100)
    assert len(chunks) > 1
    # Each chunk respects the size budget (allow small slack for sentence snap).
    for c in chunks:
        assert len(c) <= 700


def test_sentence_boundary_preference():
    # First chunk should end at a sentence boundary if one exists in the lookback.
    text = ("Alpha sentence one. " * 30) + ("Beta sentence two. " * 30)
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    # The first chunk must end with a sentence terminator + (optional space) trimmed.
    assert chunks[0].rstrip().endswith(".")


def test_deterministic_ids():
    entity = {"name": "Albert Einstein", "wikipedia_title": "Albert Einstein"}
    raw = "A. " * 500
    a = build_chunks(entity, "person", raw, chunk_size=200, overlap=40)
    b = build_chunks(entity, "person", raw, chunk_size=200, overlap=40)
    assert [c.id for c in a] == [c.id for c in b]
    assert a[0].id == "albert-einstein-0000"
    assert a[1].id == "albert-einstein-0001"


def test_build_chunks_metadata():
    entity = {"name": "Eiffel Tower", "wikipedia_title": "Eiffel Tower"}
    chunks = build_chunks(entity, "place", "Some text about it.")
    assert len(chunks) == 1
    c = chunks[0]
    assert c.entity_name == "Eiffel Tower"
    assert c.entity_type == "place"
    assert c.chunk_index == 0
    assert "Eiffel" in c.source_url
