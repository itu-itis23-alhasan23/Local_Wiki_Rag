"""Hand-written sliding-window chunker with sentence-boundary preference.

No external library is used. The function takes a long string and returns a
list of overlapping text chunks. When possible the cut point is moved
backwards onto the closest sentence ending so a chunk does not finish in the
middle of a sentence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .entities import slugify, wikipedia_url


@dataclass
class Chunk:
    id: str
    entity_name: str
    entity_type: str
    chunk_index: int
    text: str
    source_url: str


def _find_sentence_break(text: str, start: int, end: int) -> int:
    """Return an index in (start, end] preferring a sentence boundary.

    Search backwards from ``end`` for ``. ``, ``? `` or ``! ``. If a
    boundary is found within a small look-back window, return the index
    just after the punctuation. Otherwise return ``end`` (hard cut).
    """
    if end >= len(text):
        return len(text)
    # Look back at most 25% of the window for a sentence terminator.
    lookback = max(40, (end - start) // 4)
    floor = max(start + 1, end - lookback)
    for i in range(end, floor, -1):
        # check punctuation immediately followed by whitespace
        if i - 2 >= 0 and text[i - 2] in ".?!" and text[i - 1] == " ":
            return i  # cut right after the space
    return end


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> List[str]:
    """Split ``text`` into overlapping chunks.

    Empty / whitespace-only input returns ``[]``. Strings shorter than
    ``chunk_size`` are returned as a single chunk.
    """
    if not text:
        return []
    text = text.strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    n = len(text)
    if n <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            end = _find_sentence_break(text, start, end)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        # Advance with overlap; ensure forward progress.
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return chunks


def build_chunks(entity: dict, type_: str, raw_text: str,
                 chunk_size: int = 700, overlap: int = 100) -> List[Chunk]:
    """Wrap ``chunk_text`` and emit ``Chunk`` objects with deterministic IDs."""
    slug = slugify(entity["name"])
    url = wikipedia_url(entity["wikipedia_title"])
    pieces = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
    return [
        Chunk(
            id=f"{slug}-{i:04d}",
            entity_name=entity["name"],
            entity_type=type_,
            chunk_index=i,
            text=piece,
            source_url=url,
        )
        for i, piece in enumerate(pieces)
    ]
