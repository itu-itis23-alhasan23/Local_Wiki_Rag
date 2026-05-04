"""Wikipedia ingestion.

The Wikipedia ``action=query`` endpoint is called directly via ``requests`` —
no third-party ``wikipedia`` package, no LangChain document loader.
"""
from __future__ import annotations

from typing import Iterable

import requests

from . import config
from .chunker import Chunk, build_chunks
from .embedder import embed
from .entities import PEOPLE, PLACES, slugify
from .vector_store import add_chunks, existing_ids


WIKI_API = "https://en.wikipedia.org/w/api.php"


def fetch_wikipedia(title: str, timeout: int = 30) -> str:
    """Return the plain-text extract for a Wikipedia article title."""
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
    }
    r = requests.get(WIKI_API, params=params, timeout=timeout,
                     headers={"User-Agent": "local-wiki-rag/0.1 (course project)"})
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    for _pageid, page in pages.items():
        if "missing" in page:
            raise RuntimeError(f"Wikipedia page not found for title: {title!r}")
        text = page.get("extract", "")
        if not text:
            raise RuntimeError(f"Empty extract for {title!r} (possibly disambiguation)")
        return text
    raise RuntimeError(f"No pages returned for {title!r}")


def _raw_path(entity: dict):
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    return config.RAW_DIR / f"{slugify(entity['name'])}.txt"


def _load_raw(entity: dict, force: bool) -> str:
    path = _raw_path(entity)
    if path.exists() and not force:
        return path.read_text(encoding="utf-8")
    text = fetch_wikipedia(entity["wikipedia_title"])
    path.write_text(text, encoding="utf-8")
    return text


def ingest_entity(entity: dict, type_: str, force: bool = False) -> int:
    """Fetch + chunk + embed + upsert one entity. Returns chunks added."""
    raw_text = _load_raw(entity, force=force)
    chunks = build_chunks(entity, type_, raw_text,
                          chunk_size=config.CHUNK_SIZE,
                          overlap=config.CHUNK_OVERLAP)
    if not chunks:
        return 0
    if not force:
        already = existing_ids([c.id for c in chunks])
        chunks = [c for c in chunks if c.id not in already]
        if not chunks:
            return 0
    embeddings = embed([c.text for c in chunks])
    add_chunks(chunks, embeddings)
    return len(chunks)


def ingest_all(force: bool = False, limit: int | None = None,
               on_progress=None) -> dict:
    """Iterate PEOPLE then PLACES.

    Args:
        force: re-fetch Wikipedia and re-embed even if the cache hits.
        limit: optional cap on entities per category (debugging).
        on_progress: optional callable receiving (idx, total, entity, type_, chars, n_chunks).

    Returns a small summary dict suitable for the script's final print.
    """
    summary = {"people": 0, "places": 0, "chunks": 0, "errors": []}
    items: list[tuple[dict, str]] = []
    for e in PEOPLE[: limit if limit else None]:
        items.append((e, "person"))
    for e in PLACES[: limit if limit else None]:
        items.append((e, "place"))
    total = len(items)
    for idx, (entity, type_) in enumerate(items, start=1):
        try:
            raw_text = _load_raw(entity, force=force)
            n_chunks = ingest_entity(entity, type_, force=force)
            summary["chunks"] += n_chunks
            if type_ == "person":
                summary["people"] += 1
            else:
                summary["places"] += 1
            if on_progress:
                on_progress(idx, total, entity, type_, len(raw_text), n_chunks)
            else:
                print(f"[{idx:>2}/{total}] {entity['name']}: "
                      f"{len(raw_text)} chars, {n_chunks} chunks ({type_})")
        except Exception as exc:
            summary["errors"].append((entity["name"], str(exc)))
            print(f"[{idx:>2}/{total}] {entity['name']}: ERROR — {exc}")
    return summary
