"""Thin wrapper around a single ChromaDB persistent collection.

Design choice — Option B: one collection, ``type`` metadata field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import chromadb

from . import config
from .chunker import Chunk


@dataclass
class ChunkResult:
    text: str
    metadata: dict
    distance: float
    id: str


_client = None
_collection = None


def _get_client():
    global _client
    if _client is None:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client


def get_collection():
    global _collection
    if _collection is None:
        client = _get_client()
        _collection = client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def existing_ids(ids: List[str]) -> set:
    if not ids:
        return set()
    col = get_collection()
    got = col.get(ids=ids)
    return set(got.get("ids", []) or [])


def add_chunks(chunks: List[Chunk], embeddings: List[List[float]]) -> None:
    if not chunks:
        return
    col = get_collection()
    col.upsert(
        ids=[c.id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "name": c.entity_name,
                "type": c.entity_type,
                "chunk_index": c.chunk_index,
                "source_url": c.source_url,
            }
            for c in chunks
        ],
    )


def query(embedding: List[float], top_k: int = config.TOP_K,
          where: Optional[dict] = None) -> List[ChunkResult]:
    col = get_collection()
    kwargs = dict(query_embeddings=[embedding], n_results=top_k)
    if where:
        kwargs["where"] = where
    res = col.query(**kwargs)
    out: List[ChunkResult] = []
    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    for i in range(len(ids)):
        out.append(ChunkResult(
            id=ids[i],
            text=docs[i],
            metadata=metas[i] or {},
            distance=float(dists[i]) if dists[i] is not None else 0.0,
        ))
    return out


def count() -> int:
    return get_collection().count()


def reset() -> None:
    """Drop and recreate the collection."""
    global _collection
    client = _get_client()
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    _collection = None
    get_collection()
