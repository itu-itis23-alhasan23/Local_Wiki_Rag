"""Retriever orchestration.

Hand-rolled: embed the query, query Chroma with the appropriate filter,
return formatted results. No LangChain Retriever class used.
"""
from __future__ import annotations

from typing import List, Optional

from . import config
from .classifier import QueryRoute, where_filter
from .embedder import embed_one
from .vector_store import ChunkResult, query as vs_query


def retrieve(query: str,
             route: QueryRoute,
             top_k: int = config.TOP_K,
             model: str = config.EMBEDDING_MODEL,
             host: str = config.OLLAMA_HOST) -> List[ChunkResult]:
    embedding = embed_one(query, model=model, host=host)
    where = where_filter(route)
    return vs_query(embedding, top_k=top_k, where=where)


def best_distance(results: List[ChunkResult]) -> Optional[float]:
    if not results:
        return None
    return min(r.distance for r in results)
