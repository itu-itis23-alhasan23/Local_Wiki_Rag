"""End-to-end RAG orchestrator.

The single public class ``RAGPipeline`` exposes one method ``ask`` that
returns an iterator of typed events. The Streamlit UI and the CLI both
consume this iterator. Cache, history, classifier, retriever and generator
are wired here — nowhere else.
"""
from __future__ import annotations

import json
import time
from typing import Iterator, List, Optional

from . import cache, config, history
from .classifier import QueryRoute, classify
from .generator import build_prompt, stream_generate
from .retriever import best_distance, retrieve
from .vector_store import ChunkResult


_FALLBACK_ANSWER = "I don't know based on the available data."


def _sources_payload(results: List[ChunkResult]) -> List[dict]:
    out = []
    for r in results:
        snippet = r.text[:280] + ("..." if len(r.text) > 280 else "")
        out.append({
            "id": r.id,
            "name": r.metadata.get("name"),
            "type": r.metadata.get("type"),
            "chunk_index": r.metadata.get("chunk_index"),
            "source_url": r.metadata.get("source_url"),
            "distance": round(r.distance, 4),
            "snippet": snippet,
        })
    return out


def _route_from_history(session_id: str) -> Optional[QueryRoute]:
    """Build a route from the previous user turn so follow-ups can inherit it."""
    prev_user = history.last_user_message(session_id)
    if not prev_user:
        return None
    return classify(prev_user, previous_route=None)


class RAGPipeline:
    def __init__(self,
                 model: str = config.LLM_MODEL,
                 top_k: int = config.TOP_K,
                 history_turns: int = config.HISTORY_TURNS,
                 distance_threshold: float = config.DISTANCE_THRESHOLD):
        self.model = model
        self.top_k = top_k
        self.history_turns = history_turns
        self.distance_threshold = distance_threshold

    def ask(self, query: str, session_id: str, stream: bool = True) -> Iterator[dict]:
        query = (query or "").strip()
        if not query:
            yield {"type": "done",
                   "value": {"answer": "", "timing": {"retrieval_ms": 0,
                                                       "generation_ms": 0,
                                                       "total_ms": 0}}}
            return

        t_total_start = time.perf_counter()

        # ---------- cache ----------
        key = cache.cache_key(query, self.model, self.top_k)
        hit = cache.get_cached(key)
        if hit is not None:
            yield {"type": "cache_hit", "value": True}
            yield {"type": "sources", "value": hit["sources"]}
            if stream:
                yield {"type": "token", "value": hit["answer"]}
            total_ms = int((time.perf_counter() - t_total_start) * 1000)
            history.append(session_id, "user", query)
            history.append(session_id, "assistant", hit["answer"],
                           sources_json=json.dumps(hit["sources"]))
            yield {"type": "done",
                   "value": {"answer": hit["answer"],
                             "timing": {"retrieval_ms": 0,
                                        "generation_ms": 0,
                                        "total_ms": total_ms}}}
            return

        yield {"type": "cache_hit", "value": False}

        # ---------- classify (with previous-turn carry-over) ----------
        prev_route = _route_from_history(session_id)
        route = classify(query, previous_route=prev_route)
        yield {"type": "route", "value": route}

        # ---------- retrieve ----------
        t_r0 = time.perf_counter()
        try:
            results = retrieve(query, route, top_k=self.top_k)
        except Exception as exc:
            yield {"type": "token", "value": f"[Error during retrieval: {exc}]"}
            total_ms = int((time.perf_counter() - t_total_start) * 1000)
            yield {"type": "done",
                   "value": {"answer": "",
                             "timing": {"retrieval_ms": 0,
                                        "generation_ms": 0,
                                        "total_ms": total_ms}}}
            return
        retrieval_ms = int((time.perf_counter() - t_r0) * 1000)

        sources = _sources_payload(results)
        yield {"type": "sources", "value": sources}

        # ---------- short-circuit on weak retrieval for unknown queries ----------
        bd = best_distance(results)
        if (route.query_type == "unknown"
                and (bd is None or bd > self.distance_threshold)):
            answer = _FALLBACK_ANSWER
            if stream:
                yield {"type": "token", "value": answer}
            total_ms = int((time.perf_counter() - t_total_start) * 1000)
            cache.set_cached(key, answer, sources)
            history.append(session_id, "user", query)
            history.append(session_id, "assistant", answer,
                           sources_json=json.dumps(sources))
            yield {"type": "done",
                   "value": {"answer": answer,
                             "timing": {"retrieval_ms": retrieval_ms,
                                        "generation_ms": 0,
                                        "total_ms": total_ms}}}
            return

        # ---------- prompt + generate ----------
        recent_msgs = history.recent(session_id, n=self.history_turns)
        history_dicts = [{"role": m.role, "content": m.content} for m in recent_msgs]
        prompt = build_prompt(config.SYSTEM_PROMPT, history_dicts, results, query)

        t_g0 = time.perf_counter()
        chunks: list[str] = []
        try:
            for tok in stream_generate(prompt, model=self.model):
                chunks.append(tok)
                if stream:
                    yield {"type": "token", "value": tok}
        except Exception as exc:
            err = f"[Error during generation: {exc}]"
            chunks.append(err)
            if stream:
                yield {"type": "token", "value": err}
        generation_ms = int((time.perf_counter() - t_g0) * 1000)

        answer = "".join(chunks).strip()
        total_ms = int((time.perf_counter() - t_total_start) * 1000)

        if answer:
            cache.set_cached(key, answer, sources)
        history.append(session_id, "user", query)
        history.append(session_id, "assistant", answer,
                       sources_json=json.dumps(sources))

        yield {"type": "done",
               "value": {"answer": answer,
                         "timing": {"retrieval_ms": retrieval_ms,
                                    "generation_ms": generation_ms,
                                    "total_ms": total_ms}}}
