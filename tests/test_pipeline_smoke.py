"""End-to-end smoke test. Requires Ollama running with both models pulled.

Skipped automatically if Ollama is unreachable or if the vector store is
empty (i.e., ingestion has not been run).
"""
import time
import uuid

import pytest
import requests

from src import config
from src.pipeline import RAGPipeline
from src.vector_store import count as vs_count


def _ollama_available() -> bool:
    try:
        r = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


@pytest.mark.skipif(not _ollama_available(),
                    reason="Ollama is not reachable on localhost:11434")
def test_einstein_smoke():
    if vs_count() == 0:
        pytest.skip("Vector store is empty — run scripts/run_ingest.py first.")

    pipeline = RAGPipeline()
    sources: list = []
    answer_parts: list[str] = []
    timing: dict = {}
    t0 = time.perf_counter()
    for ev in pipeline.ask("Who was Albert Einstein?", str(uuid.uuid4()),
                           stream=True):
        if ev["type"] == "sources":
            sources = ev["value"]
        elif ev["type"] == "token":
            answer_parts.append(ev["value"])
        elif ev["type"] == "done":
            timing = ev["value"]["timing"]
    elapsed = time.perf_counter() - t0
    answer = "".join(answer_parts).strip()

    assert answer, "expected a non-empty answer"
    assert len(sources) >= 1, "expected at least one retrieved source"
    assert "einstein" in answer.lower(), f"answer did not mention Einstein: {answer!r}"
    assert elapsed < 30, f"smoke test ran too long: {elapsed:.1f}s"
    assert "total_ms" in timing
