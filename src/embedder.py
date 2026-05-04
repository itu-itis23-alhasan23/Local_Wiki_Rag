"""Direct HTTP wrapper around Ollama's ``/api/embeddings`` endpoint.

Hand-written: no third-party RAG framework, just ``requests``.
"""
from __future__ import annotations

import time
from typing import List

import requests

from . import config


class OllamaUnreachableError(RuntimeError):
    pass


def _post_embedding(text: str, model: str, host: str, timeout: int = 60) -> List[float]:
    url = f"{host}/api/embeddings"
    try:
        r = requests.post(url, json={"model": model, "prompt": text}, timeout=timeout)
    except requests.exceptions.ConnectionError as e:
        raise OllamaUnreachableError(
            f"Ollama is not reachable at {host}. Run 'ollama serve'."
        ) from e
    if r.status_code >= 500:
        # one quick retry on transient server-side errors
        time.sleep(0.5)
        r = requests.post(url, json={"model": model, "prompt": text}, timeout=timeout)
    if r.status_code == 404:
        raise RuntimeError(
            f"Model '{model}' not found in Ollama. Run 'ollama pull {model}'."
        )
    r.raise_for_status()
    data = r.json()
    if "embedding" not in data:
        raise RuntimeError(f"Unexpected response from Ollama embeddings: {data!r}")
    return data["embedding"]


def embed(texts: List[str],
          model: str = config.EMBEDDING_MODEL,
          host: str = config.OLLAMA_HOST) -> List[List[float]]:
    """Embed each text sequentially via Ollama's HTTP API."""
    if isinstance(texts, str):
        texts = [texts]
    return [_post_embedding(t, model, host) for t in texts]


def embed_one(text: str,
              model: str = config.EMBEDDING_MODEL,
              host: str = config.OLLAMA_HOST) -> List[float]:
    return _post_embedding(text, model, host)
