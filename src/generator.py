"""Streaming generation against Ollama's ``/api/generate`` endpoint.

The NDJSON response stream is consumed line by line — no third-party
client library. The function yields token strings as they arrive.
"""
from __future__ import annotations

import json
from typing import Iterable, Iterator, List

import requests

from . import config
from .vector_store import ChunkResult


def build_prompt(system_prompt: str,
                 history: List[dict],
                 chunks: List[ChunkResult],
                 query: str) -> str:
    """Render the prompt template defined in PRD §11.7."""
    if history:
        history_lines = []
        for msg in history:
            role = msg.get("role", "user").upper()
            history_lines.append(f"{role}: {msg.get('content', '')}")
        history_block = "\n".join(history_lines)
    else:
        history_block = "(no prior turns)"

    if chunks:
        chunk_lines = []
        for i, c in enumerate(chunks, start=1):
            name = c.metadata.get("name", "unknown")
            type_ = c.metadata.get("type", "unknown")
            chunk_lines.append(f"[#{i} - {name} ({type_})]\n{c.text}")
        context_block = "\n\n".join(chunk_lines)
    else:
        context_block = "(no context retrieved)"

    return (
        f"{system_prompt}\n\n"
        f"[CONVERSATION HISTORY (most recent first, may be empty)]\n"
        f"{history_block}\n\n"
        f"[CONTEXT]\n{context_block}\n\n"
        f"[USER QUESTION]\n{query}\n\n"
        f"[ANSWER]\n"
    )


def stream_generate(prompt: str,
                    model: str = config.LLM_MODEL,
                    host: str = config.OLLAMA_HOST,
                    timeout: int = 300) -> Iterator[str]:
    """Yield token strings from Ollama's NDJSON stream."""
    url = f"{host}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": True}
    try:
        r = requests.post(url, json=payload, stream=True, timeout=timeout)
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            f"Cannot reach Ollama at {host}. Run 'ollama serve' and try again."
        ) from e
    if r.status_code == 404:
        raise RuntimeError(
            f"Model '{model}' not found. Run 'ollama pull {model}'."
        )
    r.raise_for_status()
    for raw_line in r.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        try:
            data = json.loads(raw_line)
        except json.JSONDecodeError:
            # streaming JSON parse failure → break cleanly with what we have
            break
        if "error" in data:
            raise RuntimeError(f"Ollama error: {data['error']}")
        token = data.get("response", "")
        if token:
            yield token
        if data.get("done"):
            break
