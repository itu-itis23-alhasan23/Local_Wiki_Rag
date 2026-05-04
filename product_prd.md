# Product Requirements Document
# Local Wikipedia RAG Assistant

**Codename:** `local-wiki-rag`
**Course:** BLG483E — Project 3
**Runtime:** A single laptop, fully offline after the initial Wikipedia fetch and `ollama pull`.
**Primary deliverable:** A Streamlit chat app (plus a CLI) that answers questions about famous people and famous places using local retrieval-augmented generation against a curated Wikipedia corpus.

> This document is the source of truth. If anything in the README or in code disagrees with this PRD, the PRD wins.

---

## 1. Project Overview

This project builds a simplified, fully-local ChatGPT-style assistant. It ingests Wikipedia content for a curated set of famous people and places, embeds the content using a local model, stores everything in a local vector database, and answers user questions by retrieving relevant chunks and feeding them to a local LLM running through Ollama.

Pedagogical lineage:
- **Project 1** — indexing and retrieval.
- **Project 2** — AI-driven workflows.
- **Project 3 (this one)** — combining both into a working RAG application.

## 2. Objectives & Success Criteria

The system is successful when **all** of the following are true:

1. A user can run `ollama serve`, run the ingestion script once, then launch the Streamlit app and ask natural-language questions about any of the 20+20 minimum entities and receive grounded answers within ~10 seconds on a typical laptop.
2. Out-of-corpus questions (e.g., "Who is the president of Mars") return `I don't know based on the available data.` rather than a hallucinated answer.
3. The retrieval pipeline correctly classifies queries as **person**, **place**, **mixed**, or **unknown** and filters the vector store accordingly.
4. The grader can clone the repo and follow the README to a working instance with no out-of-band help.
5. All four chosen optional extensions — streaming, citations, multi-turn history, caching + latency — are demonstrable.

## 3. Users & User Stories

**Primary user:** the course instructor evaluating the submission.
**Secondary user:** any developer with a laptop and Ollama.

User stories:
- As a user, I open the chat app and ask "Who was Albert Einstein?" and receive a 2–5 sentence answer based only on the ingested Wikipedia content.
- As a user, I expand a "Sources" panel and see exactly which chunks the model used, with the entity name and Wikipedia URL.
- As a user, I ask a follow-up like "What did he win?" and the system understands "he" refers to Einstein from the previous turn.
- As a user, I ask "Compare the Eiffel Tower and the Statue of Liberty" and the system retrieves chunks for both places.
- As a user, I ask "Who is John Doe?" and the system says it doesn't know.
- As a user, I see retrieval / generation / total latency for every answer.
- As a user, I see a "Cached" indicator when an identical query has been asked before.
- As a developer, I can run the same pipeline through a CLI for scripted use.

## 4. Scope

### 4.1 In Scope
Wikipedia ingestion for the listed entities, custom chunking, local embedding via Ollama, persistent ChromaDB store, rule-based query classification, top-K retrieval with metadata filtering, grounded LLM generation with `llama3.2:3b`, Streamlit chat UI, CLI, multi-turn history, response caching, latency display, source citations, streaming token output, end-to-end and unit tests.

### 4.2 Out of Scope (Non-goals)
- Web crawling beyond the explicitly listed Wikipedia pages.
- Fine-tuning of any model.
- Any external LLM API integration whatsoever.
- Production-grade authentication, multi-user support, or multi-tenant deployment (deferred to `recommendation.md`).
- Cloud deployment (this is `localhost` only).

---

## 5. Functional Requirements

### 5.1 Ingestion (`src/ingest.py`)
- Fetch raw plain-text content for each entity in `src/entities.py` using the Wikipedia `action=query` API directly via `requests`. Endpoint:
  `https://en.wikipedia.org/w/api.php?action=query&format=json&titles=<title>&prop=extracts&explaintext=1&redirects=1`
- Save raw text to `data/raw/<slug>.txt` for caching and reproducibility.
- Re-runs are idempotent: if the raw file exists and `--force` is not passed, skip the network call.
- Each entity carries metadata: `name`, `type` (`"person" | "place"`), `wikipedia_url`, `wikipedia_title`.
- Print progress with counts (e.g., `[ 7/40] Eiffel Tower: 4231 chars, 7 chunks`).

### 5.2 Chunking (`src/chunker.py`) — must be hand-written, see §8
- Sliding window with configurable size and overlap. Defaults: `chunk_size=700`, `overlap=100` characters.
- Snap to sentence boundaries when possible (search backwards from the boundary for `. `, `? `, `! `; if not found within a small window, hard cut).
- Output a list of `Chunk` objects: `{id, entity_name, entity_type, chunk_index, text, source_url}`.
- IDs must be deterministic (e.g., `f"{slug}-{chunk_index:04d}"`) so re-ingestion upserts cleanly.

### 5.3 Embedding & Vector Store (`src/embedder.py`, `src/vector_store.py`)
- **Embedding model:** `nomic-embed-text` via Ollama's `/api/embeddings` endpoint. The wrapper calls Ollama's HTTP API directly with `requests`. Do **not** use a LangChain embedder.
- **Vector store:** ChromaDB `PersistentClient` at `data/chroma/`.
- **Design choice — Option B (single collection with metadata).** Justification (this exact text must appear in `README.md`'s design notes):
  > A single collection named `wiki_rag` with a `type` metadata field (`"person"` or `"place"`) gives us the same isolation as two collections via `where={"type": "person"}`, but also lets mixed queries hit both types in one call by passing no filter or `where={"type": {"$in": ["person", "place"]}}`. It avoids duplicated code paths and makes follow-ups across types trivial.
- Collection name: `wiki_rag`.
- Each chunk is stored with its embedding and metadata `{name, type, chunk_index, source_url}`.

### 5.4 Query Classification (`src/classifier.py`) — hand-written rule-based
1. Lowercase the query.
2. Match against the canonical names of ingested people and places (and a small alias list, e.g., `"einstein" → "Albert Einstein"`).
3. If only people are matched → `"person"`. Only places → `"place"`. Both → `"mixed"`. Neither → `"unknown"`.
4. On `"unknown"`, apply keyword heuristics:
   - place keywords: `where`, `located`, `country`, `city`, `tower`, `mountain`, `wonder`, `landmark`, `building`, `wall`, `pyramid`, `canyon`, etc.
   - person keywords: `born`, `died`, `discovered`, `wrote`, `painted`, `composed`, `scientist`, `physicist`, `singer`, `painter`, `writer`, `player`, etc.
5. If the previous user turn matched a specific entity, propagate that entity to the current turn (this is how follow-ups like "What did he win?" work). The pipeline passes the previous turn into the classifier.
6. If still `"unknown"`, the retriever runs without a `where` filter and the pipeline applies a distance threshold before deciding to call the LLM.
- Returns a `QueryRoute` dataclass: `{query_type, matched_entities, confidence}`.

### 5.5 Retrieval (`src/retriever.py`)
- Embed the query.
- Query ChromaDB with the appropriate `where` filter from the classifier (none, `{"type": "person"}`, `{"type": "place"}`, or no filter for mixed/unknown).
- Top K = 5 by default, configurable.
- Return `[(chunk_text, metadata, distance)]`.

### 5.6 Generation (`src/generator.py`)
- Use Ollama's `/api/generate` with `llama3.2:3b`, `stream=True`. The wrapper consumes the NDJSON stream by reading line by line — hand-written, no library.
- Build a prompt that contains: a system instruction enforcing groundedness, the retrieved chunks (numbered, with entity name), the chat history (last N=3 turns), and the user question. See §11.7 for the exact template.
- Output: a generator that yields token strings (for Streamlit streaming) and accumulates the full answer in a closure or class instance.
- Hard rule baked into the system prompt: *"If the answer is not contained in the context, reply exactly: `I don't know based on the available data.`"*

### 5.7 Chat Interfaces

**Primary: Streamlit UI (`app.py`)**
- Chat layout using `st.chat_message` and `st.chat_input`.
- Streaming responses via `st.write_stream`.
- Sidebar with: model picker (defaults to `llama3.2:3b`), Top-K slider (3–10), "Show sources" toggle (default on), "Clear chat" button, "Reset entire system" button (with confirmation — wipes ChromaDB + history + cache), latency stats for the last query, cache hit indicator.
- After each answer, a collapsible **Sources** panel listing each retrieved chunk with: entity name, type, chunk index, distance score, Wikipedia URL.

**Secondary: CLI (`cli.py`)**
- Interactive REPL: typed query in, streamed answer out, optional `--show-sources` flag prints sources after the answer.
- Commands: `:reset`, `:history`, `:sources`, `:quit`.

### 5.8 Optional Extensions — all four are REQUIRED for this build

1. **Streaming responses.** Token-by-token streaming via Ollama's stream mode, rendered in Streamlit with `st.write_stream`. The CLI prints tokens as they arrive.
2. **Citations / source chunks.** Every answer is followed by a "Sources" expander listing the chunks that grounded it (entity, distance, URL, snippet).
3. **Multi-turn chat history.** The last 3 user/assistant pairs are included in the LLM prompt. The classifier also receives the previous user turn so that "What did he win?" resolves "he" by reusing the prior matched entity. History is stored in SQLite (`data/app.db`, table `messages`) keyed by `session_id`.
4. **Response caching + latency display.** SQLite cache (table `query_cache`) keyed by `sha256(normalized_query + model + top_k)`. On hit, skip retrieval + LLM and replay the stored answer + sources. Cache misses also store the result. UI shows a "⚡ Cached" badge on hits and three latency numbers on every response: retrieval time, generation time, total time.

---

## 6. Non-Functional Requirements

- **Performance:** end-to-end latency target ≤ 10 s on a modern laptop with `llama3.2:3b`. Cache hits ≤ 200 ms.
- **Reliability:** ingestion is idempotent. Re-running does not duplicate Chroma entries (upsert by deterministic id).
- **Reproducibility:** dependencies pinned in `requirements.txt`.
- **Operability:** after `ollama serve` + `ollama pull`, a single `python scripts/run_ingest.py` is the only setup step.

---

## 7. Architecture

### 7.1 High-level data flow

```
              ┌──────────────────────┐
              │   Wikipedia REST     │
              └──────────┬───────────┘
                         │ requests
                         ▼
              ┌──────────────────────┐
              │  ingest.py           │ ── caches → data/raw/*.txt
              └──────────┬───────────┘
                         ▼
              ┌──────────────────────┐
              │  chunker.py (custom) │
              └──────────┬───────────┘
                         ▼
              ┌──────────────────────┐    Ollama HTTP
              │  embedder.py         │ ─────────────► /api/embeddings
              └──────────┬───────────┘   (nomic-embed-text)
                         ▼
              ┌──────────────────────┐
              │  ChromaDB persistent │
              │  collection wiki_rag │
              └──────────────────────┘

  user query ──► classifier ──► retriever ──► generator (Ollama llama3.2:3b)
                                                    │
                                                    ▼
                                          streamed answer + sources
                          (history + cache wired in via pipeline.py)
```

### 7.2 Component responsibilities

See §11. Every component has one clearly-scoped responsibility. The only orchestrator is `pipeline.py`.

---

## 8. CRITICAL: Language Native Library Policy

The brief states: *"To the greatest extent possible please use language native functionality rather than fully featured libraries that do the core work of the exercise out of the box."*

**This is non-negotiable.** Failing this constraint defeats the pedagogical purpose of the assignment and will cost points.

### 8.1 Allowed (infrastructure, not RAG core)
- Python standard library: `sqlite3`, `hashlib`, `json`, `re`, `pathlib`, `time`, `dataclasses`, `typing`, `urllib.parse`, `argparse`, `uuid`, `os`, `sys`.
- `requests` — for Wikipedia REST and the Ollama HTTP API.
- `chromadb` — explicitly named in the spec.
- `streamlit` — UI.
- `pytest` — tests.
- (Fallback only) `sentence-transformers` is permitted **only** if Ollama embeddings are unavailable. The default path must be Ollama's `nomic-embed-text`.

### 8.2 Forbidden — do not import, anywhere, ever
- `langchain`, `langchain_core`, `langchain_community`, `langchain_text_splitters`, `langchain_openai`, etc.
- `llama_index`, `llama-index-*`.
- `haystack-ai`.
- Any framework or wrapper that provides a pre-built RAG pipeline, document loader, text splitter, retriever, or "chain" abstraction.
- Do not use the `wikipedia` Python package as a shortcut — call the API directly with `requests`. The spirit is to see the URL and the JSON.

### 8.3 Must implement yourself, by hand
- The chunker (sliding window with sentence-boundary snapping).
- The query classifier (rule-based + alias matching + heuristic fallback).
- The retriever orchestration (embed → query Chroma → format).
- The prompt builder.
- The pipeline orchestration (`pipeline.py`).
- The Ollama NDJSON stream consumer.
- The cache lookup / store layer.
- The chat history management.

If during implementation you find yourself reaching for a library that "just does the whole thing," **stop and write the function yourself**. The 30–100 lines you write are the entire point of this project.

### 8.4 Verification
The acceptance gate (§15) includes a `grep` step that fails the build if any forbidden import appears in `src/`, `app.py`, `cli.py`, or `scripts/`.

---

## 9. Tech Stack

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.10+ | type hints, dataclasses |
| Local LLM | Ollama with `llama3.2:3b` | configurable in `src/config.py` |
| Embeddings | Ollama with `nomic-embed-text` | dim 768 |
| Vector DB | ChromaDB persistent | single collection, **Option B** design |
| App SQLite | `sqlite3` (stdlib) | history + cache |
| HTTP | `requests` | Ollama + Wikipedia |
| UI | Streamlit | streaming via `st.write_stream` |
| CLI | `argparse` + `input()` loop | secondary interface |
| Tests | `pytest` | unit + smoke |

---

## 10. Project Structure

```
local-wiki-rag/
├── README.md
├── product_prd.md
├── recommendation.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                # Cached Wikipedia text (gitignored)
│   ├── chroma/             # ChromaDB persistent dir (gitignored)
│   └── app.db              # SQLite for history + cache (gitignored)
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── entities.py         # Canonical lists of people + places
│   ├── ingest.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── classifier.py
│   ├── retriever.py
│   ├── generator.py
│   ├── cache.py
│   ├── history.py
│   └── pipeline.py
├── scripts/
│   ├── run_ingest.py
│   └── reset_system.py
├── app.py                  # Streamlit entrypoint
├── cli.py                  # CLI entrypoint
└── tests/
    ├── __init__.py
    ├── test_chunker.py
    ├── test_classifier.py
    ├── test_cache.py
    └── test_pipeline_smoke.py
```

`requirements.txt` (exact contents):
```
requests>=2.31
chromadb>=0.5
streamlit>=1.32
pytest>=8.0
```

`.gitignore` (exact contents):
```
.venv/
__pycache__/
*.pyc
data/raw/
data/chroma/
data/app.db
.streamlit/
.DS_Store
```

---

## 11. Detailed Component Specs

### 11.1 `src/config.py`
```python
from pathlib import Path

OLLAMA_HOST       = "http://localhost:11434"
LLM_MODEL         = "llama3.2:3b"
EMBEDDING_MODEL   = "nomic-embed-text"
CHUNK_SIZE        = 700
CHUNK_OVERLAP     = 100
TOP_K             = 5
HISTORY_TURNS     = 3
DISTANCE_THRESHOLD = 0.7  # if best chunk is farther than this on unknown queries → "I don't know"

DATA_DIR    = Path("data")
RAW_DIR     = DATA_DIR / "raw"
CHROMA_DIR  = DATA_DIR / "chroma"
SQLITE_PATH = DATA_DIR / "app.db"
COLLECTION_NAME = "wiki_rag"

SYSTEM_PROMPT = (
    "You are a careful assistant that answers ONLY using the supplied context.\n"
    "Rules:\n"
    "1. If the answer is not present in the context, reply exactly: "
    "\"I don't know based on the available data.\"\n"
    "2. Keep answers concise (2-5 sentences) unless asked for detail.\n"
    "3. Do not invent facts, dates, or names.\n"
    "4. When citing, refer to entities by their canonical names.\n"
)
```

### 11.2 `src/entities.py`
A list of dicts (see §12 for the full required list):
```python
PEOPLE = [
    {"name": "Albert Einstein",
     "wikipedia_title": "Albert Einstein",
     "aliases": ["einstein"]},
    # ... 19 more
]
PLACES = [
    {"name": "Eiffel Tower",
     "wikipedia_title": "Eiffel Tower",
     "aliases": []},
    # ... 19 more
]
```

### 11.3 `src/ingest.py`
- `fetch_wikipedia(title: str) -> str` — uses the action API URL above.
- `ingest_entity(entity: dict, type_: str, force: bool=False) -> int` — fetch (or load cached), chunk, embed, upsert into Chroma. Returns chunks added. Skip embedding if all expected IDs already exist in Chroma.
- `ingest_all(force: bool=False)` — iterate `PEOPLE` then `PLACES` with progress prints.

### 11.4 `src/chunker.py`
```python
@dataclass
class Chunk:
    id: str
    entity_name: str
    entity_type: str
    chunk_index: int
    text: str
    source_url: str

def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Sliding window with sentence-boundary preference. Hand-written, no library."""

def build_chunks(entity: dict, type_: str, raw_text: str) -> list[Chunk]:
    """Wraps chunk_text and emits Chunk objects with deterministic IDs."""
```
Tests must cover: empty string, text shorter than `chunk_size`, exact multiples, sentence-boundary snapping, deterministic IDs.

### 11.5 `src/embedder.py`
- `embed(texts: list[str]) -> list[list[float]]` — POST `/api/embeddings` per text. Sequential with simple retry on 5xx.
- Friendly error if Ollama is down: `RuntimeError("Ollama is not reachable at <host>. Run 'ollama serve'.")`.

### 11.6 `src/vector_store.py`
- `get_collection()` — returns the Chroma collection, creating it if missing.
- `add_chunks(chunks: list[Chunk], embeddings: list[list[float]])` — `upsert` by id.
- `query(embedding, top_k, where=None) -> list[ChunkResult]`.
- `reset()` — drop and recreate the collection.

### 11.7 Prompt template
```
{system_prompt}

[CONVERSATION HISTORY (most recent first, may be empty)]
{history}

[CONTEXT]
{numbered_chunks_with_entity_names}

[USER QUESTION]
{query}

[ANSWER]
```
Where each chunk in `[CONTEXT]` is rendered as:
```
[#1 — {entity_name} ({entity_type})]
{chunk_text}
```

### 11.8 `src/classifier.py`
Pure functions, no LLM call. Tests must include: pure-person, pure-place, mixed, unknown, follow-up that resolves through history, alias resolution.

### 11.9 `src/cache.py`
```python
def cache_key(query: str, model: str, top_k: int) -> str
def get_cached(key: str) -> dict | None
def set_cached(key: str, answer: str, sources: list[dict]) -> None
```
Normalization: lowercase, strip whitespace, collapse internal spaces.

### 11.10 `src/history.py`
```python
def append(session_id: str, role: str, content: str, sources_json: str | None = None) -> None
def recent(session_id: str, n: int = 3) -> list[Message]
def clear(session_id: str) -> None
```

### 11.11 `src/pipeline.py`
The orchestrator. One public class `RAGPipeline` with one method:
```python
def ask(self, query: str, session_id: str, stream: bool=True) -> Iterator[Event]:
    """Yields:
       {"type": "cache_hit", "value": True/False}
       {"type": "route",     "value": QueryRoute}
       {"type": "sources",   "value": list[dict]}
       {"type": "token",     "value": str}      # may be many
       {"type": "done",      "value": {"answer": str, "timing": {"retrieval_ms": int, "generation_ms": int, "total_ms": int}}}
    """
```
The UI consumes this iterator and updates the chat / sources / badges accordingly.

### 11.12 `app.py` (Streamlit)
- Layout: chat area + sidebar.
- Initialize a `session_id` via `st.session_state` (UUID4 on first load).
- On submit: instantiate `RAGPipeline`, iterate events, stream tokens with `st.write_stream`, then render Sources expander and timing badges.
- "Reset entire system" calls the same logic as `scripts/reset_system.py`.

### 11.13 `cli.py`
- `argparse` flags: `--session`, `--show-sources`, `--no-stream`.
- Loop reading stdin, prints streamed output. Special commands `:reset`, `:history`, `:sources`, `:quit`.

### 11.14 `scripts/run_ingest.py`
- Thin wrapper that calls `ingest.ingest_all()` with optional `--force` and prints a summary table at the end.

### 11.15 `scripts/reset_system.py`
- Drops Chroma collection, deletes SQLite tables, optionally clears `data/raw/` if `--purge-raw`.

---

## 12. Required Entities

**People (10 mandatory + ≥10 more — total ≥ 20):**
Albert Einstein, Marie Curie, Leonardo da Vinci, William Shakespeare, Ada Lovelace, Nikola Tesla, Lionel Messi, Cristiano Ronaldo, Taylor Swift, Frida Kahlo *(mandatory)*; plus: Isaac Newton, Mahatma Gandhi, Pablo Picasso, Wolfgang Amadeus Mozart, Cleopatra, Galileo Galilei, Charles Darwin, Stephen Hawking, Vincent van Gogh, **Mustafa Kemal Atatürk** *(included specifically to support the "famous person from Turkey" mixed-query example).*

**Places (10 mandatory + ≥10 more — total ≥ 20):**
Eiffel Tower, Great Wall of China, Taj Mahal, Grand Canyon, Machu Picchu, Colosseum, Hagia Sophia, Statue of Liberty, Pyramids of Giza, Mount Everest *(mandatory)*; plus: Sagrada Família, Petra, Stonehenge, Acropolis of Athens, Christ the Redeemer, Angkor Wat, Sydney Opera House, Niagara Falls, **Cappadocia** *(another Turkey hook)*, Mount Fuji.

---

## 13. Implementation Phases

| Phase | Goal | Approx time |
|---|---|---|
| 0 | Bootstrap: skeleton, `requirements.txt`, `.gitignore`, `config.py`, `entities.py` | 15 min |
| 1 | `ingest.py` + raw caching. Verify a few `data/raw/*.txt` files | 30 min |
| 2 | Hand-written chunker + unit tests | 20 min |
| 3 | Ollama embedding wrapper, Chroma collection, ingestion pipeline | 30 min |
| 4 | Classifier (rule + heuristic + alias) + unit tests | 20 min |
| 5 | Retriever + Generator (Ollama streaming consumer) | 30 min |
| 6 | `pipeline.py` + history + cache | 30 min |
| 7 | Streamlit UI with streaming, sources, sidebar, reset | 45 min |
| 8 | CLI | 15 min |
| 9 | All tests + end-to-end smoke run | 30 min |
| 10 | README polish, verify example queries | 15 min |

---

## 14. Testing Plan

### 14.1 Unit tests (no Ollama required)
- `test_chunker.py` — empty input; input shorter than chunk_size; exact size; overlap correctness; sentence-boundary preference; deterministic IDs.
- `test_classifier.py` — pure-person, pure-place, mixed, unknown; alias resolution; follow-up resolution via previous-turn entity propagation.
- `test_cache.py` — hit / miss; key normalization (whitespace + case insensitive); set/get round-trip; different models / top_k yield different keys.

### 14.2 Smoke test (requires Ollama running with both models pulled)
- `test_pipeline_smoke.py` — Run `RAGPipeline.ask("Who was Albert Einstein?")` and assert: non-empty answer, ≥1 source, answer mentions "Einstein", total latency < 30 s. Skip with `pytest.skip` if Ollama is unreachable.

### 14.3 Manual verification checklist (run in Streamlit, document in PR)
- All 5 person example questions return grounded answers.
- All 5 place example questions return grounded answers.
- All 4 mixed example questions retrieve from both types.
- Both failure-case questions return `I don't know based on the available data.`.
- A follow-up like "When was he born?" after "Who was Einstein?" works.
- Asking the same question twice shows the "⚡ Cached" badge on the second.
- Latency display shows three numbers (retrieval, generation, total).
- "Reset entire system" wipes everything; ingestion can be re-run.

---

## 15. Acceptance Criteria

- [ ] Repo follows the structure in §10.
- [ ] `pip install -r requirements.txt` succeeds on a clean Python 3.10+ env.
- [ ] `python scripts/run_ingest.py` populates Chroma with ≥ 40 entities and prints a success summary.
- [ ] `streamlit run app.py` opens and answers all manual queries correctly.
- [ ] `python cli.py` runs an interactive session.
- [ ] All unit tests pass: `pytest tests/ -v`.
- [ ] `grep -rE '(^|[^a-z_])(langchain|llama_index|haystack)([^a-z_]|$)' src/ app.py cli.py scripts/ tests/` returns nothing.
- [ ] README is sufficient for a fresh clone-and-run by the instructor.
- [ ] All four optional extensions visibly demonstrable.

---

## 16. Edge Cases & Failure Modes

- Wikipedia returns a redirect → follow it via `redirects=1`.
- Wikipedia returns a disambiguation page → log a warning and skip; the mandatory list is unambiguous.
- Ollama not running → friendly error in the UI: *"Cannot reach Ollama at localhost:11434. Run `ollama serve` and try again."*
- Model not pulled → friendly error: *"Model `llama3.2:3b` not found. Run `ollama pull llama3.2:3b`."*
- Query that matches no entity and no keyword → search the full collection without filter; if the best-match distance > `DISTANCE_THRESHOLD`, return `I don't know based on the available data.` *without* calling the LLM (saves time, prevents drift).
- Empty query → ignore and re-prompt.
- Streaming JSON parse failure mid-stream → break the loop cleanly; surface partial answer.

---

## 17. Future Improvements
*(See `recommendation.md` for the full version.)*
- Hybrid search (BM25 + dense) for better recall on rare names.
- Cross-encoder re-ranking.
- LLM-based classifier for ambiguous queries.
- Multi-language support.
- Evaluation harness with question/answer pairs (RAGAS).
- Auto-refresh ingestion against Wikipedia revision IDs.
