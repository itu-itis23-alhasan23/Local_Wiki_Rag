# Local Wikipedia RAG Assistant

YouTube Link: https://youtu.be/Pgt8Xj1W0JI


A fully-local ChatGPT-style assistant that answers questions about famous people and famous places using Wikipedia content and a local LLM. Nothing leaves your machine after the initial Wikipedia download and `ollama pull`.

Built for **BLG483E — Project 3**.

---

## Features

- 100% local — no external API
- Ingests 20+ famous people and 20+ famous places directly from Wikipedia
- Hand-written chunker, classifier, and retriever (no LangChain / LlamaIndex / Haystack)
- ChromaDB vector store with metadata filtering
- Local LLM via Ollama (`llama3.2:3b` by default)
- Streamlit chat UI **and** a CLI
- Streaming responses (token-by-token)
- Source citations for every answer
- Multi-turn conversation memory (handles "What did **he** win?" follow-ups)
- Response caching with latency display

---

## Architecture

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
```

### Why one vector store with metadata (Option B)?

A single ChromaDB collection (`wiki_rag`) with a `type` metadata field (`"person"` or `"place"`) gives us the same isolation as two separate collections — by passing `where={"type": "person"}` — but also lets mixed queries hit both types in a single call. It avoids duplicated code paths and makes follow-ups across types trivial.

---

## Prerequisites

- **Python 3.10 or newer**
- **Ollama** — install from [ollama.com](https://ollama.com)
- ~5 GB free disk for models + data

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd local-wiki-rag

python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate            # Windows PowerShell

pip install -r requirements.txt
```

### 2. Start Ollama and pull the models

In a separate terminal, run:
```bash
ollama serve
```

Then pull the two models we need (only required once):
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### 3. Ingest Wikipedia data (one time, ~3–5 min)

```bash
python scripts/run_ingest.py
```

This fetches each entity's Wikipedia page, chunks it, embeds the chunks via Ollama, and stores them in ChromaDB at `data/chroma/`. Re-runs are idempotent — pass `--force` if you want to re-fetch.

### 4. Launch the app

**Streamlit (recommended):**
```bash
streamlit run app.py
```
Then open the URL Streamlit prints (usually `http://localhost:8501`).

**CLI:**
```bash
python cli.py
# optionally:
python cli.py --show-sources
python cli.py --no-stream
```

---

## Example queries

### People
- *Who was Albert Einstein and what is he known for?*
- *What did Marie Curie discover?*
- *Why is Nikola Tesla famous?*
- *Compare Lionel Messi and Cristiano Ronaldo.*
- *What is Frida Kahlo known for?*

### Places
- *Where is the Eiffel Tower located?*
- *Why is the Great Wall of China important?*
- *What is Machu Picchu?*
- *What was the Colosseum used for?*
- *Where is Mount Everest?*

### Mixed
- *Which famous place is located in Turkey?*
- *Which person is associated with electricity?*
- *Compare Albert Einstein and Nikola Tesla.*
- *Compare the Eiffel Tower and the Statue of Liberty.*

### Failure cases (system should say "I don't know")
- *Who is the president of Mars?*
- *Tell me about a random unknown person John Doe.*

### Follow-up (multi-turn memory)
After asking *"Who was Albert Einstein?"*, try:
- *When was he born?*
- *What did he win?*

---

## Configuration

All knobs live in `src/config.py`:

| Setting | Default | Purpose |
|---|---|---|
| `LLM_MODEL` | `llama3.2:3b` | Ollama model used for generation |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama model used for embeddings |
| `CHUNK_SIZE` | `700` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between adjacent chunks |
| `TOP_K` | `5` | Retrieved chunks per query |
| `HISTORY_TURNS` | `3` | Past turns included in the prompt |
| `DISTANCE_THRESHOLD` | `0.7` | Cutoff above which an unknown query short-circuits to "I don't know" |

Swap models freely — anything pullable in Ollama works.

---

## Project structure

```
local-wiki-rag/
├── app.py                  # Streamlit UI
├── cli.py                  # CLI
├── src/
│   ├── config.py           # Knobs
│   ├── entities.py         # Canonical lists of people + places
│   ├── ingest.py           # Wikipedia fetch
│   ├── chunker.py          # Custom chunker
│   ├── embedder.py         # Ollama embedding wrapper
│   ├── vector_store.py     # Chroma wrapper
│   ├── classifier.py       # Person / place / mixed / unknown
│   ├── retriever.py        # Embed + Chroma query
│   ├── generator.py        # Ollama streaming consumer
│   ├── cache.py            # SQLite response cache
│   ├── history.py          # SQLite chat history
│   └── pipeline.py         # End-to-end orchestrator
├── scripts/
│   ├── run_ingest.py       # Populate the vector store
│   └── reset_system.py     # Wipe Chroma + SQLite
├── tests/                  # pytest unit + smoke tests
├── data/                   # gitignored: raw, chroma, app.db
├── requirements.txt
├── product_prd.md          # Project spec
├── recommendation.md       # Production deployment notes
└── README.md               # This file
```

---

## Resetting the system

From the UI: click **Reset entire system** in the sidebar.

From the command line:
```bash
python scripts/reset_system.py            # wipes Chroma + SQLite, keeps raw text
python scripts/reset_system.py --purge-raw # also clears data/raw/
```

After resetting you must re-run `python scripts/run_ingest.py`.

---

## Running the tests

```bash
pytest tests/ -v
```

Unit tests (chunker, classifier, cache) run without Ollama. The smoke test in `tests/test_pipeline_smoke.py` requires Ollama to be running with both models pulled — it is automatically skipped otherwise.

---

## Troubleshooting

**"Cannot reach Ollama at localhost:11434"**
Run `ollama serve` in another terminal.

**"Model `llama3.2:3b` not found"**
Run `ollama pull llama3.2:3b` (and `ollama pull nomic-embed-text`).

**Streamlit shows no answers / empty sources**
You haven't ingested yet. Run `python scripts/run_ingest.py`.

**Answers feel slow on the first query**
The local LLM warms up on the first call. Subsequent queries are faster, and identical queries are cached.

**Wikipedia rate-limits during ingestion**
Re-run the ingestion script — it skips already-cached entities and continues where it left off.

---

## License

This project is for coursework. Wikipedia content is used under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
