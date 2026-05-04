# Recommendations for Production Deployment

This document outlines what would change if we took the localhost prototype to a production-grade deployment serving real users. The current build is intentionally minimal and runs on a single laptop; everything below is deferred future work.

---

## 1. Hosting & infrastructure

The localhost prototype is a single Python process. A production version would split into at least three services:

- **API service** — replaces `pipeline.py` with a FastAPI or similar HTTP service that exposes `/chat` and `/ingest` endpoints. Stateless and horizontally scalable.
- **Inference service** — Ollama is fine for a laptop but is not a production inference server. Replace with **vLLM**, **TGI** (HuggingFace Text Generation Inference), or **NVIDIA Triton** running on GPU instances. These give you batched generation, paged attention, and dramatically higher throughput per dollar.
- **Vector DB service** — see §3.

Container these with Docker, orchestrate with Kubernetes (or ECS / Cloud Run for smaller teams). Use a managed cluster from a major cloud (AWS, GCP, Azure) with autoscaling on a queue depth or latency metric.

For a small-scale launch (≤ 100 users), a single GPU VM (e.g., AWS `g5.xlarge` with an A10G) running everything in containers is sufficient and roughly $1/hour spot.

---

## 2. Model serving at scale

`llama3.2:3b` via Ollama on a laptop tops out around 1–2 generations per second per process. For multi-user load:

- Move to **vLLM** with continuous batching — typically 5–10× higher throughput on the same hardware.
- Quantize to AWQ / GPTQ if memory is tight; INT4 quantization roughly halves VRAM cost for ~2% quality loss on small models.
- For higher quality, swap to a 7B–13B model (e.g., `llama3.1:8b`, `qwen2.5:7b`) on a beefier GPU. Run an offline eval (see §10) before switching.
- Set hard timeouts and per-request token budgets to prevent runaway generations.

---

## 3. Vector database

ChromaDB persistent client is great for prototyping and small datasets. At production scale (>100k chunks, multiple readers/writers, high QPS), migrate:

- **Qdrant** or **Weaviate** — strong open-source alternatives, both run as a service.
- **pgvector** on managed Postgres — strong choice if you already run Postgres for app data; lets you join filters with relational data.
- **Pinecone** — fully managed, good baseline if cost is acceptable.

What changes in code: only the `src/vector_store.py` wrapper. Because we kept the abstraction thin, the rest of the pipeline doesn't care.

---

## 4. Embedding pipeline

- **Batch embedding** — rather than embedding sequentially per chunk, embed in batches of 32–128 for ~10× throughput. Ollama's `/api/embeddings` is one-at-a-time; for batch, switch to a hosted endpoint (e.g., a vLLM-served encoder, or a managed embedding API) or to `sentence-transformers` running on GPU.
- **Incremental ingestion** — track a `last_revision_id` per Wikipedia article. On a daily/weekly job, fetch only articles whose revision changed and re-embed those chunks. The deterministic chunk IDs in our design make this straightforward — re-emit chunks for changed articles, upsert by id.
- **Embedding model versioning** — when you change the embedding model, the entire index must be rebuilt. Tag the collection with the model name (`wiki_rag_nomic_v1`) and run two collections in parallel during a migration; switch traffic when validated.

---

## 5. Data freshness

- Run an **APScheduler** or **Airflow** DAG that re-ingests on a schedule (daily for current events, weekly for stable entities).
- Track ingestion runs in a `runs` SQLite (or Postgres) table with timestamps, counts, and error logs.
- Surface a "Data freshness" badge in the UI (e.g., "Last refreshed: 3 days ago").

---

## 6. Caching tiers

The current SQLite cache is per-process. In production:

- **L1: In-memory LRU** in the API service for the last few thousand queries.
- **L2: Redis** shared across replicas. Same key scheme as today (`sha256(normalized_query + model + top_k)`).
- **L3: Semantic cache** — embed the incoming query, look for an embedding in the cache within a similarity threshold. Returns a hit for paraphrases like *"Who was Einstein?"* vs *"Tell me about Einstein."* Use Redis with a vector module or a small dedicated Qdrant collection.

Cache invalidation: tie cache keys to the embedding-model version and the LLM version. When either changes, the cache is naturally bypassed.

---

## 7. Observability

You cannot operate a RAG system without telemetry on retrieval quality and generation behavior.

- **Tracing** — OpenTelemetry spans for `classify → retrieve → generate`, plus per-chunk distance scores. Send to Jaeger / Tempo / Honeycomb.
- **LLM-specific tracing** — Langfuse, Phoenix (Arize), or LangSmith. These show you the prompt, retrieved chunks, output, and latency for every query, which is invaluable for debugging hallucinations.
- **Metrics** — Prometheus + Grafana dashboards: p50/p95/p99 latency by stage; cache hit rate; "I don't know" rate; chunks retrieved per query distribution.
- **User feedback** — thumbs up/down per answer, stored alongside the trace. Use it as labeled data for the eval harness.

---

## 8. Security

The prototype trusts the user. Production cannot.

- **Authentication** — OAuth / SSO; per-user session ids replace the UUID we generate today.
- **Rate limiting** — per-user and per-IP (e.g., Redis token bucket).
- **Prompt injection defense** — the retrieved chunks are user-influenceable (someone could vandalize a Wikipedia page). Add a content filter that strips obvious instruction-injection patterns from chunks before they hit the prompt. Sandwich the chunks between clear delimiters and instruct the model to treat them as data, not instructions (we already do this somewhat in the system prompt).
- **PII** — Wikipedia is public, so this corpus is low risk. If you extend to private corpora, add PII detection at ingest time and/or at output time.
- **Output filtering** — moderation pass on outputs before they reach the user, especially if the corpus expands beyond Wikipedia.
- **Secrets** — config via environment variables; do not check in any keys (we don't have any today, but the moment you add a hosted embedding API you will).

---

## 9. Cost optimization

Local inference is "free" because you eat the electricity. Hosted inference at scale is not.

- **Model right-sizing** — start with the smallest model that passes your eval (§10). Don't reach for 70B because it sounds nicer.
- **Cache aggressively** — for an FAQ-style RAG corpus like Wikipedia, semantic cache hit rates of 30–50% are realistic.
- **Pre-compute popular answers** — log query frequency; pre-bake answers for the top N queries on each ingestion run.
- **Quantization** — INT8 or INT4 weight-only quantization on the LLM is usually free quality-wise for the model sizes we use.
- **Batch generation** for asynchronous workloads (e.g., generating cards for every entity ahead of time).

---

## 10. Evaluation

Before shipping any model or prompt change:

- **Golden set** — 100–300 question/answer pairs covering people, places, mixed, follow-ups, and out-of-corpus. Hand-curated is fine.
- **Automated metrics** — RAGAS (faithfulness, answer relevance, context precision/recall) is the standard. You can also build simpler proxies: keyword presence, "I don't know" rate on out-of-corpus, response length distribution.
- **LLM-as-judge** — for harder questions, use a stronger model (e.g., GPT-4-class via API for offline eval only) to grade answers. Cross-check against human ratings on a sample.
- **A/B testing in production** — flag-gated model swaps with feedback signals (thumbs, dwell time, follow-up rate) as the metric.

---

## 11. Roadmap from MVP to v1

| Milestone | Scope | ETA |
|---|---|---|
| **v0.1** (today) | Localhost prototype | ✅ |
| **v0.2** | FastAPI service, Dockerfile, single-server deploy on a GPU VM | 1–2 weeks |
| **v0.3** | Migrate vector DB to Qdrant; add Redis cache; OpenTelemetry tracing | 2–3 weeks |
| **v0.4** | Auth + rate limiting; Langfuse tracing; user feedback; first golden eval set | 3–4 weeks |
| **v1.0** | vLLM serving; semantic cache; scheduled re-ingest; SLO dashboards | 6–8 weeks |
| **v1.x** | Hybrid retrieval (BM25 + dense); cross-encoder re-rank; LLM-based classifier; multi-language | ongoing |

---

## 12. Things we deliberately did not optimize for in the prototype

These were skipped on purpose to keep the code readable and the assignment-spec compliant:

- **Hand-written chunker is naive.** A production chunker should preserve section headings, drop boilerplate (`See also`, `References`), and consider semantic chunking (e.g., chunk by paragraph then merge).
- **Rule-based classifier is brittle.** Works fine on the curated 40-entity set; would not scale to thousands of entities. A small fine-tuned classifier or an LLM call (with caching) is the upgrade path.
- **No re-ranking.** Top-K from vector similarity is decent but not great. A cross-encoder re-rank on the top 20 → top 5 typically improves answer quality measurably.
- **No retrieval evaluation.** We don't measure recall@k. A production team would.
- **History is naive.** We pass the last N turns verbatim. Production: summarize older turns, prune by token budget, and consider entity coreference resolution as a separate step.
