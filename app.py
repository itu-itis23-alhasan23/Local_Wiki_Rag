"""Streamlit chat UI — primary deliverable.

Run with:
    streamlit run app.py
"""
import json
import shutil
import uuid
from pathlib import Path

import streamlit as st

from src import cache, config, history
from src.pipeline import RAGPipeline
from src.vector_store import count as vs_count, reset as vs_reset


st.set_page_config(page_title="Local Wikipedia RAG", page_icon="📚", layout="wide")


# ---------- session state ----------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, sources, cached, timing}
if "model" not in st.session_state:
    st.session_state.model = config.LLM_MODEL
if "top_k" not in st.session_state:
    st.session_state.top_k = config.TOP_K
if "show_sources" not in st.session_state:
    st.session_state.show_sources = True
if "confirm_reset" not in st.session_state:
    st.session_state.confirm_reset = False
if "last_timing" not in st.session_state:
    st.session_state.last_timing = None
if "last_cached" not in st.session_state:
    st.session_state.last_cached = False


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    st.session_state.model = st.text_input("LLM model", value=st.session_state.model)
    st.session_state.top_k = st.slider("Top-K retrieved chunks", 3, 10,
                                       value=st.session_state.top_k)
    st.session_state.show_sources = st.toggle("Show sources",
                                              value=st.session_state.show_sources)

    st.divider()
    st.caption(f"Vector store entries: **{vs_count()}**")

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        history.clear(st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.last_timing = None
        st.session_state.last_cached = False
        st.rerun()

    st.divider()
    st.subheader("Danger zone")
    if not st.session_state.confirm_reset:
        if st.button("Reset entire system", type="secondary",
                     use_container_width=True):
            st.session_state.confirm_reset = True
            st.rerun()
    else:
        st.warning("This wipes ChromaDB, history, and the cache. "
                   "You will need to re-run ingestion.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Confirm", type="primary", use_container_width=True):
                try:
                    vs_reset()
                except Exception as exc:
                    st.error(f"Vector store reset failed: {exc}")
                cache.clear()
                history.clear()
                st.session_state.messages = []
                st.session_state.last_timing = None
                st.session_state.last_cached = False
                st.session_state.confirm_reset = False
                st.success("System reset. Re-run scripts/run_ingest.py.")
                st.rerun()
        with c2:
            if st.button("Cancel", use_container_width=True):
                st.session_state.confirm_reset = False
                st.rerun()

    st.divider()
    st.subheader("Last query")
    if st.session_state.last_cached:
        st.markdown("⚡ **Cached**")
    if st.session_state.last_timing:
        t = st.session_state.last_timing
        st.markdown(
            f"- retrieval: **{t['retrieval_ms']} ms**\n"
            f"- generation: **{t['generation_ms']} ms**\n"
            f"- total: **{t['total_ms']} ms**"
        )


# ---------- main column ----------
st.title("Local Wikipedia RAG Assistant")
st.caption("Fully local. Backed by Ollama + ChromaDB + 40 curated Wikipedia entities.")


def _render_sources(sources: list) -> None:
    if not sources or not st.session_state.show_sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            st.markdown(
                f"**[{i}] {s['name']}** ({s['type']}, chunk #{s['chunk_index']}) "
                f"— distance `{s['distance']}` — "
                f"[wiki]({s['source_url']})"
            )
            st.write(s["snippet"])


# Replay prior turns.
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant" and m.get("cached"):
            st.markdown("⚡ **Cached**")
        st.markdown(m["content"])
        if m["role"] == "assistant":
            _render_sources(m.get("sources", []))
            t = m.get("timing")
            if t:
                st.caption(f"retrieval {t['retrieval_ms']} ms · "
                           f"generation {t['generation_ms']} ms · "
                           f"total {t['total_ms']} ms")


# ---------- chat input ----------
prompt = st.chat_input("Ask about a famous person or place ...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    pipeline = RAGPipeline(model=st.session_state.model,
                           top_k=st.session_state.top_k)

    sources_holder: list = []
    cached_flag = {"v": False}
    timing_holder = {}

    def event_stream():
        for ev in pipeline.ask(prompt, st.session_state.session_id, stream=True):
            t = ev["type"]
            if t == "cache_hit":
                cached_flag["v"] = bool(ev["value"])
            elif t == "sources":
                sources_holder.extend(ev["value"])
            elif t == "token":
                yield ev["value"]
            elif t == "done":
                timing_holder.update(ev["value"]["timing"])

    with st.chat_message("assistant"):
        badge_slot = st.empty()
        full_answer = st.write_stream(event_stream())
        if cached_flag["v"]:
            badge_slot.markdown("⚡ **Cached**")
        _render_sources(sources_holder)
        if timing_holder:
            st.caption(f"retrieval {timing_holder.get('retrieval_ms', 0)} ms · "
                       f"generation {timing_holder.get('generation_ms', 0)} ms · "
                       f"total {timing_holder.get('total_ms', 0)} ms")

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer if isinstance(full_answer, str) else "".join(full_answer),
        "sources": sources_holder,
        "cached": cached_flag["v"],
        "timing": timing_holder,
    })
    st.session_state.last_timing = timing_holder or None
    st.session_state.last_cached = cached_flag["v"]
