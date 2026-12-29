"""Standalone Streamlit UI for DocuMind AI (no FastAPI server needed).

Streamlit Community Cloud: add GROQ_API_KEY = "..." under the app's Secrets.
"""
import copy
import os
import threading

import streamlit as st
from groq import GroqError
from qdrant_client import QdrantClient

from app.rag_engine import RAGEngine

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

st.set_page_config(page_title="DocuMind AI", page_icon="📄")


def load_secrets() -> None:
    """Copy Streamlit secrets into the environment; otherwise keep os.getenv values."""
    for key in ("GROQ_API_KEY", "GROQ_MODEL"):
        try:
            value = st.secrets.get(key)
        except FileNotFoundError:  # no secrets.toml, e.g. local run or Docker
            return
        if value:
            os.environ[key] = str(value)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_engine() -> RAGEngine:
    return RAGEngine()


def session_engine() -> RAGEngine:
    """Share the cached model, but give each visitor a private document index."""
    if "engine" not in st.session_state:
        engine = copy.copy(load_engine())
        engine.qdrant = QdrantClient(":memory:")
        engine.chunks, engine.tokens, engine.bm25 = [], [], None
        engine._lock = threading.Lock()
        st.session_state.engine = engine
    return st.session_state.engine


load_secrets()
engine = session_engine()

st.title("📄 DocuMind AI")

if not os.getenv("GROQ_API_KEY"):
    st.warning("GROQ_API_KEY is not set. Add it to Streamlit secrets or your .env file.")

with st.sidebar:
    upload = st.file_uploader("Upload a PDF", type="pdf")
    if upload and st.button("Index document", type="primary"):
        if upload.size > MAX_UPLOAD_BYTES:
            st.error("File exceeds the 20 MB limit.")
        else:
            try:
                with st.spinner("Indexing..."):
                    pages, chunks = engine.ingest(upload.getvalue())
                st.session_state.document = f"{upload.name}: {pages} pages, {chunks} chunks"
            except ValueError as exc:
                st.error(str(exc))
    if "document" in st.session_state:
        st.success(f"Indexed {st.session_state.document}")
    mode = st.selectbox("Retrieval mode", ["hybrid", "dense", "bm25"])
    top_k = st.slider("Chunks to retrieve", 1, 10, 4)

question = (st.chat_input("Ask a question about your document", max_chars=2000) or "").strip()
if question:
    st.chat_message("user").write(question)
    result = None
    try:
        with st.spinner("Thinking..."):
            result = engine.query(question, mode, top_k)
    except (LookupError, RuntimeError) as exc:
        st.error(str(exc))
    except GroqError as exc:
        st.error(f"LLM request failed: {type(exc).__name__}")

    if result:
        with st.chat_message("assistant"):
            st.markdown(result.answer)
            cols = st.columns(3)
            cols[0].metric("Latency (sec)", result.metrics.latency_sec)
            cols[1].metric("Chunks retrieved", result.metrics.chunks_retrieved)
            cols[2].metric("Mode", result.metrics.retrieval_mode)
            for source in result.sources:
                with st.expander(f"{source.citation} · score {source.score}"):
                    st.text(source.text)