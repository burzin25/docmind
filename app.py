"""Streamlit demo UI for DocMind.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from src import config
from src.rag import DocMindRAG

st.set_page_config(page_title="DocMind — Hybrid Search RAG", page_icon="🔎", layout="wide")

st.title("🔎 DocMind")
st.caption("Hybrid (BM25 + dense) search with cross-encoder reranking and cited answers.")


@st.cache_resource(show_spinner="Loading index...")
def load_rag() -> DocMindRAG | None:
    try:
        return DocMindRAG()
    except FileNotFoundError:
        return None


rag = load_rag()

if rag is None:
    st.warning(
        "No index found yet. From a terminal, run:\n\n"
        "```\npython scripts/download_sample_papers.py   # or add your own PDFs to data/raw/\n"
        "python -m src.ingest\n```\n\nthen restart this app."
    )
    st.stop()

with st.sidebar:
    st.subheader("Search settings")
    mode = st.radio("Retrieval mode", ["hybrid", "dense", "sparse"], index=0,
                     help="hybrid = BM25 + dense fused with RRF, then cross-encoder reranked.")
    top_k = st.slider("Chunks to retrieve", min_value=1, max_value=10, value=config.FINAL_TOP_K)
    use_reranker = st.checkbox("Use cross-encoder reranker", value=True,
                                disabled=(mode != "hybrid"))
    generate = st.checkbox("Generate cited answer (calls the LLM API)", value=True)
    st.caption(f"Indexed chunks: {len(rag.retriever.docstore)}")

query = st.text_input("Ask a question about your documents", placeholder="e.g. What is retrieval-augmented generation?")

if query:
    with st.spinner("Searching..."):
        result = rag.ask(query, top_k=top_k, mode=mode, use_reranker=use_reranker, generate=generate)

    if generate:
        st.subheader("Answer")
        st.markdown(result.answer)

    st.subheader(f"Retrieved chunks ({mode})")
    for i, c in enumerate(result.chunks, start=1):
        with st.expander(f"[{i}] {c.source} — page {c.page}  ·  score {c.score:.3f}"):
            st.write(c.text)
