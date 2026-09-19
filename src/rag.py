"""End-to-end pipeline tying retrieval and generation together.

Both app.py (Streamlit UI) and evaluate.py (eval harness) go through this
one class so the "real" query path is exercised identically in both.
"""
from __future__ import annotations

from dataclasses import dataclass

from src import config
from src.generate import generate_answer
from src.retriever import HybridRetriever, RetrievedChunk


@dataclass
class RAGResult:
    query: str
    answer: str
    chunks: list[RetrievedChunk]


class DocMindRAG:
    def __init__(self) -> None:
        self.retriever = HybridRetriever()

    def retrieve(self, query: str, top_k: int = config.FINAL_TOP_K, mode: str = "hybrid",
                 use_reranker: bool = True) -> list[RetrievedChunk]:
        return self.retriever.search(query, top_k=top_k, mode=mode, use_reranker=use_reranker)

    def ask(self, query: str, top_k: int = config.FINAL_TOP_K, mode: str = "hybrid",
             use_reranker: bool = True, generate: bool = True) -> RAGResult:
        chunks = self.retrieve(query, top_k=top_k, mode=mode, use_reranker=use_reranker)
        answer = generate_answer(query, chunks) if generate else ""
        return RAGResult(query=query, answer=answer, chunks=chunks)
