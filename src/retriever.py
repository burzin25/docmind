"""Hybrid retriever: dense (FAISS) + sparse (BM25) fused with Reciprocal
Rank Fusion, then refined with a cross-encoder reranker.

This is the core upgrade over the course notebook, which only did a single
dense+sparse call through Pinecone's proprietary hybrid alpha-blend. Here
the two retrievers are fully separate and independently swappable, fused
with RRF (a simple, well-known, weight-free way to combine ranked lists),
and then reranked with a cross-encoder for the final ordering — the
combination most hybrid-RAG writeups converge on.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from functools import lru_cache

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src import config
from src.text_utils import tokenize


@dataclass
class RetrievedChunk:
    id: int
    text: str
    source: str
    page: int
    score: float   # final score used for ordering (RRF or reranker)


def _load_docstore() -> list[dict]:
    with open(config.DOCSTORE_PATH, "rb") as f:
        return pickle.load(f)


def _load_faiss() -> faiss.Index:
    return faiss.read_index(str(config.FAISS_INDEX_PATH))


def _load_bm25() -> BM25Okapi:
    with open(config.BM25_PATH, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _embed_model() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL_NAME)


@lru_cache(maxsize=1)
def _cross_encoder() -> CrossEncoder:
    return CrossEncoder(config.CROSS_ENCODER_MODEL)


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]], k: int = config.RRF_K
) -> list[tuple[int, float]]:
    """Combine several ranked ID lists into one fused ranking.

    score(doc) = sum over lists containing doc of  1 / (k + rank_in_list)

    RRF needs no score normalization between retrievers (BM25 and cosine
    similarity live on totally different scales), which is what makes it
    the standard choice for hybrid search fusion.
    """
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    def __init__(self) -> None:
        missing = [p for p in (config.FAISS_INDEX_PATH, config.DOCSTORE_PATH, config.BM25_PATH)
                   if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Index not found. Run `python -m src.ingest` first. "
                f"Missing: {[str(p) for p in missing]}"
            )
        self.docstore: list[dict] = _load_docstore()
        self.faiss_index: faiss.Index = _load_faiss()
        self.bm25: BM25Okapi = _load_bm25()

    def _dense_search(self, query: str, top_k: int) -> list[int]:
        query_vec = _embed_model().encode([query], normalize_embeddings=True)
        query_vec = np.asarray(query_vec, dtype="float32")
        _, ids = self.faiss_index.search(query_vec, top_k)
        return [int(i) for i in ids[0] if i != -1]

    def _sparse_search(self, query: str, top_k: int) -> list[int]:
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_ids = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in top_ids]

    def search(
        self,
        query: str,
        top_k: int = config.FINAL_TOP_K,
        dense_k: int = config.DENSE_TOP_K,
        sparse_k: int = config.SPARSE_TOP_K,
        fused_candidates: int = config.FUSED_CANDIDATES,
        use_reranker: bool = True,
        mode: str = "hybrid",  # "hybrid" | "dense" | "sparse" - for eval/demo comparisons
    ) -> list[RetrievedChunk]:
        if mode == "dense":
            ranked_ids = self._dense_search(query, top_k)
            candidate_ids = ranked_ids
            fused_scores = {i: 1.0 / (r + 1) for r, i in enumerate(ranked_ids)}
        elif mode == "sparse":
            ranked_ids = self._sparse_search(query, top_k)
            candidate_ids = ranked_ids
            fused_scores = {i: 1.0 / (r + 1) for r, i in enumerate(ranked_ids)}
        else:
            dense_ids = self._dense_search(query, dense_k)
            sparse_ids = self._sparse_search(query, sparse_k)
            fused = reciprocal_rank_fusion([dense_ids, sparse_ids])[:fused_candidates]
            candidate_ids = [doc_id for doc_id, _ in fused]
            fused_scores = dict(fused)

        if not candidate_ids:
            return []

        if use_reranker and mode == "hybrid" and len(candidate_ids) > 1:
            pairs = [(query, self.docstore[i]["text"]) for i in candidate_ids]
            rerank_scores = _cross_encoder().predict(pairs)
            order = np.argsort(rerank_scores)[::-1][:top_k]
            final = [(candidate_ids[i], float(rerank_scores[i])) for i in order]
        else:
            final = [(i, fused_scores.get(i, 0.0)) for i in candidate_ids[:top_k]]

        results = []
        for doc_id, score in final:
            row = self.docstore[doc_id]
            results.append(
                RetrievedChunk(
                    id=doc_id,
                    text=row["text"],
                    source=row["source"],
                    page=row["page"],
                    score=score,
                )
            )
        return results

    def trace(self, query: str, dense_k: int = config.DENSE_TOP_K, sparse_k: int = config.SPARSE_TOP_K,
              fused_candidates: int = config.FUSED_CANDIDATES, top_k: int = config.FINAL_TOP_K) -> dict:
        """Run the hybrid pipeline and return every intermediate stage.

        Used by scripts/export_demo.py to show how a chunk moves between stages.
        The final list is the same one `search(..., mode="hybrid")` returns.
        """
        qv = np.asarray(_embed_model().encode([query], normalize_embeddings=True), dtype="float32")
        d_scores, d_ids = self.faiss_index.search(qv, dense_k)
        dense = [(int(i), float(s)) for i, s in zip(d_ids[0], d_scores[0]) if i != -1]

        bm_scores = self.bm25.get_scores(tokenize(query))
        s_ids = np.argsort(bm_scores)[::-1][:sparse_k]
        sparse = [(int(i), float(bm_scores[i])) for i in s_ids]

        fused = reciprocal_rank_fusion([[i for i, _ in dense], [i for i, _ in sparse]])[:fused_candidates]
        dense_rank = {i: r + 1 for r, (i, _) in enumerate(dense)}
        sparse_rank = {i: r + 1 for r, (i, _) in enumerate(sparse)}
        fused_rows = [
            {"id": i, "rrf": score, "dense_rank": dense_rank.get(i), "sparse_rank": sparse_rank.get(i)}
            for i, score in fused
        ]

        cand = [i for i, _ in fused]
        rerank = []
        if len(cand) > 1:
            scores = _cross_encoder().predict([(query, self.docstore[i]["text"]) for i in cand])
            order = np.argsort(scores)[::-1]
            rerank = [(cand[j], float(scores[j])) for j in order]
        else:
            rerank = [(i, 0.0) for i in cand]
        return {
            "dense": dense,
            "sparse": sparse,
            "fused": fused_rows,
            "reranked": rerank,
            "final": [i for i, _ in rerank[:top_k]],
        }
