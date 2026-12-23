"""Export real pipeline outputs for the interactive portfolio demo.

For every question in eval/qa_pairs.json this records what each stage of the
pipeline returned (dense, BM25, fused, reranked) plus the passages involved, and
the benchmark numbers for dense / sparse / fusion / hybrid. Nothing is simulated:
it all comes from the index you built with `python -m src.ingest`.

Usage:
    python scripts/export_demo.py                    # retrieval only
    python scripts/export_demo.py --answers          # also record cited LLM answers (needs GROQ_API_KEY)
    python scripts/export_demo.py --out demo_export
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import date
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from evaluate import SETUPS, evaluate_setup, load_qa_pairs  # noqa: E402
from src import config  # noqa: E402
from src.eval_utils import is_hit, is_scorable  # noqa: E402
from src.rag import DocMindRAG  # noqa: E402

TITLES = {
    "2005.11401.pdf": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    "2004.04906.pdf": "Dense Passage Retrieval for Open-Domain Question Answering",
    "2112.09118.pdf": "Unsupervised Dense Information Retrieval with Contrastive Learning",
    "2310.11511.pdf": "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
    "1910.13461.pdf": "BART: Denoising Sequence-to-Sequence Pre-training",
}
SHOW = 10  # how many rows of each stage the demo shows


def clean(text: str) -> str:
    """Display text: fold PDF ligatures, drop soft hyphens, squeeze whitespace (case kept)."""
    t = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    return re.sub(r"\s+", " ", t).strip()


def rank_of(ids: list[int], gold: set[int]) -> int | None:
    for r, i in enumerate(ids, start=1):
        if i in gold:
            return r
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Export demo data for the portfolio walkthrough.")
    ap.add_argument("--out", default="demo_export")
    ap.add_argument("--k", type=int, default=config.FINAL_TOP_K)
    ap.add_argument("--answers", action="store_true", help="Also generate a cited answer per question (LLM API).")
    args = ap.parse_args()

    qa_pairs = [q for q in load_qa_pairs() if is_scorable(q)]
    rag = DocMindRAG()
    store = rag.retriever.docstore

    used: set[int] = set()
    questions = []
    mismatches = 0
    for n, qa in enumerate(qa_pairs):
        q = qa["question"]
        tr = rag.retriever.trace(q, top_k=args.k)
        gold = {c["id"] for c in store if is_hit(qa, c["source"], c["text"])}

        check = [c.id for c in rag.retrieve(q, top_k=args.k, mode="hybrid", use_reranker=True)]
        if check != tr["final"]:
            mismatches += 1

        dense_ids = [i for i, _ in tr["dense"]]
        sparse_ids = [i for i, _ in tr["sparse"]]
        fused_ids = [r["id"] for r in tr["fused"]]
        rerank_ids = [i for i, _ in tr["reranked"]]
        row = {
            "id": f"q{n + 1:02d}",
            "type": qa.get("type", "other"),
            "question": q,
            "gold_phrase": qa.get("expected_phrase", ""),
            "gold_chunks": sorted(gold),
            "gold_rank": {
                "dense": rank_of(dense_ids, gold),
                "sparse": rank_of(sparse_ids, gold),
                "fused": rank_of(fused_ids, gold),
                "reranked": rank_of(rerank_ids, gold),
            },
            "dense": [{"id": i, "score": round(s, 4)} for i, s in tr["dense"][:SHOW]],
            "sparse": [{"id": i, "score": round(s, 3)} for i, s in tr["sparse"][:SHOW]],
            "fused": [
                {"id": r["id"], "rrf": round(r["rrf"], 5), "dense_rank": r["dense_rank"], "sparse_rank": r["sparse_rank"]}
                for r in tr["fused"]  # all candidates, so rank changes in the reranker can be shown
            ],
            "reranked": [{"id": i, "score": round(s, 3)} for i, s in tr["reranked"]],
            "final": tr["final"],
            "answer": None,
        }
        for key in ("dense", "sparse", "fused", "reranked"):
            used.update(r["id"] for r in row[key])
        used.update(gold)
        questions.append(row)
        print(f"  {row['id']} {row['type']:<8} gold rank {row['gold_rank']}")

    if mismatches:
        print(f"WARNING: trace() and search() disagreed on {mismatches} question(s); check for score ties.")

    llm = None
    if args.answers:
        from src.generate import generate_answer

        llm = config.GROQ_MODEL
        for row in questions:
            chunks = rag.retrieve(row["question"], top_k=args.k, mode="hybrid", use_reranker=True)
            for attempt in (1, 2):
                try:
                    row["answer"] = generate_answer(row["question"], chunks)
                    break
                except Exception as exc:  # noqa: BLE001 - record the gap, keep going
                    print(f"  answer failed for {row['id']} (attempt {attempt}): {exc}")
                    time.sleep(3)
            time.sleep(1)

    bench = {name: evaluate_setup(rag, qa_pairs, name, k=args.k) for name in SETUPS}
    benchmark = {
        "k": args.k,
        "n_questions": len(qa_pairs),
        "setups": {
            name: {
                "hits": r["hits"],
                "total": r["total"],
                "hit_rate": r["hit_rate"],
                "mrr": r["mrr"],
                "by_type": {t: {"hits": v["hits"], "total": v["total"], "hit_rate": v["hit_rate"]} for t, v in r["by_type"].items()},
                "ranks": [p["rank"] for p in r["per_question"]],
            }
            for name, r in bench.items()
        },
    }

    docs = sorted({c["source"] for c in store})
    demo = {
        "meta": {
            "generated": date.today().isoformat(),
            "n_chunks": len(store),
            "docs": [{"source": d, "title": TITLES.get(d, d), "chunks": sum(1 for c in store if c["source"] == d)} for d in docs],
            "embed_model": config.EMBED_MODEL_NAME,
            "cross_encoder": config.CROSS_ENCODER_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "dense_k": config.DENSE_TOP_K,
            "sparse_k": config.SPARSE_TOP_K,
            "rrf_k": config.RRF_K,
            "fused_candidates": config.FUSED_CANDIDATES,
            "final_top_k": args.k,
            "llm_model": llm,
        },
        "chunks": {str(i): {"source": store[i]["source"], "page": store[i]["page"], "text": clean(store[i]["text"])} for i in sorted(used)},
        "questions": questions,
        "benchmark": benchmark,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "demo.json").write_text(json.dumps(demo, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {out / 'demo.json'}  ({len(questions)} questions, {len(used)} passages)")
    for name, s in benchmark["setups"].items():
        print(f"  {name:<7} hit-rate@{args.k} {s['hits']}/{s['total']}  MRR {s['mrr']:.2f}")


if __name__ == "__main__":
    main()
