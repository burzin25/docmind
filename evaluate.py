"""Evaluation harness: measures whether hybrid search actually helps.

Two things are scored, per question in eval/qa_pairs.json:

1. Retrieval hit-rate@k — did the expected source document appear in the
   top-k retrieved chunks? Run once per mode (dense-only, sparse-only,
   hybrid) so you can see the lift hybrid search gives you, in a table,
   not just take it on faith.
2. Answer keyword coverage — a cheap, dependency-free proxy for answer
   quality: what fraction of the question's important words show up in
   the generated answer's cited context. (Swap in `ragas` here for a more
   rigorous LLM-judged score if you want to go further.)

Usage:
    python evaluate.py                  # retrieval-only eval (fast, free)
    python evaluate.py --with-answers    # also generate + score answers (uses LLM API)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.rag import DocMindRAG
from src.text_utils import tokenize

QA_PATH = Path(__file__).parent / "eval" / "qa_pairs.json"
RESULTS_PATH = Path(__file__).parent / "eval" / "results.json"

MODES = ["dense", "sparse", "hybrid"]


def load_qa_pairs() -> list[dict]:
    with open(QA_PATH) as f:
        return json.load(f)


def hit_rate_at_k(rag: DocMindRAG, qa_pairs: list[dict], mode: str, k: int = 5) -> dict:
    total, hits = 0, 0
    per_question = []
    for qa in qa_pairs:
        expected = qa.get("expected_source_contains", "")
        if not expected:
            continue  # skip rows without a ground-truth source to check against
        total += 1
        chunks = rag.retrieve(qa["question"], top_k=k, mode=mode,
                               use_reranker=(mode == "hybrid"))
        hit = any(expected in c.source for c in chunks)
        hits += int(hit)
        per_question.append({"question": qa["question"], "hit": hit,
                              "retrieved_sources": [c.source for c in chunks]})
    rate = hits / total if total else None
    return {"mode": mode, "k": k, "total": total, "hits": hits, "hit_rate": rate,
            "per_question": per_question}


def keyword_coverage(question: str, answer: str) -> float:
    q_tokens = set(tokenize(question))
    a_tokens = set(tokenize(answer))
    if not q_tokens:
        return 0.0
    return len(q_tokens & a_tokens) / len(q_tokens)


def run_answer_eval(rag: DocMindRAG, qa_pairs: list[dict]) -> list[dict]:
    results = []
    for qa in qa_pairs:
        result = rag.ask(qa["question"], mode="hybrid", generate=True)
        coverage = keyword_coverage(qa["question"], result.answer)
        results.append({
            "question": qa["question"],
            "answer": result.answer,
            "sources": [f"{c.source} p.{c.page}" for c in result.chunks],
            "keyword_coverage": coverage,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocMind's retrieval and generation.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--with-answers", action="store_true",
                         help="Also generate answers and score keyword coverage (calls the LLM API).")
    args = parser.parse_args()

    qa_pairs = load_qa_pairs()
    rag = DocMindRAG()

    report = {"retrieval": {}}
    print(f"\n{'Mode':<10}{'Hit-rate@' + str(args.k):<15}{'Hits/Total':<12}")
    print("-" * 37)
    for mode in MODES:
        r = hit_rate_at_k(rag, qa_pairs, mode, k=args.k)
        report["retrieval"][mode] = r
        rate_str = f"{r['hit_rate']:.0%}" if r["hit_rate"] is not None else "n/a"
        hits_str = f"{r['hits']}/{r['total']}"
        print(f"{mode:<10}{rate_str:<15}{hits_str:<12}")

    if args.with_answers:
        print("\nGenerating answers for keyword-coverage scoring...")
        answer_results = run_answer_eval(rag, qa_pairs)
        report["answers"] = answer_results
        avg_coverage = sum(a["keyword_coverage"] for a in answer_results) / len(answer_results)
        print(f"Average question-keyword coverage in answers: {avg_coverage:.0%}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull report saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
