"""Evaluation harness: measures whether hybrid search actually helps.

Every question in eval/qa_pairs.json has an `expected_phrase`, the passage that holds
the answer. A retrieved chunk is a hit when it contains that phrase. Four retrieval
setups are compared, so each added stage can be judged on its own:

    dense   embeddings only (FAISS)
    sparse  BM25 only
    fusion  dense + BM25 merged with Reciprocal Rank Fusion, no reranker
    hybrid  fusion + cross-encoder reranker (the full pipeline)

Reported per setup: hit-rate@k and MRR@k, overall and by question type.

Usage:
    python evaluate.py                  # retrieval only (fast, free)
    python evaluate.py --with-answers   # also generate answers (uses the LLM API)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.eval_utils import first_hit_rank, is_scorable, summarize
from src.rag import DocMindRAG
from src.text_utils import tokenize

QA_PATH = Path(__file__).parent / "eval" / "qa_pairs.json"
RESULTS_PATH = Path(__file__).parent / "eval" / "results.json"

# name -> (retriever mode, use reranker)
SETUPS = {
    "dense": ("dense", False),
    "sparse": ("sparse", False),
    "fusion": ("hybrid", False),
    "hybrid": ("hybrid", True),
}


def load_qa_pairs() -> list[dict]:
    with open(QA_PATH) as f:
        return json.load(f)


def evaluate_setup(rag: DocMindRAG, qa_pairs: list[dict], name: str, k: int = 5) -> dict:
    mode, rerank = SETUPS[name]
    ranks, per_question = [], []
    by_type: dict[str, list] = defaultdict(list)
    for qa in qa_pairs:
        if not is_scorable(qa):
            continue
        chunks = rag.retrieve(qa["question"], top_k=k, mode=mode, use_reranker=rerank)
        rank = first_hit_rank(qa, [(c.source, c.text) for c in chunks])
        ranks.append(rank)
        by_type[qa.get("type", "other")].append(rank)
        per_question.append({
            "question": qa["question"],
            "type": qa.get("type", "other"),
            "rank": rank,
            "hit": rank is not None,
            "retrieved": [f"{c.source} p.{c.page}" for c in chunks],
        })
    return {
        "setup": name,
        "k": k,
        **summarize(ranks, k),
        "by_type": {t: summarize(r, k) for t, r in by_type.items()},
        "per_question": per_question,
    }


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
        results.append({
            "question": qa["question"],
            "answer": result.answer,
            "sources": [f"{c.source} p.{c.page}" for c in result.chunks],
            "keyword_coverage": keyword_coverage(qa["question"], result.answer),
        })
    return results


def fmt(v) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocMind's retrieval and generation.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--with-answers", action="store_true",
                        help="Also generate answers and score keyword coverage (calls the LLM API).")
    args = parser.parse_args()

    qa_pairs = load_qa_pairs()
    rag = DocMindRAG()

    report = {"k": args.k, "n_questions": sum(is_scorable(q) for q in qa_pairs),
              "n_chunks": len(rag.retriever.docstore), "retrieval": {}}
    print(f"\n{report['n_questions']} questions, {report['n_chunks']} chunks, k={args.k}")
    print(f"\n{'Setup':<9}{'Hit-rate':<11}{'MRR':<8}{'Hits/Total'}")
    print("-" * 40)
    for name in SETUPS:
        r = evaluate_setup(rag, qa_pairs, name, k=args.k)
        report["retrieval"][name] = r
        mrr = "n/a" if r["mrr"] is None else f"{r['mrr']:.2f}"
        print(f"{name:<9}{fmt(r['hit_rate']):<11}{mrr:<8}{r['hits']}/{r['total']}")

    types = sorted({t for r in report["retrieval"].values() for t in r["by_type"]})
    print(f"\nHit-rate@{args.k} by question type")
    print(f"{'Type':<10}" + "".join(f"{n:<9}" for n in SETUPS))
    for t in types:
        row = "".join(f"{fmt(report['retrieval'][n]['by_type'].get(t, {}).get('hit_rate')):<9}" for n in SETUPS)
        print(f"{t:<10}{row}")

    if args.with_answers:
        print("\nGenerating answers for keyword-coverage scoring...")
        answer_results = run_answer_eval(rag, qa_pairs)
        report["answers"] = answer_results
        avg = sum(a["keyword_coverage"] for a in answer_results) / len(answer_results)
        print(f"Average question-keyword coverage in answers: {avg:.0%}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull report saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
