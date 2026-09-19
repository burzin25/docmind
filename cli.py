"""Quick command-line query tool, useful for smoke-testing without Streamlit.

Usage:
    python cli.py "What is retrieval-augmented generation?"
    python cli.py "..." --mode dense --no-generate
"""
from __future__ import annotations

import argparse

from src import config
from src.rag import DocMindRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the DocMind hybrid search index.")
    parser.add_argument("question", type=str)
    parser.add_argument("--mode", choices=["hybrid", "dense", "sparse"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=config.FINAL_TOP_K)
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--no-generate", action="store_true")
    args = parser.parse_args()

    rag = DocMindRAG()
    result = rag.ask(
        args.question,
        top_k=args.top_k,
        mode=args.mode,
        use_reranker=not args.no_reranker,
        generate=not args.no_generate,
    )

    print(f"\n=== Retrieved chunks ({args.mode}) ===")
    for i, c in enumerate(result.chunks, start=1):
        print(f"[{i}] {c.source} p.{c.page} (score={c.score:.3f})")
        print(f"    {c.text[:200]}{'...' if len(c.text) > 200 else ''}\n")

    if not args.no_generate:
        print("=== Answer ===")
        print(result.answer)


if __name__ == "__main__":
    main()
