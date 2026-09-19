"""Download a small sample corpus of arXiv papers into data/raw so the
project can be tried end-to-end without hunting for your own PDFs.

Usage:
    python scripts/download_sample_papers.py
    python scripts/download_sample_papers.py --query "hybrid retrieval" --max-results 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import arxiv

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

DEFAULT_IDS = [
    "2005.11401",  # Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
    "2004.04906",  # Dense Passage Retrieval for Open-Domain Question Answering
    "2112.09118",  # Unsupervised Dense Information Retrieval with Contrastive Learning
    "2310.11511",  # Self-RAG
    "1910.13461",  # BART (useful generic NLP paper for contrast queries)
]


def download_by_ids(ids: list[str], out_dir: Path) -> None:
    client = arxiv.Client()
    search = arxiv.Search(id_list=ids)
    for result in client.results(search):
        arxiv_id = result.get_short_id().split("v")[0]
        filename = f"{arxiv_id}.pdf"
        print(f"Downloading {arxiv_id} — {result.title}")
        result.download_pdf(dirpath=str(out_dir), filename=filename)


def download_by_query(query: str, max_results: int, out_dir: Path) -> None:
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=max_results,
                           sort_by=arxiv.SortCriterion.Relevance)
    for result in client.results(search):
        arxiv_id = result.get_short_id().split("v")[0]
        filename = f"{arxiv_id}.pdf"
        print(f"Downloading {arxiv_id} — {result.title}")
        result.download_pdf(dirpath=str(out_dir), filename=filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a sample PDF corpus from arXiv.")
    parser.add_argument("--query", type=str, default=None,
                         help="If set, search arXiv by this query instead of using the default paper list.")
    parser.add_argument("--max-results", type=int, default=5)
    args = parser.parse_args()

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.query:
        download_by_query(args.query, args.max_results, config.RAW_DIR)
    else:
        download_by_ids(DEFAULT_IDS, config.RAW_DIR)

    print(f"\nDone. PDFs saved to {config.RAW_DIR}")
    print("Next: python -m src.ingest")


if __name__ == "__main__":
    main()
