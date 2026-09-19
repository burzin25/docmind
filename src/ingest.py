"""Ingestion pipeline: PDFs on disk -> chunked, embedded, hybrid index.

Usage:
    python -m src.ingest                      # ingest everything in data/raw
    python -m src.ingest --input path/to/dir   # ingest a specific folder
"""
from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import faiss
import fitz  # pymupdf
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src import config
from src.text_utils import split_into_chunks, tokenize


@dataclass
class Chunk:
    id: int
    text: str
    source: str        # file name, used as the citation label
    page: int            # 1-indexed page number
    chunk_index: int      # position of this chunk within its page/doc


def load_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, page_text), ...] for a PDF file."""
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                pages.append((i + 1, text))
    return pages


def build_chunks(pdf_paths: list[Path]) -> list[Chunk]:
    chunks: list[Chunk] = []
    next_id = 0
    for path in tqdm(pdf_paths, desc="Loading + chunking PDFs"):
        try:
            pages = load_pdf_pages(path)
        except Exception as e:  # noqa: BLE001 - report and skip bad files
            print(f"  [skip] failed to read {path.name}: {e}", file=sys.stderr)
            continue
        for page_num, page_text in pages:
            pieces = split_into_chunks(page_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
            for i, piece in enumerate(pieces):
                chunks.append(
                    Chunk(
                        id=next_id,
                        text=piece,
                        source=path.name,
                        page=page_num,
                        chunk_index=i,
                    )
                )
                next_id += 1
    return chunks


def embed_chunks(chunks: list[Chunk], model_name: str = config.EMBED_MODEL_NAME) -> np.ndarray:
    model = SentenceTransformer(model_name)
    texts = [c.text for c in chunks]
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,  # so inner product == cosine similarity
    )
    return np.asarray(embeddings, dtype="float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # exact search; fine up to ~1M chunks
    index.add(embeddings)
    return index


def build_bm25(chunks: list[Chunk]) -> BM25Okapi:
    tokenized_corpus = [tokenize(c.text) for c in chunks]
    return BM25Okapi(tokenized_corpus)


def save_index(chunks: list[Chunk], faiss_index: faiss.Index, bm25: BM25Okapi) -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(faiss_index, str(config.FAISS_INDEX_PATH))
    with open(config.DOCSTORE_PATH, "wb") as f:
        pickle.dump([asdict(c) for c in chunks], f)
    with open(config.BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)


def ingest(input_dir: Path) -> None:
    pdf_paths = sorted(input_dir.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {input_dir}. Add files there or run "
              f"scripts/download_sample_papers.py first.")
        return

    print(f"Found {len(pdf_paths)} PDF(s) in {input_dir}")
    chunks = build_chunks(pdf_paths)
    if not chunks:
        print("No text could be extracted from any PDF (are they scanned images?).")
        return
    print(f"Built {len(chunks)} chunks")

    embeddings = embed_chunks(chunks)
    faiss_index = build_faiss_index(embeddings)
    bm25 = build_bm25(chunks)
    save_index(chunks, faiss_index, bm25)

    print(f"Saved dense index -> {config.FAISS_INDEX_PATH}")
    print(f"Saved BM25 index  -> {config.BM25_PATH}")
    print(f"Saved docstore    -> {config.DOCSTORE_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into a hybrid search index.")
    parser.add_argument("--input", type=str, default=str(config.RAW_DIR),
                         help="Directory of PDFs to ingest (default: data/raw)")
    args = parser.parse_args()
    ingest(Path(args.input))


if __name__ == "__main__":
    main()
