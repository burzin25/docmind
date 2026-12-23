"""Central configuration for DocMind.

Keeping every path and knob in one place makes the rest of the codebase
readable and makes it obvious what to tweak when experimenting.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)  # .env wins over stale shell variables

# --- Paths -------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = BASE_DIR / "index"

FAISS_INDEX_PATH = INDEX_DIR / "dense.faiss"
DOCSTORE_PATH = INDEX_DIR / "docstore.pkl"
BM25_PATH = INDEX_DIR / "bm25.pkl"

for d in (DATA_DIR, RAW_DIR, INDEX_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Chunking ------------------------------------------------------------
CHUNK_SIZE = 800  # characters per chunk
CHUNK_OVERLAP = 120  # characters of overlap between consecutive chunks

# --- Models --------------------------------------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim, fast
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # reranker

# --- Retrieval -------------------------------------------------------------
DENSE_TOP_K = 20  # candidates pulled from the dense index
SPARSE_TOP_K = 20  # candidates pulled from BM25
RRF_K = 60  # smoothing constant for Reciprocal Rank Fusion
FUSED_CANDIDATES = 20  # how many fused candidates go into the reranker
FINAL_TOP_K = 5  # chunks handed to the LLM / shown to the user

# --- Generation ------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
