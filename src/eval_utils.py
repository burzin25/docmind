"""Pure-Python evaluation helpers (no torch / faiss), so they are easy to unit-test.

A retrieved chunk counts as a hit for a question when it contains the question's
`expected_phrase`, the passage that actually holds the answer. If a question has
no phrase it falls back to matching `expected_source_contains` against the file name.
"""
from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> str:
    """Lowercase, fold PDF ligatures (fi, ffl ...), drop soft hyphens, squeeze whitespace."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).lower().strip()


def is_hit(qa: dict, source: str, text: str) -> bool:
    phrase = qa.get("expected_phrase", "")
    if phrase:
        return normalize(phrase) in normalize(text)
    expected = qa.get("expected_source_contains", "")
    return bool(expected) and expected in source


def is_scorable(qa: dict) -> bool:
    return bool(qa.get("expected_phrase") or qa.get("expected_source_contains"))


def first_hit_rank(qa: dict, retrieved: list[tuple[str, str]]) -> int | None:
    """1-based rank of the first hit in [(source, text), ...], or None."""
    for rank, (source, text) in enumerate(retrieved, start=1):
        if is_hit(qa, source, text):
            return rank
    return None


def summarize(ranks: list[int | None], k: int) -> dict:
    """Hit-rate@k and MRR@k from the first-hit rank of each question."""
    total = len(ranks)
    hits = sum(1 for r in ranks if r is not None and r <= k)
    mrr = sum(1.0 / r for r in ranks if r is not None and r <= k) / total if total else None
    return {
        "total": total,
        "hits": hits,
        "hit_rate": hits / total if total else None,
        "mrr": mrr,
    }
