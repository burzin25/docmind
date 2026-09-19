"""Small, dependency-free text utilities: chunking and tokenizing.

Written by hand (instead of pulling in langchain's text splitter) so the
chunking strategy is transparent and easy to tune for this project.
"""
from __future__ import annotations

import re

# A minimal stopword list is enough for BM25 term weighting purposes -
# BM25's own IDF term already downweights common words, so this doesn't
# need to be exhaustive.
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "is", "are", "was", "were",
    "be", "been", "being", "of", "in", "on", "at", "to", "for", "with",
    "as", "by", "that", "this", "these", "those", "it", "its", "from",
    "into", "than", "then", "so", "such", "not", "no", "do", "does", "did",
    "we", "you", "he", "she", "they", "i", "their", "our", "your", "his",
    "her", "them", "us", "can", "will", "would", "should", "could", "may",
    "might", "shall", "about", "over", "under", "between",
}

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, drop stopwords. Used for BM25 only —
    the dense embedder handles raw text itself."""
    words = _WORD_RE.findall(text.lower())
    return [w for w in words if w not in _STOPWORDS]


def split_into_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Recursively split text on the largest available separator
    (paragraphs -> lines -> sentences -> words) that keeps chunks under
    chunk_size, then stitch adjacent chunks together with overlap so a
    fact split across a boundary isn't lost.

    This is a compact reimplementation of the idea behind
    RecursiveCharacterTextSplitter, kept dependency-free and easy to read.
    """
    text = text.strip()
    if not text:
        return []

    separators = ["\n\n", "\n", ". ", " "]

    def _split(t: str, seps: list[str]) -> list[str]:
        if len(t) <= chunk_size:
            return [t]
        if not seps:
            # Hard cut as a last resort.
            return [t[i:i + chunk_size] for i in range(0, len(t), chunk_size)]
        sep, rest = seps[0], seps[1:]
        parts = t.split(sep)
        pieces: list[str] = []
        for part in parts:
            if len(part) > chunk_size:
                pieces.extend(_split(part, rest))
            else:
                pieces.append(part)
        return pieces

    raw_pieces = [p for p in _split(text, separators) if p.strip()]

    # Greedily pack pieces into chunks close to chunk_size, adding overlap
    # between consecutive chunks.
    chunks: list[str] = []
    current = ""
    for piece in raw_pieces:
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)

    if chunk_overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_tail = chunks[i - 1][-chunk_overlap:]
        overlapped.append((prev_tail + " " + chunks[i]).strip())
    return overlapped
