import pytest

from src.text_utils import split_into_chunks, tokenize


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the BM25 ranking function?") == ["what", "bm25", "ranking", "function"]


def test_chunks_respect_size_limit():
    text = " ".join(f"word{i}" for i in range(600))
    chunks = split_into_chunks(text, 200, 30)
    assert len(chunks) > 1
    assert all(len(c) <= 200 + 30 + 20 for c in chunks)


def test_rrf_rewards_agreement():
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    from src.retriever import reciprocal_rank_fusion

    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 9]], k=60)
    order = [i for i, _ in fused]
    assert order[:2] == [1, 3]          # ranked high by both lists
    assert set(order) == {1, 2, 3, 9}
