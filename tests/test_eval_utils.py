from src.eval_utils import first_hit_rank, is_hit, is_scorable, normalize, summarize


def test_normalize_folds_ligatures_and_whitespace():
    assert normalize("Fine-\u00adgrained  \n interactions \ufb01nd") == "fine-grained interactions find"


def test_phrase_hit_is_case_and_ligature_insensitive():
    qa = {"expected_phrase": "fine-grained interactions"}
    assert is_hit(qa, "x.pdf", "prevents capturing \ufb01ne-grained   Interactions between terms")
    assert not is_hit(qa, "x.pdf", "nothing relevant")


def test_source_fallback_when_no_phrase():
    qa = {"expected_source_contains": "2005.11401"}
    assert is_hit(qa, "2005.11401.pdf", "anything")
    assert not is_hit(qa, "1910.13461.pdf", "anything")


def test_is_scorable():
    assert is_scorable({"expected_phrase": "x"})
    assert is_scorable({"expected_source_contains": "x"})
    assert not is_scorable({"question": "q", "expected_source_contains": ""})


def test_first_hit_rank():
    qa = {"expected_phrase": "needle"}
    got = first_hit_rank(qa, [("a", "hay"), ("b", "has a Needle in it"), ("c", "needle")])
    assert got == 2
    assert first_hit_rank(qa, [("a", "hay")]) is None


def test_summarize_hit_rate_and_mrr():
    s = summarize([1, 2, None, 6], k=5)
    assert s["total"] == 4 and s["hits"] == 2
    assert s["hit_rate"] == 0.5
    assert abs(s["mrr"] - (1 + 0.5) / 4) < 1e-9


def test_summarize_empty():
    assert summarize([], k=5)["hit_rate"] is None
