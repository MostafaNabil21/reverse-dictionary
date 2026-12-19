import pytest

import rag


def fake_candidates(n=30):
    return [
        {"score": 0.5, "word": f"w{i}", "pos": "n", "lemmas": [f"w{i}"],
         "definition": f"definition {i}", "examples": []}
        for i in range(n)
    ]


def llm_result(candidates):
    return {"no_good_match": False, "summary": "ok", "matches": candidates[:1]}


@pytest.fixture(autouse=True)
def no_rewrite_by_default(monkeypatch):
    """Tests never call the real API: query rewriting is off unless a test turns it on."""
    monkeypatch.setattr(rag, "rewrite_query", lambda q: None)


def test_rejects_short_query():
    with pytest.raises(ValueError):
        rag.find_words("hi")


def test_rejects_long_query():
    with pytest.raises(ValueError):
        rag.find_words("a" * 501)


def test_whitespace_is_stripped_before_validation():
    with pytest.raises(ValueError):
        rag.find_words("     hi     ")


def test_happy_path_uses_llm_result(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, top_k: fake_candidates())
    monkeypatch.setattr(rag, "rerank_and_explain", lambda q, c: llm_result(c))
    result = rag.find_words("a valid description of a word")
    assert result["llm_used"] is True
    assert len(result["matches"]) == 1


def test_llm_failure_falls_back_to_retrieval(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, top_k: fake_candidates())

    def boom(query, candidates):
        raise RuntimeError("API down")

    monkeypatch.setattr(rag, "rerank_and_explain", boom)
    result = rag.find_words("a valid description of a word")
    assert result["llm_used"] is False
    assert result["no_good_match"] is False
    assert len(result["matches"]) == 5


def test_rewrite_adds_phrasings_and_looked_up_words(monkeypatch):
    plan = {"description_en": "restated", "definitions": ["a definition"],
            "guess_words": ["alpha"]}
    looked_up = [{"score": 0.4, "word": "alpha", "pos": "n", "lemmas": ["alpha"],
                  "definition": "first letter", "examples": []}]
    seen = {}

    def fake_search_many(queries, top_k):
        seen["queries"] = queries
        return fake_candidates(30)

    def fake_rerank(query, candidates):
        seen["candidates"] = candidates
        return llm_result(candidates)

    monkeypatch.setattr(rag, "rewrite_query", lambda q: plan)
    monkeypatch.setattr(rag, "search_many", fake_search_many)
    monkeypatch.setattr(rag, "lookup_words", lambda words, query: looked_up)
    monkeypatch.setattr(rag, "rerank_and_explain", fake_rerank)

    result = rag.find_words("my original description")

    assert seen["queries"] == ["my original description", "restated", "a definition"]
    assert len(seen["candidates"]) == rag.CANDIDATES
    assert seen["candidates"][-1]["lemmas"] == ["alpha"]
    assert result["interpreted_as"] == "restated"


def test_looked_up_duplicates_are_not_added_twice(monkeypatch):
    plan = {"description_en": "", "definitions": [], "guess_words": ["w3"]}
    semantic = fake_candidates(30)
    seen = {}

    monkeypatch.setattr(rag, "rewrite_query", lambda q: plan)
    monkeypatch.setattr(rag, "search_many", lambda queries, top_k: semantic)
    monkeypatch.setattr(rag, "lookup_words", lambda words, query: [dict(semantic[3])])
    monkeypatch.setattr(
        rag, "rerank_and_explain",
        lambda q, c: seen.update(candidates=c) or llm_result(c),
    )

    rag.find_words("a valid description of a word")
    assert len(seen["candidates"]) == 30


def test_rewrite_failure_falls_back_to_plain_search(monkeypatch):
    def boom(query):
        raise RuntimeError("rewrite down")

    monkeypatch.setattr(rag, "rewrite_query", boom)
    monkeypatch.setattr(rag, "search", lambda q, top_k: fake_candidates())
    monkeypatch.setattr(rag, "rerank_and_explain", lambda q, c: llm_result(c))

    result = rag.find_words("a valid description of a word")
    assert result["llm_used"] is True
    assert result["interpreted_as"] == ""


def test_rewrite_can_be_turned_off(monkeypatch):
    def must_not_run(query):
        raise AssertionError("rewrite_query should not be called")

    monkeypatch.setattr(rag, "USE_REWRITE", False)
    monkeypatch.setattr(rag, "rewrite_query", must_not_run)
    monkeypatch.setattr(rag, "search", lambda q, top_k: fake_candidates())
    monkeypatch.setattr(rag, "rerank_and_explain", lambda q, c: llm_result(c))

    result = rag.find_words("a valid description of a word")
    assert result["llm_used"] is True