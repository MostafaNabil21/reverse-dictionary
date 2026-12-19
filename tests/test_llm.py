import json

import pytest

import llm

CANDIDATES = [
    {"score": 0.5, "word": f"w{i}", "pos": "n", "lemmas": [f"w{i}"],
     "definition": f"definition {i}", "examples": []}
    for i in range(8)
]


class FakeResponse:
    def __init__(self, payload):
        self.text = payload if isinstance(payload, str) else json.dumps(payload)


@pytest.fixture(autouse=True)
def isolate_cache(monkeypatch):
    """Never touch the real llm_cache.json during tests."""
    monkeypatch.setattr(llm, "_cache", {})
    monkeypatch.setattr(llm, "_save_cache", lambda: None)


def run(monkeypatch, payload):
    monkeypatch.setattr(llm, "generate_with_retry", lambda prompt, config: FakeResponse(payload))
    return llm.rerank_and_explain("some query", CANDIDATES)


def test_valid_ids_map_to_real_candidates(monkeypatch):
    res = run(monkeypatch, {
        "no_good_match": False, "summary": "s",
        "matches": [{"id": 2, "reason": "because", "difference": "diff"}],
    })
    assert res["matches"][0]["lemmas"] == ["w2"]
    assert res["matches"][0]["reason"] == "because"


def test_invalid_ids_are_dropped(monkeypatch):
    res = run(monkeypatch, {
        "no_good_match": False, "summary": "s",
        "matches": [{"id": 99}, {"id": -1}, {"id": "x"}, {"id": 0, "reason": "ok"}],
    })
    assert [m["lemmas"] for m in res["matches"]] == [["w0"]]


def test_all_invalid_ids_become_no_match(monkeypatch):
    res = run(monkeypatch, {"no_good_match": False, "summary": "", "matches": [{"id": 99}]})
    assert res["no_good_match"] is True
    assert res["matches"] == []


def test_explicit_no_match_is_respected(monkeypatch):
    res = run(monkeypatch, {"no_good_match": True, "summary": "not found", "matches": []})
    assert res["no_good_match"] is True
    assert res["summary"] == "not found"


def test_matches_are_capped_at_five(monkeypatch):
    res = run(monkeypatch, {
        "no_good_match": False, "summary": "s",
        "matches": [{"id": i} for i in range(8)],
    })
    assert len(res["matches"]) == 5


def test_malformed_json_raises(monkeypatch):
    with pytest.raises(json.JSONDecodeError):
        run(monkeypatch, "this is not json")


def test_non_object_json_raises(monkeypatch):
    with pytest.raises(ValueError):
        run(monkeypatch, "[1, 2, 3]")


def test_identical_call_is_served_from_cache(monkeypatch):
    calls = []
    payload = {"no_good_match": False, "summary": "s", "matches": [{"id": 0}]}

    def fake(prompt, config):
        calls.append(1)
        return FakeResponse(payload)

    monkeypatch.setattr(llm, "generate_with_retry", fake)
    llm.rerank_and_explain("same query", CANDIDATES)
    llm.rerank_and_explain("same query", CANDIDATES)
    assert len(calls) == 1


def test_low_confidence_matches_are_dropped(monkeypatch):
    res = run(monkeypatch, {
        "no_good_match": False, "summary": "closest is w1",
        "matches": [{"id": 1, "confidence": "low", "reason": "related"}],
    })
    assert res["no_good_match"] is True
    assert res["matches"] == []
    assert res["summary"] == ""


def test_missing_confidence_defaults_to_medium(monkeypatch):
    res = run(monkeypatch, {"no_good_match": False, "summary": "s", "matches": [{"id": 0}]})
    assert res["matches"][0]["confidence"] == "medium"


def test_rewrite_query_cleans_the_output(monkeypatch):
    payload = {
        "description_en": "  restated  ",
        "definitions": ["d1", 5, "", "d2", "d3", "d4"],
        "guess_words": ["a", None, "b"],
    }
    monkeypatch.setattr(llm, "generate_with_retry", lambda prompt, config: FakeResponse(payload))
    plan = llm.rewrite_query("some query")
    assert plan["description_en"] == "restated"
    assert plan["definitions"] == ["d1", "d2", "d3"]
    assert plan["guess_words"] == ["a", "b"]


def test_rewrite_query_handles_missing_fields(monkeypatch):
    monkeypatch.setattr(llm, "generate_with_retry", lambda prompt, config: FakeResponse({}))
    plan = llm.rewrite_query("some query")
    assert plan == {"description_en": "", "definitions": [], "guess_words": []}