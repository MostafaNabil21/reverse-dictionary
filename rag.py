import logging
import os

from llm import rerank_and_explain, rewrite_query
from search import lookup_words, search, search_many

logger = logging.getLogger(__name__)

CANDIDATES = 30      # how many candidates the LLM sees
LOOKUP_SLOTS = 8     # at most this many candidates come from words the LLM guessed
MIN_CHARS = 5
MAX_CHARS = 500

# Query rewriting costs one extra LLM call per search. Set USE_QUERY_REWRITE=0 to turn it off.
USE_REWRITE = os.getenv("USE_QUERY_REWRITE", "1") == "1"


def _key(candidate: dict) -> tuple:
    return (candidate["pos"], tuple(candidate["lemmas"]), candidate["definition"])


def _retrieve_with_plan(query: str, plan: dict) -> dict:
    # Search with the original text plus the rewritten phrasings
    phrasings = [query]
    if plan["description_en"]:
        phrasings.append(plan["description_en"])
    phrasings.extend(plan["definitions"])
    phrasings = list(dict.fromkeys(phrasings))  # remove duplicates, keep order

    semantic = search_many(phrasings, top_k=CANDIDATES)

    # Add dictionary entries for the words the LLM guessed (the final answer still
    # has to come from these dictionary entries, so nothing is invented)
    semantic_keys = {_key(c) for c in semantic}
    extra, extra_keys = [], set()
    for c in lookup_words(plan["guess_words"], plan["description_en"] or query):
        k = _key(c)
        if k not in semantic_keys and k not in extra_keys:
            extra.append(c)
            extra_keys.add(k)
    extra = extra[:LOOKUP_SLOTS]

    candidates = semantic[: CANDIDATES - len(extra)] + extra
    return {
        "candidates": candidates,
        "rewrite_used": True,
        "interpreted_as": plan["description_en"],
    }


def retrieve(query: str) -> dict:
    """Get candidate entries. Falls back to a plain search if query rewriting fails."""
    if USE_REWRITE:
        try:
            plan = rewrite_query(query)
            if plan:
                return _retrieve_with_plan(query, plan)
        except Exception:
            logger.exception("Query rewriting failed, using the original query only")

    return {
        "candidates": search(query, top_k=CANDIDATES),
        "rewrite_used": False,
        "interpreted_as": "",
    }


def find_words(query: str) -> dict:
    """Full RAG pipeline: validate -> retrieve -> rerank/explain (with fallback)."""
    query = query.strip()
    if len(query) < MIN_CHARS:
        raise ValueError("Please describe the meaning in a few more words.")
    if len(query) > MAX_CHARS:
        raise ValueError(f"Please keep the description under {MAX_CHARS} characters.")

    retrieval = retrieve(query)
    candidates = retrieval["candidates"]

    # Generation (Gemini). If it fails, degrade gracefully to plain semantic search.
    try:
        result = rerank_and_explain(query, candidates)
        result["llm_used"] = True
    except Exception:
        logger.exception("LLM step failed, falling back to retrieval only")
        result = {
            "no_good_match": False,
            "summary": "",
            "matches": [{**c, "reason": "", "difference": ""} for c in candidates[:5]],
            "llm_used": False,
        }

    result["interpreted_as"] = retrieval["interpreted_as"]
    return result