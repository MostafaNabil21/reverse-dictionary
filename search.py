import json
import math
import os
import re
from array import array
from dotenv import load_dotenv

import faiss
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
INDEX_FILE = os.getenv("FAISS_INDEX_FILE", "wordnet.faiss")

# Load everything once at startup
print("Loading data...")
with open("docs.json", encoding="utf-8") as f:
    docs = json.load(f)
index = faiss.read_index(INDEX_FILE)
model = SentenceTransformer(MODEL_NAME)
if index.d != model.get_sentence_embedding_dimension():
    raise ValueError(
        f"Index dimension {index.d} does not match {MODEL_NAME} dimension "
        f"{model.get_sentence_embedding_dimension()}; rebuild the index."
    )

# Lowercase word -> positions of the synsets containing it (for exact word lookups)
_lemma_index: dict[str, list[int]] = {}
_postings: dict[str, tuple[array, array]] = {}
_doc_lengths: list[int] = []
for _i, _doc in enumerate(docs):
    for _lemma in _doc["lemmas"]:
        _lemma_index.setdefault(_lemma.lower(), []).append(_i)
    _tokens = re.findall(r"[\w]+", _doc["text"].casefold().replace("_", " "))
    _doc_lengths.append(len(_tokens))
    _counts: dict[str, int] = {}
    for _token in _tokens:
        _counts[_token] = _counts.get(_token, 0) + 1
    for _token, _count in _counts.items():
        if _token not in _postings:
            _postings[_token] = (array("I"), array("B"))
        _postings[_token][0].append(_i)
        _postings[_token][1].append(min(_count, 255))
_avg_doc_length = sum(_doc_lengths) / max(1, len(_doc_lengths))


def _lexical_search(query: str, limit: int) -> list[tuple[int, float]]:
    """BM25 ranking over definitions, examples, and lemmas."""
    tokens = set(re.findall(r"[\w]+", query.casefold().replace("_", " ")))
    scores: dict[int, float] = {}
    n_docs = len(docs)
    k1, b = 1.5, 0.75
    # Rare terms carry more useful signal. Ignoring very common terms both
    # reduces noise and prevents a generic word from visiting most documents.
    useful = [(token, _postings[token]) for token in tokens if token in _postings]
    useful = [(token, posting) for token, posting in useful
              if len(posting[0]) <= n_docs * 0.2]
    useful.sort(key=lambda item: len(item[1][0]))
    for _, (doc_ids, frequencies) in useful[:12]:
        df = len(doc_ids)
        idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        for doc_id, tf in zip(doc_ids, frequencies):
            norm = tf + k1 * (1 - b + b * _doc_lengths[doc_id] / max(_avg_doc_length, 1))
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (k1 + 1) / norm
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]


def _to_result(score: float, i: int) -> dict:
    doc = docs[i]
    return {
        "score": float(score),
        "word": doc["lemmas"][0],
        "pos": doc["pos"],
        "lemmas": doc["lemmas"],
        "definition": doc["definition"],
        "examples": doc["examples"],
        "source": doc.get("source", "Open English WordNet"),
        "source_version": doc.get("source_version", ""),
        "language": doc.get("language", "English"),
        "category": doc.get("category", "dictionary"),
        "register": doc.get("register", "standard"),
    }


def search(query: str, top_k: int = 5) -> list[dict]:
    """Return the top_k synsets whose meaning is closest to the query."""
    return search_many([query], top_k=top_k)


def search_many(queries: list[str], top_k: int = 30) -> list[dict]:
    """Search with several phrasings of the same idea.

    Dense semantic and BM25 lexical ranks are fused with reciprocal rank fusion.
    This lets exact terminology help without losing meaning-based matches.
    """
    if not queries or top_k <= 0:
        return []
    q_vecs = model.encode(queries, normalize_embeddings=True)
    pool_size = min(index.ntotal, max(60, top_k * 2))
    scores, ids = index.search(q_vecs, pool_size)

    fused: dict[int, float] = {}
    semantic_scores: dict[int, float] = {}
    rrf_k = 60
    for query, row_scores, row_ids in zip(queries, scores, ids):
        for rank, (score, raw_id) in enumerate(zip(row_scores, row_ids), start=1):
            doc_id = int(raw_id)
            if doc_id < 0:
                continue
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
            semantic_scores[doc_id] = max(semantic_scores.get(doc_id, -1.0), float(score))

        for rank, (doc_id, _) in enumerate(_lexical_search(query, pool_size), start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 0.7 / (rrf_k + rank)

    ranked = sorted(fused, key=lambda i: (fused[i], semantic_scores.get(i, -1.0)), reverse=True)[:top_k]
    return [_to_result(semantic_scores.get(i, 0.0), i) for i in ranked]


def lookup_words(words: list[str], query: str, per_word: int = 3) -> list[dict]:
    """Find dictionary entries for specific words (for example, words guessed by the LLM).

    A word with several senses can match many synsets, so the senses are ranked by
    similarity to the query and only the best per_word are kept. A multi-word phrase with
    no exact entry falls back to entries containing the phrase (for example,
    "diminishing returns" finds "law of diminishing returns").
    """
    q_vec = model.encode([query], normalize_embeddings=True)[0]
    results = []
    for word in words:
        key = word.strip().lower()
        if not key:
            continue

        ids = list(_lemma_index.get(key, []))
        if not ids and " " in key:
            keys = sorted((k for k in _lemma_index if key in k), key=len)[:10]
            ids = [i for k in keys for i in _lemma_index[k]]

        scored = [(float(index.reconstruct(i) @ q_vec), i) for i in ids[:50]]
        scored.sort(reverse=True)
        results.extend(_to_result(score, i) for score, i in scored[:per_word])
    return results


if __name__ == "__main__":
    queries = [
        "A feeling of happiness when you see someone succeed, even if you gain nothing from it",
        "I need a word for understanding and sharing another person's feelings",
        "the fear of being in small enclosed spaces",
        "a sentimental longing for the past",
        "how to bake bread",
    ]
    for q in queries:
        print(f"\nQUERY: {q}")
        for r in search(q):
            print(f"  {r['score']:.3f}  [{r['pos']}] {', '.join(r['lemmas'])}: {r['definition']}")
