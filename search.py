import json
import os

import faiss
from sentence_transformers import SentenceTransformer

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
for _i, _doc in enumerate(docs):
    for _lemma in _doc["lemmas"]:
        _lemma_index.setdefault(_lemma.lower(), []).append(_i)


def _to_result(score: float, i: int) -> dict:
    doc = docs[i]
    return {
        "score": float(score),
        "word": doc["lemmas"][0],
        "pos": doc["pos"],
        "lemmas": doc["lemmas"],
        "definition": doc["definition"],
        "examples": doc["examples"],
    }


def search(query: str, top_k: int = 5) -> list[dict]:
    """Return the top_k synsets whose meaning is closest to the query."""
    q_vec = model.encode([query], normalize_embeddings=True)
    scores, ids = index.search(q_vec, top_k)
    return [_to_result(s, int(i)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def search_many(queries: list[str], top_k: int = 30) -> list[dict]:
    """Search with several phrasings of the same idea.

    Each synset keeps its best score across the phrasings, then the top_k are returned.
    """
    q_vecs = model.encode(queries, normalize_embeddings=True)
    scores, ids = index.search(q_vecs, top_k)

    best: dict[int, float] = {}
    for row_scores, row_ids in zip(scores, ids):
        for score, i in zip(row_scores, row_ids):
            i = int(i)
            if i >= 0 and (i not in best or score > best[i]):
                best[i] = float(score)

    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [_to_result(score, i) for i, score in ranked]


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
