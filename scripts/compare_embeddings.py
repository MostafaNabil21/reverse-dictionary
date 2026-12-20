"""Compare retrieval models on the development set, never on hard_tests.json."""
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]


def load_cases(filename):
    if not os.path.exists(filename):
        return []
    with open(filename, encoding="utf-8") as f:
        return json.load(f)


def main():
    with open("docs.json", encoding="utf-8") as f:
        docs = json.load(f)
    cases = load_cases("dev_tests.json")
    if not cases:
        raise SystemExit("No evaluation cases found")
    texts = [d["text"] for d in docs]
    for model_name in MODELS:
        model = SentenceTransformer(model_name)
        vectors = np.asarray(model.encode(texts, batch_size=64,
                              normalize_embeddings=True, show_progress_bar=True),
                             dtype="float32")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        totals = [0, 0, 0, 0]
        for case in cases:
            q = model.encode([case["query"]], normalize_embeddings=True)
            _, ids = index.search(np.asarray(q, dtype="float32"), 30)
            accepted = {a.casefold() for a in case["answers"]}
            rank = next((n for n, i in enumerate(ids[0], 1)
                         if any(w.casefold() in accepted for w in docs[int(i)]["lemmas"])), None)
            row = totals
            row[0] += 1
            row[1] += rank is not None and rank <= 1
            row[2] += rank is not None and rank <= 5
            row[3] += rank is not None and rank <= 30
        print(f"\n{model_name} ({vectors.shape[1]} dims)")
        n, top1, top5, top30 = totals
        print(f"  development: top1 {top1}/{n}, top5 {top5}/{n}, top30 {top30}/{n}")


if __name__ == "__main__":
    main()
