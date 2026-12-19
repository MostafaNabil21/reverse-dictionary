import json
import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# 1) Load the documents
with open("docs.json", encoding="utf-8") as f:
    docs = json.load(f)
texts = [d["text"] for d in docs]
print("documents:", len(texts))

# 2) Embeddings (the slow part, run once)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
start = time.time()
vectors = model.encode(
    texts,
    batch_size=64,
    normalize_embeddings=True,
    show_progress_bar=True,
)
vectors = np.asarray(vectors, dtype="float32")
print(f"done in {(time.time() - start) / 60:.1f} min, shape: {vectors.shape}")

# 3) FAISS index (inner product on normalized vectors = cosine similarity))
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

# 4) Save to disk
faiss.write_index(index, "wordnet.faiss")
print("saved wordnet.faiss, vectors in index:", index.ntotal)