import json
import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
INDEX_FILE = os.getenv("FAISS_INDEX_FILE", "wordnet.faiss")
METADATA_FILE = os.getenv("INDEX_METADATA_FILE", "index_metadata.json")
# 1) Load the documents
with open("docs.json", encoding="utf-8") as f:
    docs = json.load(f)
texts = [d["text"] for d in docs]
print("documents:", len(texts))

# 2) Embeddings (the slow part, run once)
model = SentenceTransformer(MODEL_NAME)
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
faiss.write_index(index, INDEX_FILE)
with open(METADATA_FILE, "w", encoding="utf-8") as f:
    json.dump({"embedding_model": MODEL_NAME, "dimensions": int(vectors.shape[1]),
               "documents": len(docs), "index": INDEX_FILE}, f, indent=2)
print("saved", INDEX_FILE, "vectors in index:", index.ntotal)
