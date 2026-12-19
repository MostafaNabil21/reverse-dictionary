# embed_demo.py
import faiss
from sentence_transformers import SentenceTransformer

# 1)  A small "dataset": a word and its definition
docs = [
    "empathy: the ability to understand and share another person's feelings",
    "compassion: sympathetic concern for the suffering of others",
    "schadenfreude: pleasure derived from another person's misfortune",
    "mudita: joy felt at another person's success or good fortune",
    "nostalgia: a sentimental longing for the past",
    "ambition: a strong desire to achieve success",
]

# 2) Embeddings
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
doc_vectors = model.encode(docs, normalize_embeddings=True)
print(doc_vectors.shape)  # (6, 384)

# 3) FAISS index
index = faiss.IndexFlatIP(doc_vectors.shape[1])  # IP = inner product
index.add(doc_vectors)

# 4) Search
query = "how to bake bread"
q_vec = model.encode([query], normalize_embeddings=True)
scores, ids = index.search(q_vec, 3)

for score, i in zip(scores[0], ids[0]):
    print(f"{score:.3f}  {docs[i]}")