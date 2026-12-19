import os
import sys
import types

# Dummy key so importing llm.py works without a real key
os.environ.setdefault("GEMINI_API_KEY", "test-key")

# Stub the heavy `search` module: the real one loads a model and a 185 MB index on import
_fake_search = types.ModuleType("search")
_fake_search.search = lambda query, top_k=5: []
_fake_search.search_many = lambda queries, top_k=30: []
_fake_search.lookup_words = lambda words, query, per_word=3: []
sys.modules["search"] = _fake_search