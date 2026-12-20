# Architecture

WordFinder is a reverse dictionary: the user describes a meaning, and the app
returns the words that fit. This document explains how it is built and why each
design decision was made.

## 1. The problem

A normal search box matches keywords. A person who cannot remember a word does
not have the keyword: they only remember the meaning. The system therefore has
to search **by meaning**, not by text. And people describe meanings loosely, in
their own words, which is harder than matching dictionary wording.

## 2. High-level design

The system has two phases. The expensive work happens once, offline. Each user
query only runs the online phase.

```
OFFLINE (run once)
  WordNet ──> scripts/build_docs.py ──> docs.json ──> scripts/build_index.py ──> wordnet.faiss
  (synsets)   (1 text per meaning)     (about 120k     (embeddings + FAISS)      (vector index)
                                        documents)

ONLINE (every query)
  user text
     │
     ▼
  rag.py: validate length (5-500 characters)
     │
     ▼
  llm.py rewrite_query: restated description + dictionary-style definitions
                        + guessed words                              (LLM call 1)
     │
     ▼
  search.py: semantic FAISS + BM25 lexical retrieval ──> reciprocal-rank fusion
             + exact lookup of guessed words in the dictionary
     │
     ▼
  up to 30 candidate dictionary entries
     │
     ▼
  llm.py rerank_and_explain: pick up to 5, label confidence, or "no match"
                                                                     (LLM call 2)
     │
     ▼
  app.py: Streamlit UI shows words, definitions, examples, reasons
```

## 3. Components

| File | Responsibility |
| --- | --- |
| `scripts/build_docs.py` | Loads Open English WordNet 2026 by default and turns every synset into one document. It also loads curated slang and borrowed-word entries with provenance metadata. |
| `scripts/build_index.py` | Embeds documents with the configured `EMBEDDING_MODEL` and stores them in a FAISS `IndexFlatIP`. |
| `scripts/compare_embeddings.py` | Compares three embedding models on development descriptions using top-1, top-5, and top-30 retrieval. |
| `search.py` | Loads the index, embedding model, and lexical postings once. Fuses semantic and BM25 rankings across phrasings; supports exact dictionary lookup. |
| `llm.py` | All Gemini calls: `rewrite_query` and `rerank_and_explain`. Parses and validates the JSON, caches answers, retries, handles quota. |
| `rag.py` | The entry point `find_words(query)`: validation, retrieval (with rewriting and its fallback), generation, and the fallback path. |
| `app.py` | Streamlit interface. Contains no retrieval or LLM logic. |
| `eval.py` | Measures each stage separately (plain search, with rewriting, after the LLM) plus negative tests. |
| `scripts/check_word.py` | Debugging tool: is a word in the dictionary, and with which meanings? |
| `tests/` | 21 unit tests that run in about a second without an API key or a model download. |

## 4. Key design decisions

**One document per synset, not per word.** A word like `bank` has many
meanings. Embedding each *meaning* separately lets a description of a river
bank and a description of a financial institution land on different entries.

**The document contains the words, not only the definition.** WordNet
definitions are short and old-fashioned (for example, `empathy` is defined as
"understanding and entering into another's feelings"). Including the lemmas and
an example gives the embedding model more to work with.

**Normalized embeddings with inner product.** When vectors have length 1, the
inner product equals cosine similarity, so `IndexFlatIP` ranks by angle between
meanings.

**Exact search instead of an approximate index.** With about 120,000 vectors,
comparing the query against all of them is fast enough. An approximate index
(IVF, HNSW) would add complexity and a small accuracy loss for no real gain.

**Hybrid retrieval before reranking.** Semantic similarity can find paraphrases,
while lexical ranking can rescue candidates that share distinctive words or
phrases with the description. The system retrieves a pool from both FAISS and
BM25, then combines their ranks with reciprocal rank fusion across the original
and rewritten phrasings. The LLM still chooses among the fused candidate list.
This improvement has not yet been evaluated; `eval.py` now includes four slang
and borrowed-word descriptions in the development set for measurement.

**Retrieve 30, show 5.** The right word is often retrieved but buried, so the
LLM sees 30 candidates and picks the best few.

**Why an LLM reranks.** The small embedding model is distracted by shared
phrasing (for example the word "feeling") more than by the underlying idea. In
the evaluation, plain search put the right word first in about 4 of 10 cases and
the LLM step made it first in all 22 development cases.

**Query rewriting, and what it does not do.** Descriptions written in a user's
own words can miss the right entry entirely. Two failures found by hand showed
this: "getting more and more money doesn't make you any happier after a certain
point" never retrieved *law of diminishing returns* although it is in the
dictionary, and a sad-but-comforting description never retrieved *bittersweet*.
The cause is that the small embedding model matches the topic words (money,
happiness, sad) rather than the abstract relation between them. Before
retrieval, the LLM restates the description in dictionary style, writes one to
three definitions, and guesses up to five words. Every phrasing is searched, each
meaning keeps its best score, and the guessed words are looked up in the
dictionary. In the evaluation this raised the share of tests where the right word
is among the 30 candidates from 20/22 to 22/22, but it did not improve the
ordering: it moved the right word up in 7 cases and down in 7, and the LLM
reranker does the ordering. Because rewriting can push the right word down
(one description went from 2nd to 16th), the reranker sees a wide window of 30
candidates. It also costs one extra LLM call per search,
so it can be turned off with `USE_QUERY_REWRITE=0`.

**Guessed words are only candidates.** The LLM's guesses come from its own
knowledge, which is not the dictionary. They are looked up in the dictionary and
added as candidates, and the reranker then judges them like any other. A guess
that has no dictionary entry is ignored. If a phrase has no exact entry, entries
containing it are used (for example "diminishing returns" finds "law of
diminishing returns"), ranked by similarity to the description. At most 8
candidates can come from guessed words, so they cannot crowd out the semantic
results.

**Grounded generation.** The reranker receives a numbered list and must answer
with ids from that list. The code maps each id back to a real dictionary entry
and discards any invalid id. The model therefore cannot invent a dictionary
entry. Words the model suggests from its own knowledge appear only in a separate
"AI note (not from the dictionary)" line.

**Same concept, not same topic.** The reranker prompt says a candidate is a
match only if it names the same concept, and that sharing a topic is not enough.
This came from a real failure: *downshift* (a career change for a calmer life)
was accepted for a description about money and happiness, with a confident
explanation. Each match also carries a confidence label. Low-confidence matches
are dropped in code, and medium ones are shown as "Close, but not an exact fit".
The label is the model's own estimate, not a guarantee.

**Honesty over coverage.** If no candidate fits, the model returns
`no_good_match` and the app says so. For a word that is not in the dictionary
(for example *people-pleaser*), this is the correct answer.

## 5. Failure handling

These behaviors came from real errors seen during development.

| Situation | Behavior |
| --- | --- |
| `503` (model overloaded) | Retry with exponential backoff (1s, 2s, 4s), then try the fallback model. |
| `429` per-minute rate limit | Same retry logic. |
| `429` daily quota exhausted | Retrying cannot help, so skip that model immediately and remember it is exhausted for one hour. |
| Query rewriting fails or quota is gone | Search with the original description only. |
| All models unavailable | `rag.py` catches the error and returns plain semantic-search results, with a notice that explanations are unavailable. |
| Invalid or malformed LLM output | Invalid ids are dropped. If no valid match remains, the result becomes "no good match". Malformed JSON raises and triggers the fallback. |
| Low-confidence match | Dropped, and the model's summary naming it is hidden. |
| Repeated identical call | Answer served from the on-disk cache (`llm_cache.json`), which saves free-tier quota. |
| Too short or too long input | Rejected with a clear message before any model call. |

## 6. Evaluation

The historical table below is from the original 22 positive descriptions and
5 negative descriptions, before BM25 hybrid retrieval was added. `eval.py` now
also includes four slang and borrowed-word cases, for 26 positive development
descriptions. Run it again to measure the current hybrid pipeline. The separate
30-case `hard_tests.json` set is available for a final held-out report.

| Stage | Correct word first | In top 5 | In top 30 |
| --- | --- | --- | --- |
| Plain semantic search | 9/22 (41%) | 17/22 (77%) | 20/22 (91%) |
| + query rewriting | 8/22 (36%) | 17/22 (77%) | 22/22 (100%) |
| + LLM reranking (final) | 22/22 (100%) | 22/22 (100%) | n/a |

Words not in the dictionary were correctly rejected in 5/5 cases.

How to read these numbers:

- Recall at 30 is the ceiling for the whole system: the LLM can only choose
  among what retrieval gives it.
- This is a **development set**. The prompt and the retrieval were tuned using
  these same descriptions, including the two that plain search missed, and the
  rejection set was also used while tuning. A perfect score on a set used for
  tuning does not mean the app is perfect.
- The test set is small and leans toward dictionary wording.
- `eval.py` reads `hard_tests.json` first and reports it separately. These cases
  are newly authored and must not be used for prompt or model tuning.

## 7. Testing

21 unit tests cover input validation, the id-to-entry mapping and the dropping of
invalid and low-confidence matches, the five-result cap, malformed and non-object
JSON, the cache, query-rewrite cleaning, merging of candidates and removal of
duplicates, the rewrite fallback and switch, and the fallback to plain results
when the LLM fails. The heavy parts (the embedding model, the index, the Gemini
API) are replaced with stubs in `conftest.py` and with `monkeypatch`, so the suite
needs no key, no network and no download. The retrieval functions in `search.py`
were checked separately on a tiny index, since the stubs hide them.

## 8. Known limitations

- The dictionary and the embedding model are English. Query rewriting may help
  with other languages, but this was not tested.
- Coverage is limited to the dictionary. Modern slang and loanwords are often
  missing, which is why the app can answer "no good match".
- Retrieval quality limits everything: a word that is never a candidate cannot
  be chosen by the LLM.
- Each search makes two LLM calls. The Gemini free tier has a small daily
  request limit, which matters for any public deployment.
- The new held-out set has not yet been evaluated.

## 9. Possible improvements

1. Keep `hard_tests.json` out of prompt and model tuning, then report it separately.
2. Compare OEWN 2026 with the earlier release using the held-out set.
3. Compare embedding models on development descriptions, then measure the
   selected model once on the held-out set. This may show whether stronger
   retrieval reduces the need for rewriting.
4. **Non-English input**, tested explicitly.
5. **More dictionary sources** (for example Wiktionary) for modern words and
   loanwords, stored with a `source` field and filtered for quality.
