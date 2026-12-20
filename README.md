# WordFinder: a Reverse Dictionary powered by RAG

Describe a meaning, and WordFinder finds the word. It is built for the moment
when you know *what* you want to say but cannot remember the word for it.

![WordFinder screenshot](docs/screenshot.png)
![An honest "no good match"](docs/screenshot-no-match.png)

**Example**

> *"a place that feels sad but in a nice, comforting way"*
> → **bittersweet**, with close alternatives (*melancholy*, *wistful*) and how they differ.

## Features

- **Search by meaning**, not by keyword, over Open English WordNet senses (the count depends on release and supplemental entries).
- **Query rewriting.** Real users describe things loosely or figuratively. An LLM
  first restates the description in dictionary style and guesses possible words,
  and both are used to find candidates. The app shows how it understood you.
- **Top 5 matches** with definition, example, a short "why it fits", and "how it
  differs" from the other matches. Weaker matches are labeled "Close, but not an
  exact fit".
- **Honest answers.** When no dictionary entry names the concept, the app says so
  instead of showing weak results. Words suggested from the AI's own knowledge are
  shown separately as an "AI note (not from the dictionary)".
- **Grounded generation.** The final answer can only be a real dictionary entry.
  The LLM returns ids from a numbered list, and the code validates every id.
- **Graceful degradation.** If query rewriting or the LLM is unavailable, the app
  falls back to simpler search instead of failing.
- **Measured quality.** An evaluation script reports each stage separately, and
  21 unit tests run without any API key.

## How it works

```
user description
      │
      ▼
 LLM query rewriting: restated description, dictionary-style definitions,
 guessed words                                              (1 API call)
      │
      ▼
 hybrid semantic + BM25 lexical retrieval over WordNet and curated entries,
 using the original text and every rewritten phrasing
 + exact dictionary lookup of the guessed words
      │
      ▼
 up to 30 candidate dictionary entries
      │
      ▼
 Gemini picks the best 5, labels each with a confidence level,
 or answers "no good match"                                 (1 API call)
      │
      ▼
 Streamlit UI: words, definitions, examples, reasons
```

1. **Knowledge base.** Open English WordNet 2026 by default. Each synset (one *meaning*)
   becomes one text document: its words, its definition, and its first example.
   Supplemental entries can be loaded from `lexical_additions.json` with provenance metadata.
2. **Embeddings.** Every document becomes a vector. The default MiniLM model creates
   384-number vectors; other configured models can use different dimensions. Texts with similar
   meaning get similar vectors, even when they share no words.
3. **Retrieval.** Dense FAISS similarity finds meanings with related wording;
   BM25 finds entries sharing useful terms. Reciprocal rank fusion combines both
   rankings for the original and rewritten descriptions. Guessed words are looked
   up in the dictionary and added, but only as candidates.
4. **Generation.** Gemini receives the original description and the numbered
   candidates, and returns the ids of the best matches with explanations. The
   code maps ids back to real entries and discards invalid or low-confidence ones.

For the reasoning behind each decision, see [ARCHITECTURE.md](ARCHITECTURE.md).

## Results

Current measurements from `eval.py` (December 20, 2026), using OEWN 2026 plus the
25 curated entries, the MiniLM embedding model, and hybrid semantic/BM25
retrieval. The development set has 26 known-word descriptions; five negative
descriptions check rejection.

| Stage | Correct word first | In top 5 | In top 30 |
| --- | --- | --- | --- |
| Hybrid retrieval, original query | 17/26 (65%) | 20/26 (77%) | 23/26 (88%) |
| Query rewriting + hybrid retrieval | 15/26 (58%) | 22/26 (85%) | 25/26 (96%) |
| Gemini reranking | 23/26 (88%) | 24/26 (92%) | n/a |

Negative descriptions were rejected in 4/5 cases. These are development-set
results used during tuning, not estimates of real-world accuracy. The 30-case
held-out set has not been run.

## Tech stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 |
| Knowledge base | Open English WordNet 2026 WN-LMF plus curated lexical additions |
| Embeddings | `sentence-transformers` with `all-MiniLM-L6-v2` |
| Vector search | FAISS (`faiss-cpu`, exact inner-product search) |
| LLM | Google Gemini API (`google-genai`) |
| Interface | Streamlit |
| Tests | pytest |

## Project structure

```
reverse-dictionary/
├── app.py              # Streamlit interface
├── rag.py              # pipeline: validate → rewrite → retrieve → LLM → fallback
├── search.py           # embeddings, FAISS search, exact word lookup
├── llm.py              # Gemini calls: rewriting, reranking, retries, cache
├── eval.py             # evaluation of each pipeline stage
├── scripts/
│   ├── build_docs.py   # WordNet → docs.json
│   ├── build_index.py  # docs.json → wordnet.faiss
│   └── check_word.py   # debugging: is a word in the dictionary?
├── tests/              # unit tests (no API key needed)
├── docs/               # screenshots
├── experiments/        # early learning scripts, not used by the app
├── ARCHITECTURE.md     # design decisions and failure handling
├── conftest.py         # test stubs for the heavy modules
├── pytest.ini
├── requirements.txt
├── .env.example
└── .gitignore
```

Generated locally and not committed: `docs.json`, `wordnet.faiss`,
`llm_cache.json`, `eval_results.json`, `.env`.

## Getting started

Run every command from the project root.

**1. Install**

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

**2. Add your Gemini API key.** Create a free key in
[Google AI Studio](https://aistudio.google.com), then:

```bash
copy .env.example .env            # Windows (use cp on macOS / Linux)
```

Open `.env` and paste your key.

**3. Build the data (one time).**

```bash
python scripts/build_docs.py      # downloads WordNet, writes docs.json
python scripts/build_index.py     # embeds every synset, writes wordnet.faiss
```

The current OEWN 2026 plus curated corpus has 107,560 documents. The MiniLM
index took about 5.3 minutes to rebuild on this CPU. Larger embedding models
take longer and use more disk space.

**4. Run the app.**

```bash
streamlit run app.py
```

## Configuration

Set these in `.env`:

| Variable | Meaning |
| --- | --- |
| `GEMINI_API_KEY` | Your Gemini API key (required). |
| `GEMINI_MODEL` | Primary model name. Model names change, so check AI Studio for the current ones. |
| `GEMINI_FALLBACK_MODEL` | Optional second model, used when the first is overloaded or out of daily quota. Quotas are per model. |
| `USE_QUERY_REWRITE` | `1` (default) enables query rewriting. `0` disables it and saves one API call per search. |
| `WORDNET_VERSION` | Open English WordNet release used by `scripts/build_docs.py` (default `2026`). |
| `EMBEDDING_MODEL` | Sentence Transformers model used both when building and loading the index. Rebuild the index after changing it. |
| `FAISS_INDEX_FILE` | Index filename, useful for keeping model comparisons side by side. |
| `EXTRA_ENTRIES_FILE` | Supplemental entries JSON file (default `lexical_additions.json`). |

The bundled [`lexical_additions.json`](lexical_additions.json) adds curated slang
and borrowed-word senses. These definitions were written for WordFinder and are
marked CC BY 4.0; entries record source, source version, language, category, and
register. The [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)
applies to this curated file. To add further supplemental senses, create an entries file using
[`extra_entries.example.json`](extra_entries.example.json) as the schema. Each
entry must keep its source, source version, and license. Check the source's reuse
terms before distributing a combined dataset. Then rebuild `docs.json` and the
FAISS index. Wiktionary text has attribution and share-alike requirements, so it
needs a deliberate import and distribution plan before being bundled.

## Tests and evaluation

```bash
python -m pytest -v               # 21 unit tests, about 1 second, no key needed
python eval.py --dev-only         # current development and negative-case results
python eval.py                    # quality metrics for each stage (calls the Gemini API)
python scripts/check_word.py bittersweet   # is this word in the dictionary?
```

The unit tests cover input validation, mapping LLM ids back to real entries,
dropping invalid and low-confidence matches, the five-result cap, malformed JSON,
the cache, query rewriting and its fallbacks, candidate merging, and the fallback
to plain results when the LLM fails.

`dev_tests.json` contains the 22 original descriptions plus four slang and
borrowed-word cases. `hard_tests.json` is a newly authored 30-description
held-out set. Keep it out of prompt and model tuning; once used for tuning, it
is a development set. Run
`python scripts/compare_embeddings.py` to compare retrieval models on the
development set, reporting top-1, top-5, and top-30 separately. The comparison
rebuilds vectors in memory and can take several minutes per model. To use a different model in
the app, set `EMBEDDING_MODEL` and rebuild the index with `scripts/build_index.py`.

`eval.py` stops calling the API when the daily quota is exhausted and reports
metrics only for the tests that ran. Answers are cached in `llm_cache.json`, so a
repeated run does not spend quota on tests that already finished.

## Reliability

| Situation | Behavior |
| --- | --- |
| Model overloaded (`503`) or per-minute limit (`429`) | Retry with exponential backoff, then try the fallback model. |
| Daily quota exhausted | Skip that model immediately and avoid it for one hour. |
| Query rewriting fails | Search with the original description only. |
| Every model unavailable | Show plain semantic-search results with a notice. |
| Invalid or malformed LLM output | Drop invalid ids; treat it as "no good match" if nothing valid remains. |
| Low-confidence match from the LLM | Not shown as an answer. |
| Too short or too long input | Rejected with a clear message before any model call. |

## Limitations

- **English dictionary.** Both the dictionary and the embedding model are English.
  Query rewriting might help with other languages, but this was not tested.
- **Coverage is limited to WordNet.** Modern slang and borrowed words (for
  example *people-pleaser*) are often missing, which is why the app can answer
  "no good match".
- **The reported baseline uses a development set.** Held-out results have not yet
  been measured.
- **Cost per search.** Each search makes two LLM calls (rewriting and reranking).
  The free Gemini tier has a small daily limit (20 requests per day per model when
  this project was built; check Google's current limits), which matters for any
  public deployment.
- **Hybrid candidate retrieval.** Dense semantic search is fused with BM25 lexical
  retrieval before the LLM sees candidates. The earlier measured baseline used
  semantic retrieval only; the hybrid change has not yet been measured.

## Roadmap

- Run the new held-out set and report results separately from the development set.
- Compare OEWN 2026 with the earlier release on held-out cases.
- Compare embedding models on development descriptions, then report the chosen
  model's held-out result once.
- Test non-English descriptions.
- Optional: additional dictionary sources for modern words and loanwords.

## Credits

- [Open English WordNet](https://en-word.net) (CC BY 4.0)
- [sentence-transformers](https://www.sbert.net) and the `all-MiniLM-L6-v2` model
- [FAISS](https://github.com/facebookresearch/faiss), [Streamlit](https://streamlit.io), [Google Gemini API](https://ai.google.dev)
