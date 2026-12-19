# WordFinder: a Reverse Dictionary powered by RAG

Describe a meaning, and WordFinder finds the word. It is built for the moment
when you know *what* you want to say but cannot remember the word for it.

![WordFinder screenshot](docs/screenshot.png)
![An honest "no good match"](docs/screenshot-no-match.png)

**Example**

> *"a place that feels sad but in a nice, comforting way"*
> → **bittersweet**, with close alternatives (*melancholy*, *wistful*) and how they differ.

## Features

- **Search by meaning**, not by keyword, over 120,630 senses of Open English WordNet.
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
 embeddings (all-MiniLM-L6-v2, local) + FAISS search over 120,630 synsets,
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

1. **Knowledge base.** Open English WordNet 2024. Each synset (one *meaning*)
   becomes one text document: its words, its definition, and its first example.
2. **Embeddings.** Every document becomes a 384-number vector. Texts with similar
   meaning get similar vectors, even when they share no words.
3. **Retrieval.** The description is embedded the same way, together with its
   rewritten versions, and FAISS returns the nearest meanings. Each meaning keeps
   its best score across the phrasings. The words the LLM guessed are looked up in
   the dictionary and added, but only as candidates.
4. **Generation.** Gemini receives the original description and the numbered
   candidates, and returns the ids of the best matches with explanations. The
   code maps ids back to real entries and discards invalid or low-confidence ones.

For the reasoning behind each decision, see [ARCHITECTURE.md](ARCHITECTURE.md).

## Results

Measured with `eval.py` on 22 hand-written descriptions of known words (some with
several accepted answers) and 5 descriptions of words that are not in the
dictionary. **This is a development set**: I used it while tuning the prompt and
the retrieval, so these numbers are optimistic. They should not be read as the
app's accuracy for real users.

| Stage | Correct word first | In top 5 | In top 30 |
| --- | --- | --- | --- |
| Plain semantic search | 9/22 (41%) | 17/22 (77%) | 20/22 (91%) |
| + query rewriting | 8/22 (36%) | 17/22 (77%) | **22/22 (100%)** |
| + LLM reranking (final) | **22/22 (100%)** | **22/22 (100%)** | n/a |

Words that are not in the dictionary were correctly rejected in 5/5 cases.

What the numbers show:

- **The LLM does the ranking.** Plain search puts the right word first in about
  four cases out of ten. After the LLM step it was first in all 22 development
  cases.
- **Query rewriting widens the candidate pool but does not improve the ordering.**
  Compared description by description, it moved the right word up in 7 cases,
  down in 7, and left it unchanged in 8. It rescued two descriptions that plain
  search never retrieved ("more money, not happier" and "a place that feels sad
  in a comforting way"), which are the two that motivated the feature, and it
  lifted three that were buried deep (13th, 23rd and 30th). But it can also push
  the right word down: "careful with money and spending as little as possible"
  went from 2nd to 16th. This is why the LLM sees 30 candidates.

**Caveats.** The test set is small, was used for tuning, and the descriptions
lean toward dictionary wording. There is no held-out set yet, so real-world
accuracy is unknown and likely lower. `eval.py` supports a separate
`hard_tests.json` file for that purpose.

## Tech stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 |
| Knowledge base | Open English WordNet 2024, loaded with the `wn` library |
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

The index build took about 7 minutes on a CPU for 120,630 documents. The
resulting index is about 185 MB.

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

## Tests and evaluation

```bash
python -m pytest -v               # 21 unit tests, about 1 second, no key needed
python eval.py                    # quality metrics for each stage (calls the Gemini API)
python scripts/check_word.py bittersweet   # is this word in the dictionary?
```

The unit tests cover input validation, mapping LLM ids back to real entries,
dropping invalid and low-confidence matches, the five-result cap, malformed JSON,
the cache, query rewriting and its fallbacks, candidate merging, and the fallback
to plain results when the LLM fails.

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
- **No held-out evaluation.** The reported numbers come from a set used for tuning.
- **Cost per search.** Each search makes two LLM calls (rewriting and reranking).
  The free Gemini tier has a small daily limit (20 requests per day per model when
  this project was built; check Google's current limits), which matters for any
  public deployment.
- **Ranking before the LLM is weak**, so the final quality depends on the LLM step.

## Roadmap

- Write a held-out test set in natural user language and report it separately.
- Upgrade to Open English WordNet 2025 (proper nouns removed) and compare with
  `eval.py`.
- Compare a stronger embedding model on the same evaluation set.
- Test non-English descriptions.
- Optional: additional dictionary sources for modern words and loanwords.

## Credits

- [Open English WordNet](https://en-word.net) (CC BY 4.0)
- [sentence-transformers](https://www.sbert.net) and the `all-MiniLM-L6-v2` model
- [FAISS](https://github.com/facebookresearch/faiss), [Streamlit](https://streamlit.io), [Google Gemini API](https://ai.google.dev)