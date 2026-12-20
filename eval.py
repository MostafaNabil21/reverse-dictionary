import json
import os
import sys
import time

from llm import QuotaExhausted, rerank_and_explain
from rag import CANDIDATES, retrieve
from search import search

# ---------------------------------------------------------------------------
# DEV SET: these sentences were used while tuning the prompt and the retrieval.
# Good numbers here do NOT prove the system generalizes.
# (query, set of accepted answers in lowercase)
# ---------------------------------------------------------------------------
DEV_TESTS = [
    ("the habit of delaying tasks until the last minute", {"procrastination"}),
    ("a fear of heights", {"acrophobia"}),
    ("giving favors to relatives because of their connection, not their merit", {"nepotism"}),
    ("lasting for a very short time", {"ephemeral", "ephemerality", "transient"}),
    ("the unselfish concern for the welfare of others", {"altruism"}),
    ("having mixed feelings about something, wanting and not wanting it at once", {"ambivalence"}),
    ("a pleasant surprise that happens by pure luck", {"serendipity"}),
    ("a mild word used to replace something harsh or offensive", {"euphemism"}),
    ("the strange feeling that you have already lived this exact moment", {"deja vu", "déjà vu"}),
    ("the fear of being in small enclosed spaces", {"claustrophobia"}),
    ("a sentimental longing for the past", {"nostalgia"}),
    ("understanding and sharing another person's feelings", {"empathy"}),
    ("the inability to sleep", {"insomnia"}),
    ("presenting someone else's work as your own", {"plagiarism"}),
    ("pretending to have beliefs or virtues that you do not really have", {"hypocrisy"}),
    ("easily deceived or tricked because you trust too much", {"gullible"}),
    ("careful with money and spending as little as possible", {"frugal", "thrifty"}),
    ("a person who prefers solitude and avoids social events", {"introvert", "loner", "recluse"}),
    ("when you walk into a room and completely forget why you went there", {"senior moment"}),
    ("a person who is always sure they are right and refuses to listen to others",
     {"know-it-all", "know-all", "dogmatist"}),
    ("getting more and more money doesn't make you any happier after a certain point",
     {"law of diminishing returns"}),
    ("a place that feels sad but in a nice, comforting way", {"bittersweet", "wistful"}),
    ("informal slang for charm or skill at attracting a romantic partner", {"rizz"}),
    ("to suddenly stop contacting someone without giving an explanation", {"ghost"}),
    ("pleasure at seeing someone else suffer a setback", {"schadenfreude"}),
    ("being irritable because you have not eaten", {"hangry"}),
]

# Descriptions of words that are NOT in the dictionary. The correct behavior is
# "no good match". Verify each word with check_word.py before trusting a negative test.
NEGATIVE_TESTS = [
    "the realization that every stranger you pass has a life as complex as your own",
    "the joy of watching a loved one be happy with someone else",
    "a longing for a home you can never return to, or that never existed",
    "the fear of missing out on something others are enjoying",
    "someone who always says yes to everyone and then feels exhausted and resentful",
]

# ---------------------------------------------------------------------------
# HELD-OUT SET: write it AFTER finishing the changes, never tune on it.
# File format: [{"query": "...", "answers": ["word", "other accepted word"]}, ...]
# ---------------------------------------------------------------------------
HELD_OUT_FILE = "hard_tests.json"
DEV_CASE_DELAY_SECONDS = 8  # rewriting and reranking can each make an API call
NEGATIVE_CASE_DELAY_SECONDS = 5


def load_held_out():
    if not os.path.exists(HELD_OUT_FILE):
        return []
    with open(HELD_OUT_FILE, encoding="utf-8") as f:
        items = json.load(f)
    return [(it["query"], {a.lower() for a in it["answers"]}) for it in items]


def rank_of(items: list[dict], accepted: set[str]):
    """1-based rank of the first item containing an accepted word, else None."""
    for i, item in enumerate(items, start=1):
        if any(lemma.lower() in accepted for lemma in item["lemmas"]):
            return i
    return None


def evaluate(tests, llm_available):
    rows = []
    for query, accepted in tests:
        baseline_rank = rank_of(search(query, top_k=CANDIDATES), accepted)

        retrieval = retrieve(query)
        new_rank = rank_of(retrieval["candidates"], accepted)

        llm_rank, llm_ran = None, False
        if llm_available:
            try:
                result = rerank_and_explain(query, retrieval["candidates"])
                llm_rank = rank_of(result["matches"], accepted)
                llm_ran = True
            except QuotaExhausted:
                print("Daily quota exhausted: skipping the LLM for the remaining tests.")
                llm_available = False
            except Exception as e:
                print(f"LLM failed on '{query}': {e}")

        rows.append({
            "query": query,
            "baseline_rank": baseline_rank,
            "new_retrieval_rank": new_rank,
            "rewrite_used": retrieval["rewrite_used"],
            "llm_rank": llm_rank,
            "llm_ran": llm_ran,
        })
        print(f"hybrid={baseline_rank!s:>4}  rewrite+hybrid={new_rank!s:>4}  "
              f"llm={llm_rank!s:>4}  {query[:55]}")
        if retrieval["rewrite_used"] or llm_ran:
            time.sleep(DEV_CASE_DELAY_SECONDS)  # stay under per-minute limits
    return rows, llm_available


def pct(k, total):
    return f"{k}/{total} ({100 * k / total:.0f}%)" if total else "n/a"


def summarize(title, rows):
    print(f"\n--- {title} ---")
    n = len(rows)

    def at(key, k, subset):
        return sum(1 for r in subset if r[key] and r[key] <= k)

    print(f"Hybrid retrieval        top-1: {pct(at('baseline_rank', 1, rows), n)}   "
          f"top-5: {pct(at('baseline_rank', 5, rows), n)}   "
          f"top-30: {pct(at('baseline_rank', 30, rows), n)}")

    ran = [r for r in rows if r["rewrite_used"]]
    if ran:
        m = len(ran)
        print(f"Same tests, hybrid     top-30: {pct(at('baseline_rank', 30, ran), m)}  "
              f"(only the {m} tests where rewriting ran)")
        print(f"Rewrite + hybrid       top-1: {pct(at('new_retrieval_rank', 1, ran), m)}   "
              f"top-5: {pct(at('new_retrieval_rank', 5, ran), m)}   "
              f"top-30: {pct(at('new_retrieval_rank', 30, ran), m)}")
    else:
        print("Query rewriting did not run for any test in this set.")

    llm_rows = [r for r in rows if r["llm_ran"]]
    if llm_rows:
        k = len(llm_rows)
        print(f"After the LLM ({k} tests ran)   top-1: {pct(at('llm_rank', 1, llm_rows), k)}   "
              f"top-5: {pct(at('llm_rank', 5, llm_rows), k)}")


def main():
    held_out_only = "--held-out-only" in sys.argv
    dev_only = "--dev-only" in sys.argv
    llm_available = True
    all_rows = {}

    # The held-out set goes first, so it gets the API quota before anything else
    held_out = load_held_out()
    if held_out and not dev_only:
        print("=== HELD-OUT SET ===")
        rows, llm_available = evaluate(held_out, llm_available)
        all_rows["held_out"] = rows
    elif not dev_only:
        print(f"(no {HELD_OUT_FILE} found: write your own sentences there to measure generalization)")

    correct = tested = 0
    if not held_out_only:
        print("\n=== DEV SET ===")
        rows, llm_available = evaluate(DEV_TESTS, llm_available)
        all_rows["dev"] = rows

        print("\n=== NEGATIVE TESTS (expected: no good match) ===")
        for q in NEGATIVE_TESTS:
            if not llm_available:
                break
            retrieval = retrieve(q)
            try:
                res = rerank_and_explain(q, retrieval["candidates"])
            except QuotaExhausted:
                print("Quota exhausted, stopping negative tests.")
                break
            tested += 1
            ok = res["no_good_match"]
            correct += ok
            shown = "none" if ok else ", ".join(m["lemmas"][0] for m in res["matches"][:2])
            print(f"{'OK  ' if ok else 'MISS'} {q[:55]}  -> {shown}")
            time.sleep(NEGATIVE_CASE_DELAY_SECONDS)

    if "held_out" in all_rows:
        summarize("HELD-OUT SET (the honest number)", all_rows["held_out"])
    if "dev" in all_rows:
        summarize("DEV SET (used for tuning, optimistic)", all_rows["dev"])
        print(f"\nCorrect rejections: {pct(correct, tested)}")

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
