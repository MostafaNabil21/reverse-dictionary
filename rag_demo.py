from llm import rerank_and_explain
from search import search

CANDIDATES = 30  # retrieve more than we show, so the LLM can rescue buried results

queries = [
    "A feeling of happiness when you see someone succeed, even if you gain nothing from it",
    "I need a word for understanding and sharing another person's feelings",
    "the fear of being in small enclosed spaces",
]

for q in queries:
    print(f"\nQUERY: {q}")
    candidates = search(q, top_k=CANDIDATES)
    result = rerank_and_explain(q, candidates)

    if result["no_good_match"]:
        print("  No good match found in the dictionary.")
        print(f"  {result['summary']}")
        continue

    print(f"  Summary: {result['summary']}")
    for i, m in enumerate(result["matches"], start=1):
        print(f"  {i}. {', '.join(m['lemmas'])} [{m['pos']}]")
        print(f"     def:    {m['definition']}")
        print(f"     why:    {m['reason']}")
        if m["difference"]:
            print(f"     vs.:    {m['difference']}")