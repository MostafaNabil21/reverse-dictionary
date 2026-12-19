# check_word.py: is a word in the dictionary at all?
import json
import sys

with open("docs.json", encoding="utf-8") as f:
    docs = json.load(f)

for word in sys.argv[1:]:
    w = word.lower()
    print(f"\n== {word} ==")
    hits = [d for d in docs if any(w in l.lower() for l in d["lemmas"])]
    if not hits:
        print("  NOT IN THE DICTIONARY")
    for d in hits[:8]:
        print(f"  [{d['pos']}] {', '.join(d['lemmas'])}: {d['definition'][:90]}")