import os
import wn
import json
from dotenv import load_dotenv

load_dotenv()

WORDNET_VERSION = os.getenv("WORDNET_VERSION", "2026")
WORDNET_SPEC = f"oewn:{WORDNET_VERSION}"
EXTRA_ENTRIES_FILE = os.getenv("EXTRA_ENTRIES_FILE", "lexical_additions.json")
wn.download(WORDNET_SPEC) # Does nothing if the data is already downloaded
en = wn.Wordnet(WORDNET_SPEC)

docs = []
for ss in en.synsets():
    lemmas = ss.lemmas()
    definition = ss.definition()
    if not definition:
        continue

    examples = ss.examples()
    text = f"{', '.join(lemmas)}: {definition}"
    if examples:
        text += f". Example: {examples[0]}"

    docs.append({
        "id": ss.id,
        "source": "Open English WordNet",
        "source_version": WORDNET_VERSION,
        "license": "CC BY 4.0 (with WordNet attribution)",
        "pos": ss.pos,
        "lemmas": lemmas,
        "definition": definition,
        "examples": examples,
        "text": text,               # this is the text that gets embedded
    })

# Optional supplemental dictionary entries. Keep one record per sense and retain
# source and license fields so results can be attributed and sources audited.
if os.path.exists(EXTRA_ENTRIES_FILE):
    with open(EXTRA_ENTRIES_FILE, encoding="utf-8") as f:
        extras = json.load(f)
    for d in extras:
        required = ("id", "lemmas", "pos", "definition", "source", "source_version", "license")
        if not all(d.get(k) for k in required):
            raise ValueError(f"Supplemental entries must include {required}: {d}")
        d.setdefault("examples", [])
        d["text"] = (f"{', '.join(d['lemmas'])}: {d['definition']}" +
                      (f". Example: {d['examples'][0]}" if d["examples"] else ""))
        docs.append(d)

print("Number of documents:", len(docs))

with open("docs.json", "w", encoding="utf-8") as f:
    json.dump(docs, f, ensure_ascii=False)

# Print a few documents for a quick sanity check 
for d in docs[:3]:
    print(d["text"])
for d in docs:
    if "empathy" in d["lemmas"]:
        print(d["text"])
