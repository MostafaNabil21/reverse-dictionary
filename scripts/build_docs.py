import wn
import json

wn.download("oewn:2024")
en = wn.Wordnet("oewn:2024")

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
        "pos": ss.pos,
        "lemmas": lemmas,
        "definition": definition,
        "examples": examples,
        "text": text,   # ده اللي هيتحوّل لـ embedding
    })

print("Number of documents:", len(docs))

with open("docs.json", "w", encoding="utf-8") as f:
    json.dump(docs, f, ensure_ascii=False)

# اطبع 3 أمثلة للمراجعة
for d in docs[:3]:
    print(d["text"])
for d in docs:
    if "empathy" in d["lemmas"]:
        print(d["text"])