import wn

# أول مرة بس: بينزّل البيانات (حوالي 10-20 MB)
wn.download("oewn:2024")

en = wn.Wordnet("oewn:2024")

print("Number of synsets:", len(en.synsets()))
print("Number of Words:", len(en.words()))

# أمثلة على synsets حقيقية
for word in ["empathy", "nostalgia", "bank"]:
    print(f"\n=== {word} ===")
    for ss in en.synsets(word):
        lemmas = ss.lemmas()
        definition = ss.definition()
        examples = ss.examples()
        print(f"  {ss.pos} | {lemmas}")
        print(f"      def: {definition}")
        if examples:
            print(f"      ex:  {examples[0]}")