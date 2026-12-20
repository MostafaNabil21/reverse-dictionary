"""Build searchable sense documents from OEWN and supplemental entries."""
import gzip
import json
import os
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

import wn
from dotenv import load_dotenv

load_dotenv()

WORDNET_VERSION = os.getenv("WORDNET_VERSION", "2026")
EXTRA_ENTRIES_FILE = os.getenv("EXTRA_ENTRIES_FILE", "lexical_additions.json")
OEWN_2026_URL = "https://en-word.net/downloads/english-wordnet-2026.xml.gz"
OEWN_2026_CACHE = Path(".cache/english-wordnet-2026.xml.gz")


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _text(element: ET.Element, name: str) -> list[str]:
    return [child.text.strip() for child in element if _tag(child) == name and child.text]


def _download_oewn_2026() -> Path:
    if not OEWN_2026_CACHE.exists():
        OEWN_2026_CACHE.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading OEWN 2026 from {OEWN_2026_URL}")
        urllib.request.urlretrieve(OEWN_2026_URL, OEWN_2026_CACHE)
    return OEWN_2026_CACHE


def _load_oewn_2026() -> list[dict]:
    """Read OEWN 2026 WN-LMF directly; wn's indexed registry/parser predates LMF 1.5."""
    path = _download_oewn_2026()
    entry_lemmas: dict[str, str] = {}
    docs = []
    with gzip.open(path, "rb") as source:
        for _, element in ET.iterparse(source, events=("end",)):
            kind = _tag(element)
            if kind == "LexicalEntry":
                lemma = next((child.attrib.get("writtenForm") for child in element
                              if _tag(child) == "Lemma"), None)
                if lemma:
                    entry_lemmas[element.attrib["id"]] = lemma.replace("_", " ")
                element.clear()
            elif kind == "Synset":
                definition = next(iter(_text(element, "Definition")), "")
                if definition:
                    lemmas = [entry_lemmas[item] for item in
                              element.attrib.get("members", "").split()
                              if item in entry_lemmas]
                    examples = _text(element, "Example")
                    text = f"{', '.join(lemmas)}: {definition}"
                    if examples:
                        text += f". Example: {examples[0]}"
                    docs.append({
                        "id": element.attrib["id"],
                        "source": "Open English WordNet",
                        "source_version": WORDNET_VERSION,
                        "license": "CC BY 4.0 (with WordNet attribution)",
                        "pos": element.attrib.get("partOfSpeech", ""),
                        "lemmas": lemmas,
                        "definition": definition,
                        "examples": examples,
                        "text": text,
                    })
                element.clear()
    return docs


def _load_indexed_wordnet() -> list[dict]:
    spec = f"oewn:{WORDNET_VERSION}"
    wn.download(spec)
    en = wn.Wordnet(spec)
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
            "text": text,
        })
    return docs


docs = _load_oewn_2026() if WORDNET_VERSION == "2026" else _load_indexed_wordnet()

# Optional supplemental dictionary entries retain their source and license.
if os.path.exists(EXTRA_ENTRIES_FILE):
    with open(EXTRA_ENTRIES_FILE, encoding="utf-8") as f:
        extras = json.load(f)
    for doc in extras:
        required = ("id", "lemmas", "pos", "definition", "source", "source_version", "license")
        if not all(doc.get(key) for key in required):
            raise ValueError(f"Supplemental entries must include {required}: {doc}")
        doc.setdefault("examples", [])
        doc["text"] = f"{', '.join(doc['lemmas'])}: {doc['definition']}"
        if doc["examples"]:
            doc["text"] += f". Example: {doc['examples'][0]}"
        docs.append(doc)

print("Number of documents:", len(docs))
with open("docs.json", "w", encoding="utf-8") as f:
    json.dump(docs, f, ensure_ascii=False)

for doc in docs[:3]:
    print(doc["text"])
for doc in docs:
    if "empathy" in doc["lemmas"]:
        print(doc["text"])
