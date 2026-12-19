import hashlib
import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

MODELS = [
    os.getenv("GEMINI_MODEL", "gemini-3.7-flash"),
    os.getenv("GEMINI_FALLBACK_MODEL", ""),
]
MODELS = [m for m in MODELS if m]

RETRIES_PER_MODEL = 3
CACHE_FILE = "llm_cache.json"
EXHAUSTED_COOLDOWN = 3600  # seconds to avoid a model after its daily quota is gone
_exhausted_until: dict[str, float] = {}

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


class QuotaExhausted(RuntimeError):
    """Raised when every configured model has hit its daily free-tier quota."""


# ---------- Simple on-disk cache (saves quota) ----------
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, encoding="utf-8") as f:
        _cache = json.load(f)
else:
    _cache = {}


def _save_cache() -> None:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False)


# ---------- Prompts ----------
REWRITE_PROMPT = """You help a reverse dictionary search.
The user describes a meaning in their own words. The description may be informal,
figurative, vague, or written in a language other than English.

Return JSON only, in exactly this shape:
{
  "description_en": "the description restated clearly in English, in one sentence",
  "definitions": ["1 to 3 short dictionary-style definitions of the concept the user probably means"],
  "guess_words": ["up to 5 English words or phrases that might name this concept"]
}

Rules:
- Write definitions the way a dictionary would, for example "a feeling of ...".
- If the description could mean several different things, cover the main ones.
- Do not add explanations or any text outside the JSON."""

SYSTEM_PROMPT = """You are the reasoning engine of a reverse dictionary.
The user describes a meaning but cannot remember the word.
You receive the user's description and a numbered list of candidate dictionary
entries retrieved by semantic search. The retrieval is imperfect, so many
candidates may be irrelevant.

Rules:
- Choose ONLY from the numbered candidates. Never invent a word that is not in the list.
- A candidate is a match only if it names the SAME concept the user describes.
  A candidate that merely shares a topic with the description is NOT a match
  (for example, a word about careers is not a match for a description of how
  money affects happiness).
- Judge the underlying concept, not the exact wording. Users often describe things
  loosely or figuratively (for example, describing a feeling as if it were a place).
  Do not reject a candidate only because of such wording.
- Pick up to 5 matches, ordered from best to worst.
- Give each match a "confidence": "high" (names the concept), "medium" (close, but
  broader, narrower, or slightly different), or "low" (related, but not the same concept).
- If a match fits only part of the description, say which part in "reason".
- If none of the candidates names the described concept, set "no_good_match" to true
  and return an empty "matches" list. Being honest is better than forcing a match.
- For each match, write a short "reason" (1-2 sentences).
- For each match, write a short "difference" explaining how it differs from the
  other matches (empty string if there is only one match).
- Write a short "summary" (1-2 sentences) naming the closest word.

Respond with JSON only, in exactly this shape:
{
  "no_good_match": false,
  "summary": "...",
  "matches": [
    {"id": 3, "confidence": "high", "reason": "...", "difference": "..."}
  ]
}"""


def format_candidates(candidates: list[dict]) -> str:
    lines = []
    for i, c in enumerate(candidates):
        line = f"{i}. [{c['pos']}] {', '.join(c['lemmas'])}: {c['definition']}"
        if c["examples"]:
            line += f" (e.g. {c['examples'][0]})"
        lines.append(line)
    return "\n".join(lines)


# ---------- API access ----------
def _is_daily_quota(e: errors.APIError) -> bool:
    return e.code == 429 and "PerDay" in str(e)


def generate_with_retry(prompt: str, config: types.GenerateContentConfig):
    """Try each model in order. Retry temporary errors; skip models with no daily quota."""
    last_error = None
    daily_quota_hits = 0

    for model in MODELS:
        if time.time() < _exhausted_until.get(model, 0):
            daily_quota_hits += 1
            continue  # known to be out of quota, do not waste a call

        for attempt in range(RETRIES_PER_MODEL):
            try:
                return client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
            except errors.APIError as e:
                last_error = e
                if _is_daily_quota(e):
                    print(f"[{model}] daily quota exhausted, skipping this model")
                    _exhausted_until[model] = time.time() + EXHAUSTED_COOLDOWN
                    daily_quota_hits += 1
                    break
                if e.code == 429 or (e.code and e.code >= 500):
                    wait = 2 ** attempt
                    print(f"[{model}] error {e.code}, retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        else:
            print(f"[{model}] still failing, trying next model...")

    if daily_quota_hits == len(MODELS):
        raise QuotaExhausted("Daily free-tier quota exhausted for all configured models.")
    raise RuntimeError(f"All Gemini models failed: {last_error}")


def _generate_json(system_prompt: str, prompt: str) -> dict:
    """Call the LLM expecting a JSON object. Identical calls are served from the cache."""
    key = hashlib.sha256((system_prompt + prompt).encode("utf-8")).hexdigest()
    data = _cache.get(key)
    if data is not None:
        return data

    response = generate_with_retry(
        prompt,
        types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    data = json.loads(response.text)
    if not isinstance(data, dict):
        raise ValueError("Unexpected LLM output: expected a JSON object")

    _cache[key] = data
    _save_cache()
    return data


# ---------- Public functions ----------
def rewrite_query(query: str) -> dict:
    """Restate a vague or non-English description in dictionary style, to improve retrieval."""
    data = _generate_json(REWRITE_PROMPT, f"User description:\n{query}")

    def clean(items, limit: int, max_len: int) -> list[str]:
        if not isinstance(items, list):
            return []
        out = [x.strip()[:max_len] for x in items if isinstance(x, str) and x.strip()]
        return out[:limit]

    description = data.get("description_en")
    return {
        "description_en": description.strip()[:500] if isinstance(description, str) else "",
        "definitions": clean(data.get("definitions"), 3, 300),
        "guess_words": clean(data.get("guess_words"), 5, 40),
    }


def rerank_and_explain(query: str, candidates: list[dict]) -> dict:
    """Ask Gemini to pick and explain the best matches among the candidates."""
    prompt = (
        f"User description:\n{query}\n\n"
        f"Candidates:\n{format_candidates(candidates)}"
    )
    data = _generate_json(SYSTEM_PROMPT, prompt)

    # Safety net: map ids back to real candidates and drop anything invalid
    matches = []
    for m in data.get("matches", [])[:5]:
        idx = m.get("id")
        if isinstance(idx, int) and 0 <= idx < len(candidates):
            confidence = m.get("confidence", "medium")
            if confidence not in ("high", "medium", "low"):
                confidence = "medium"
            matches.append({**candidates[idx],
                            "reason": m.get("reason", ""),
                            "difference": m.get("difference", ""),
                            "confidence": confidence})

    # Low-confidence matches are only loosely related: do not present them as answers
    matches = [m for m in matches if m["confidence"] != "low"]

    # If we dropped everything, the model's summary named a weak match: do not show it
    summary = data.get("summary", "")
    if not matches and not data.get("no_good_match", False):
        summary = ""

    return {
        "no_good_match": data.get("no_good_match", False) or not matches,
        "summary": summary,
        "matches": matches,
    }