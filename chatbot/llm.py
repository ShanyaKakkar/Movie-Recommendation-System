import os
import json
import time
from dotenv import load_dotenv

load_dotenv()

# Try the main model first, then the backup if Gemini is busy
MODELS = [
    os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
    "gemini-3.5-flash-lite",
]

_client = None
_types = None
_cooldown_until = {}   # model -> unix timestamp until which we skip it after 503/429


def _get_client():
    global _client, _types
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    if _client is None:
        from google import genai
        from google.genai import types

        _types = types
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=12000),   # 12s (>= Gemini 10s minimum)
        )
    return _client


def generate(prompt, json_mode=False, retries=0):
    """Send a prompt to Gemini and return the text, or None if everything failed.
    Uses a short circuit-breaker cooldown so 503/429 spikes fail fast (< 0.1s)
    instead of stalling web requests."""
    client = _get_client()
    if client is None:
        print("[llm] GEMINI_API_KEY is not set; skipping LLM call.")
        return None
    config = _types.GenerateContentConfig(
        temperature=0 if json_mode else 0.7,
        response_mime_type="application/json" if json_mode else None,
    )
    now = time.time()
    for model in MODELS:
        if _cooldown_until.get(model, 0) > now:
            continue
        for attempt in range(retries + 1):
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                return resp.text
            except Exception as e:
                msg = str(e).replace("\n", " ")[:300]
                print(f"[llm] {model} attempt {attempt + 1} failed: {type(e).__name__}: {msg}")
                if any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                    _cooldown_until[model] = time.time() + 60
                    break
                if attempt < retries:
                    time.sleep(0.5)
    return None


def generate_json(prompt):
    """Like generate(), but returns a Python dict (or None if it fails)."""
    text = generate(prompt, json_mode=True)
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":
    print("TEXT:", generate("Ek line mein Hinglish mein hello bolo"))
    print("JSON:", generate_json(
        'Return JSON with keys "genre" and "mood" for this request: "koi sad romantic film batao"'
    ))