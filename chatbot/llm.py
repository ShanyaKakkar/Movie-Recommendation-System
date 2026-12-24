import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Try the main model first, then the backup if Gemini is busy
MODELS = [
    os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
    "gemini-3.5-flash-lite",
]

_cooldown_until = {}   # model -> unix timestamp until which we skip it after 503/429/timeout


def generate(prompt, json_mode=False, retries=0):
    """Lightweight Gemini REST API caller using requests (no heavy SDK, hard socket timeout).
    Returns text on success, or None if everything failed so the app falls back to pure NLP."""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        print("[llm] GEMINI_API_KEY is not set; skipping LLM call.")
        return None

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0 if json_mode else 0.7,
        },
    }
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    now = time.time()
    for model in MODELS:
        if not model or _cooldown_until.get(model, 0) > now:
            continue
        url = f"{GEMINI_API_BASE}/{model}:generateContent"
        for attempt in range(retries + 1):
            try:
                resp = requests.post(
                    url,
                    params={"key": api_key},
                    json=payload,
                    timeout=(4, 12),   # hard 4s connect / 12s read timeout
                )
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if candidates:
                        parts = (candidates[0].get("content") or {}).get("parts") or []
                        text = "".join(str(p.get("text", "")) for p in parts).strip()
                        if text:
                            return text
                    print(f"[llm] {model} returned empty candidates.")
                    break
                msg = resp.text.replace("\n", " ")[:240]
                print(f"[llm] {model} HTTP {resp.status_code}: {msg}")
                if resp.status_code in (429, 500, 502, 503, 504):
                    _cooldown_until[model] = time.time() + 60
                    break
                if resp.status_code in (400, 403, 404):
                    _cooldown_until[model] = time.time() + 300
                    break
            except Exception as e:
                msg = str(e).replace("\n", " ")[:240]
                print(f"[llm] {model} attempt {attempt + 1} failed: {type(e).__name__}: {msg}")
                _cooldown_until[model] = time.time() + 45
                break
    return None


def generate_json(prompt):
    """Like generate(), but returns a Python dict (or None if it fails)."""
    text = generate(prompt, json_mode=True)
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Handle rare markdown-fenced JSON responses cleanly
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").lstrip("json").strip()
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                return None
        return None


if __name__ == "__main__":
    print("TEXT:", generate("Ek line mein Hinglish mein hello bolo"))
    print("JSON:", generate_json(
        'Return JSON with keys "genre" and "mood" for this request: "koi sad romantic film batao"'
    ))
