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
            http_options=types.HttpOptions(timeout=18000),   # 18 seconds
        )
    return _client


def generate(prompt, json_mode=False, retries=0):
    """Send a prompt to Gemini and return the text, or None if everything failed.
    This is the ONLY function the rest of the app uses, so the LLM can be
    swapped (for example to Ollama) by changing just this file."""
    client = _get_client()
    if client is None:
        print("[llm] GEMINI_API_KEY is not set; skipping LLM call.")
        return None
    config = _types.GenerateContentConfig(
        temperature=0 if json_mode else 0.7,
        response_mime_type="application/json" if json_mode else None,
    )
    for model in MODELS:
        for attempt in range(retries + 1):
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                return resp.text
            except Exception as e:
                msg = str(e).replace("\n", " ")[:300]
                print(f"[llm] {model} attempt {attempt + 1} failed: {type(e).__name__}: {msg}")
                if attempt < retries:
                    time.sleep(1.0 * (attempt + 1))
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