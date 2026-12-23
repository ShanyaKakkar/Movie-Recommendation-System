import os
import requests
from dotenv import load_dotenv
from google import genai

load_dotenv()

# 1. Test TMDB
try:
    r = requests.get(
        "https://api.themoviedb.org/3/discover/movie",
        params={
            "api_key": os.getenv("TMDB_API_KEY"),
            "with_original_language": "hi",
            "sort_by": "popularity.desc",
        },
        timeout=20,
    )
    print("TMDB status:", r.status_code)
    for m in r.json().get("results", [])[:3]:
        print(" -", m["title"], m["release_date"])
except Exception as e:
    print("TMDB FAILED:", type(e).__name__)

# 2. Test Gemini
try:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    out = client.interactions.create(
        model=os.getenv("GEMINI_MODEL"),
        input="Ek line mein Hinglish mein hello bolo",
    )
    print("Gemini:", out.output_text)
except Exception as e:
    print("GEMINI FAILED:", type(e).__name__, str(e)[:200])