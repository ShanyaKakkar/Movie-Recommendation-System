import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=60000),  # 60 seconds
)

# 1. List the flash models your key can use
print("Flash models available:")
try:
    for m in client.models.list():
        if "flash" in m.name:
            print(" -", m.name)
except Exception as e:
    print("LIST FAILED:", type(e).__name__, str(e)[:200])

# 2. Try a short generation with the model from .env
print("\nUsing model:", os.getenv("GEMINI_MODEL"))
try:
    out = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),
        contents="Ek line mein Hinglish mein hello bolo",
    )
    print("Gemini:", out.text)
except Exception as e:
    print("GEMINI FAILED:", type(e).__name__, str(e)[:300])