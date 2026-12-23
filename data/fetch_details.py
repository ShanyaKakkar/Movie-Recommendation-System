import os
import json
import time
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")
BASE = "https://api.tmdb.org/3"

os.makedirs("data/raw", exist_ok=True)


def get(path, params=None, retries=6):
    """Call TMDB. If the network hiccups, wait a bit and try again."""
    params = dict(params or {})
    params["api_key"] = API_KEY
    for attempt in range(retries):
        try:
            r = requests.get(f"{BASE}{path}", params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            return None
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_one(movie_id):
    path = f"data/raw/{movie_id}.json"
    if os.path.exists(path):          # already downloaded, skip
        return True
    data = get(f"/movie/{movie_id}", {"append_to_response": "credits"})
    if not data:
        return False
    credits = data.get("credits", {})
    slim = {                          # keep only what we need
        "movie_id": data["id"],
        "imdb_id": data.get("imdb_id"),
        "title": data.get("title"),
        "original_title": data.get("original_title"),
        "year": (data.get("release_date") or "")[:4],
        "genres": [g["name"] for g in data.get("genres", [])],
        "runtime": data.get("runtime"),
        "overview": data.get("overview"),
        "tagline": data.get("tagline"),
        "vote_average": data.get("vote_average"),
        "vote_count": data.get("vote_count"),
        "popularity": data.get("popularity"),
        "poster_path": data.get("poster_path"),
        "cast": [c["name"] for c in credits.get("cast", [])[:8]],
        "director": [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(slim, f, ensure_ascii=False)
    return True


ids = pd.read_csv("data/movie_ids.csv")["movie_id"].tolist()

with ThreadPoolExecutor(max_workers=6) as pool:
    results = list(tqdm(pool.map(fetch_one, ids), total=len(ids), desc="Movies"))

ok = sum(results)
print(f"\nDone. Saved: {ok}   Failed: {len(results) - ok}")