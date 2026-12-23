import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")
BASE = "https://api.tmdb.org/3"   # the address that works reliably for you

session = requests.Session()


def get(path, params=None, retries=6):
    """Call TMDB. If the network hiccups, wait a bit and try again."""
    params = dict(params or {})
    params["api_key"] = API_KEY
    for attempt in range(retries):
        try:
            r = session.get(f"{BASE}{path}", params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)      # wait 1s, 2s, 4s...
                continue
            print("HTTP", r.status_code, path)
            return None
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


rows = []
for year in tqdm(range(1950, 2027), desc="Years"):
    page = 1
    while True:
        data = get("/discover/movie", {
            "with_original_language": "hi",
            "primary_release_date.gte": f"{year}-01-01",
            "primary_release_date.lte": f"{year}-12-31",
            "vote_count.gte": 1,          # include indie & brand-new 2026 releases
            "include_adult": "false",
            "sort_by": "popularity.desc",
            "page": page,
        })
        if not data:
            break
        for m in data["results"]:
            rows.append({
                "movie_id": m["id"],
                "title": m["title"],
                "year": year,
                "vote_count": m["vote_count"],
            })
        if page >= data["total_pages"]:
            break
        page += 1

df = pd.DataFrame(rows).drop_duplicates("movie_id")
df.to_csv("data/movie_ids.csv", index=False)

print("\nTotal movies collected:", len(df))
print(df.head())
print("\nMovies per decade:")
print(df.groupby(df.year // 10 * 10).size())