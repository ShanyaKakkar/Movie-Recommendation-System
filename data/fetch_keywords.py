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
OUT = "data/keywords.json"


def get(path, retries=6):
    for attempt in range(retries):
        try:
            r = requests.get(f"{BASE}{path}", params={"api_key": API_KEY}, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            return None
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


movies = pd.read_csv("data/movies.csv")
ids = movies["movie_id"].tolist()

store = {}
if os.path.exists(OUT):                       # resume if the script was stopped
    with open(OUT, encoding="utf-8") as f:
        store = json.load(f)

todo = [i for i in ids if str(i) not in store]
print("To download:", len(todo))


def fetch(mid):
    data = get(f"/movie/{mid}/keywords")
    if data is None:
        return mid, None
    return mid, [k["name"] for k in data.get("keywords", [])]


with ThreadPoolExecutor(max_workers=6) as pool:
    for mid, kws in tqdm(pool.map(fetch, todo), total=len(todo)):
        if kws is not None:
            store[str(mid)] = kws

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(store, f, ensure_ascii=False)

# Add a "keywords" column to movies.csv (row order stays the same,
# so the saved embeddings still line up)
movies["keywords"] = movies["movie_id"].astype(str).map(lambda k: "|".join(store.get(k, [])))
movies.to_csv("data/movies.csv", index=False)

has = (movies["keywords"] != "").sum()
print(f"\nFilms with keywords: {has} of {len(movies)}")
for name in ["3 Idiots", "Chhichhore"]:
    row = movies[movies["title"].str.lower() == name.lower()]
    if len(row):
        print(f"\n{name}:", row.iloc[0]["keywords"].replace("|", ", "))
    else:
        print(f"\n{name}: not in your data")