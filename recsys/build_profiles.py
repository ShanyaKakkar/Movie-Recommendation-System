import json
import time
import pandas as pd

from chatbot.llm import generate_json

OUT = "data/profiles.json"

movies = pd.read_csv("data/movies.csv")
for col in ["genres", "overview", "director", "cast"]:
    movies[col] = movies[col].fillna("")

with open(OUT, encoding="utf-8") as f:
    profiles = json.load(f)

todo = movies[~movies["movie_id"].astype(str).isin(profiles)]
print("Leftover:", len(todo))


def prompt_for(r):
    cast = ", ".join(str(r["cast"]).split(", ")[:3])
    plot = str(r["overview"]).replace("\n", " ").strip()[:350]
    return (
        "You are a Bollywood film expert. Write a THEME PROFILE for this film: one sentence "
        "of at most 30 words describing what it is really ABOUT: core story, themes, "
        "emotional tone. Do not invent details.\n\n"
        f"[{int(r['movie_id'])}] {r['title']} ({int(r['year'])}) | Director: {r['director']} "
        f"| Cast: {cast} | Genres: {r['genres']} | Plot: {plot}\n\n"
        'Return JSON only: {"profiles": [{"id": 123, "profile": "text"}]}'
    )


still_bad = []
for _, r in todo.iterrows():
    key = str(int(r["movie_id"]))
    data = generate_json(prompt_for(r))
    ok = False
    if isinstance(data, dict):
        for p in data.get("profiles", []):
            text = str(p.get("profile", "")).strip()
            if str(p.get("id")) == key and text:
                profiles[key] = text
                ok = True
    if ok:
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(profiles, f, ensure_ascii=False)
    else:
        still_bad.append(r["title"])
        print("FAILED:", r["title"], "| got:", type(data).__name__, "| plot length:", len(str(r["overview"])))
    time.sleep(1)

print("\nSaved:", len(profiles), "of", len(movies))
print("Still failing:", still_bad)