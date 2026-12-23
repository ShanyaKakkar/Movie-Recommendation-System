import os
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

movies = pd.read_csv("data/movies.csv")
for col in ["genres", "tagline", "overview", "keywords"]:
    if col not in movies.columns:
        movies[col] = ""
    movies[col] = movies[col].fillna("")

profiles = {}
if os.path.exists("data/profiles.json"):
    with open("data/profiles.json", encoding="utf-8") as f:
        profiles = json.load(f)
movies["profile"] = movies["movie_id"].astype(str).map(profiles).fillna("")
print("Films with an LLM profile:", (movies["profile"] != "").sum(), "of", len(movies))

themes = movies["keywords"].apply(lambda s: ", ".join(s.split("|")[:20]) if s else "")

# Profile and themes come BEFORE the overview so they are never cut off.
texts = (
    "Profile: " + movies["profile"] + ". "
    + "Genres: " + movies["genres"] + ". "
    + "Themes: " + themes + ". "
    + movies["tagline"] + " "
    + movies["overview"]
).tolist()

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
model.max_seq_length = 256

emb = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
np.save("data/embeddings.npy", emb)
print("Saved embeddings:", emb.shape)