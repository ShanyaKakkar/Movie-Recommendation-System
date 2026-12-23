import glob
import json
import pandas as pd

# 1. Load every downloaded movie file
files = glob.glob("data/raw/*.json")
print("Raw files found:", len(files))

rows = []
for path in files:
    with open(path, encoding="utf-8") as f:
        rows.append(json.load(f))

df = pd.DataFrame(rows)
df = df.drop_duplicates("movie_id")
print("Movies loaded:", len(df))

# 2. Year must be a valid number
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df = df.dropna(subset=["year"])
df["year"] = df["year"].astype(int)

# 3. Overview is our main text, so drop missing or very short ones
df["overview"] = df["overview"].fillna("").str.strip()
before = len(df)
df = df[df["overview"].str.len() >= 30]
print("Dropped (missing/short overview):", before - len(df))

# 4. Runtime: 0 means unknown; drop very short films (under 40 min)
df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
df.loc[df["runtime"] == 0, "runtime"] = float("nan")
before = len(df)
df = df[df["runtime"].isna() | (df["runtime"] >= 40)]
print("Dropped (shorts):", before - len(df))

# 5. Turn lists into readable text
df["genres"] = df["genres"].apply(lambda x: ", ".join(x))
df["cast"] = df["cast"].apply(lambda x: ", ".join(x))
df["director"] = df["director"].apply(lambda x: ", ".join(x))

# 6. One combined text per movie, used later for embeddings
df["text"] = (
    df["title"] + " (" + df["year"].astype(str) + "). "
    + "Genres: " + df["genres"] + ". "
    + "Director: " + df["director"] + ". "
    + "Cast: " + df["cast"] + ". "
    + df["overview"]
)

# 7. Keep final columns and save
cols = ["movie_id", "imdb_id", "title", "year", "genres", "cast", "director",
        "runtime", "overview", "tagline", "vote_average", "vote_count",
        "popularity", "poster_path", "text"]
df = df[cols].sort_values("vote_count", ascending=False).reset_index(drop=True)
df.to_csv("data/movies.csv", index=False)

# 8. Quick report
print("\nFINAL movies saved:", len(df))
print("Missing posters:", df["poster_path"].isna().sum())
print("Missing director:", (df["director"] == "").sum())
print("\nTop 10 by votes:")
print(df[["title", "year", "vote_average", "vote_count"]].head(10).to_string())
print("\nMovies per decade:")
print(df.groupby(df.year // 10 * 10).size())