import pandas as pd


def load_movies(path="data/movies.csv"):
    df = pd.read_csv(path)
    for col in ["genres", "cast", "director", "tagline"]:
        df[col] = df[col].fillna("")
    return df


def add_popularity_score(movies, min_votes_pct=0.75):
    """IMDb-style weighted rating.
    A film with few votes is pulled toward the average rating,
    so 14 votes at 8.7 cannot beat 4000 votes at 8.5."""
    df = movies.copy()
    C = df["vote_average"].mean()                    # average rating of all films
    m = df["vote_count"].quantile(min_votes_pct)     # "enough votes" threshold
    v = df["vote_count"]
    R = df["vote_average"]
    df["pop_score"] = (v / (v + m)) * R + (m / (v + m)) * C
    return df


def top_movies(movies, n=10, genre=None, year_from=None, year_to=None,
               actor=None, director=None):
    df = add_popularity_score(movies)                # score on ALL films first
    if genre:
        df = df[df["genres"].str.contains(genre, case=False, na=False)]
    if actor:
        df = df[df["cast"].str.contains(actor, case=False, na=False)]
    if director:
        df = df[df["director"].str.contains(director, case=False, na=False)]
    if year_from:
        df = df[df["year"] >= year_from]
    if year_to:
        df = df[df["year"] <= year_to]
    return df.sort_values("pop_score", ascending=False).head(n)


def latest_movies(movies, n=10, years=2, genre=None):
    """Newest films in our data (last `years` years), best-scored first."""
    year_from = int(movies["year"].max()) - years + 1
    return top_movies(movies, n=n, genre=genre, year_from=year_from)


if __name__ == "__main__":
    movies = load_movies()
    cols = ["title", "year", "genres", "vote_average", "vote_count", "pop_score"]

    print("TOP 10 OVERALL")
    print(top_movies(movies)[cols].to_string(index=False))

    print("\nTOP 5 COMEDY")
    print(top_movies(movies, n=5, genre="Comedy")[cols].to_string(index=False))

    print("\nTOP 5 FROM THE 1990s")
    print(top_movies(movies, n=5, year_from=1990, year_to=1999)[cols].to_string(index=False))

    print("\nTOP 5 WITH SHAH RUKH KHAN")
    print(top_movies(movies, n=5, actor="Shah Rukh Khan")[cols].to_string(index=False))

    print("\nLATEST (last 2 years)")
    print(latest_movies(movies, n=5)[cols].to_string(index=False))