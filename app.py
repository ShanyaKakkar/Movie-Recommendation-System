import math
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chatbot.router import _clean_str, _poster_url, _safe_float, _safe_int, route_and_recommend
from recsys.content import ContentRecommender
from recsys.popularity import add_popularity_score, latest_movies, top_movies

load_dotenv()

_state: dict[str, Any] = {}


def _serialize_card(row) -> dict[str, Any]:
    return {
        "movie_id": _safe_int(row.get("movie_id")),
        "title": _clean_str(row.get("title")),
        "year": _safe_int(row.get("year")),
        "genres": _clean_str(row.get("genres")),
        "overview": _clean_str(row.get("overview")),
        "tagline": _clean_str(row.get("tagline")),
        "cast": _clean_str(row.get("cast")),
        "director": _clean_str(row.get("director")),
        "runtime": _safe_int(row.get("runtime")),
        "vote_average": round(_safe_float(row.get("vote_average")) or 0.0, 1),
        "vote_count": _safe_int(row.get("vote_count")) or 0,
        "poster_url": _poster_url(row.get("poster_path")),
        "reason": _clean_str(row.get("reason")),
    }


def _with_posters(df: pd.DataFrame) -> pd.DataFrame:
    if "poster_path" not in df.columns:
        return df
    mask = df["poster_path"].notna() & (df["poster_path"].astype(str).str.strip() != "") & (df["poster_path"].astype(str).str.lower() != "nan")
    return df[mask]


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[app] Loading ContentRecommender...")
    rec = ContentRecommender(theme_weight=0.3)
    _state["rec"] = rec
    _state["scored"] = add_popularity_score(_with_posters(rec.movies))
    print(f"[app] Loaded {len(rec.movies)} movies ({len(_state['scored'])} with posters).")
    yield
    _state.clear()


app = FastAPI(title="Filmy — Bollywood Streaming & Discovery", lifespan=lifespan)


class RecommendRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/api/health")
def health():
    rec = _state.get("rec")
    return {"status": "ok", "movies": len(rec.movies) if rec is not None else 0}


@app.get("/api/home")
def home():
    scored = _state["scored"]
    rec = _state["rec"]
    poster_movies = _with_posters(rec.movies)

    # Pick 5 iconic Bollywood spotlight movies with strong posters & ratings
    hero_df = scored[scored["year"] >= 1995].sort_values("pop_score", ascending=False).head(5)
    featured = [_serialize_card(r) for _, r in hero_df.iterrows()]

    def row_items(df: pd.DataFrame, limit: int = 16):
        return [_serialize_card(r) for _, r in df.head(limit).iterrows()]

    categories = [
        {
            "id": "trending",
            "title": "Trending & Most Loved",
            "subtitle": "All-time fan favourites across Bollywood",
            "movies": row_items(scored.sort_values("pop_score", ascending=False), 18),
        },
        {
            "id": "latest",
            "title": "Latest Releases",
            "subtitle": "Fresh Hindi cinema from the newest years",
            "movies": row_items(latest_movies(poster_movies, n=18, years=2), 18),
        },
        {
            "id": "comedy",
            "title": "Feel-Good Comedy",
            "subtitle": "Laugh-out-loud entertainers for movie night",
            "movies": row_items(top_movies(poster_movies, n=18, genre="Comedy"), 18),
        },
        {
            "id": "romance",
            "title": "Timeless Romance",
            "subtitle": "Iconic love stories, music & heart-melting moments",
            "movies": row_items(top_movies(poster_movies, n=18, genre="Romance"), 18),
        },
        {
            "id": "family",
            "title": "Family & Drama",
            "subtitle": "Emotional, heartwarming stories to watch together",
            "movies": row_items(top_movies(poster_movies, n=18, genre="Family"), 18),
        },
        {
            "id": "thriller",
            "title": "Gripping Thrillers",
            "subtitle": "Twists, suspense & edge-of-your-seat stories",
            "movies": row_items(top_movies(poster_movies, n=18, genre="Thriller"), 18),
        },
        {
            "id": "action",
            "title": "High-Octane Action",
            "subtitle": "Blockbuster thrills & adrenaline hits",
            "movies": row_items(top_movies(poster_movies, n=18, genre="Action"), 18),
        },
        {
            "id": "90s",
            "title": "Golden 90s Nostalgia",
            "subtitle": "Classics that defined a whole generation",
            "movies": row_items(top_movies(poster_movies, n=18, year_from=1990, year_to=1999), 18),
        },
        {
            "id": "2000s",
            "title": "Iconic 2000s Hits",
            "subtitle": "Unforgettable soundtracks & comfort rewatches",
            "movies": row_items(top_movies(poster_movies, n=18, year_from=2000, year_to=2009), 18),
        },
        {
            "id": "crime",
            "title": "Crime & Mystery",
            "subtitle": "Whodunits, gritty dramas & sharp detective tales",
            "movies": row_items(top_movies(poster_movies, n=18, genre="Crime"), 18),
        },
    ]

    # Collect clean sorted genre pills present in catalog
    genres_set = set()
    for g_str in poster_movies["genres"].dropna().astype(str):
        for g in g_str.split(","):
            name = g.strip()
            if name:
                genres_set.add(name)

    return {
        "featured": featured,
        "categories": [c for c in categories if len(c["movies"]) > 0],
        "genres": sorted(genres_set),
        "total_movies": len(poster_movies),
    }


@app.get("/api/browse")
def browse(
    genre: str | None = Query(default=None),
    decade: int | None = Query(default=None),
    q: str | None = Query(default=None),
    sort: str = Query(default="popular"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=18, ge=1, le=48),
):
    df = _state["scored"].copy()
    if genre and genre.strip().lower() != "all":
        df = df[df["genres"].str.contains(genre.strip(), case=False, na=False)]
    if decade:
        df = df[(df["year"] >= decade) & (df["year"] <= decade + 9)]
    if q and q.strip():
        needle = q.strip().lower()
        mask = (
            df["title"].str.lower().str.contains(needle, regex=False, na=False)
            | df["cast"].str.lower().str.contains(needle, regex=False, na=False)
            | df["director"].str.lower().str.contains(needle, regex=False, na=False)
            | df["genres"].str.lower().str.contains(needle, regex=False, na=False)
        )
        df = df[mask]

    if sort == "latest":
        df = df.sort_values(["year", "pop_score"], ascending=[False, False])
    elif sort == "rating":
        df = df.sort_values(["pop_score", "vote_count"], ascending=[False, False])
    else:
        df = df.sort_values(["pop_score", "vote_count"], ascending=[False, False])

    total = len(df)
    total_pages = max(1, math.ceil(total / page_size))
    safe_page = min(page, total_pages)
    start = (safe_page - 1) * page_size
    page_df = df.iloc[start : start + page_size]

    return {
        "movies": [_serialize_card(r) for _, r in page_df.iterrows()],
        "total": total,
        "page": safe_page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@app.get("/api/movie/{movie_id}")
def movie_detail(movie_id: int):
    rec = _state["rec"]
    hits = rec.movies[rec.movies["movie_id"] == movie_id]
    if len(hits) == 0:
        raise HTTPException(status_code=404, detail="Movie not found")
    row = hits.iloc[0]
    title = _clean_str(row.get("title"))
    sim_df = rec.similar_to(title, n=16, mode="plot")
    sim_df = _with_posters(sim_df) if sim_df is not None else pd.DataFrame()
    return {
        "movie": _serialize_card(row),
        "similar": [_serialize_card(r) for _, r in sim_df.head(12).iterrows()],
    }


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    rec = _state["rec"]
    return route_and_recommend(rec, req.message, req.history, n=24)


app.mount("/", StaticFiles(directory="public", html=True), name="public")
