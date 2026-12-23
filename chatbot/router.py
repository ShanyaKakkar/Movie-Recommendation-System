import math
import re
import time

import pandas as pd

from chatbot.llm import generate_json
from recsys.popularity import latest_movies, top_movies
from recsys.rerank import search_with_llm, similar_with_llm

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

HINGLISH_MARKERS = {
    "mujhe", "batao", "koi", "jaisi", "jaisa", "acchi", "achhi", "yaar",
    "dikhao", "dekhni", "dekhna", "chahiye", "bhai", "kuch", "aur", "wali",
    "wala", "film", "bhi", "nahi", "karo", "sunao", "hai", "hain", "mei",
    "mein", "type", "types", "ke", "ki", "ka", "hum", "shaadi", "shadi",
}

GENRE_ALIASES = {
    "comedy": "Comedy",
    "funny": "Comedy",
    "romance": "Romance",
    "romantic": "Romance",
    "love": "Romance",
    "thriller": "Thriller",
    "suspense": "Thriller",
    "action": "Action",
    "drama": "Drama",
    "emotional": "Drama",
    "sad": "Drama",
    "horror": "Horror",
    "scary": "Horror",
    "crime": "Crime",
    "mystery": "Mystery",
    "adventure": "Adventure",
    "family": "Family",
    "music": "Music",
    "musical": "Music",
    "history": "History",
    "historical": "History",
    "war": "War",
    "fantasy": "Fantasy",
    "sci-fi": "Science Fiction",
    "science fiction": "Science Fiction",
    "documentary": "Documentary",
    "animation": "Animation",
}

# Minimal offline fallback seeds ONLY used when Gemini is unreachable (503/timeout).
# Strictly accurate — no love-marriage films in arranged marriage!
TROPE_SEEDS = [
    (
        re.compile(r"\barrang\w*\s+marr\w*\b", re.IGNORECASE),
        [
            "Vivah",
            "Hum Saath Saath Hain",
            "Hum Aapke Hain Koun..!",
            "Shaadi Mein Zaroor Aana",
            "Dum Laga Ke Haisha",
            "Tanu Weds Manu",
            "Rab Ne Bana Di Jodi",
            "Namastey London",
            "Sooryavansham",
            "Dhadkan",
            "Ginny Weds Sunny",
            "Hum Dil De Chuke Sanam",
        ],
        "Genuine arranged-marriage & family matchmaking story.",
    ),
    (
        re.compile(r"\b(?:mountain|mountains|pahad|pahadi|himalay\w*|hill station|snowy|manali|ladakh|shimla|ooty|darjeeling|kashmir)\b", re.IGNORECASE),
        [
            "Highway",
            "Yeh Jawaani Hai Deewani",
            "Kedarnath",
            "Manjhi: The Mountain Man",
            "Jab We Met",
            "Krrish",
            "3 Idiots",
            "Golmaal Again",
            "Barfi!",
            "Lakshya",
            "Rockstar",
            "Shikara",
        ],
        "Set or memorably filmed amidst mountains & scenic hill stations.",
    ),
]

SIMILAR_PATTERNS = [
    re.compile(r"^(?:movies?|films?)\s+like\s+(.+)$", re.IGNORECASE),
    re.compile(r"^similar\s+to\s+(.+)$", re.IGNORECASE),
    re.compile(r"^more\s+like\s+(.+)$", re.IGNORECASE),
    re.compile(r"^(.+?)\s+jais[ie]\s+(?:movies?|films?)$", re.IGNORECASE),
    re.compile(r"^(?:movies?|films?)\s+similar\s+to\s+(.+)$", re.IGNORECASE),
]

DECADE_PATTERN = re.compile(r"\b(19[5-9]0|20[0-2]0)s?\b|\b([5-9]0)s\b", re.IGNORECASE)
YEAR_RANGE_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\s*(?:to|-|–)\s*(19\d{2}|20\d{2})\b")
AFTER_YEAR_PATTERN = re.compile(r"\b(?:after|since|from)\s+(19\d{2}|20\d{2})\b", re.IGNORECASE)


def _is_nan(value):
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _fix_mojibake(text):
    if "â" not in text and "Ã" not in text:
        return text
    cleaned = text
    for bad, good in (
        ("â€¦", "…"),
        ("â€™", "’"),
        ("â€˜", "‘"),
        ("â€œ", "“"),
        ("â€\x9d", "”"),
        ("â€”", "—"),
        ("â€“", "–"),
        ("â€¢", "•"),
        ("Â", ""),
    ):
        cleaned = cleaned.replace(bad, good)
    if "â" in cleaned or "Ã" in cleaned:
        try:
            return cleaned.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return cleaned
    return cleaned


def _clean_str(value, max_len=None):
    if _is_nan(value):
        return ""
    text = _fix_mojibake(str(value).strip())
    if text.lower() == "nan":
        return ""
    return text[:max_len] if max_len else text


def _safe_int(value):
    if _is_nan(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _safe_float(value):
    if _is_nan(value):
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _poster_url(poster_path):
    p = _clean_str(poster_path)
    if not p:
        return ""
    if p.startswith("http://") or p.startswith("https://"):
        return p
    if not p.startswith("/"):
        p = "/" + p
    return f"{TMDB_IMAGE_BASE}{p}"


def _detect_style(message):
    tokens = set(re.findall(r"[a-z]+", (message or "").lower()))
    return "hinglish" if len(tokens & HINGLISH_MARKERS) >= 2 else "english"


def _strip_title(raw):
    cleaned = raw.strip().strip("\"'?.!,")
    cleaned = re.sub(r"\s+(?:please|pls|plz|movie|film)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _extract_direct_similar(message):
    text = (message or "").strip()
    for pat in SIMILAR_PATTERNS:
        m = pat.match(text)
        if m:
            candidate = _strip_title(m.group(1))
            if candidate and len(candidate) <= 80:
                return candidate
    return None


def _trope_fallback_seeds(message):
    for pat, seeds, reason in TROPE_SEEDS:
        if pat.search(message or ""):
            return list(seeds), reason
    return [], ""


def _format_movies(df, default_reason_fn=None):
    items = []
    if df is None or len(df) == 0:
        return items
    for _, row in df.iterrows():
        title = _clean_str(row.get("title"))
        if not title:
            continue
        reason = _clean_str(row.get("reason"))
        if not reason and default_reason_fn is not None:
            reason = default_reason_fn(row)
        items.append({
            "movie_id": _safe_int(row.get("movie_id")),
            "title": title,
            "year": _safe_int(row.get("year")),
            "genres": _clean_str(row.get("genres")),
            "overview": _clean_str(row.get("overview")),
            "poster_url": _poster_url(row.get("poster_path")),
            "reason": reason,
        })
    return items


def _rating_reason(row):
    rating = _safe_float(row.get("vote_average"))
    votes = _safe_int(row.get("vote_count")) or 0
    if rating and votes > 0:
        return f"Rated {rating:.1f}/10 across {votes:,} votes."
    year = _safe_int(row.get("year"))
    if year:
        return f"Standout pick from {year}."
    return "Popular pick from our Bollywood catalogue."


def _search_reason(row):
    profile = _clean_str(row.get("profile"))
    if profile:
        return profile[:110].rsplit(" ", 1)[0] + ("…" if len(profile) > 110 else "")
    return "Matches the mood and themes you asked for."


def _resolve_suggested(rec, suggested, genre=None, year_from=None, year_to=None):
    """Map LLM-suggested Bollywood titles strictly to verified rows in movies.csv."""
    matched_indices = []
    reasons = {}
    seen = set()

    for item in suggested or []:
        if isinstance(item, dict):
            raw_title = _clean_str(item.get("title"))
            raw_reason = _clean_str(item.get("reason"), 180)
        else:
            raw_title = _clean_str(item)
            raw_reason = ""
        if not raw_title:
            continue

        idx = rec.find_movie(raw_title, strict=True)
        if idx is None or idx in seen:
            continue

        row = rec.movies.loc[idx]
        if year_from and (_safe_int(row.get("year")) or 0) < year_from:
            continue
        if year_to and (_safe_int(row.get("year")) or 9999) > year_to:
            continue
        if genre and genre.lower() not in _clean_str(row.get("genres")).lower():
            continue

        matched_indices.append(int(idx))
        seen.add(int(idx))
        if raw_reason:
            reasons[int(idx)] = raw_reason

    return matched_indices, reasons


def _rule_parse(message):
    lower = (message or "").lower()
    style = _detect_style(message)
    intent = "search"
    genre = None
    year_from = None
    year_to = None
    latest_first = False

    direct_title = _extract_direct_similar(message)
    if direct_title:
        return {
            "intent": "similar",
            "title": direct_title,
            "query": None,
            "query_kind": "story",
            "core_definition": "",
            "must_exclude": "",
            "story_keywords": [],
            "genre": None,
            "year_from": None,
            "year_to": None,
            "actor": None,
            "director": None,
            "latest_first": False,
            "style": style,
            "reply": "",
            "suggested": [],
            "_from_llm": False,
        }

    for alias, canonical in GENRE_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lower):
            genre = canonical
            break

    yr_range = YEAR_RANGE_PATTERN.search(lower)
    if yr_range:
        year_from, year_to = int(yr_range.group(1)), int(yr_range.group(2))
    else:
        dec = DECADE_PATTERN.search(lower)
        if dec:
            base = int(dec.group(1)) if dec.group(1) else 1900 + int(dec.group(2))
            year_from, year_to = base, base + 9
        else:
            after = AFTER_YEAR_PATTERN.search(lower)
            if after:
                year_from = int(after.group(1))

    if re.search(r"\b(latest|newest|recent|new releases?|202[56])\b", lower):
        intent = "latest"
        latest_first = True
    elif re.search(r"\b(top|best|highest rated|greatest|must watch|classic)\b", lower):
        intent = "top"

    seeds, _ = _trope_fallback_seeds(message)
    is_setting = bool(re.search(r"\b(mountain|mountains|pahad|hill station|snowy|beach|goa|train|desert|village|rain|monsoon)\b", lower))
    return {
        "intent": intent,
        "title": None,
        "query": message.strip(),
        "query_kind": "setting" if is_setting else "story",
        "core_definition": "",
        "must_exclude": "",
        "story_keywords": [],
        "genre": genre,
        "year_from": year_from,
        "year_to": year_to,
        "actor": None,
        "director": None,
        "latest_first": latest_first,
        "style": style,
        "reply": "",
        "suggested": [{"title": t, "reason": ""} for t in seeds],
        "_from_llm": False,
    }


def _understand_query(message, history):
    """Stage 1: Like a human film expert, truly understand what the user means,
    extract story/setting keywords, define inclusions & exclusions, and brainstorm
    real Bollywood titles that genuinely qualify."""
    direct_title = _extract_direct_similar(message)
    if direct_title:
        return {
            "intent": "similar",
            "title": direct_title,
            "query": None,
            "query_kind": "story",
            "core_definition": "",
            "must_exclude": "",
            "story_keywords": [],
            "genre": None,
            "year_from": None,
            "year_to": None,
            "actor": None,
            "director": None,
            "latest_first": False,
            "style": _detect_style(message),
            "reply": "",
            "suggested": [],
            "_fast_path": True,
            "_from_llm": False,
        }

    recent = []
    for item in (history or [])[-6:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role", "user")
        content = _clean_str(item.get("content"), 300)
        if content:
            recent.append(f"{role}: {content}")
    history_block = "\n".join(recent) if recent else "(none)"

    prompt = (
        "You are Filmy, a Bollywood film scholar who thinks like a HUMAN before recommending movies.\n"
        "Carefully understand the TRUE story meaning (or setting/location meaning) of the user's request.\n\n"
        f"Recent conversation:\n{history_block}\n\n"
        f"User message: {message}\n\n"
        "Step 1 — Classify intent:\n"
        '- "similar": wants movies like a specific named film (put exact title in "title")\n'
        '- "top": wants top/best/highest-rated films (with optional genre, year, actor, director)\n'
        '- "latest": wants recent/newest releases (optional genre)\n'
        '- "search": wants films by mood, story trope, theme, relationship dynamic, or setting/location\n\n'
        "Step 2 — Think through the TRUE definition & extract keywords yourself:\n"
        '- "query_kind": "setting" if the user asks for a place/backdrop/visual setting '
        '(e.g. mountains, hill stations, beaches, Goa, trains, rain, village, desert — where films '
        'memorably shot/set there count even if their genre is comedy or superhero), else "story".\n'
        '- "core_definition": one precise sentence defining what ACTUALLY qualifies '
        '(distinguish nuances! e.g. arranged marriage = parents/families fix or introduce the match, '
        'NOT two people who independently fell in love first; school = K-12 schools/teachers/classrooms/boarding schools, '
        'NOT college/university campus stories).\n'
        '- "must_exclude": one precise sentence listing deceptive false positives to reject.\n'
        '- "story_keywords": 8 to 14 English keywords/phrases extracted by understanding the story or '
        'setting (including specific Indian locations/tropes like hill station names if setting-based).\n'
        '- "query": a rich, accurate English semantic search description.\n'
        '- "candidate_titles": up to 22 real, well-known Hindi/Bollywood movie titles from across '
        'decades (1970s–2020s) that GENUINELY satisfy "core_definition" and NEVER violate "must_exclude".\n'
        "  (Be brutally honest about each film's actual plot! Never guess a love-marriage film as arranged marriage.)\n\n"
        "Use TMDB English genre names when explicitly asked (Action, Adventure, Animation, Comedy, "
        "Crime, Documentary, Drama, Family, Fantasy, History, Horror, Music, Mystery, Romance, "
        "Science Fiction, Thriller, War).\n"
        'Set "style" to "hinglish" if the user writes in Hinglish, else "english".\n'
        'Write "reply" as one warm, concise intro sentence in that style (max 20 words). Do NOT mention a number in "reply".\n\n'
        "Return JSON only:\n"
        "{\n"
        '  "intent": "search",\n'
        '  "title": null,\n'
        '  "query_kind": "story",\n'
        '  "core_definition": "...",\n'
        '  "must_exclude": "...",\n'
        '  "story_keywords": ["keyword1", "keyword2"],\n'
        '  "query": "english semantic query",\n'
        '  "genre": null,\n'
        '  "year_from": null,\n'
        '  "year_to": null,\n'
        '  "actor": null,\n'
        '  "director": null,\n'
        '  "latest_first": false,\n'
        '  "style": "english",\n'
        '  "reply": "...",\n'
        '  "candidate_titles": ["Movie 1", "Movie 2"]\n'
        "}"
    )

    parsed = generate_json(prompt)
    if not isinstance(parsed, dict):
        return _rule_parse(message)

    intent = str(parsed.get("intent", "search")).lower().strip()
    if intent not in {"similar", "search", "top", "latest"}:
        intent = "search"

    query_kind = str(parsed.get("query_kind", "story")).lower().strip()
    if query_kind not in {"story", "setting"}:
        query_kind = "story"

    style = str(parsed.get("style", _detect_style(message))).lower().strip()
    if style not in {"english", "hinglish"}:
        style = _detect_style(message)

    story_keywords = parsed.get("story_keywords")
    if not isinstance(story_keywords, list):
        story_keywords = []

    raw_candidates = parsed.get("candidate_titles")
    if not isinstance(raw_candidates, list):
        raw_candidates = []

    return {
        "intent": intent,
        "title": _clean_str(parsed.get("title")) or None,
        "query": _clean_str(parsed.get("query")) or message.strip(),
        "query_kind": query_kind,
        "core_definition": _clean_str(parsed.get("core_definition"), 320),
        "must_exclude": _clean_str(parsed.get("must_exclude"), 320),
        "story_keywords": [_clean_str(k, 40) for k in story_keywords if _clean_str(k, 40)][:14],
        "genre": _clean_str(parsed.get("genre")) or None,
        "year_from": _safe_int(parsed.get("year_from")),
        "year_to": _safe_int(parsed.get("year_to")),
        "actor": _clean_str(parsed.get("actor")) or None,
        "director": _clean_str(parsed.get("director")) or None,
        "latest_first": bool(parsed.get("latest_first", False)),
        "style": style,
        "reply": _clean_str(parsed.get("reply"), 240),
        "suggested": [{"title": _clean_str(t), "reason": ""} for t in raw_candidates if _clean_str(t)],
        "_from_llm": True,
    }


def route_and_recommend(rec, message, history=None, n=24):
    """Route a chat message using story understanding, dynamic keyword hybrid retrieval,
    and story-based LLM verification, returning up to `n` paginated picks."""
    text = (message or "").strip()
    if not text:
        return {
            "reply": "Tell me a Bollywood movie you love or the mood you're in, and I'll pick a few for you!",
            "movies": [],
        }

    t_start = time.time()
    plan = _understand_query(text, history)
    intent = plan["intent"]
    style = plan["style"]
    reply = plan["reply"]

    # 1. Similar movies (embedding pool + Gemini reranking with automatic fallback)
    if intent == "similar" and plan["title"]:
        idx = rec.find_movie(plan["title"])
        if idx is not None:
            matched_title = _clean_str(rec.movies.loc[idx, "title"])
            sim_n = min(n, 16)
            df = similar_with_llm(rec, matched_title, n=sim_n, pool=36, style=style)
            movies = _format_movies(
                df,
                default_reason_fn=lambda row: f"Shares similar story and themes with {matched_title}.",
            )
            if not reply:
                reply = (
                    f"Agar aapko {matched_title} pasand hai, yeh films bhi zaroor try karo!"
                    if style == "hinglish"
                    else f"Since you liked {matched_title}, here are Bollywood films with a similar vibe and story:"
                )
            return {"reply": reply, "movies": movies}
        reply = (
            f"I couldn't find '{plan['title']}' in my catalogue, so here are the closest matches by story instead:"
        )
        intent = "search"

    # 2. Latest releases
    if intent == "latest":
        df = latest_movies(rec.movies, n=n, years=2, genre=plan["genre"])
        if len(df) == 0 and plan["genre"]:
            df = latest_movies(rec.movies, n=n, years=3, genre=None)
        movies = _format_movies(df, default_reason_fn=_rating_reason)
        if not reply:
            g = f" {plan['genre']}" if plan["genre"] else ""
            reply = f"Here are some of the latest{g} Bollywood picks in our catalogue:"
        return {"reply": reply, "movies": movies}

    # 3. Top / highest-rated with filters
    if intent == "top":
        df = top_movies(
            rec.movies,
            n=n,
            genre=plan["genre"],
            year_from=plan["year_from"],
            year_to=plan["year_to"],
            actor=plan["actor"],
            director=plan["director"],
        )
        if len(df) > 0:
            movies = _format_movies(df, default_reason_fn=_rating_reason)
            if not reply:
                parts = ["top"]
                if plan["genre"]:
                    parts.append(plan["genre"])
                parts.append("Bollywood films")
                if plan["actor"]:
                    parts.append(f"with {plan['actor']}")
                if plan["director"]:
                    parts.append(f"by {plan['director']}")
                if plan["year_from"] and plan["year_to"]:
                    parts.append(f"({plan['year_from']}–{plan['year_to']})")
                elif plan["year_from"]:
                    parts.append(f"from {plan['year_from']} onwards")
                reply = f"Here are some of the {' '.join(parts)}:"
            return {"reply": reply, "movies": movies}
        intent = "search"

    # 4. Story-aware hybrid search + dynamic LLM keywords + story verification
    query = plan["query"] or text
    suggested = plan.get("suggested") or []
    seed_titles_for_pool = [
        _clean_str(s.get("title") if isinstance(s, dict) else s)
        for s in suggested
        if s
    ]
    trope_seeds, trope_reason = _trope_fallback_seeds(text)
    if not seed_titles_for_pool and trope_seeds:
        seed_titles_for_pool = trope_seeds

    cands = rec.hybrid_search(
        query,
        n=55,
        year_from=plan["year_from"],
        year_to=plan["year_to"],
        genre=plan["genre"],
        latest_first=plan["latest_first"],
        seed_titles=seed_titles_for_pool,
        dynamic_keywords=plan.get("story_keywords") or [],
    )

    # Relax hard metadata filters if pool ended up tiny
    if len(cands) < 8:
        cands = rec.hybrid_search(
            query,
            n=55,
            seed_titles=seed_titles_for_pool,
            dynamic_keywords=plan.get("story_keywords") or [],
        )

    if plan.get("_from_llm") and (time.time() - t_start) < 20.0:
        # Stage 2: Read each film's actual story/profile/keywords, reject false positives, rank best-first
        df = search_with_llm(
            rec,
            text,
            cands,
            n=n,
            style=style,
            core_definition=plan.get("core_definition", ""),
            must_exclude=plan.get("must_exclude", ""),
            query_kind=plan.get("query_kind", "story"),
        )
    else:
        matched_indices, reason_map = _resolve_suggested(
            rec,
            suggested,
            genre=plan["genre"],
            year_from=plan["year_from"],
            year_to=plan["year_to"],
        )
        df = cands.head(n).copy()
        df["reason"] = [
            reason_map.get(int(idx), trope_reason if trope_seeds and int(idx) in matched_indices else "")
            for idx in df.index
        ]

    movies = _format_movies(df, default_reason_fn=_search_reason)
    if not reply:
        reply = (
            "Aapke mood aur story ke hisaab se yeh verified Bollywood picks best rahengi:"
            if style == "hinglish"
            else "Here are verified Bollywood picks that genuinely match your request:"
        )
    return {"reply": reply, "movies": movies}
