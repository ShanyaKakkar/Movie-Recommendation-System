from recsys.content import ContentRecommender
from chatbot.llm import generate_json

_cache = {}          # remember similar-movie answers
_search_cache = {}    # remember search-rerank answers


def _short(text, n):
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def _candidate_lines(cands):
    lines = []
    for _, r in cands.iterrows():
        profile = str(r.get("profile", "") or "").strip()
        summary = profile if profile else _short(r.get("overview", ""), 200)
        themes = str(r.get("keywords", "") or "").replace("|", ", ")
        theme_part = f" | Themes: {_short(themes, 90)}" if themes else ""
        lines.append(
            f"[{int(r['movie_id'])}] {r['title']} ({int(r['year'])}) - {r['genres']}"
            f"{theme_part} | About: {_short(summary, 200)}"
        )
    return "\n".join(lines)


def _apply_picks(cands, picks, n, fill_remaining=True):
    by_id = {int(r["movie_id"]): idx for idx, r in cands.iterrows()}
    chosen, reasons = [], {}
    for p in picks:
        try:
            mid = int(p.get("id"))
        except (TypeError, ValueError, AttributeError):
            continue
        if mid in by_id and by_id[mid] not in chosen:
            chosen.append(by_id[mid])
            reasons[by_id[mid]] = str(p.get("reason", "")).strip()
        if len(chosen) == n:
            break

    used_llm = len(chosen) > 0
    if fill_remaining:
        for idx in cands.index:
            if len(chosen) >= n:
                break
            if idx not in chosen:
                chosen.append(idx)

    out = cands.loc[chosen].copy()
    out["reason"] = [reasons.get(idx, "") for idx in chosen]
    return out, used_llm


def search_with_llm(rec, user_query, cands, n=24, style="english",
                    core_definition="", must_exclude="", query_kind="story"):
    """Gemini reads every candidate's ACTUAL story (profile + overview + keywords),
    strictly filters out false positives, and ranks up to `n` genuine matches."""
    if cands is None or len(cands) == 0:
        return cands

    pool_df = cands.head(48)
    key = (
        user_query.lower().strip(),
        tuple(int(x) for x in pool_df["movie_id"].tolist()),
        n,
        style,
        core_definition[:100],
        query_kind,
    )
    if key in _search_cache:
        return _search_cache[key]

    style_desc = ("Hinglish (Hindi written in English letters, mixed with English)"
                  if style == "hinglish" else "crisp, warm English")

    setting_rule = (
        "This is a SETTING/LOCATION query (e.g., mountains, hill stations, beaches, trains). "
        "Include BOTH films whose plot is about the setting AND well-known films visibly set "
        "or memorably filmed in that setting (even if their main genre is comedy, romance, or superhero — "
        "use your Bollywood knowledge when a TMDB overview omits filming locations)."
        if query_kind == "setting"
        else
        "This is a STORY/THEME/TROPE query. Carefully READ each film's actual story summary, genres, "
        "keywords, and theme profile AND apply your Bollywood knowledge (including 2023–2026 releases). "
        "Accept closely related synonyms and films whose TMDB plot is brief or poetic (e.g., for "
        "'singer' / 'musician' queries, INCLUDE Music-genre films, musical romances, rockstars, "
        "rappers, composers, and singers even when the plot says 'harmony through music' or "
        "'artistic souls' rather than the literal word 'singer'). STRICTLY REJECT genuinely "
        "contradictory films (e.g., do NOT label a pure love-marriage film as arranged marriage, "
        "and do NOT include off-topic films that only share one surface word)."
    )

    def_block = f"\nWHAT TRULY QUALIFIES: {core_definition}" if core_definition else ""
    exc_block = f"\nMUST EXCLUDE (reject strictly): {must_exclude}" if must_exclude else ""

    lines = []
    for _, r in pool_df.iterrows():
        profile = str(r.get("profile", "") or "").strip()
        overview = _short(r.get("overview", ""), 140)
        keywords = str(r.get("keywords", "") or "").replace("|", ", ").strip()
        votes = int(r.get("vote_count") or 0)
        parts = [f"[{int(r['movie_id'])}] {r['title']} ({int(r['year'])}, {votes} votes) - {r['genres']}"]
        if keywords:
            parts.append(f"KW: {_short(keywords, 60)}")
        if profile:
            parts.append(f"Themes: {_short(profile, 100)}")
        if overview:
            parts.append(f"Plot: {overview}")
        lines.append(" | ".join(parts))

    prompt = (
        "You are Filmy, a Bollywood film scholar who reads every movie's actual story "
        "like a human before recommending it.\n\n"
        f'USER REQUEST: "{user_query}"{def_block}{exc_block}\n\n'
        f"VERIFICATION RULE: {setting_rule}\n\n"
        "CANDIDATE FILMS (choose ONLY IDs from this list):\n"
        + "\n".join(lines)
        + "\n\n"
        f"Task: Select up to {n} films that GENUINELY qualify, ordered strongest & most iconic/popular first. "
        "Notice the pool is already pre-ranked by our NLP hybrid search (BM25 + TF-IDF + neural embeddings + RRF) — "
        "do NOT skip strong, popular Music/theme matches just because a plot summary is poetic or short. "
        "NEVER include films that violate MUST EXCLUDE.\n"
        f"For each kept film, write a crisp one-sentence reason (max 18 words) in {style_desc} "
        "explaining specifically HOW its story or setting matches the user's request.\n"
        'Return JSON only: {"picks": [{"id": 123, "reason": "text"}]}'
    )

    data = generate_json(prompt)
    picks = data.get("picks", []) if isinstance(data, dict) else []
    # Don't pad with unverified off-topic rows when the LLM returned >= 6 verified picks!
    fill_remaining = len(picks) < 6
    out, used_llm = _apply_picks(pool_df, picks, n, fill_remaining=fill_remaining)
    if used_llm and len(out) > 0:
        _search_cache[key] = out
        return out
    return pool_df.head(n).copy()


def similar_with_llm(rec, title, n=8, pool=30, style="english"):
    """Embeddings find `pool` candidates, Gemini picks and orders the best `n`."""
    key = (title.lower(), n, pool, style)
    if key in _cache:
        return _cache[key]

    i = rec.find_movie(title)
    if i is None:
        return None
    src = rec.movies.loc[i]
    cands = rec.similar_to(title, n=pool, mode="plot")

    lines = []
    for _, r in cands.iterrows():
        lines.append(
            f"[{int(r['movie_id'])}] {r['title']} ({int(r['year'])}) - {r['genres']} "
            f"| Plot: {_short(r['overview'], 220)}"
        )

    style_desc = ("Hinglish (Hindi written in English letters, mixed with English)"
                  if style == "hinglish" else "simple English")
    themes = str(src.get("keywords", "")).replace("|", ", ")

    prompt = (
        "You are a film expert helping a Bollywood recommendation app.\n\n"
        f"SOURCE FILM:\n{src['title']} ({int(src['year'])}) - genres: {src['genres']}\n"
        f"Themes: {themes}\nPlot: {_short(src['overview'], 500)}\n\n"
        "CANDIDATES (choose ONLY from these):\n" + "\n".join(lines) + "\n\n"
        f"Task: pick the {n} candidates most similar to the source film in STORY, THEMES and "
        "EMOTIONAL TONE (for example college life, friendship, ambition, family pressure, "
        "coming of age). Do NOT rank by genre alone: a candidate with the same genre but a "
        "different story must rank lower. Order the best match first.\n"
        f"For each pick give a one-sentence reason (max 20 words) naming what it shares with "
        f"the source film, written in {style_desc}.\n"
        'Return JSON only, in this format: {"picks": [{"id": 123, "reason": "text"}]}'
    )

    data = generate_json(prompt)
    picks = data.get("picks", []) if isinstance(data, dict) else []

    by_id = {int(r["movie_id"]): idx for idx, r in cands.iterrows()}
    chosen, reasons = [], {}
    for p in picks:
        try:
            mid = int(p.get("id"))
        except (TypeError, ValueError, AttributeError):
            continue
        if mid in by_id and by_id[mid] not in chosen:      # must be one of our candidates
            chosen.append(by_id[mid])
            reasons[by_id[mid]] = str(p.get("reason", ""))
        if len(chosen) == n:
            break

    used_llm = len(chosen) > 0
    for idx in cands.index:                                # top up with embedding order
        if len(chosen) >= n:
            break
        if idx not in chosen:
            chosen.append(idx)

    out = cands.loc[chosen].copy()
    out["reason"] = [reasons.get(idx, "") for idx in chosen]
    if used_llm:
        _cache[key] = out
    return out


if __name__ == "__main__":
    rec = ContentRecommender()
    out = similar_with_llm(rec, "3 Idiots", n=8)
    for k, (_, r) in enumerate(out.iterrows(), 1):
        print(f"{k}. {r['title']} ({int(r['year'])}) - {r['reason']}")

    names = out["title"].str.lower().tolist()
    print("\nChhichhore in the LLM top list:", any("chhichhore" in t for t in names))
    print("Embedding-only rank of Chhichhore:", rec.rank_of("3 Idiots", "chhichhore"))