import json
import os
import re
import numpy as np

from recsys.popularity import load_movies

_model = None

TROPE_EXPANSIONS = [
    (re.compile(r"\barrang\w*\s+marr\w*\b", re.IGNORECASE), ["arranged marriage", "wedding", "marriage", "bride", "groom", "vivah", "shaadi", "traditional family", "joint family"]),
    (re.compile(r"\b(?:shaadi|shadi|wedding|vivah)\b", re.IGNORECASE), ["wedding", "marriage", "arranged marriage", "bride", "groom", "family celebration"]),
    (re.compile(r"\b(?:joint family|family drama|sanskari|sanskaari|parivar|parivaar)\b", re.IGNORECASE), ["family", "joint family", "tradition", "values", "wedding", "siblings"]),
    (re.compile(r"\b(?:college|hostel|campus)\b", re.IGNORECASE), ["college", "university", "student", "hostel", "friendship", "youth"]),
    (re.compile(r"\b(?:dosti|friendship|friends|yaari)\b", re.IGNORECASE), ["friendship", "friends", "road trip", "bond", "loyalty"]),
    (re.compile(r"\b(?:heartbreak|breakup|sad love|dhoka)\b", re.IGNORECASE), ["heartbreak", "breakup", "unrequited love", "separation", "romance", "emotional"]),
    (re.compile(r"\b(?:deshbhakti|patriotic|army|soldier|india)\b", re.IGNORECASE), ["patriotism", "soldier", "army", "india", "freedom", "sacrifice"]),
]


def get_model():
    """Load the embedding model once, only when first needed."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        _model.max_seq_length = 256
    return _model


def _split_keywords(s):
    return [k for k in s.split("|") if k]


def _norm_text(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


class ContentRecommender:
    def __init__(self, theme_weight=0.0):
        self.movies = load_movies()
        for col in ["keywords", "overview", "genres", "tagline"]:
            if col not in self.movies.columns:
                self.movies[col] = ""
            self.movies[col] = self.movies[col].fillna("")

        profiles = {}
        if os.path.exists("data/profiles.json"):
            with open("data/profiles.json", encoding="utf-8") as f:
                profiles = json.load(f)
        self.movies["profile"] = self.movies["movie_id"].astype(str).map(profiles).fillna("")

        self.emb_plot = np.load("data/embeddings.npy", mmap_mode="r")  # plot + themes
        v1 = "data/embeddings_v1.npy"                                  # cast + style
        if os.path.exists(v1):
            emb_v1 = np.load(v1, mmap_mode="r")
            self.emb_style = emb_v1 if len(emb_v1) == len(self.movies) else self.emb_plot
        else:
            self.emb_style = self.emb_plot
        assert len(self.movies) == len(self.emb_plot), "movies.csv and embeddings.npy do not match"

        self.titles = self.movies["title"].str.lower()
        self.norm_titles = self.movies["title"].apply(_norm_text)
        self.theme_weight = theme_weight
        self.theme = None
        self._theme_built = False

        # Lazy-build heavy NLP index (BM25 + TF-IDF) on first search so cloud startup is instant!
        self._nlp = None
        votes = np.log1p(self.movies["vote_count"].fillna(0).clip(lower=0).to_numpy(dtype=float))
        self._pop_norm = votes / max(float(votes.max()), 1.0)
        self._years = self.movies["year"].fillna(0).to_numpy(dtype=int)
        self._vote_counts = self.movies["vote_count"].fillna(0).to_numpy(dtype=float)

    def get_nlp(self):
        if self._nlp is None:
            from recsys.nlp import NLPSearchIndex

            self._nlp = NLPSearchIndex(self.movies)
        return self._nlp

    def _build_theme_matrix(self):
        """TF-IDF over keyword phrases: rare shared themes count more."""
        if self._theme_built:
            return self.theme
        self._theme_built = True
        kw = self.movies["keywords"]
        if (kw != "").sum() < 50:
            self.theme = None
            return None
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vec = TfidfVectorizer(tokenizer=_split_keywords, lowercase=False,
                                  token_pattern=None, min_df=2, max_df=0.15)
            self.theme = vec.fit_transform(kw)
            return self.theme
        except ValueError:
            self.theme = None
            return None

    def find_movie(self, title, strict=False):
        """Row index of a movie by title (exact match first, then normalized, then partial)."""
        t = str(title or "").lower().strip()
        if not t:
            return None
        exact = self.movies.index[self.titles == t]
        if len(exact):
            return int(exact[0])
        nt = _norm_text(t)
        if nt:
            norm_exact = self.movies.index[self.norm_titles == nt]
            if len(norm_exact):
                return int(norm_exact[0])
        if strict and len(nt) < 4:
            return None
        # Avoid matching tiny substrings inside huge unrelated titles in strict mode
        partial = self.movies.index[self.norm_titles.str.contains(nt or t, regex=False)]
        if len(partial):
            if strict:
                # Only allow strict partial match if title length is close or starts with query
                best = None
                for idx in partial:
                    cand = self.norm_titles.loc[idx]
                    if cand.startswith(nt) or (len(nt) >= 6 and nt in cand and len(cand) <= len(nt) + 18):
                        if best is None or self.movies.loc[idx, "vote_count"] > self.movies.loc[best, "vote_count"]:
                            best = int(idx)
                return best
            return int(self.movies.loc[partial, "vote_count"].idxmax())
        return None

    def _plot_sims(self, i, theme_weight):
        sims = np.asarray(self.emb_plot @ self.emb_plot[i], dtype=float)
        if theme_weight > 0:
            theme = self._build_theme_matrix()
            if theme is not None:
                t = (theme @ theme[i].T).toarray().ravel()
                sims = (1 - theme_weight) * sims + theme_weight * t
        return sims

    def _rank(self, sims, n, exclude=None, year_from=None, genre=None, latest_first=False):
        df = self.movies.copy()
        df["similarity"] = sims
        if exclude is not None:
            df = df.drop(index=exclude)                 # don't recommend the film itself
        if year_from:
            df = df[df["year"] >= year_from]
        if genre:
            df = df[df["genres"].str.contains(genre, case=False, na=False)]
        df = df.sort_values("similarity", ascending=False)
        if latest_first:
            df = df.head(max(n * 3, 30)).sort_values(["year", "similarity"], ascending=False)
        return df.head(n)

    def similar_to(self, title, n=10, mode="plot", year_from=None, genre=None,
                   latest_first=False, theme_weight=None):
        """mode='plot'  -> similar story and themes
           mode='style' -> similar cast, genre and feel"""
        i = self.find_movie(title)
        if i is None:
            return None
        w = self.theme_weight if theme_weight is None else theme_weight
        if mode == "plot":
            sims = self._plot_sims(i, w)
        else:
            sims = self.emb_style @ self.emb_style[i]
        return self._rank(sims, n, exclude=i, year_from=year_from,
                          genre=genre, latest_first=latest_first)

    def search(self, query, n=10, year_from=None, genre=None, latest_first=False):
        q = get_model().encode([query], normalize_embeddings=True)[0]
        sims = self.emb_plot @ q
        return self._rank(sims, n, year_from=year_from, genre=genre,
                          latest_first=latest_first)

    def hybrid_search(self, query, n=45, year_from=None, year_to=None,
                      genre=None, latest_first=False, seed_titles=None,
                      dynamic_keywords=None):
        """True NLP Hybrid Retrieval using Reciprocal Rank Fusion (RRF):
        Multilingual dense embeddings + Okapi BM25 + Word (1,2)-gram TF-IDF
        + Character (3,5)-gram TF-IDF + Bollywood concept thesaurus + popularity/recency tie-break."""
        from recsys.nlp import expand_concepts

        raw_query = (query or "").strip()
        expanded_phrases, _ = expand_concepts(raw_query, dynamic_keywords)

        emb_query = raw_query
        if expanded_phrases:
            emb_query = raw_query + " " + " ".join(expanded_phrases[:20])

        if os.getenv("RENDER"):
            dense_sims = np.zeros(len(self.movies), dtype=float)
        else:
            try:
                q = get_model().encode([emb_query], normalize_embeddings=True)[0]
                dense_sims = (self.emb_plot @ q).astype(float)
            except Exception:
                # Lightweight cloud deployments run BM25 + TF-IDF + RRF cleanly
                dense_sims = np.zeros(len(self.movies), dtype=float)

        combined, signals = self.get_nlp().score(
            raw_query,
            dense_sims=dense_sims,
            dynamic_keywords=dynamic_keywords,
            pop_norm=self._pop_norm,
            years=self._years,
            vote_counts=self._vote_counts,
        )

        df = self.movies.copy()
        df["similarity"] = np.clip(dense_sims, 0.0, 1.0)
        df["bm25"] = signals["bm25"]
        df["hybrid_score"] = combined

        if year_from:
            df = df[df["year"] >= year_from]
        if year_to:
            df = df[df["year"] <= year_to]
        if genre:
            df = df[df["genres"].str.contains(genre, case=False, na=False)]

        df = df.sort_values("hybrid_score", ascending=False)
        if latest_first:
            top = df.head(max(n * 3, 50)).sort_values(["year", "hybrid_score"], ascending=False)
        else:
            top = df

        # Collect verified LLM seed titles (capped so NLP top hits are never drowned out!)
        pinned = []
        seen_pin = set()
        for title in (seed_titles or []):
            idx = self.find_movie(title, strict=True)
            if idx is not None and idx not in seen_pin and idx in self.movies.index:
                pinned.append(int(idx))
                seen_pin.add(int(idx))
            if len(pinned) >= 18:
                break

        # Fair fusion: keep top pure-NLP matches AND LLM seeds in the candidate pool
        nlp_indices = [int(idx) for idx in top.index[:n]]
        result_indices = []
        seen = set()
        max_len = max(len(nlp_indices), len(pinned))
        for k in range(max_len):
            if k < len(nlp_indices) and nlp_indices[k] not in seen:
                result_indices.append(nlp_indices[k])
                seen.add(nlp_indices[k])
            if k < len(pinned) and pinned[k] not in seen:
                result_indices.append(pinned[k])
                seen.add(pinned[k])
            if len(result_indices) >= n:
                break

        out = self.movies.loc[result_indices].copy()
        out["similarity"] = np.clip(dense_sims[result_indices], 0.0, 1.0)
        out["bm25"] = signals["bm25"][result_indices]
        out["hybrid_score"] = combined[result_indices]
        return out

    def rank_of(self, from_title, target_title, theme_weight=None):
        """Position of target_title in the 'similar plot' list of from_title (1 = best)."""
        i = self.find_movie(from_title)
        j = self.find_movie(target_title)
        if i is None or j is None:
            return None
        w = self.theme_weight if theme_weight is None else theme_weight
        sims = self._plot_sims(i, w)
        sims[i] = -1
        return int((sims > sims[j]).sum()) + 1


if __name__ == "__main__":
    rec = ContentRecommender()
    cols = ["title", "year", "genres", "similarity"]

    for w in [0.0, 0.3, 0.5]:
        print(f"SIMILAR PLOT to 3 Idiots (theme_weight={w})")
        print(rec.similar_to("3 Idiots", 8, mode="plot", theme_weight=w)[cols].to_string(index=False))
        print()

    print("RANK of Chhichhore in 3 Idiots' similar list (1 = best):")
    for w in [0.0, 0.3, 0.5]:
        print(f"  theme_weight={w}: rank", rec.rank_of("3 Idiots", "chhichhore", theme_weight=w))