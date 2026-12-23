import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "is", "are", "was", "were", "be", "been", "being", "as", "it",
    "its", "this", "that", "these", "those", "movie", "movies", "film", "films",
    "show", "me", "some", "good", "best", "top", "want", "watch", "give", "find",
    "about", "like", "type", "types", "wali", "wala", "batao", "dikhao", "koi",
    "chahiye", "aur", "ke", "ki", "ka", "hai", "hain", "mein", "mei", "hindi",
    "bollywood", "indian", "yaar", "bhai", "please", "pls", "dekhni", "dekhna",
    "kuch", "acchi", "achhi", "nice", "great", "suggest", "recommend",
}

# Generalizable English + Hinglish domain concept thesaurus (WordNet-style synonym graph).
# Maps conceptual queries to related plot/genre/keyword vocabulary — NO hardcoded movie lists!
CONCEPT_THESAURUS = [
    (
        {"singer", "singing", "song", "songs", "gaana", "gayak", "vocalist", "musician",
         "music", "musical", "rockstar", "concert", "band", "rapper", "rap", "composer",
         "lyricist", "melody", "playlist", "soundtrack", "ghazal", "qawwali", "popstar"},
        ["music", "musical", "singer", "singing", "musician", "rock star", "young singer",
         "artist", "song", "melody", "harmony", "concert", "band", "rap", "composer",
         "stage", "album", "passion", "talent"],
    ),
    (
        {"arrange", "arranged", "arrangement", "matchmaking", "rishta", "shaadi", "shadi",
         "vivah", "betrothal", "arrangedmarriage"},
        ["arranged marriage", "wedding", "marriage", "bride", "groom", "matchmaker",
         "traditional", "family", "in-laws", "spouse", "ritual", "engagement", "chosen"],
    ),
    (
        {"mountain", "mountains", "pahad", "pahadi", "himalaya", "himalayan", "hill",
         "hills", "hillstation", "snow", "snowy", "valley", "peak", "trek", "trekking",
         "kashmir", "manali", "shimla", "ladakh", "himachal", "ooty", "darjeeling",
         "dehradun", "nainital", "mussoorie", "uttarakhand", "kargil"},
        ["mountain", "hill station", "himalaya", "snow", "valley", "kashmir", "himachal",
         "manali", "shimla", "ladakh", "ooty", "darjeeling", "trek", "peak", "scenic",
         "landscape", "journey"],
    ),
    (
        {"school", "schools", "teacher", "teachers", "classroom", "education", "educational",
         "principal", "boarding", "pathshaala", "paathshaala", "padhai", "guru", "mentor",
         "tutor", "tuition", "class", "exam", "exams", "homework", "childhood", "notebook"},
        ["school", "teacher", "classroom", "student", "education", "boarding school",
         "mentorship", "principal", "learning", "children", "kids", "diary", "notebook",
         "chalk", "blackboard", "academic", "dyslexia", "poverty", "inspiring"],
    ),
    (
        {"college", "campus", "university", "hostel", "student", "students", "engineering",
         "graduation", "dorm", "freshers"},
        ["college", "university", "student", "hostel", "campus", "engineering", "youth",
         "coming of age", "friendship", "ambition", "ragging"],
    ),
    (
        {"dosti", "friendship", "friends", "yaari", "buddy", "squad", "gang", "bestfriend"},
        ["friendship", "friends", "bond", "loyalty", "road trip", "coming of age", "reunion"],
    ),
    (
        {"heartbreak", "breakup", "sad", "cry", "emotional", "unrequited", "separation",
         "bewafa", "dhoka", "tragic", "dukh", "dard"},
        ["heartbreak", "breakup", "unrequited love", "separation", "grief", "tragic love",
         "sacrifice", "longing", "loss", "emotional"],
    ),
    (
        {"horror", "ghost", "haunted", "bhoot", "scary", "spooky", "paranormal", "chudail",
         "supernatural", "demon"},
        ["horror", "ghost", "haunted", "supernatural", "spirit", "curse", "exorcism",
         "paranormal", "witch", "possession", "fear"],
    ),
    (
        {"dance", "dancer", "dancing", "choreography", "naach", "ballet", "hiphop"},
        ["dance", "dancer", "choreographer", "competition", "stage", "rhythm", "performance"],
    ),
    (
        {"sports", "cricket", "football", "boxing", "wrestling", "athlete", "coach", "champion",
         "khel", "running", "hockey"},
        ["sports", "athlete", "coach", "training", "championship", "underdog", "team",
         "cricket", "wrestling", "boxing", "hockey", "tournament"],
    ),
    (
        {"patriotic", "deshbhakti", "army", "soldier", "military", "war", "fauji", "india",
         "freedom", "border", "navy", "airforce", "spy", "raw"},
        ["patriotism", "soldier", "army", "military", "war", "sacrifice", "freedom",
         "intelligence", "mission", "nation", "spy", "espionage"],
    ),
    (
        {"detective", "mystery", "whodunit", "investigation", "murder", "suspense", "twist",
         "thriller", "jasoos", "clues"},
        ["mystery", "detective", "investigation", "murder", "suspense", "twist", "crime",
         "killer", "secret", "conspiracy", "police"],
    ),
    (
        {"revenge", "badla", "vengeance", "payback", "betrayal"},
        ["revenge", "vengeance", "betrayal", "justice", "vendetta", "retribution", "rivalry"],
    ),
    (
        {"roadtrip", "travel", "journey", "trip", "adventure", "explore", "wanderlust",
         "safar", "goa"},
        ["road trip", "travel", "journey", "adventure", "wanderlust", "self-discovery",
         "vacation", "backpacking", "escape"],
    ),
    (
        {"courtroom", "lawyer", "advocate", "judge", "trial", "case", "justice", "wakeel"},
        ["courtroom", "lawyer", "trial", "justice", "legal", "verdict", "evidence", "witness"],
    ),
    (
        {"gangster", "mafia", "underworld", "don", "mob", "crime", "cartel", "smuggler"},
        ["gangster", "mafia", "underworld", "crime boss", "syndicate", "smuggling", "violence", "noir"],
    ),
    (
        {"village", "rural", "gaon", "smalltown", "farmer", "kisan", "desh"},
        ["village", "rural", "small town", "farmer", "countryside", "community", "grassroots"],
    ),
    (
        {"rain", "monsoon", "baarish", "barish"},
        ["rain", "monsoon", "romance", "umbrella", "season", "nostalgia"],
    ),
    (
        {"biopic", "true", "biography", "real", "lifestory", "inspired"},
        ["biography", "based on true story", "real life", "memoir", "history", "inspiring"],
    ),
    (
        {"superhero", "superpower", "alien", "scifi", "sci-fi", "robot", "future", "space", "timetravel"},
        ["superhero", "superpower", "science fiction", "alien", "futuristic", "robot", "time travel"],
    ),
    (
        {"family", "parivar", "parivaar", "sanskari", "sanskaari", "parents", "siblings", "joint"},
        ["family", "parents", "siblings", "values", "tradition", "reconciliation", "bond", "home"],
    ),
]


def fix_mojibake(text: str) -> str:
    if not text:
        return ""
    if "â" not in text and "Ã" not in text:
        return text
    cleaned = text
    for bad, good in (
        ("â€¦", "…"), ("â€™", "’"), ("â€˜", "‘"),
        ("â€œ", "“"), ("â€\x9d", "”"), ("â€”", "—"),
        ("â€“", "–"), ("â€¢", "•"), ("Â", ""),
    ):
        cleaned = cleaned.replace(bad, good)
    if "â" in cleaned or "Ã" in cleaned:
        try:
            return cleaned.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return cleaned
    return cleaned


def stem_token(tok: str) -> str:
    """Lightweight English + Hinglish stemmer tailored for movie search."""
    if len(tok) <= 3:
        return tok
    # Targeted semantic normalizations so morphological variants collide cleanly
    exact_map = {
        "singer": "sing", "singers": "sing", "singing": "sing", "sang": "sing", "sung": "sing",
        "music": "music", "musical": "music", "musicals": "music", "musician": "music", "musicians": "music",
        "arranged": "arrang", "arranging": "arrang", "arrange": "arrang", "arrangement": "arrang",
        "marriage": "marri", "marriages": "marri", "married": "marri", "marry": "marri", "marrying": "marri",
        "romance": "romanc", "romantic": "romanc", "romancing": "romanc",
        "friends": "friend", "friendship": "friend", "friendships": "friend",
        "mountains": "mountain", "mountainous": "mountain",
        "dancing": "danc", "dancer": "danc", "dancers": "danc", "dance": "danc", "danced": "danc",
        "college": "colleg", "colleges": "colleg",
        "students": "student", "student": "student",
        "songs": "song", "song": "song",
        "thrillers": "thrill", "thriller": "thrill", "thrilling": "thrill",
        "comedies": "comedi", "comedy": "comedi", "comic": "comedi", "funny": "funni",
        "families": "famili", "family": "famili",
        "wedding": "wed", "weddings": "wed",
        "ghosts": "ghost", "haunted": "haunt", "haunting": "haunt",
        "soldiers": "soldier", "patriotic": "patriot", "patriotism": "patriot",
        "detectives": "detect", "detective": "detect", "mystery": "mysteri", "mysteries": "mysteri",
        "emotional": "emot", "emotions": "emot", "emotion": "emot",
        "memories": "memori", "memory": "memori",
        "stories": "stori", "story": "stori",
        "lovers": "love", "loving": "love", "loved": "love", "loves": "love",
    }
    if tok in exact_map:
        return exact_map[tok]
    for suf in ("ation", "ition", "ment", "ness", "ship", "able", "ible", "ical", "ious", "ous"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    for suf in ("ing", "ers", "ies", "ed", "er", "es", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            if suf == "ies":
                return tok[:-3] + "i"
            return tok[: -len(suf)]
    return tok


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    clean = re.sub(r"[^a-z0-9]+", " ", fix_mojibake(text).lower())
    out = []
    for raw in clean.split():
        if len(raw) < 2:
            continue
        if drop_stop and raw in STOPWORDS:
            continue
        out.append(stem_token(raw))
    return out


def expand_concepts(query: str, extra_terms: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Expand raw query using Bollywood domain thesaurus + dynamic LLM keywords.
    Returns (expanded_phrase_list, unique_raw_tokens)."""
    raw_tokens = re.findall(r"[a-z0-9]+", (query or "").lower())
    token_set = set(raw_tokens)
    compact = "".join(raw_tokens)

    phrases: list[str] = []
    for triggers, expansions in CONCEPT_THESAURUS:
        if (token_set & triggers) or any(t in compact for t in triggers if len(t) >= 8):
            phrases.extend(expansions)

    for kw in (extra_terms or []):
        cleaned = str(kw or "").strip().lower()
        if len(cleaned) >= 2:
            phrases.append(cleaned)

    return list(dict.fromkeys(phrases)), raw_tokens


class NLPSearchIndex:
    """Fast multi-signal NLP retrieval index for Bollywood movies:
    - Field-weighted Okapi BM25 over stemmed tokens
    - Word (1,2)-gram TF-IDF cosine similarity
    - Character (3,5)-gram TF-IDF cosine similarity (typo & Hinglish resilient)
    - Combined with dense multilingual embeddings via Reciprocal Rank Fusion (RRF)
    """

    def __init__(self, movies_df):
        self.n_docs = len(movies_df)

        titles = movies_df["title"].fillna("").astype(str).map(fix_mojibake).tolist()
        genres = movies_df["genres"].fillna("").astype(str).map(fix_mojibake).tolist()
        keywords = movies_df["keywords"].fillna("").astype(str).str.replace("|", " ", regex=False).map(fix_mojibake).tolist()
        profiles = movies_df["profile"].fillna("").astype(str).map(fix_mojibake).tolist()
        taglines = movies_df["tagline"].fillna("").astype(str).map(fix_mojibake).tolist()
        overviews = movies_df["overview"].fillna("").astype(str).map(fix_mojibake).tolist()

        # Field-weighted documents for BM25 & TF-IDF (genres, keywords, profile carry high semantic weight!)
        self.bm25_docs: list[list[str]] = []
        self.word_docs: list[str] = []
        self.char_docs: list[str] = []
        self.norm_titles: list[str] = []

        for i in range(self.n_docs):
            t, g, kw, pr, tg, ov = titles[i], genres[i], keywords[i], profiles[i], taglines[i], overviews[i]
            self.norm_titles.append(re.sub(r"[^a-z0-9]+", " ", t.lower()).strip())

            # Weighted repetition gives true field-level BM25F-style scoring
            weighted_text = f"{t} {t} {g} {g} {kw} {kw} {kw} {pr} {pr} {pr} {tg} {ov}"
            toks = tokenize(weighted_text, drop_stop=True)
            self.bm25_docs.append(toks)
            self.word_docs.append(" ".join(toks))
            self.char_docs.append(f"{t} {g} {kw} {pr}".lower())

        # Precompute Okapi BM25 inverted index (fast & low-RAM on Render Free Tier)
        self.doc_lens = np.array([len(d) for d in self.bm25_docs], dtype=np.float32)
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs else 1.0
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, toks in enumerate(self.bm25_docs):
            for term, tf in Counter(toks).items():
                entry = postings.get(term)
                if entry is None:
                    postings[term] = ([i], [tf])
                else:
                    entry[0].append(i)
                    entry[1].append(tf)
        self.postings = {
            term: (np.array(ids, dtype=np.int32), np.array(tfs, dtype=np.float32))
            for term, (ids, tfs) in postings.items()
        }
        self.idf = {
            term: math.log(1.0 + (self.n_docs - len(ids) + 0.5) / (len(ids) + 0.5))
            for term, (ids, _) in self.postings.items()
        }
        self.bm25_docs = []  # free raw token lists immediately

        # Word (1,2)-gram TF-IDF index (memory-tuned for cloud Free Tier)
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_features=12000,
        )
        self.word_mat = self.word_vec.fit_transform(self.word_docs)
        self.word_docs = []

        # Character (3,4)-gram TF-IDF index (fuzzy typos & Hinglish, lightweight)
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            sublinear_tf=True,
            min_df=4,
            max_features=8000,
        )
        self.char_mat = self.char_vec.fit_transform(self.char_docs)
        self.char_docs = []

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if not query_tokens:
            return scores
        q_weights = Counter(query_tokens)
        norm_len = 1.0 - b + b * (self.doc_lens / max(self.avgdl, 1.0))
        for term, qw in q_weights.items():
            posting = self.postings.get(term)
            if posting is None:
                continue
            doc_ids, tfs = posting
            idf = self.idf[term]
            eff_w = 1.0 + 0.35 * min(qw - 1, 3)
            denom = tfs + k1 * norm_len[doc_ids]
            scores[doc_ids] += eff_w * idf * ((tfs * (k1 + 1.0)) / denom)
        return scores

    @staticmethod
    def _ranks(scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(scores))
        return ranks

    def score(
        self,
        query: str,
        dense_sims: np.ndarray,
        dynamic_keywords: list[str] | None = None,
        pop_norm: np.ndarray | None = None,
        years: np.ndarray | None = None,
        vote_counts: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Fuse BM25 + Word TF-IDF + Char TF-IDF + Dense Embeddings via Reciprocal Rank Fusion (RRF)."""
        raw_q = (query or "").strip()
        expanded_phrases, raw_tokens = expand_concepts(raw_q, dynamic_keywords)

        # Build stemmed query tokens (original query weighted higher than synonyms)
        orig_toks = tokenize(raw_q, drop_stop=True)
        exp_toks = tokenize(" ".join(expanded_phrases), drop_stop=True)
        bm25_q = orig_toks * 3 + list(dict.fromkeys(exp_toks))

        bm25 = self._bm25_scores(bm25_q)

        tfidf_q_text = " ".join(bm25_q)
        if tfidf_q_text:
            qv_w = self.word_vec.transform([tfidf_q_text])
            word_sim = (self.word_mat @ qv_w.T).toarray().ravel()
        else:
            word_sim = np.zeros(self.n_docs, dtype=float)

        char_q_text = f"{raw_q} {' '.join(expanded_phrases[:10])}".lower().strip()
        if char_q_text:
            qv_c = self.char_vec.transform([char_q_text])
            char_sim = (self.char_mat @ qv_c.T).toarray().ravel()
        else:
            char_sim = np.zeros(self.n_docs, dtype=float)

        # Reciprocal Rank Fusion (RRF, k=50)
        k = 50.0
        r_bm25 = self._ranks(bm25)
        r_word = self._ranks(word_sim)
        r_char = self._ranks(char_sim)

        has_dense = dense_sims is not None and not np.allclose(dense_sims, 0.0)
        rrf = (
            1.35 / (k + r_bm25)
            + 1.00 / (k + r_word)
            + 0.45 / (k + r_char)
        )
        if has_dense:
            r_dense = self._ranks(dense_sims)
            rrf += 1.20 / (k + r_dense)

        # Normalize RRF to 0..1 scale so popularity & exact title bonus combine cleanly
        rrf_max = float(rrf.max()) if rrf.size else 1.0
        combined = rrf / max(rrf_max, 1e-9)

        # Direct title match boost (helps exact movie queries & typos)
        q_norm = re.sub(r"[^a-z0-9]+", " ", raw_q.lower()).strip()
        if len(q_norm) >= 3:
            for i, nt in enumerate(self.norm_titles):
                if nt == q_norm:
                    combined[i] += 0.45
                elif len(q_norm) >= 5 and q_norm in nt:
                    combined[i] += 0.18

        # Gentle popularity + recent-hit awareness (keep BM25/story relevance dominant!)
        if pop_norm is not None:
            combined += 0.10 * pop_norm
        if years is not None and vote_counts is not None:
            recent_hit = (years >= 2023) & (vote_counts >= 40)
            combined += np.where(recent_hit, 0.06, 0.0)

        return combined, {
            "bm25": bm25,
            "word_tfidf": word_sim,
            "char_tfidf": char_sim,
            "dense": dense_sims,
        }
