# Filmy — Simple Project Guide

Easy guide to understand and rebuild **Movie Recommendation System (Filmy)** from scratch.

---

## 1. What Is It?

A **Netflix-style Bollywood website** with **2,635 movies (1950–2026)** and a **full-page AI Chatbox** that understands English & Hinglish moods (like *"arrange marriage"*, *"school movie"*, *"singer movie"*, or *"movies like 3 Idiots"*).

**Live Demo:** https://movie-recommendation-system-kfsg.onrender.com/

---

## 2. How It Works (Big Picture)

```mermaid
flowchart LR
    A["TMDB API"] --> B["data/*.py<br/>Fetch & Clean"]
    B --> C["movies.csv<br/>2,635 films"]
    C --> D["NLP Engine<br/>BM25 + TF-IDF + Embeddings"]
    C --> E["FastAPI Backend<br/>app.py"]
    D --> F["Gemini AI<br/>Verify & Rank"]
    F --> E
    E --> G["Pastel Frontend<br/>public/"]
```

---

## 3. Folder Map (What Each File Does)

| Path | Role (in 1 line) |
|------|------------------|
| `data/fetch_ids.py` | Gets 2,669 Bollywood movie IDs from TMDB (1950–2026). |
| `data/fetch_details.py` | Downloads title, plot, cast, director, poster & rating for each movie. |
| `data/clean.py` | Removes shorts/bad rows → saves **2,635 clean films** to `data/movies.csv`. |
| `data/fetch_keywords.py` | Fetches TMDB theme keywords and adds them to `movies.csv`. |
| `recsys/popularity.py` | IMDb weighted rating formula so rare movies with 2 votes don't beat classics. |
| `recsys/build_profiles.py` | Optional: uses Gemini to write a short theme summary per film (`profiles.json`). |
| `recsys/build_embeddings.py` | Converts each film into a 384-number vector (`data/embeddings.npy`). |
| `recsys/nlp.py` | **Core NLP search**: stemming, concept synonyms, BM25, Word & Char TF-IDF, RRF. |
| `recsys/content.py` | Combines NLP + embeddings + popularity and powers *"More Like This"*. |
| `recsys/rerank.py` | Uses Gemini to read candidate plots, remove wrong matches & write reasons. |
| `chatbot/llm.py` | Single Gemini API wrapper (with timeout, fallback model & JSON mode). |
| `chatbot/router.py` | Understands user intent (`similar` / `top` / `latest` / `search`) + Hinglish. |
| `app.py` | FastAPI server — serves the website + all `/api/*` endpoints. |
| `public/` | Pastel HTML, CSS & JS UI (`index.html`, `style.css`, `app.js`). |
| `render.yaml` / `requirements-render.txt` | Lightweight config to deploy free on Render. |

---

## 4. How to Build This Step-by-Step

1. **Collect data**
   - Get a free key from TMDB → put it in `.env` as `TMDB_API_KEY`.
   - Run: `fetch_ids.py` → `fetch_details.py` → `clean.py` → `fetch_keywords.py`.
2. **Add popularity ranking**
   - Use IMDb weighted rating in `popularity.py`:
     `score = (v / (v + m)) * R + (m / (v + m)) * C`
   - `R` = movie rating, `v` = votes, `C` = avg rating, `m` = minimum vote threshold.
3. **Add embeddings (meaning search)**
   - Run `python -m recsys.build_embeddings`.
   - Uses `paraphrase-multilingual-MiniLM-L12-v2` so English & Hinglish share the same meaning space.
4. **Add hybrid NLP search (`recsys/nlp.py`)**
   - Why? Pure embeddings can miss exact themes (e.g., *Vivah* vs *Hawas*).
   - Solution: combine **4 signals** using **Reciprocal Rank Fusion (RRF)**:
     1. **Okapi BM25** — scores rare important words higher across weighted fields.
     2. **Word (1,2)-gram TF-IDF** — matches exact phrases (`"arranged marriage"`).
     3. **Char (3,5)-gram TF-IDF** — handles typos & Hinglish spellings.
     4. **Dense embeddings** — captures deeper meaning.
   - Add a **Bollywood concept thesaurus** (e.g., `singer` ↔ `music`, `musical`, `rockstar` so *Saiyaara* is found even without the word `"singer"`).
5. **Add AI story check (`chatbot/router.py` + `recsys/rerank.py`)**
   - Stage 1 asks Gemini what *truly* qualifies (e.g., arranged marriage ≠ love marriage like *2 States*; school ≠ college).
   - Stage 2 reads each candidate's plot/profile/genres/keywords, removes false positives, and writes a 1-line reason.
   - If Gemini is busy (`503`), the app still works using pure NLP!
6. **Build the API (`app.py`)**
   - `GET /api/home` — Hero spotlight + 10 category rows + genre pills.
   - `GET /api/browse` — Search, filter & paginate all 2,628 poster movies.
   - `GET /api/movie/{id}` — Details + 12 instant *"More Like This"* picks.
   - `POST /api/recommend` — AI Chatbox (up to 24 paginated results).
7. **Build the frontend (`public/`)**
   - Clean HTML/CSS/JS — no React build step needed!
   - Uses a dreamy pastel palette (`#7BDFF2`, `#B2F7EF`, `#EFF7F6`, `#F7D6E0`, `#F2B5D4`).
   - Big `Filmy` masthead, large italic category headings, slide arrows, movie modal & full-page Chatbox.
8. **Deploy**
   - Push to GitHub (keep `.env` inside `.gitignore`).
   - Deploy on Render using `requirements-render.txt` (skips heavy PyTorch so it fits in 512 MB free RAM).

---

## 5. Quick Viva / Interview Q&A

- **Why hybrid search instead of only embeddings or only LLM?**
  - *Embeddings alone* gave wrong matches (*Hawas* for arranged marriage). *LLM alone* can hallucinate fake movies. **Hybrid NLP + LLM verification** only returns real movies from `movies.csv` with accurate stories.
- **Why RRF (Reciprocal Rank Fusion)?**
  - BM25, TF-IDF, and embeddings use different score scales. RRF combines their **ranks** (`1 / (k + rank)`), which is simple, fair, and reliable.
- **How does *"More Like This"* work so fast?**
  - It multiplies precomputed normalized vectors (`embeddings.npy`) with NumPy — instant dot product, no LLM wait!
- **How does it work on Render's 512 MB free plan?**
  - `requirements-render.txt` skips PyTorch; Render runs **BM25 + TF-IDF + RRF + precomputed `embeddings.npy` + Gemini** under 512 MB RAM.

---

## 6. Run It Locally

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
# copy .env.example -> .env and add your TMDB & Gemini keys
uvicorn app:app --host 127.0.0.1 --port 8000
```

Made by **Shanya** ♡
