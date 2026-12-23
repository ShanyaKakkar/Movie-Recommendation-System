# Movie Recommendation System — Filmy

A dreamy pastel **Netflix-style Bollywood streaming & discovery hub** paired with a **full-page AI Chatbox** powered by hybrid NLP retrieval (**BM25 + Word/Char TF-IDF + Multilingual Dense Embeddings + RRF**) and Gemini story verification.

Made by **Shanya** ♡

**Live Demo:** https://movie-recommendation-system-kfsg.onrender.com/

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/ShanyaKakkar/Movie-Recommendation-System)

> 📘 New here? Read the short, easy step-by-step guide in **[DOCUMENTATION.md](DOCUMENTATION.md)** to learn how this project works and how to build it from scratch!

---

## Features

- **Netflix-Style Home Page**:
  - Auto-rotating featured spotlight banner with TMDB posters
  - 10 curated horizontal movie carousels with smooth `‹` / `›` slide arrows (*Trending & Most Loved*, *Latest Releases*, *Feel-Good Comedy*, *Timeless Romance*, *Family & Drama*, *Gripping Thrillers*, *High-Octane Action*, *Golden 90s Nostalgia*, *Iconic 2000s Hits*, *Crime & Mystery*)
  - 19 genre filter pills, live search (title, cast, director, genre), and paginated browse grids
  - Rich movie detail modals with cast, director, ratings, runtime, and instant **More Like This** recommendations
- **Full-Page AI Chatbox (`✦ Chatbox`)**:
  - Supports **English & Hinglish** queries (moods, story tropes, filming settings, or *"Movies like X"*)
  - **2-Stage Story Understanding + NLP Hybrid Engine**:
    - Stage 1: Extracts query intent, story/setting keywords, inclusion criteria, and false-positive exclusions
    - Retrieval: **Field-weighted Okapi BM25 + Word (1,2)-gram TF-IDF + Character (3,5)-gram TF-IDF + `paraphrase-multilingual-MiniLM-L12-v2` embeddings** fused with **Reciprocal Rank Fusion (RRF)** and a Bollywood domain thesaurus
    - Stage 2: Verifies candidates against their actual plot/profile/genres/keywords and returns paginated picks (`← Prev | 1 2 3 | Next →`)
  - Gracefully falls back to pure NLP hybrid search if Gemini is temporarily unavailable

---

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn
- **NLP / RecSys**: `sentence-transformers`, `scikit-learn`, NumPy, Pandas, custom Okapi BM25 + RRF engine
- **LLM**: Google GenAI (`google-genai` / Gemini)
- **Frontend**: Vanilla HTML5, CSS3 (pastel glassmorphic UI), JavaScript (zero build step)
- **Data**: 2,635 Bollywood films (1950–2026) sourced from TMDB (`2,628` with posters)

---

## Local Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/ShanyaKakkar/Movie-Recommendation-System.git
   cd Movie-Recommendation-System
   ```

2. **Create a virtual environment & install dependencies**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   Copy `.env.example` to `.env` and add your API keys:
   ```env
   TMDB_API_KEY=your_tmdb_api_key_here
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-flash-lite-latest
   ```

4. **Run the app**
   ```powershell
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```
   Open **http://127.0.0.1:8000** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check & movie count |
| `GET` | `/api/home` | Featured spotlight, 10 category carousels & genres |
| `GET` | `/api/browse` | Filter, search & paginate the catalogue |
| `GET` | `/api/movie/{id}` | Full movie metadata & 12 instant similar films |
| `POST` | `/api/recommend` | Full-page AI chatbox recommendation endpoint |

---

## Refreshing or Expanding the Dataset

The data pipeline scripts in `data/` are resume-safe:

```powershell
python data/fetch_ids.py
python data/fetch_details.py
python data/clean.py
python data/fetch_keywords.py
python -m recsys.build_profiles
python -m recsys.build_embeddings
```

*(Lower `vote_count.gte` in `data/fetch_ids.py` to pull even more Bollywood/indie titles.)*
