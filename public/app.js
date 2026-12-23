/* ==========================================================================
   Filmy — Dreamy Girlish Pastel Netflix Hub + Full-Page AI Chatbox
   ========================================================================== */

const API_BASE_URL = "";
const CHAT_TIMEOUT_MS = 65000;
const CHAT_PAGE_SIZE = 8;

const brandHome = document.getElementById("brandHome");
const navLinks = Array.from(document.querySelectorAll(".nav-link"));
const searchInput = document.getElementById("searchInput");
const homeNavBtn = document.getElementById("homeNavBtn");
const openChatBtn = document.getElementById("openChatBtn");

const homeView = document.getElementById("homeView");
const browseView = document.getElementById("browseView");
const chatPageView = document.getElementById("chatPageView");
const siteFooter = document.getElementById("siteFooter");

const heroBackdrop = document.getElementById("heroBackdrop");
const heroBadge = document.getElementById("heroBadge");
const heroTitle = document.getElementById("heroTitle");
const heroMeta = document.getElementById("heroMeta");
const heroOverview = document.getElementById("heroOverview");
const heroWatchBtn = document.getElementById("heroWatchBtn");
const heroSimilarBtn = document.getElementById("heroSimilarBtn");
const heroChatBtn = document.getElementById("heroChatBtn");
const heroDots = document.getElementById("heroDots");
const heroPosterCard = document.getElementById("heroPosterCard");
const heroPosterImg = document.getElementById("heroPosterImg");

const genreStrip = document.getElementById("genreStrip");
const homeRows = document.getElementById("homeRows");
const browseTitle = document.getElementById("browseTitle");
const browseSubtitle = document.getElementById("browseSubtitle");
const browseGrid = document.getElementById("browseGrid");
const browsePagination = document.getElementById("browsePagination");
const clearBrowseBtn = document.getElementById("clearBrowseBtn");
const footerCount = document.getElementById("footerCount");

const chatBackHomeBtn = document.getElementById("chatBackHomeBtn");
const newChatBtn = document.getElementById("newChatBtn");
const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const chatSendBtn = document.getElementById("chatSendBtn");

const movieModal = document.getElementById("movieModal");
const modalClose = document.getElementById("modalClose");
const modalContent = document.getElementById("modalContent");

const CHAT_SUGGESTIONS = [
  "Arranged marriage classics",
  "Mountain & hill station movies",
  "Movies like 3 Idiots",
  "College dosti wali movies",
  "Top 90s comedy",
  "Cute romantic Bollywood films",
];

let featuredMovies = [];
let heroIndex = 0;
let heroTimer = null;
let activeGenre = "All";
let searchDebounce = null;

// AI Chat state
let chatHistory = [];
let chatLoading = false;
let chatController = null;
let chatReqId = 0;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function safeUrl(value) {
  if (typeof value !== "string" || !value.trim()) return "";
  try {
    const u = new URL(value);
    return (u.protocol === "https:" || u.protocol === "http:") ? u.href : "";
  } catch {
    return "";
  }
}

/* ---------- View Switcher (Home / Browse / Full-Page Chatbox) ---------- */
function setActiveView(viewName) {
  homeView.hidden = viewName !== "home";
  browseView.hidden = viewName !== "browse";
  chatPageView.hidden = viewName !== "chat";
  siteFooter.hidden = viewName === "chat";
  openChatBtn.classList.toggle("active", viewName === "chat");
  if (homeNavBtn) homeNavBtn.classList.toggle("active", viewName === "home");

  if (viewName === "chat") {
    navLinks.forEach((b) => b.classList.remove("active"));
    if (!chatMessages.children.length) renderChatWelcome();
    window.scrollTo({ top: 0, behavior: "smooth" });
    setTimeout(() => chatInput.focus(), 120);
  }
}

function showHomeView() {
  activeGenre = "All";
  Array.from(genreStrip.children).forEach((c) => c.classList.toggle("active", c.textContent === "All"));
  navLinks.forEach((b) => b.classList.toggle("active", b.dataset.nav === "home"));
  setActiveView("home");
}

function openChatPage() {
  setActiveView("chat");
}

/* ---------- Clean Poster-First Movie Card (NO Big First Letter!) ---------- */
function createMovieCard(movie, index = 0, showReason = false) {
  const card = el("button", "movie-card");
  card.type = "button";
  card.style.setProperty("--i", String(Math.min(index, 14)));
  card.setAttribute("aria-label", `View details for ${movie.title}`);

  const frame = el("div", "poster-frame");
  const posterUrl = safeUrl(movie.poster_url);

  if (posterUrl) {
    const img = document.createElement("img");
    img.src = posterUrl;
    img.alt = `${movie.title} poster`;
    img.loading = "lazy";
    img.decoding = "async";
    img.referrerPolicy = "no-referrer";
    img.addEventListener("error", () => {
      img.remove();
      frame.append(el("div", "poster-fallback", movie.title));
    });
    frame.append(img);
  } else {
    frame.append(el("div", "poster-fallback", movie.title));
  }

  if (movie.vote_average && Number(movie.vote_average) > 0) {
    frame.append(el("span", "rating-chip", `★ ${Number(movie.vote_average).toFixed(1)}`));
  }

  const info = el("div", "card-info");
  info.append(el("h3", "card-title", movie.title || "Untitled"));
  const subParts = [movie.year, (movie.genres || "").split(",")[0]?.trim()].filter(Boolean);
  info.append(el("p", "card-sub", subParts.join(" · ") || "Bollywood"));

  if (showReason && movie.reason) {
    info.append(el("p", "card-reason", movie.reason));
  }

  card.append(frame, info);
  card.addEventListener("click", () => openMovieModal(movie));
  return card;
}

/* ---------- Featured Hero Spotlight ---------- */
function renderHero(index) {
  if (!featuredMovies.length) return;
  heroIndex = (index + featuredMovies.length) % featuredMovies.length;
  const m = featuredMovies[heroIndex];

  heroBadge.textContent = `✦ SPOTLIGHT #${heroIndex + 1} IN BOLLYWOOD`;
  heroTitle.textContent = m.title;

  heroMeta.replaceChildren();
  if (m.vote_average > 0) {
    heroMeta.append(el("span", "meta-pill rating", `★ ${Number(m.vote_average).toFixed(1)} / 10`));
  }
  if (m.year) heroMeta.append(el("span", "meta-pill", String(m.year)));
  if (m.runtime) heroMeta.append(el("span", "meta-pill", `${m.runtime} min`));
  (m.genres || "").split(",").map((g) => g.trim()).filter(Boolean).slice(0, 3).forEach((g) => {
    heroMeta.append(el("span", "meta-pill", g));
  });

  heroOverview.textContent = m.overview || m.tagline || "An unforgettable Bollywood classic.";
  const posterUrl = safeUrl(m.poster_url);
  if (posterUrl) {
    heroPosterImg.src = posterUrl;
    heroPosterImg.alt = `${m.title} poster`;
    heroBackdrop.style.backgroundImage = `url("${posterUrl}")`;
  }

  heroWatchBtn.onclick = () => openMovieModal(m);
  heroPosterCard.onclick = () => openMovieModal(m);
  heroSimilarBtn.onclick = () => {
    openChatPage();
    sendChatMessage(`Movies like ${m.title}`);
  };
  heroChatBtn.onclick = () => openChatPage();

  heroDots.replaceChildren();
  featuredMovies.forEach((_, idx) => {
    const dot = el("button", `hero-dot${idx === heroIndex ? " active" : ""}`);
    dot.type = "button";
    dot.setAttribute("aria-label", `Show featured movie ${idx + 1}`);
    dot.addEventListener("click", () => {
      renderHero(idx);
      restartHeroTimer();
    });
    heroDots.append(dot);
  });
}

function restartHeroTimer() {
  if (heroTimer) clearInterval(heroTimer);
  if (featuredMovies.length > 1) {
    heroTimer = setInterval(() => renderHero(heroIndex + 1), 7000);
  }
}

/* ---------- Netflix Category Rows (LARGE HEADINGS!) ---------- */
function renderCategoryRows(categories) {
  homeRows.replaceChildren();
  categories.forEach((cat) => {
    const section = el("section", "row-section");

    const header = el("div", "row-header");
    const titles = el("div", "");
    titles.append(el("h2", "row-title", cat.title));
    if (cat.subtitle) titles.append(el("p", "row-subtitle", cat.subtitle));

    const seeAll = el("button", "row-see-all", "See all →");
    seeAll.type = "button";
    seeAll.addEventListener("click", () => openCategoryBrowse(cat));
    header.append(titles, seeAll);

    const wrap = el("div", "carousel-wrap");
    const track = el("div", "movie-track");
    cat.movies.forEach((m, idx) => track.append(createMovieCard(m, idx, false)));

    const prev = el("button", "carousel-arrow prev", "‹");
    prev.type = "button";
    prev.setAttribute("aria-label", `Scroll ${cat.title} left`);
    prev.addEventListener("click", () => track.scrollBy({ left: -track.clientWidth * 0.8, behavior: "smooth" }));

    const next = el("button", "carousel-arrow next", "›");
    next.type = "button";
    next.setAttribute("aria-label", `Scroll ${cat.title} right`);
    next.addEventListener("click", () => track.scrollBy({ left: track.clientWidth * 0.8, behavior: "smooth" }));

    wrap.append(prev, track, next);
    section.append(header, wrap);
    homeRows.append(section);
  });
}

function renderGenreStrip(genres) {
  genreStrip.replaceChildren();
  const list = ["All", ...genres];
  list.forEach((g) => {
    const pill = el("button", `genre-pill${g === activeGenre ? " active" : ""}`, g);
    pill.type = "button";
    pill.addEventListener("click", () => {
      activeGenre = g;
      Array.from(genreStrip.children).forEach((c) => c.classList.toggle("active", c.textContent === g));
      if (g === "All") {
        showHomeView();
      } else {
        loadBrowse({ genre: g, sort: "popular", page: 1, title: `${g} Bollywood`, subtitle: `Top-rated ${g.toLowerCase()} movies with posters` });
      }
    });
    genreStrip.append(pill);
  });
}

function openCategoryBrowse(cat) {
  if (cat.id === "latest") {
    loadBrowse({ sort: "latest", page: 1, title: cat.title, subtitle: cat.subtitle });
  } else if (cat.id === "90s") {
    loadBrowse({ decade: 1990, sort: "popular", page: 1, title: cat.title, subtitle: cat.subtitle });
  } else if (cat.id === "2000s") {
    loadBrowse({ decade: 2000, sort: "popular", page: 1, title: cat.title, subtitle: cat.subtitle });
  } else if (cat.id === "trending") {
    loadBrowse({ sort: "popular", page: 1, title: cat.title, subtitle: cat.subtitle });
  } else {
    const map = { comedy: "Comedy", romance: "Romance", family: "Family", thriller: "Thriller", action: "Action", crime: "Crime" };
    loadBrowse({ genre: map[cat.id] || "", sort: "popular", page: 1, title: cat.title, subtitle: cat.subtitle });
  }
}

async function loadBrowse(params) {
  setActiveView("browse");
  browseTitle.textContent = params.title || "Explore Bollywood";
  browseSubtitle.textContent = params.subtitle || "Loading movies…";
  browseGrid.replaceChildren(el("div", "empty-state", "Loading movies…"));
  browsePagination.hidden = true;
  window.scrollTo({ top: 0, behavior: "smooth" });

  const qs = new URLSearchParams();
  if (params.genre) qs.set("genre", params.genre);
  if (params.decade) qs.set("decade", String(params.decade));
  if (params.q) qs.set("q", params.q);
  qs.set("sort", params.sort || "popular");
  qs.set("page", String(params.page || 1));
  qs.set("page_size", "18");

  try {
    const res = await fetch(`${API_BASE_URL}/api/browse?${qs.toString()}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    browseGrid.replaceChildren();
    if (!data.movies.length) {
      browseGrid.append(el("div", "empty-state", "No movies found for this filter. Try another search or open the AI Chatbox!"));
      browsePagination.hidden = true;
      return;
    }

    data.movies.forEach((m, idx) => browseGrid.append(createMovieCard(m, idx, false)));
    browseSubtitle.textContent = `${data.total.toLocaleString()} movies found · Page ${data.page} of ${data.total_pages}`;
    renderPaginationBar(browsePagination, data.page, data.total_pages, data.total, 18, (nextPage) => {
      loadBrowse({ ...params, page: nextPage });
    });
  } catch {
    browseGrid.replaceChildren(el("div", "empty-state", "Couldn't load movies right now. Please try again."));
  }
}

function renderPaginationBar(container, currentPage, totalPages, totalItems, pageSize, onChange) {
  if (totalPages <= 1) {
    container.hidden = true;
    container.replaceChildren();
    return;
  }
  container.hidden = false;
  container.replaceChildren();

  const prev = el("button", "page-btn", "← Prev");
  prev.type = "button";
  prev.disabled = currentPage <= 1;
  prev.addEventListener("click", () => onChange(currentPage - 1));
  container.append(prev);

  const windowStart = Math.max(1, currentPage - 2);
  const windowEnd = Math.min(totalPages, windowStart + 4);
  for (let p = windowStart; p <= windowEnd; p++) {
    const btn = el("button", `page-btn${p === currentPage ? " active" : ""}`, String(p));
    btn.type = "button";
    btn.addEventListener("click", () => onChange(p));
    container.append(btn);
  }

  const next = el("button", "page-btn", "Next →");
  next.type = "button";
  next.disabled = currentPage >= totalPages;
  next.addEventListener("click", () => onChange(currentPage + 1));
  container.append(next);

  const startItem = (currentPage - 1) * pageSize + 1;
  const endItem = Math.min(currentPage * pageSize, totalItems);
  container.append(el("span", "page-count", `${startItem}–${endItem} of ${totalItems}`));
}

/* ---------- Movie Details Modal ---------- */
async function openMovieModal(movie) {
  modalContent.replaceChildren();
  const top = el("div", "modal-top");

  const posterWrap = el("div", "modal-poster");
  const pUrl = safeUrl(movie.poster_url);
  if (pUrl) {
    const img = document.createElement("img");
    img.src = pUrl;
    img.alt = `${movie.title} poster`;
    img.referrerPolicy = "no-referrer";
    posterWrap.append(img);
  } else {
    posterWrap.append(el("div", "poster-fallback", movie.title));
  }

  const details = el("div", "modal-details");
  details.append(el("h2", "modal-title", movie.title));

  const meta = el("div", "modal-meta");
  if (movie.vote_average > 0) meta.append(el("span", "meta-pill rating", `★ ${Number(movie.vote_average).toFixed(1)}`));
  if (movie.year) meta.append(el("span", "meta-pill", String(movie.year)));
  if (movie.runtime) meta.append(el("span", "meta-pill", `${movie.runtime} min`));
  details.append(meta);

  const genres = el("div", "modal-genres");
  (movie.genres || "").split(",").map((g) => g.trim()).filter(Boolean).forEach((g) => {
    genres.append(el("span", "genre-tag", g));
  });
  details.append(genres);

  if (movie.reason) {
    details.append(el("p", "modal-reason", movie.reason));
  }
  details.append(el("p", "modal-overview", movie.overview || "No overview available."));

  const credits = el("div", "modal-credits");
  if (movie.director) credits.append(el("div", "", `Director: ${movie.director}`));
  if (movie.cast) credits.append(el("div", "", `Cast: ${movie.cast}`));
  details.append(credits);

  const actions = el("div", "hero-actions");
  const askMore = el("button", "btn-secondary", "✦ Ask AI for Similar Films");
  askMore.type = "button";
  askMore.addEventListener("click", () => {
    closeMovieModal();
    openChatPage();
    sendChatMessage(`Movies like ${movie.title}`);
  });
  actions.append(askMore);
  details.append(actions);

  top.append(posterWrap, details);
  modalContent.append(top);

  const similarWrap = el("div", "modal-similar");
  similarWrap.append(el("h3", "", "More Like This"));
  const simGrid = el("div", "modal-similar-grid");
  simGrid.append(el("p", "card-sub", "Finding similar movies…"));
  similarWrap.append(simGrid);
  modalContent.append(similarWrap);

  movieModal.hidden = false;
  document.body.style.overflow = "hidden";
  modalClose.focus();

  if (movie.movie_id) {
    try {
      const res = await fetch(`${API_BASE_URL}/api/movie/${movie.movie_id}`);
      if (!res.ok) return;
      const data = await res.json();
      if (data.movie) {
        if (!movie.overview && data.movie.overview) {
          details.querySelector(".modal-overview").textContent = data.movie.overview;
        }
        if (!movie.cast && data.movie.cast) {
          credits.replaceChildren();
          if (data.movie.director) credits.append(el("div", "", `Director: ${data.movie.director}`));
          if (data.movie.cast) credits.append(el("div", "", `Cast: ${data.movie.cast}`));
        }
      }
      simGrid.replaceChildren();
      if (Array.isArray(data.similar) && data.similar.length) {
        data.similar.forEach((sm, idx) => simGrid.append(createMovieCard(sm, idx, false)));
      } else {
        similarWrap.hidden = true;
      }
    } catch {
      similarWrap.hidden = true;
    }
  } else {
    similarWrap.hidden = true;
  }
}

function closeMovieModal() {
  movieModal.hidden = true;
  document.body.style.overflow = "";
}

modalClose.addEventListener("click", closeMovieModal);
movieModal.addEventListener("click", (e) => {
  if (e.target === movieModal) closeMovieModal();
});

/* ---------- FULL-PAGE AI CHATBOX ---------- */
function renderChatWelcome() {
  chatMessages.replaceChildren();
  const msg = el("div", "chat-msg assistant");
  msg.append(el("div", "chat-bubble", "Hey movie bestie! ♡ Ask me for any mood, story trope, setting, or Bollywood movie — I'll understand the story and pick the prettiest matches for you (English ya Hinglish)!"));
  const chips = el("div", "chat-chips");
  CHAT_SUGGESTIONS.forEach((text) => {
    const chip = el("button", "chat-chip", `✦ ${text}`);
    chip.type = "button";
    chip.addEventListener("click", () => sendChatMessage(text));
    chips.append(chip);
  });
  msg.append(chips);
  chatMessages.append(msg);
}

function scrollChatBottom() {
  requestAnimationFrame(() => {
    window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" });
  });
}

function renderChatRecs(reply, movies) {
  const msg = el("div", "chat-msg assistant");
  msg.append(el("div", "chat-bubble", reply || "Here are my picks for you:"));

  if (Array.isArray(movies) && movies.length) {
    const grid = el("div", "chatpage-movie-grid");
    const pager = el("div", "pagination-bar");
    const totalPages = Math.ceil(movies.length / CHAT_PAGE_SIZE);

    const drawPage = (pageNum, doScroll = false) => {
      const start = (pageNum - 1) * CHAT_PAGE_SIZE;
      grid.replaceChildren();
      movies.slice(start, start + CHAT_PAGE_SIZE).forEach((m, i) => {
        grid.append(createMovieCard(m, i, true));
      });
      renderPaginationBar(pager, pageNum, totalPages, movies.length, CHAT_PAGE_SIZE, (np) => {
        drawPage(np, true);
      });
      if (doScroll) {
        msg.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    };

    drawPage(1, false);
    msg.append(grid);
    if (totalPages > 1) msg.append(pager);
  }

  chatMessages.append(msg);
  scrollChatBottom();
}

async function sendChatMessage(raw) {
  const message = String(raw || "").trim();
  if (!message || chatLoading) return;

  chatHistory.push({ role: "user", content: message });
  const userMsg = el("div", "chat-msg user");
  userMsg.append(el("div", "chat-bubble", message));
  chatMessages.append(userMsg);
  chatInput.value = "";
  chatInput.style.height = "auto";

  chatLoading = true;
  chatSendBtn.disabled = true;
  const reqId = ++chatReqId;
  const controller = new AbortController();
  chatController = controller;

  const typing = el("div", "chat-msg assistant");
  const tb = el("div", "chat-bubble typing-bubble");
  tb.append(el("span", "typing-dot"), el("span", "typing-dot"), el("span", "typing-dot"));
  typing.append(tb);
  chatMessages.append(typing);
  scrollChatBottom();

  const timer = setTimeout(() => controller.abort(), CHAT_TIMEOUT_MS);
  try {
    const res = await fetch(`${API_BASE_URL}/api/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history: chatHistory.slice(-12) }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (reqId !== chatReqId) return;

    typing.remove();
    chatHistory.push({ role: "assistant", content: data.reply || "" });
    renderChatRecs(data.reply, data.movies || []);
  } catch {
    if (reqId !== chatReqId) return;
    typing.remove();
    const err = el("div", "chat-msg assistant");
    err.append(el("div", "chat-bubble", "Oops! Couldn't get AI picks just now. Please try again."));
    chatMessages.append(err);
    scrollChatBottom();
  } finally {
    clearTimeout(timer);
    if (reqId === chatReqId) {
      chatLoading = false;
      chatSendBtn.disabled = false;
      chatController = null;
    }
  }
}

openChatBtn.addEventListener("click", openChatPage);
if (homeNavBtn) {
  homeNavBtn.addEventListener("click", () => {
    searchInput.value = "";
    showHomeView();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
}
chatBackHomeBtn.addEventListener("click", showHomeView);
newChatBtn.addEventListener("click", () => {
  chatReqId++;
  if (chatController) chatController.abort();
  chatHistory = [];
  chatLoading = false;
  chatSendBtn.disabled = false;
  renderChatWelcome();
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendChatMessage(chatInput.value);
});
chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});
chatInput.addEventListener("input", () => {
  chatInput.style.height = "auto";
  chatInput.style.height = `${Math.min(chatInput.scrollHeight, 120)}px`;
});

/* ---------- Navigation & Live Search ---------- */
brandHome.addEventListener("click", (e) => {
  e.preventDefault();
  searchInput.value = "";
  showHomeView();
  window.scrollTo({ top: 0, behavior: "smooth" });
});

clearBrowseBtn.addEventListener("click", () => {
  searchInput.value = "";
  showHomeView();
  window.scrollTo({ top: 0, behavior: "smooth" });
});

navLinks.forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.nav;
    navLinks.forEach((b) => b.classList.toggle("active", b === btn));
    searchInput.value = "";
    if (mode === "home") {
      showHomeView();
      window.scrollTo({ top: 0, behavior: "smooth" });
    } else if (mode === "latest") {
      loadBrowse({ sort: "latest", page: 1, title: "Latest Releases", subtitle: "Fresh Hindi cinema sorted newest first" });
    } else if (mode === "top") {
      loadBrowse({ sort: "rating", page: 1, title: "Top Rated Bollywood", subtitle: "Highest IMDb-weighted ratings" });
    } else if (mode === "90s") {
      loadBrowse({ decade: 1990, sort: "popular", page: 1, title: "Golden 90s Classics", subtitle: "Unforgettable hits from 1990–1999" });
    } else {
      loadBrowse({ sort: "popular", page: 1, title: "Explore All Bollywood", subtitle: "Browse our full curated catalogue" });
    }
  });
});

searchInput.addEventListener("input", () => {
  clearTimeout(searchDebounce);
  const q = searchInput.value.trim();
  if (!q) {
    showHomeView();
    return;
  }
  searchDebounce = setTimeout(() => {
    loadBrowse({ q, sort: "popular", page: 1, title: `Results for "${q}"`, subtitle: "Matching title, cast, director, or genre" });
  }, 260);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !movieModal.hidden) closeMovieModal();
});

/* ---------- Boot Home Page ---------- */
async function init() {
  try {
    const res = await fetch(`${API_BASE_URL}/api/home`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    featuredMovies = data.featured || [];
    if (data.total_movies) footerCount.textContent = data.total_movies.toLocaleString();
    renderHero(0);
    restartHeroTimer();
    renderGenreStrip(data.genres || []);
    renderCategoryRows(data.categories || []);
  } catch {
    homeRows.replaceChildren(el("div", "empty-state", "Failed to load movies. Make sure the server is running."));
  }
}

init();
