# RivalScope AI

A source-grounded competitor research agent built with FastAPI, LangChain, local vector embeddings (`fastembed`), hybrid retrieval, structured fact extraction, review sentiment/topic analysis, research-versioned caching, and an offline evaluation suite.

## Problem Statement
Manual competitor research is repetitive and messy—you have to check pricing, features, target audiences, FAQs/policies, and customer reviews across multiple sites without mixing up facts or losing citations. RivalScope AI organizes public competitor pages and uploaded customer reviews into a saved project, extracts verifiable facts with exact quotes, tracks report coverage, and guides you with targeted follow-up questions.

## Architecture

```mermaid
flowchart LR
    UI["Web Dashboard (index.html)"] --> API["FastAPI Backend (app/main.py)"]
    API --> Collect["Collector & Chunker (app/collect.py)"]
    API --> Reviews["Review Sentiment & Topics (app/reviews.py)"]
    API --> Extract["Fact Extraction & Citation Validator (app/extract.py)"]
    API --> RAG["Hybrid RAG, Checklist & Cache (app/rag.py)"]
    RAG --> LC["LangChain Retriever & LCEL Chain (app/chain.py)"]
    LC --> LLM["OpenRouter / OpenAI-compatible API"]
    Collect & Reviews & Extract & RAG --> DB["SQLite (marketscout.db)"]
```

## End-to-End Pipeline

```mermaid
flowchart TD
    A["Create / Edit Project + 1-5 Competitor URLs"] --> B["7-Step Research Plan (Job State Machine)"]
    B --> C["Collect Webpages + Discover Subpages (robots.txt + SSRF safe)"]
    C --> D["Clean HTML & Paragraph-Aware Chunking"]
    D --> E["Local Embeddings (fastembed all-MiniLM-L6-v2)"]
    E --> F["Structured Fact Extraction (Pydantic + Source URL Guard)"]
    D --> G["Review CSV Sentiment & Topic Analysis"]
    F & G --> H["Hybrid RAG Chat + Citation Validation + Versioned Cache"]
    H --> I["Targeted Follow-up Questions (Skip / Stop) -> Full .md Export"]
```

## Main Features
- **Saved Projects & Editing:** Create, reopen, edit (`PATCH /projects/{id}`), and delete projects (`localStorage` auto-restore + `research_version` tracking).
- **Competitor Management:** Dedicated `competitors` table with homepage/pricing/features/FAQ slots, URL deduplication, and per-competitor status.
- **7-Step Research Plan & State Machine:** `POST /projects/{id}/run` tracks explicit states (`CREATED → PLANNING → VALIDATING → COLLECTING → EXTRACTING → ANALYZING_REVIEWS → GENERATING_REPORT → VALIDATING_REPORT → COMPLETED / PARTIALLY_COMPLETED / FAILED`).
- **Safe Multi-Source Collection:** SSRF validation, `robots.txt` check, response-size cap, HTTP status tracking, subpage discovery (`/pricing`, `/features`, `/faq`, policies), SEO noise filtering, review CSV upload (with custom column mapping), and manual text paste fallback.
- **Structured Fact Extraction:** Pydantic-validated `ExtractedFact` schema (`category`, `claim`, `evidence`, `source_id`, `source_url`, `evidence_level`) with strict canonical URL checking (LLM cannot invent URLs) and heuristic fallback when rate-limited.
- **Review Sentiment & Topic Analysis:** Per-review sentiment (`positive`/`neutral`/`negative`), negation handling, topic tagging (`price`, `usability`, `support`, `quality`, `delivery`, `reliability`, `features`), theme counts, complaints, and feature requests.
- **LangChain Hybrid RAG & Citation Validation:** Custom `MarketScoutHybridRetriever(BaseRetriever)` combining `all-MiniLM-L6-v2` cosine similarity + keyword/phrase scoring + per-URL balancing, wired into `ChatPromptTemplate | ChatOpenAI`.
- **Guided Follow-Ups & Full Export:** 7-section report readiness checklist, AI-tailored + fallback follow-ups with **Skip** persistence, and downloadable `.md` reports clearly separating *Verified facts*, *Customer signals*, *AI interpretations*, and *Opportunity hypotheses*.
- **Research-Versioned Cache:** Exact SHA-256 key `(project_id + research_version + prompt_version + sources_fingerprint + model + normalized_question)` with instant hits, `force_refresh`, stats, and automatic invalidation on source updates.
- **Observability & Metrics:** Logs latency, cache hits/misses, retrieved chunks, token usage (when provided), prompt versions, and errors (never API keys) with `/projects/{id}/metrics` and `/projects/{id}/activity`.

## Technology Stack
- **Backend:** Python 3.12, FastAPI, Pydantic v2, SQLite (WAL/indexed tables, auto-migrated)
- **AI / RAG:** LangChain (`langchain-core`, `langchain-openai`), `fastembed` (`sentence-transformers/all-MiniLM-L6-v2`), NumPy
- **Collection:** `httpx`, `trafilatura`, built-in `html.parser` & `csv`
- **Frontend:** Responsive dark single-page UI (`app/static/index.html`) served directly by FastAPI (decoupled via CORS so a React/Next.js frontend can be hosted on Vercel against `CORS_ORIGINS`)

## Measured Evaluation Results
Run reproducibly via `.venv\Scripts\python.exe eval\run_eval.py` against [data/evaluation_questions.json](data/evaluation_questions.json) (results saved to `eval/last_results.json`):

| Metric | Measured Value | Test Set Size |
| :--- | :---: | :---: |
| `retrieval_recall_at_3` | **1.000** | 10 questions |
| `retrieval_precision_at_5` | **0.445** | 10 questions |
| `mrr` | **1.000** | 10 questions |
| `pricing_exact_match` | **1.000** | 5 values |
| `feature_fact_f1` | **0.889** | 5 facts |
| `sentiment_f1` (macro) | **1.000** | 10 reviews |
| `topic_accuracy` | **1.000** | 10 reviews |
| `citation_accuracy` | **1.000** | 5 checks |
| `unsupported_answer_rate` | **0.400** *(2 intentionally invalid/missing cases)* | 5 checks |
| `cache_hit_rate` (4 repeat lookups) | **0.750** | 4 lookups |

> **Note:** On the small offline benchmark each question has 1 target source, so `retrieval_precision_at_5` naturally caps below 1.0 when additional chunks pass the relevance floor.

## Local Setup

Windows (PowerShell):
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

### Environment Variables (`.env`)
| Variable | Purpose |
| :--- | :--- |
| `LLM_BASE_URL` | OpenAI-compatible base URL (e.g. `https://openrouter.ai/api/v1`) |
| `LLM_API_KEY` | Backend-only API key (never exposed to frontend) |
| `LLM_MODEL` | Chat-completions model ID (e.g. `z-ai/glm-5.3:free`, `google/gemma-4-26b-a4b-it:free`) |
| `EMBEDDING_MODEL` | Optional override (default: `sentence-transformers/all-MiniLM-L6-v2`) |
| `CORS_ORIGINS` | Comma-separated allowed origins for separate frontend hosting |
| `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS` | Configurable chunking window (default `180` / `30`) |
| `MAX_FETCH_BYTES` | Max fetched HTML size in bytes (default `2097152`) |
| `LOG_LEVEL` | Logging verbosity (default `INFO`) |

### Run Backend & UI
```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Web UI: `http://127.0.0.1:8000/`
- API Docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

### Run Tests & Evaluation
```powershell
.venv\Scripts\python.exe eval\run_eval.py
```
And run the unit/integration test suite in [tests/test_core.py](tests/test_core.py) (compatible with `pytest` once installed, or Python directly).

Sample review dataset included at [data/sample_reviews.csv](data/sample_reviews.csv).

## What I Built Myself
- Research workflow & 7-step job state machine
- Persistent competitor memory & research versioning
- Structured fact extraction (Pydantic + canonical source URL guard)
- Review CSV sentiment & topic analyzer with custom column mapping
- LangChain hybrid RAG pipeline (`BaseRetriever` + LCEL + `ChatOpenAI`)
- Citation validation & report readiness checklist
- Targeted follow-up question engine with skip persistence
- Research-versioned & prompt-versioned exact cache
- Observability trace log, metrics endpoint & user feedback
- Offline evaluation harness & unit/integration tests

## Limitations & Future Improvements
- **Static HTML collection:** JavaScript-heavy/bot-protected sites (like Amazon) require pasting text or uploading a CSV; optional Playwright fallback can be added later.
- **SQLite vs. Postgres:** Uses SQLite for zero-setup portfolio demos; swap to PostgreSQL + `pgvector` and SQLAlchemy/Alembic for multi-user cloud scale.
- **Lexicon-based sentiment:** Current review classifier uses rating + lexicon rules for speed and zero API cost; upgrading to a fine-tuned transformer sentiment model is a natural next step.
- **Frontend framework:** Currently a zero-build single-page dashboard served by FastAPI; CORS is pre-configured for deploying a separate Next.js/React dashboard to Vercel.
- **Cleanup note:** Remove the older duplicate `marketscout-ai/marketscout-ai/` subfolder if no longer needed.

## Interview Explanation
> RivalScope AI is a competitor-research agent for small businesses and founders. A user creates a saved project with a business idea and 1–5 competitor URLs, runs a 7-step research plan with explicit job states, collects public webpages and subpages, analyzes uploaded customer review CSVs for sentiment and themes, extracts Pydantic-validated facts with verbatim quotes and canonical source URLs, and indexes everything locally with embeddings. A LangChain hybrid RAG pipeline retrieves evidence across semantic and keyword signals, validates citations, tracks missing report sections, and asks targeted follow-up questions with skip/stop controls. Every answer uses a research-versioned and prompt-versioned cache that automatically invalidates when sources change, and the entire pipeline is backed by observability metrics, automated tests, and a reproducible evaluation suite.
