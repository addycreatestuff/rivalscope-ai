import hashlib
import json
import os
import re
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

try:
    from fastembed import TextEmbedding
    _HAS_FASTEMBED = True
except ImportError:
    TextEmbedding = None
    _HAS_FASTEMBED = False

from .chain import (
    MarketScoutHybridRetriever,
    build_llm,
    build_qa_chain,
    docs_to_sources,
    extract_api_error,
    format_docs,
)
from .db import db
from .extract import validate_citations
from .prompts import CHAT_PROMPT_VERSION, CHAT_SYSTEM_PROMPT, FOLLOW_UP_MARKER

MIN_VEC_SCORE = 0.22
MIN_SCORE = 0.22
EMBEDDING_MODEL = (
    os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    if _HAS_FASTEMBED
    else "lightweight-hash-384"
)

REPORT_DIMENSIONS = [
    {
        "key": "pricing",
        "label": "Pricing & Offers",
        "keywords": ("price", "pricing", "cost", "plan", "fee", "discount", "emi", "rupee", "free", "trial", "offer", "cashback", "cheapest", "expensive"),
        "question": "What exact pricing, plans, discounts, cashback, or EMI/payment offers are mentioned across competitors?",
        "why": "Benchmark pricing tiers, hidden fees, and promos against your own offer.",
        "tip": "",
    },
    {
        "key": "features",
        "label": "Features & Value Prop",
        "keywords": ("feature", "offering", "service", "membership", "plus", "prime", "delivery", "product", "benefit", "unique", "selling", "differentiator"),
        "question": "What core features, memberships, and key differentiators does each competitor highlight?",
        "why": "Map competitor strengths so you can pick a clear wedge.",
        "tip": "",
    },
    {
        "key": "faqs",
        "label": "FAQs & Policies",
        "keywords": ("faq", "policy", "return", "refund", "exchange", "warranty", "cancel", "support", "safety", "shipping", "guarantee", "terms"),
        "question": "What FAQs, return/refund policies, warranty terms, exchange rules, and support promises are stated?",
        "why": "Spot buyer objections and policy friction competitors already address (or miss).",
        "tip": "If missing, crawl or paste the competitor's /faq, /returns, or /warranty page in Step 2.",
    },
    {
        "key": "good_reviews",
        "label": "Good Reviews (Strengths)",
        "keywords": ("good review", "positive", "praise", "love", "liked", "pros", "4 star", "5 star", "strength", "best part", "happy customer", "satisfied"),
        "question": "What do positive customer reviews praise most (specific features, quality, delivery, value, or support)? Quote exact examples.",
        "why": "Know the table-stakes qualities customers love and expect from your product.",
        "tip": "Upload a competitor review CSV in Step 2 for real positive customer quotes.",
    },
    {
        "key": "bad_reviews",
        "label": "Bad Reviews (Pain Points)",
        "keywords": ("bad review", "negative", "complaint", "complain", "cons", "disliked", "issue", "problem", "worst", "1 star", "2 star", "3 star", "flaw", "bug", "late", "damaged"),
        "question": "What are the recurring complaints and negative review pain points (defects, delays, pricing, support, sizing, bugs)? Quote exact examples.",
        "why": "Turn competitor weaknesses directly into your product roadmap.",
        "tip": "Upload a competitor review CSV in Step 2 to capture real low-rating complaints.",
    },
    {
        "key": "traffic",
        "label": "Traffic & Reach Signals",
        "keywords": ("traffic", "visitor", "visits", "seo", "search", "reach", "scale", "users", "downloads", "channel", "popularity", "market share", "ranking", "social", "growth"),
        "question": "What traffic, user scale, audience reach, popular categories, or growth signals appear in the collected sources?",
        "why": "Estimate how big each competitor is and where their demand comes from.",
        "tip": "Web pages rarely publish exact traffic — paste Similarweb/Semrush/Play Store stats in Step 2 if needed.",
    },
    {
        "key": "improvements",
        "label": "Product Improvements",
        "keywords": ("improve", "improvement", "opportunity", "gap", "beat", "build", "mvp", "roadmap", "recommend", "strategy", "should i", "better than", "advantage"),
        "question": "Based on competitor strengths, missing policies, and bad review complaints, what specific product improvements should I build to win customers?",
        "why": "Convert raw research into concrete actions to make your product better.",
        "tip": "",
    },
]

_DIM_BY_KEY = {d["key"]: d for d in REPORT_DIMENSIONS}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "have", "has", "how", "i", "in", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "should", "tell", "that", "the", "their",
    "them", "there", "these", "they", "this", "to", "us", "was", "we", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
    "about", "give", "compare", "list", "show", "any", "all", "more", "most",
}


@lru_cache
def model():
    if not _HAS_FASTEMBED:
        return None
    return TextEmbedding(EMBEDDING_MODEL)


def _hash_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    """Zero-dependency normalized feature-hashing vectors for serverless environments."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        toks = _tokens(txt or "")
        if not toks:
            toks = re.findall(r"[a-z0-9]+", (txt or "").lower())
        bigrams = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for tok in toks + bigrams:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
            idx = h % dim
            sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
            mat[row_idx, idx] += sign
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def embed(texts):
    if _HAS_FASTEMBED:
        v = np.array(list(model().embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return v / norms
    return _hash_embed(list(texts))


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9₹$€£]+", text.lower()) if len(w) > 1 and w not in STOPWORDS]


def _lexical_score(query_tokens: list[str], query_phrase: str, text: str) -> float:
    if not query_tokens:
        return 0.0
    lower = text.lower()
    chunk_tokens = set(_tokens(lower))
    matched = sum(1 for t in query_tokens if t in chunk_tokens or (len(t) >= 4 and t in lower))
    coverage = matched / len(query_tokens)
    phrase_bonus = 0.2 if len(query_phrase) >= 6 and query_phrase in lower else 0.0
    return min(1.0, coverage + phrase_bonus)


def get_research_version(project_id: str) -> int:
    with db() as con:
        row = con.execute("SELECT COALESCE(research_version, 1) FROM projects WHERE id=?", [project_id]).fetchone()
    return int(row[0]) if row else 1


def bump_research_version(project_id: str) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        con.execute(
            "UPDATE projects SET research_version = COALESCE(research_version, 1) + 1, updated_at = ? WHERE id=?",
            [now, project_id],
        )
        row = con.execute("SELECT COALESCE(research_version, 1) FROM projects WHERE id=?", [project_id]).fetchone()
    return int(row[0]) if row else 1


def record_activity(
    project_id: str,
    operation: str,
    model_name: str | None = None,
    prompt_version: str | None = None,
    latency_ms: int = 0,
    cache_hit: bool = False,
    retrieved_chunks: int = 0,
    source_ids: list[str] | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    job_id: str | None = None,
    error: str | None = None,
):
    """Record observability trace (never logs API keys or secrets)."""
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        con.execute(
            "INSERT INTO activity_events("
            "id, project_id, job_id, operation, model, prompt_version, input_tokens, output_tokens, "
            "latency_ms, cache_hit, retrieved_chunks, source_ids_json, error, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                uuid.uuid4().hex, project_id, job_id, operation, model_name, prompt_version,
                input_tokens, output_tokens, int(latency_ms), 1 if cache_hit else 0,
                int(retrieved_chunks), json.dumps(source_ids or []), (error or "")[:500] or None, now,
            ],
        )


def list_activity(project_id: str, limit: int = 40) -> list[dict]:
    with db() as con:
        rows = con.execute(
            "SELECT id, job_id, operation, model, prompt_version, input_tokens, output_tokens, "
            "latency_ms, cache_hit, retrieved_chunks, source_ids_json, error, created_at "
            "FROM activity_events WHERE project_id=? ORDER BY created_at DESC LIMIT ?",
            [project_id, limit],
        ).fetchall()
    return [
        {
            "id": r[0], "job_id": r[1], "operation": r[2], "model": r[3], "prompt_version": r[4],
            "input_tokens": r[5], "output_tokens": r[6], "latency_ms": r[7],
            "cache_hit": bool(r[8]), "retrieved_chunks": r[9],
            "source_ids": json.loads(r[10]) if r[10] else [], "error": r[11], "created_at": r[12],
        }
        for r in rows
    ]


def get_metrics(project_id: str) -> dict:
    with db() as con:
        q_row = con.execute(
            "SELECT COUNT(*), SUM(CASE WHEN cache_hit=1 THEN 1 ELSE 0 END), "
            "AVG(latency_ms), AVG(retrieved_chunks) "
            "FROM activity_events WHERE project_id=? AND operation='ask'",
            [project_id],
        ).fetchone()
        failed_jobs = con.execute(
            "SELECT COUNT(*) FROM research_jobs WHERE project_id=? AND state='FAILED'",
            [project_id],
        ).fetchone()[0]
        completed_jobs = con.execute(
            "SELECT COUNT(*) FROM research_jobs WHERE project_id=? AND state IN ('COMPLETED', 'PARTIALLY_COMPLETED')",
            [project_id],
        ).fetchone()[0]
        facts_count = con.execute("SELECT COUNT(*) FROM facts WHERE project_id=?", [project_id]).fetchone()[0]
        reviews_count = con.execute("SELECT COUNT(*) FROM reviews WHERE project_id=?", [project_id]).fetchone()[0]
        cache_entries = con.execute("SELECT COUNT(*) FROM question_cache WHERE project_id=?", [project_id]).fetchone()[0]

    total_q = int(q_row[0] or 0)
    cache_hits = int(q_row[1] or 0)
    return {
        "total_questions": total_q,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / total_q, 3) if total_q else 0.0,
        "avg_response_time_ms": round(float(q_row[2] or 0.0), 1),
        "avg_retrieved_chunks": round(float(q_row[3] or 0.0), 2),
        "failed_jobs": int(failed_jobs or 0),
        "completed_reports": int(completed_jobs or 0),
        "facts_count": int(facts_count or 0),
        "reviews_count": int(reviews_count or 0),
        "cache_entries": int(cache_entries or 0),
        "research_version": get_research_version(project_id),
        "prompt_version": CHAT_PROMPT_VERSION,
        "embedding_model": EMBEDDING_MODEL,
    }


def search(project_id, query, url=None, source_type=None, k=4, per_url_balance=False):
    sql = (
        "SELECT c.url, c.text, c.vec, s.source_type, s.label, COALESCE(c.source_id, 'legacy:' || c.url) "
        "FROM chunks c LEFT JOIN sources s ON c.source_id = s.id "
        "WHERE c.project_id=?"
    )
    args = [project_id]
    if url:
        sql, args = sql + " AND c.url=?", args + [url]
    if source_type:
        sql, args = sql + " AND COALESCE(s.source_type, 'web')=?", args + [source_type]
    with db() as con:
        rows = con.execute(sql, args).fetchall()
    if not rows:
        return []
    q = embed([query])[0]
    q_tokens = list(dict.fromkeys(_tokens(query)))
    q_phrase = " ".join(q_tokens)

    scored = []
    for u, t, v, stype, label, sid in rows:
        if len(t.strip()) < 40:
            continue
        vec_score = float(np.frombuffer(v, np.float32) @ q)
        lex_score = _lexical_score(q_tokens, q_phrase, t)
        hybrid = 0.65 * vec_score + 0.35 * lex_score
        if hybrid >= MIN_SCORE and (vec_score >= MIN_VEC_SCORE or lex_score >= 0.34):
            scored.append({
                "source_id": sid,
                "url": u,
                "text": t,
                "source_type": stype or "web",
                "label": label or u,
                "score": round(hybrid, 3),
                "vec_score": round(vec_score, 3),
                "lex_score": round(lex_score, 3),
            })

    scored.sort(key=lambda h: h["score"], reverse=True)
    if not per_url_balance or url:
        return scored[:k]

    by_url = defaultdict(list)
    for h in scored:
        by_url[h["url"]].append(h)

    picked = []
    picked_keys = set()
    round_idx = 0
    while len(picked) < k:
        added = False
        for u in by_url:
            if round_idx < len(by_url[u]):
                item = by_url[u][round_idx]
                key = (item["url"], item["text"])
                if key not in picked_keys:
                    picked.append(item)
                    picked_keys.add(key)
                    added = True
                    if len(picked) >= k:
                        break
        if not added:
            break
        round_idx += 1
    picked.sort(key=lambda h: h["score"], reverse=True)
    return picked


def infer_category(question: str) -> str:
    q = (question or "").lower()
    if any(k in q for k in ("bad review", "negative", "complaint", "complain", "pain point", "cons", "disliked", "1 star", "2 star", "3 star", "flaw")):
        return "bad_reviews"
    if any(k in q for k in ("good review", "positive", "praise", "pros", "love", "liked", "4 star", "5 star", "strength")):
        return "good_reviews"
    if any(k in q for k in ("traffic", "visitor", "visits", "seo", "reach", "scale", "market share", "ranking")):
        return "traffic"
    if any(k in q for k in ("faq", "policy", "return", "refund", "warranty", "exchange")):
        return "faqs"
    if any(k in q for k in ("improve", "improvement", "beat", "gap", "roadmap", "opportunity", "better than")):
        return "improvements"
    if any(k in q for k in ("price", "pricing", "cost", "plan", "fee", "emi", "discount", "cheapest", "cashback")):
        return "pricing"
    if any(k in q for k in ("feature", "membership", "benefit", "offering", "service", "differentiator")):
        return "features"
    best_key, best_hits = "general", 0
    for d in REPORT_DIMENSIONS:
        hits = sum(1 for kw in d["keywords"] if kw in q)
        if hits > best_hits:
            best_key, best_hits = d["key"], hits
    return best_key


def _normalize_question(question: str) -> str:
    return " ".join((question or "").lower().strip().split())


def skip_followup(project_id: str, category: str, question: str):
    now = datetime.now(timezone.utc).isoformat()
    qnorm = _normalize_question(question)
    with db() as con:
        con.execute(
            "INSERT OR REPLACE INTO skipped_followups(project_id, category, question_norm, created_at) VALUES (?,?,?,?)",
            [project_id, category or "general", qnorm, now],
        )


def get_coverage(project_id: str) -> dict:
    with db() as con:
        rows = con.execute("SELECT category FROM findings WHERE project_id=?", [project_id]).fetchall()
        skipped_rows = con.execute("SELECT category, question_norm FROM skipped_followups WHERE project_id=?", [project_id]).fetchall()
        src_types = {r[0] for r in con.execute("SELECT DISTINCT source_type FROM sources WHERE project_id=?", [project_id]).fetchall()}
    covered = {r[0] for r in rows if r[0] in _DIM_BY_KEY}
    skipped_cats = {r[0] for r in skipped_rows if r[0] in _DIM_BY_KEY}
    checklist = []
    for d in REPORT_DIMENSIONS:
        checklist.append({
            "key": d["key"],
            "label": d["label"],
            "covered": d["key"] in covered,
            "skipped": d["key"] in skipped_cats,
            "question": d["question"],
            "why": d["why"],
            "tip": d["tip"] if not (d["key"] in ("good_reviews", "bad_reviews") and "csv" in src_types) else "",
        })
    return {
        "covered_count": len(covered),
        "total_count": len(REPORT_DIMENSIONS),
        "has_csv": "csv" in src_types,
        "has_manual": "manual" in src_types,
        "covered_categories": sorted(covered),
        "missing_categories": [d["key"] for d in REPORT_DIMENSIONS if d["key"] not in covered and d["key"] not in skipped_cats],
        "checklist": checklist,
    }


def build_default_suggestions(project_id: str, project=None, current_category: str | None = None, limit: int = 5) -> list[dict]:
    cov = get_coverage(project_id)
    covered = set(cov["covered_categories"])
    if current_category:
        covered.add(current_category)
    with db() as con:
        skipped_norms = {r[0] for r in con.execute("SELECT question_norm FROM skipped_followups WHERE project_id=?", [project_id]).fetchall()}
        asked_norms = {_normalize_question(r[0]) for r in con.execute("SELECT question FROM findings WHERE project_id=?", [project_id]).fetchall()}

    skipped_cats = {c["key"] for c in cov["checklist"] if c.get("skipped")}
    has_csv = cov["has_csv"]
    idea = (project or {}).get("business_idea", "").strip()

    items = []
    priority_order = ["bad_reviews", "good_reviews", "faqs", "traffic", "pricing", "features", "improvements"]
    for key in priority_order:
        if key in covered or key in skipped_cats:
            continue
        d = _DIM_BY_KEY[key]
        q = d["question"]
        if key == "improvements" and idea:
            q = f"Based on competitor strengths, policies, and bad review complaints, what specific improvements should I make for '{idea}'?"
        if _normalize_question(q) in (skipped_norms | asked_norms):
            continue
        tip = d["tip"]
        if key in ("good_reviews", "bad_reviews") and has_csv:
            tip = ""
        items.append({
            "category": key,
            "label": d["label"],
            "question": q,
            "why": d["why"],
            "tip": tip,
            "source": "checklist",
        })
        if len(items) >= limit:
            break
    return items


def _parse_llm_with_follow_ups(raw: str, fallback: list[dict]) -> tuple[str, list[dict]]:
    if FOLLOW_UP_MARKER not in raw:
        return raw.strip(), fallback
    ans_part, fu_part = raw.split(FOLLOW_UP_MARKER, 1)
    ans_clean = ans_part.strip()
    fu_part = fu_part.strip()
    fu_part = re.sub(r"^```(?:json)?\s*", "", fu_part)
    fu_part = re.sub(r"\s*```$", "", fu_part).strip()

    suggestions = []
    try:
        parsed = json.loads(fu_part)
        if isinstance(parsed, list):
            for entry in parsed[:5]:
                if not isinstance(entry, dict):
                    continue
                q = str(entry.get("question") or "").strip()
                if len(q) < 10:
                    continue
                cat = str(entry.get("category") or "").strip().lower()
                if cat not in _DIM_BY_KEY:
                    cat = infer_category(q)
                why = str(entry.get("why") or _DIM_BY_KEY.get(cat, {}).get("why", "")).strip()
                tip = str(entry.get("tip") or "").strip()
                suggestions.append({
                    "category": cat,
                    "label": _DIM_BY_KEY.get(cat, {}).get("label", "Follow-up"),
                    "question": q,
                    "why": why,
                    "tip": tip,
                    "source": "llm",
                })
    except Exception:
        suggestions = []

    if not suggestions:
        return ans_clean or raw.strip(), fallback

    seen_cats = {s["category"] for s in suggestions}
    for fb in fallback:
        if len(suggestions) >= 5:
            break
        if fb["category"] not in seen_cats:
            suggestions.append(fb)
            seen_cats.add(fb["category"])
    return ans_clean or raw.strip(), suggestions


def _sources_fingerprint(project_id: str) -> str:
    with db() as con:
        src_rows = con.execute(
            "SELECT id, url, chunks_count, collected_at FROM sources WHERE project_id=? ORDER BY id",
            [project_id],
        ).fetchall()
        legacy = con.execute(
            "SELECT COUNT(*), COALESCE(MAX(collected_at), '') FROM chunks WHERE project_id=? AND source_id IS NULL",
            [project_id],
        ).fetchone()
    payload = json.dumps({"sources": src_rows, "legacy": list(legacy)}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _make_cache_key(project_id: str, question: str, model_name: str, research_version: int | None = None) -> str:
    rv = research_version if research_version is not None else get_research_version(project_id)
    norm_q = _normalize_question(question)
    fp = _sources_fingerprint(project_id)
    raw = f"{project_id}|v{rv}|{CHAT_PROMPT_VERSION}|{fp}|{(model_name or '').strip().lower()}|{norm_q}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def lookup_cache(project_id: str, question: str, model_name: str) -> dict | None:
    rv = get_research_version(project_id)
    ck = _make_cache_key(project_id, question, model_name, research_version=rv)
    with db() as con:
        row = con.execute(
            "SELECT answer, sources_json, follow_ups_json, category, model, hits, created_at, prompt_version "
            "FROM question_cache WHERE cache_key=?",
            [ck],
        ).fetchone()
        if not row:
            return None
        con.execute("UPDATE question_cache SET hits = hits + 1 WHERE cache_key=?", [ck])
    sources = json.loads(row[1]) if row[1] else []
    ans = row[0]
    return {
        "answer": ans,
        "sources": sources,
        "follow_ups": json.loads(row[2]) if row[2] else [],
        "category": row[3] or infer_category(question),
        "model": row[4],
        "prompt_version": row[7] or CHAT_PROMPT_VERSION,
        "research_version": rv,
        "citation_report": validate_citations(ans, sources),
        "cache_hits": (row[5] or 0) + 1,
        "cached_at": row[6],
        "cached": True,
        "ok": True,
    }


def save_cache(project_id: str, question: str, model_name: str, result: dict):
    rv = get_research_version(project_id)
    ck = _make_cache_key(project_id, question, model_name, research_version=rv)
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        con.execute(
            "INSERT OR REPLACE INTO question_cache("
            "cache_key, project_id, research_version, prompt_version, question, answer, "
            "sources_json, follow_ups_json, category, model, hits, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,0,?)",
            [
                ck, project_id, rv, CHAT_PROMPT_VERSION, question.strip(),
                result["answer"], json.dumps(result.get("sources") or []),
                json.dumps(result.get("follow_ups") or []),
                result.get("category") or "general", result.get("model") or model_name, now,
            ],
        )


def get_cache_stats(project_id: str) -> dict:
    with db() as con:
        row = con.execute(
            "SELECT COUNT(*), COALESCE(SUM(hits), 0) FROM question_cache WHERE project_id=?",
            [project_id],
        ).fetchone()
    return {"entries": int(row[0] or 0), "api_calls_saved": int(row[1] or 0)}


def clear_cache(project_id: str) -> int:
    with db() as con:
        cur = con.execute("DELETE FROM question_cache WHERE project_id=?", [project_id])
        return cur.rowcount


def answer(project_id, question, project=None, force_refresh: bool = False):
    t0 = time.perf_counter()
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
    category = infer_category(question)
    key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "").strip().rstrip("/")
    configured_model = (os.getenv("LLM_MODEL") or "").strip()

    if not force_refresh and configured_model:
        hit = lookup_cache(project_id, question, configured_model)
        if hit:
            if not hit["follow_ups"]:
                hit["follow_ups"] = build_default_suggestions(
                    project_id, project=project, current_category=hit["category"], limit=5
                )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            record_activity(
                project_id=project_id, operation="ask", model_name=hit.get("model"),
                prompt_version=CHAT_PROMPT_VERSION, latency_ms=latency_ms, cache_hit=True,
                retrieved_chunks=len(hit["sources"]),
                source_ids=[s.get("source_id", s.get("url", "")) for s in hit["sources"]],
            )
            return hit

    retriever = MarketScoutHybridRetriever(
        project_id=project_id, search_fn=search, k=8, per_url_balance=True,
    )
    docs = retriever.invoke(question)
    hits = docs_to_sources(docs)
    fallback_follow_ups = build_default_suggestions(project_id, project=project, current_category=category, limit=5)

    if not docs:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        msg = "Insufficient evidence in the collected sources. Try enabling subpage discovery, uploading a review CSV, or pasting pricing/product text directly."
        record_activity(project_id=project_id, operation="ask", prompt_version=CHAT_PROMPT_VERSION, latency_ms=latency_ms, retrieved_chunks=0)
        return {
            "answer": msg, "sources": [], "model": None, "prompt_version": CHAT_PROMPT_VERSION,
            "category": category, "follow_ups": fallback_follow_ups,
            "citation_report": validate_citations(msg, []), "cached": False, "ok": False,
        }

    context = format_docs(docs)
    if not key or not base_url or not configured_model:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        msg = "No LLM configured. Relevant excerpts are below."
        record_activity(project_id=project_id, operation="ask", prompt_version=CHAT_PROMPT_VERSION, latency_ms=latency_ms, retrieved_chunks=len(hits))
        return {
            "answer": msg, "sources": hits, "model": None, "prompt_version": CHAT_PROMPT_VERSION,
            "category": category, "follow_ups": fallback_follow_ups,
            "citation_report": validate_citations(msg, hits), "cached": False, "ok": False,
        }

    cov = get_coverage(project_id)
    missing_labels = [c["label"] for c in cov["checklist"] if not c["covered"] and c["key"] != category]

    project_lines = []
    if project:
        for field, label in (("name", "Project"), ("business_idea", "User's business idea"), ("target_customer", "Target customer"), ("industry", "Industry"), ("location", "Location")):
            if project.get(field):
                project_lines.append(f"{label}: {project[field]}")
        all_urls = project.get("competitor_urls") or []
        collected_urls = {h["url"] for h in hits}
        missing_urls = [u for u in all_urls if u not in collected_urls]
        if missing_urls:
            project_lines.append(f"URLs with no matching excerpts for this question: {', '.join(missing_urls)}")
    if missing_labels:
        project_lines.append(f"Report sections NOT covered yet: {', '.join(missing_labels)}")
    project_lines.append(f"Review CSV uploaded: {'yes' if cov['has_csv'] else 'no'}")
    project_context = "\n".join(project_lines)

    user_msg = (
        (f"{project_context}\n\n" if project_context else "")
        + f"Question: {question}\n\n"
        + f"Source excerpts:\n{context}\n\n"
        + f"Answer the specific question directly using the excerpts above, then append `{FOLLOW_UP_MARKER}` and the JSON array of 4 follow-up questions."
    )

    used_model = configured_model
    ok = False
    follow_ups = fallback_follow_ups
    in_tok = out_tok = None
    err_msg = None
    text = ""
    fallback_raw = (os.getenv("LLM_FALLBACK_MODELS") or "").strip()
    candidates = [configured_model] + [m.strip() for m in fallback_raw.split(",") if m.strip() and m.strip() != configured_model]
    errors_seen = []

    for candidate in candidates:
        try:
            llm = build_llm(base_url=base_url, api_key=key, model=candidate, temperature=0.1)
            chain = build_qa_chain(llm, system_prompt=CHAT_SYSTEM_PROMPT)
            ai_msg = chain.invoke({"user_message": user_msg})
            meta = ai_msg.response_metadata or {}
            used_model = meta.get("model_name") or candidate
            usage = meta.get("token_usage") or getattr(ai_msg, "usage_metadata", None) or {}
            in_tok = usage.get("prompt_tokens") or usage.get("input_tokens")
            out_tok = usage.get("completion_tokens") or usage.get("output_tokens")
            raw_content = ai_msg.content
            raw_text = (
                "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in raw_content).strip()
                if isinstance(raw_content, list)
                else str(raw_content or "").strip()
            )
            if not raw_text:
                errors_seen.append(f"{candidate}: empty response")
                continue
            text, follow_ups = _parse_llm_with_follow_ups(raw_text, fallback_follow_ups)
            ok = True
            err_msg = None
            break
        except Exception as e:
            errors_seen.append(f"{candidate}: {extract_api_error(e)}")

    if not ok:
        err_msg = " | ".join(errors_seen) if errors_seen else "No LLM candidates configured."
        text = err_msg

    citation_report = validate_citations(text, hits)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    record_activity(
        project_id=project_id, operation="ask", model_name=used_model,
        prompt_version=CHAT_PROMPT_VERSION, latency_ms=latency_ms, cache_hit=False,
        retrieved_chunks=len(hits),
        source_ids=[s.get("source_id", s.get("url", "")) for s in hits],
        input_tokens=in_tok, output_tokens=out_tok, error=err_msg,
    )

    result = {
        "answer": text,
        "sources": hits,
        "model": used_model,
        "prompt_version": CHAT_PROMPT_VERSION,
        "research_version": get_research_version(project_id),
        "category": category,
        "follow_ups": follow_ups,
        "citation_report": citation_report,
        "cached": False,
        "ok": ok,
    }
    if ok and configured_model:
        save_cache(project_id, question, configured_model, result)
    return result
