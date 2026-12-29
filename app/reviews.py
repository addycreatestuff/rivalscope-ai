"""Structured review sentiment, topic classification, and theme mining (PR-008)."""

import csv
import io
import json
import re
import uuid
from collections import defaultdict
from datetime import datetime, timezone

from .db import db

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "price": ("price", "pricing", "cost", "expensive", "cheap", "affordable", "value", "money", "worth", "fee", "refund", "overpriced", "discount"),
    "usability": ("easy", "ui", "interface", "ux", "confusing", "simple", "intuitive", "navigation", "beginner", "hard to use", "clunky", "onboarding"),
    "support": ("support", "service", "response", "helpful", "rude", "ticket", "agent", "customer care", "mentor", "reply", "slow support"),
    "quality": ("quality", "fabric", "broken", "damaged", "defect", "durable", "poor", "amazing", "stitch", "material", "content", "outdated", "excellent", "great", "decent"),
    "delivery": ("delivery", "shipping", "late", "delay", "fast", "arrived", "tracking", "days", "courier", "on time", "slow shipping"),
    "reliability": ("bug", "crash", "error", "downtime", "broken", "lag", "glitch", "freeze", "works well", "reliable", "unstable", "issue"),
    "features": ("feature", "missing", "add", "wish", "dark mode", "export", "integration", "app", "certificate", "size chart", "filter", "option"),
}

POSITIVE_WORDS = {
    "great", "good", "love", "loved", "fast", "easy", "helpful", "amazing", "excellent",
    "affordable", "worth", "smooth", "clean", "awesome", "best", "reliable", "quick",
    "comfortable", "soft", "intuitive", "clear", "happy", "satisfied", "value", "recommend",
}
NEGATIVE_WORDS = {
    "bad", "poor", "slow", "late", "broken", "damaged", "expensive", "overpriced", "rude",
    "confusing", "bug", "bugs", "crash", "worst", "terrible", "hard", "missing", "delay",
    "delayed", "issue", "issues", "problem", "problems", "waste", "inaccurate", "never",
    "disappointed", "refund", "horrible", "outdated", "clunky", "useless", "unresponsive",
}
REQUEST_PATTERNS = (
    r"\b(?:wish|please add|would love|need(?:s)?|missing|should have|hope they add|lack(?:s|ing)?)\b[^.!?]{0,120}",
)

_TEXT_COLS = ("review", "reviews", "text", "comment", "comments", "body", "feedback", "content", "description")
_TITLE_COLS = ("title", "headline", "summary")
_RATING_COLS = ("rating", "ratings", "stars", "score")
_DATE_COLS = ("date", "created_at", "timestamp", "reviewed_at")
_PROS_COLS = ("pros", "liked", "good")
_CONS_COLS = ("cons", "disliked", "bad", "issues")
_PRODUCT_COLS = ("product", "competitor", "company", "brand", "source")


def _find_col(headers_map: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in headers_map:
            return headers_map[c]
    for h_lower, orig in headers_map.items():
        if any(c in h_lower for c in candidates):
            return orig
    return None


def classify_sentiment(text: str, rating: float | None = None) -> str:
    """Classify review sentiment using rating + keyword lexicon."""
    normalized = re.sub(r"\bproblem\s+(?:bank|set|sets|statements?|solving)\b", "exercises", (text or "").lower())
    tokens = set(re.findall(r"[a-z]+", normalized))
    pos_hits = len(tokens & POSITIVE_WORDS)
    neg_hits = len(tokens & NEGATIVE_WORDS)
    # Negation awareness for simple phrases like "not good", "not worth"
    if re.search(r"\b(?:not|no|never|hardly)\s+(?:good|great|fast|easy|helpful|worth|reliable)\b", normalized):
        neg_hits += 2
        pos_hits = max(0, pos_hits - 1)

    if rating is not None:
        if rating >= 4:
            return "positive" if neg_hits <= pos_hits + 1 else "neutral"
        if rating <= 2:
            return "negative" if pos_hits <= neg_hits + 1 else "neutral"
        # Rating == 3 -> let text break the tie
        if neg_hits > pos_hits:
            return "negative"
        if pos_hits > neg_hits:
            return "positive"
        return "neutral"

    if pos_hits > neg_hits:
        return "positive"
    if neg_hits > pos_hits:
        return "negative"
    return "neutral"


def classify_topics(text: str) -> list[str]:
    low = (text or "").lower()
    matched = [
        topic for topic, kws in TOPIC_KEYWORDS.items()
        if any(kw in low for kw in kws)
    ]
    return matched or ["general"]


def extract_feature_requests(reviews: list[dict]) -> list[dict]:
    out = []
    for r in reviews:
        txt = f"{r.get('title', '')} {r.get('text', '')}".strip()
        for pat in REQUEST_PATTERNS:
            for m in re.finditer(pat, txt, re.IGNORECASE):
                snippet = " ".join(m.group(0).split())
                if len(snippet) >= 12:
                    out.append({
                        "excerpt": snippet[:180],
                        "row_index": r["row_index"],
                        "source_id": r["source_id"],
                        "rating": r.get("rating"),
                    })
                    break
    return out[:15]


def analyze_csv_reviews(
    project_id: str,
    source_id: str,
    csv_text: str,
    column_map: dict[str, str] | None = None,
    max_rows: int = 300,
) -> tuple[list[dict], dict]:
    """Parse CSV rows, run sentiment/topic classification, and persist into reviews + review_themes."""
    cleaned = (csv_text or "").lstrip("\ufeff").strip()
    if not cleaned:
        raise ValueError("CSV content is empty.")

    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise ValueError("CSV must include a header row.")

    headers_map = {h.strip().lower(): h for h in reader.fieldnames if h and h.strip()}
    cmap = column_map or {}

    def pick(key: str, auto_candidates: tuple[str, ...]) -> str | None:
        explicit = (cmap.get(key) or "").strip()
        if explicit:
            if explicit in reader.fieldnames:
                return explicit
            if explicit.lower() in headers_map:
                return headers_map[explicit.lower()]
        return _find_col(headers_map, auto_candidates)

    text_col = pick("review_col", _TEXT_COLS)
    title_col = pick("title_col", _TITLE_COLS)
    rating_col = pick("rating_col", _RATING_COLS)
    date_col = pick("date_col", _DATE_COLS)
    pros_col = pick("pros_col", _PROS_COLS)
    cons_col = pick("cons_col", _CONS_COLS)
    product_col = pick("product_col", _PRODUCT_COLS)

    if not text_col and not pros_col and not cons_col:
        raise ValueError(
            f"Could not find a review text column. Found headers: {list(headers_map.values())}. "
            "Map your review column in the CSV importer."
        )

    parsed_rows: list[dict] = []
    sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
    topic_pos: dict[str, list[dict]] = defaultdict(list)
    topic_neg: dict[str, list[dict]] = defaultdict(list)
    topic_all: dict[str, int] = defaultdict(int)
    ratings: list[float] = []

    now = datetime.now(timezone.utc).isoformat()
    for idx, row in enumerate(reader, 1):
        if len(parsed_rows) >= max_rows:
            break
        txt_parts = []
        if text_col and (row.get(text_col) or "").strip():
            txt_parts.append(" ".join(row[text_col].split()))
        if pros_col and (row.get(pros_col) or "").strip():
            txt_parts.append("Pros: " + " ".join(row[pros_col].split()))
        if cons_col and (row.get(cons_col) or "").strip():
            txt_parts.append("Cons: " + " ".join(row[cons_col].split()))
        full_text = " | ".join(txt_parts).strip()
        if not full_text:
            continue

        rating_val = None
        if rating_col and (row.get(rating_col) or "").strip():
            m = re.search(r"(\d+(?:\.\d+)?)", row[rating_col].strip())
            if m:
                rv = float(m.group(1))
                if 0 <= rv <= 10:
                    rating_val = rv
                    ratings.append(rv)

        title = (row.get(title_col) or "").strip() if title_col else ""
        product = (row.get(product_col) or "").strip() if product_col else ""
        rdate = (row.get(date_col) or "").strip() if date_col else ""

        sentiment = classify_sentiment(f"{title} {full_text}", rating=rating_val)
        topics = classify_topics(f"{title} {full_text}")
        sentiment_counts[sentiment] += 1

        rec = {
            "id": uuid.uuid4().hex,
            "project_id": project_id,
            "source_id": source_id,
            "row_index": idx,
            "product": product,
            "rating": rating_val,
            "review_date": rdate,
            "title": title,
            "text": full_text,
            "sentiment": sentiment,
            "topics": topics,
            "created_at": now,
        }
        parsed_rows.append(rec)

        for t in topics:
            topic_all[t] += 1
            sample = {"row_index": idx, "rating": rating_val, "excerpt": (f"{title}: {full_text}" if title else full_text)[:180]}
            if sentiment == "positive":
                topic_pos[t].append(sample)
            elif sentiment == "negative":
                topic_neg[t].append(sample)

    if not parsed_rows:
        raise ValueError("No readable review rows found in CSV.")

    with db() as con:
        con.executemany(
            "INSERT INTO reviews(id, project_id, source_id, row_index, product, rating, review_date, "
            "title, text, sentiment, topics_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    r["id"], r["project_id"], r["source_id"], r["row_index"], r["product"],
                    r["rating"], r["review_date"], r["title"], r["text"],
                    r["sentiment"], json.dumps(r["topics"]), r["created_at"],
                )
                for r in parsed_rows
            ],
        )
        theme_rows = []
        for t, items in topic_pos.items():
            theme_rows.append((uuid.uuid4().hex, project_id, source_id, "positive", t, len(items), json.dumps(items[:3]), now))
        for t, items in topic_neg.items():
            theme_rows.append((uuid.uuid4().hex, project_id, source_id, "negative", t, len(items), json.dumps(items[:3]), now))
        if theme_rows:
            con.executemany(
                "INSERT INTO review_themes(id, project_id, source_id, theme_type, topic, count, examples_json, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                theme_rows,
            )

    summary = {
        "rows_analyzed": len(parsed_rows),
        "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
        "sentiment_distribution": sentiment_counts,
        "topic_counts": dict(sorted(topic_all.items(), key=lambda kv: kv[1], reverse=True)),
        "feature_requests_count": len(extract_feature_requests(parsed_rows)),
        "columns_used": {
            "review_col": text_col, "title_col": title_col, "rating_col": rating_col,
            "date_col": date_col, "product_col": product_col, "pros_col": pros_col, "cons_col": cons_col,
        },
    }
    return parsed_rows, summary


def get_review_analysis(project_id: str) -> dict:
    """Aggregate structured review analysis across all uploaded CSVs in a project."""
    with db() as con:
        rows = con.execute(
            "SELECT id, source_id, row_index, product, rating, review_date, title, text, sentiment, topics_json "
            "FROM reviews WHERE project_id=? ORDER BY row_index",
            [project_id],
        ).fetchall()
        themes = con.execute(
            "SELECT theme_type, topic, count, examples_json, source_id FROM review_themes WHERE project_id=?",
            [project_id],
        ).fetchall()

    if not rows:
        return {
            "total_reviews": 0,
            "avg_rating": None,
            "sentiment_distribution": {"positive": 0, "neutral": 0, "negative": 0},
            "positive_themes": [],
            "negative_themes": [],
            "common_complaints": [],
            "feature_requests": [],
            "dataset_note": "No review CSV uploaded yet.",
        }

    reviews = []
    sent_dist = {"positive": 0, "neutral": 0, "negative": 0}
    ratings = []
    for r in rows:
        sent_dist[r[8]] = sent_dist.get(r[8], 0) + 1
        if r[4] is not None:
            ratings.append(r[4])
        reviews.append({
            "id": r[0], "source_id": r[1], "row_index": r[2], "product": r[3],
            "rating": r[4], "review_date": r[5], "title": r[6], "text": r[7],
            "sentiment": r[8], "topics": json.loads(r[9]) if r[9] else [],
        })

    pos_agg: dict[str, dict] = {}
    neg_agg: dict[str, dict] = {}
    for ttype, topic, cnt, ex_raw, sid in themes:
        bucket = pos_agg if ttype == "positive" else neg_agg
        entry = bucket.setdefault(topic, {"topic": topic, "count": 0, "examples": []})
        entry["count"] += cnt
        for ex in (json.loads(ex_raw) if ex_raw else []):
            if len(entry["examples"]) < 3:
                entry["examples"].append({**ex, "source_id": sid})

    pos_sorted = sorted(pos_agg.values(), key=lambda x: x["count"], reverse=True)
    neg_sorted = sorted(neg_agg.values(), key=lambda x: x["count"], reverse=True)
    complaints = [
        {"row_index": r["row_index"], "source_id": r["source_id"], "rating": r["rating"], "topics": r["topics"], "excerpt": (f"{r['title']}: {r['text']}" if r["title"] else r["text"])[:200]}
        for r in reviews if r["sentiment"] == "negative"
    ][:10]

    return {
        "total_reviews": len(reviews),
        "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
        "sentiment_distribution": sent_dist,
        "positive_themes": pos_sorted,
        "negative_themes": neg_sorted,
        "common_complaints": complaints,
        "feature_requests": extract_feature_requests(reviews),
        "dataset_note": "Derived strictly from the uploaded customer review CSV dataset(s).",
    }
