import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, HttpUrl

from .collect import (
    chunk,
    clean_extracted_text,
    collect_site,
    quality_label,
)
from .db import db
from .export_utils import build_report_data, render_docx, render_markdown, render_pdf
from .extract import (
    extract_facts_for_project,
    list_project_facts,
    validate_report_sections,
)
from .prompts import CHAT_PROMPT_VERSION, FACT_PROMPT_VERSION, REPORT_PROMPT_VERSION
from .rag import (
    REPORT_DIMENSIONS,
    answer,
    build_default_suggestions,
    bump_research_version,
    clear_cache,
    embed,
    get_cache_stats,
    get_coverage,
    get_metrics,
    get_research_version,
    list_activity,
    search,
    skip_followup,
)
from .reviews import analyze_csv_reviews, get_review_analysis

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("rivalscope")

APP_VERSION = "0.1.0"
app = FastAPI(title="RivalScope AI", version=APP_VERSION)

_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Project(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    business_idea: str = Field(min_length=1, max_length=2000)
    industry: str = ""
    target_customer: str = ""
    location: str = ""
    research_questions: list[str] = []
    competitor_urls: list[HttpUrl] = Field(min_length=1, max_length=5)


class ProjectPatch(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    business_idea: Optional[str] = Field(default=None, min_length=1, max_length=2000)
    industry: Optional[str] = None
    target_customer: Optional[str] = None
    location: Optional[str] = None
    research_questions: Optional[list[str]] = None
    competitor_urls: Optional[list[HttpUrl]] = Field(default=None, min_length=1, max_length=5)


class CompetitorCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    homepage_url: HttpUrl
    pricing_url: Optional[HttpUrl] = None
    features_url: Optional[HttpUrl] = None
    faq_url: Optional[HttpUrl] = None


class CollectOptions(BaseModel):
    discover_subpages: bool = True
    max_pages_per_url: int = Field(default=4, ge=1, le=8)


class CsvSourceRequest(BaseModel):
    filename: str = "reviews.csv"
    source_label: str = ""
    content: str = Field(min_length=1, max_length=2_000_000)
    column_map: Optional[dict[str, str]] = None


class TextSourceRequest(BaseModel):
    label: str = Field(min_length=1, max_length=160)
    url: str = ""
    text: str = Field(min_length=20, max_length=500_000)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    force_refresh: bool = False


class SkipFollowUpRequest(BaseModel):
    category: str = "general"
    question: str = Field(min_length=2, max_length=1000)


class FeedbackRequest(BaseModel):
    finding_id: Optional[str] = None
    rating: int = Field(ge=-1, le=1)
    comment: str = ""


def _dedupe_urls(urls: list[str]) -> list[str]:
    seen = set()
    out = []
    for u in urls:
        s = str(u).strip()
        key = s.rstrip("/").lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _sync_competitors_for_urls(con, pid: str, urls: list[str]):
    existing = {r[1].rstrip("/").lower(): r[0] for r in con.execute("SELECT id, homepage_url FROM competitors WHERE project_id=?", [pid]).fetchall()}
    for u in urls:
        key = u.rstrip("/").lower()
        if key not in existing:
            host = (urlparse(u).hostname or u).replace("www.", "")
            con.execute(
                "INSERT INTO competitors(id, project_id, name, homepage_url, status) VALUES (?,?,?,?,?)",
                [uuid.uuid4().hex, pid, host, u, "pending"],
            )


def load(pid: str) -> dict:
    with db() as con:
        row = con.execute("SELECT data FROM projects WHERE id=?", [pid]).fetchone()
    if not row:
        raise HTTPException(404, "Project not found")
    return json.loads(row[0])


def _store_source(
    pid: str,
    source_type: str,
    label: str,
    url: str,
    parts: list[str],
    meta: dict | None = None,
    word_count: int | None = None,
    http_status: int | None = None,
    competitor_id: str | None = None,
    source_id: str | None = None,
) -> dict:
    if not parts:
        raise ValueError("No readable chunks to index")
    vecs = embed(parts)
    now = datetime.now(timezone.utc).isoformat()
    sid = source_id or uuid.uuid4().hex
    wc = word_count if word_count is not None else sum(len(p.split()) for p in parts)
    qual = quality_label(wc)
    meta_str = json.dumps(meta or {})
    with db() as con:
        con.execute(
            "INSERT INTO sources(id, project_id, source_type, label, url, word_count, chunks_count, quality, "
            "collected_at, meta_json, http_status, competitor_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [sid, pid, source_type, label[:160], url, wc, len(parts), qual, now, meta_str, http_status, competitor_id],
        )
        con.executemany(
            "INSERT INTO chunks(project_id, url, text, collected_at, vec, source_id) VALUES (?,?,?,?,?,?)",
            [(pid, url, t, now, v.tobytes(), sid) for t, v in zip(parts, vecs)],
        )
    return {
        "id": sid, "source_type": source_type, "label": label[:160], "url": url,
        "word_count": wc, "chunks_count": len(parts), "quality": qual,
        "collected_at": now, "http_status": http_status, "competitor_id": competitor_id, "meta": meta or {},
    }


def _list_project_sources(con, pid: str) -> list[dict]:
    rows = con.execute(
        "SELECT id, source_type, label, url, word_count, chunks_count, quality, collected_at, meta_json, http_status, competitor_id "
        "FROM sources WHERE project_id=? ORDER BY collected_at DESC",
        [pid],
    ).fetchall()
    out = [
        {
            "id": sid, "source_type": stype, "label": label, "url": url,
            "word_count": wc, "chunks_count": cc, "quality": qual,
            "collected_at": ts, "meta": json.loads(meta_raw) if meta_raw else {},
            "http_status": hs, "competitor_id": cid,
        }
        for sid, stype, label, url, wc, cc, qual, ts, meta_raw, hs, cid in rows
    ]
    legacy = con.execute(
        "SELECT url, COUNT(*), MAX(collected_at) FROM chunks WHERE project_id=? AND source_id IS NULL GROUP BY url",
        [pid],
    ).fetchall()
    for url, cc, ts in legacy:
        out.append({
            "id": f"legacy:{url}", "source_type": "web", "label": url, "url": url,
            "word_count": None, "chunks_count": cc, "quality": "legacy",
            "collected_at": ts, "meta": {"legacy": True}, "http_status": None, "competitor_id": None,
        })
    return out


def _list_competitors(con, pid: str) -> list[dict]:
    rows = con.execute(
        "SELECT id, name, homepage_url, pricing_url, features_url, faq_url, status, last_error, last_collected_at "
        "FROM competitors WHERE project_id=?",
        [pid],
    ).fetchall()
    return [
        {
            "id": r[0], "name": r[1], "homepage_url": r[2], "pricing_url": r[3],
            "features_url": r[4], "faq_url": r[5], "status": r[6],
            "last_error": r[7], "last_collected_at": r[8],
        }
        for r in rows
    ]


def _delete_web_sources_for_seed(pid: str, seed_url: str):
    host = (urlparse(seed_url).hostname or "").lower()
    with db() as con:
        existing = con.execute(
            "SELECT id, url FROM sources WHERE project_id=? AND source_type IN ('web', 'subpage')",
            [pid],
        ).fetchall()
        for sid, u in existing:
            if (urlparse(u).hostname or "").lower() == host or u == seed_url:
                con.execute("DELETE FROM chunks WHERE project_id=? AND source_id=?", [pid, sid])
                con.execute("DELETE FROM sources WHERE id=?", [sid])
        legacy_urls = con.execute(
            "SELECT DISTINCT url FROM chunks WHERE project_id=? AND source_id IS NULL",
            [pid],
        ).fetchall()
        for (lu,) in legacy_urls:
            if (urlparse(lu).hostname or "").lower() == host or lu == seed_url:
                con.execute("DELETE FROM chunks WHERE project_id=? AND source_id IS NULL AND url=?", [pid, lu])


def _list_findings(con, pid: str) -> list[dict]:
    rows = con.execute(
        "SELECT id, category, question, answer, sources_json, model, prompt_version, citation_report_json, created_at "
        "FROM findings WHERE project_id=? ORDER BY created_at DESC",
        [pid],
    ).fetchall()
    return [
        {
            "id": r[0], "category": r[1], "question": r[2], "answer": r[3],
            "sources": json.loads(r[4]) if r[4] else [], "model": r[5],
            "prompt_version": r[6] or CHAT_PROMPT_VERSION,
            "citation_report": json.loads(r[7]) if r[7] else None, "created_at": r[8],
        }
        for r in rows
    ]


@app.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION}


@app.get("/api/health")
def api_health():
    return {"status": "ok", "version": APP_VERSION}


@app.get("/projects")
def list_projects():
    with db() as con:
        rows = con.execute(
            "SELECT id, data, created_at, COALESCE(research_version, 1) FROM projects "
            "ORDER BY COALESCE(created_at, '') DESC, rowid DESC"
        ).fetchall()
        out = []
        for pid, raw, created_at, rv in rows:
            data = json.loads(raw)
            sources = _list_project_sources(con, pid)
            total_chunks = sum(s["chunks_count"] for s in sources)
            last_collected = max((s["collected_at"] for s in sources if s["collected_at"]), default=None)
            out.append({
                "id": pid, **data, "created_at": created_at, "research_version": int(rv),
                "chunks_count": total_chunks, "sources_count": len(sources),
                "collected_urls_count": len(sources), "last_collected_at": last_collected,
            })
    return out


@app.get("/projects/{pid}")
def get_project(pid: str):
    with db() as con:
        row = con.execute(
            "SELECT id, data, created_at, COALESCE(research_version, 1), updated_at FROM projects WHERE id=?",
            [pid],
        ).fetchone()
        if not row:
            raise HTTPException(404, "Project not found")
        data = json.loads(row[1])
        sources = _list_project_sources(con, pid)
        competitors = _list_competitors(con, pid)
    return {
        "id": row[0], **data, "created_at": row[2], "research_version": int(row[3]), "updated_at": row[4],
        "chunks_count": sum(s["chunks_count"] for s in sources),
        "sources_count": len(sources), "sources": sources, "competitors": competitors,
        "collection": [
            {"url": s["url"], "chunks": s["chunks_count"], "collected_at": s["collected_at"], "source_type": s["source_type"]}
            for s in sources
        ],
    }


@app.post("/projects")
def create(project: Project):
    pid = uuid.uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    payload = project.model_dump(mode="json")
    payload["competitor_urls"] = _dedupe_urls(payload["competitor_urls"])
    with db() as con:
        con.execute(
            "INSERT INTO projects(id, data, created_at, research_version, updated_at) VALUES (?,?,?,?,?)",
            [pid, json.dumps(payload), now, 1, now],
        )
        _sync_competitors_for_urls(con, pid, payload["competitor_urls"])
    return {"id": pid, "research_version": 1}


@app.patch("/projects/{pid}")
def update_project(pid: str, patch: ProjectPatch):
    data = load(pid)
    updates = patch.model_dump(mode="json", exclude_none=True)
    if "competitor_urls" in updates:
        updates["competitor_urls"] = _dedupe_urls(updates["competitor_urls"])
    data.update(updates)
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        con.execute("UPDATE projects SET data=?, updated_at=? WHERE id=?", [json.dumps(data), now, pid])
        if "competitor_urls" in updates:
            _sync_competitors_for_urls(con, pid, updates["competitor_urls"])
    return {"id": pid, **data, "research_version": get_research_version(pid)}


@app.delete("/projects/{pid}")
def delete_project(pid: str):
    with db() as con:
        cur = con.execute("DELETE FROM projects WHERE id=?", [pid])
        if cur.rowcount == 0:
            raise HTTPException(404, "Project not found")
        for tbl in (
            "competitors", "sources", "chunks", "facts", "reviews", "review_themes",
            "research_jobs", "findings", "question_cache", "skipped_followups",
            "activity_events", "feedback",
        ):
            con.execute(f"DELETE FROM {tbl} WHERE project_id=?", [pid])
    return {"deleted": pid}


@app.post("/projects/{pid}/competitors")
def add_competitor(pid: str, body: CompetitorCreate):
    data = load(pid)
    cid = uuid.uuid4().hex
    hp = str(body.homepage_url)
    with db() as con:
        existing = con.execute("SELECT id, homepage_url FROM competitors WHERE project_id=?", [pid]).fetchall()
        if any(r[1].rstrip("/").lower() == hp.rstrip("/").lower() for r in existing):
            raise HTTPException(400, "Duplicate competitor URL already exists in this project.")
        if len(existing) >= 5:
            raise HTTPException(400, "Maximum of 5 competitors per project.")
        con.execute(
            "INSERT INTO competitors(id, project_id, name, homepage_url, pricing_url, features_url, faq_url, status) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [
                cid, pid, body.name.strip(), hp,
                str(body.pricing_url) if body.pricing_url else None,
                str(body.features_url) if body.features_url else None,
                str(body.faq_url) if body.faq_url else None,
                "pending",
            ],
        )
        urls = _dedupe_urls(list(data.get("competitor_urls") or []) + [hp])[:5]
        data["competitor_urls"] = urls
        con.execute("UPDATE projects SET data=? WHERE id=?", [json.dumps(data), pid])
    return {"id": cid, "name": body.name.strip(), "homepage_url": hp, "status": "pending"}


@app.delete("/competitors/{cid}")
def remove_competitor(cid: str):
    with db() as con:
        row = con.execute("SELECT project_id, homepage_url FROM competitors WHERE id=?", [cid]).fetchone()
        if not row:
            raise HTTPException(404, "Competitor not found")
        con.execute("DELETE FROM competitors WHERE id=?", [cid])
    return {"deleted": cid}


def _run_collection_for_project(pid: str, opts: CollectOptions) -> tuple[list[dict], int, int]:
    project = load(pid)
    log = []
    ok_count = 0
    fail_count = 0
    with db() as con:
        comp_rows = con.execute("SELECT id, homepage_url FROM competitors WHERE project_id=?", [pid]).fetchall()
        comp_map = {r[1].rstrip("/").lower(): r[0] for r in comp_rows}

    for seed_url in project["competitor_urls"]:
        comp_id = comp_map.get(seed_url.rstrip("/").lower())
        pages = collect_site(
            seed_url,
            discover_subpages_enabled=opts.discover_subpages,
            max_pages=opts.max_pages_per_url,
        )
        ok_pages = [p for p in pages if p["status"] == "completed"]
        if ok_pages:
            _delete_web_sources_for_seed(pid, seed_url)

        seed_ok = 0
        last_err = None
        for p in pages:
            if p["status"] != "completed":
                fail_count += 1
                last_err = p["error"]
                log.append({
                    "url": p["url"], "source_type": p["source_type"], "status": "failed",
                    "http_status": p.get("http_status"), "discovered_from": p["discovered_from"], "error": p["error"],
                })
                continue
            try:
                parts = chunk(p["text"])
                saved = _store_source(
                    pid=pid, source_type=p["source_type"], label=p["title"] or p["url"], url=p["url"],
                    parts=parts, word_count=p["word_count"], http_status=p.get("http_status"),
                    competitor_id=comp_id,
                    meta={"seed_url": seed_url, "discovered_from": p["discovered_from"], "title": p["title"]},
                )
                ok_count += 1
                seed_ok += 1
                log.append({
                    "id": saved["id"], "url": p["url"], "source_type": p["source_type"], "title": p["title"],
                    "status": "completed", "http_status": p.get("http_status"),
                    "chunks": saved["chunks_count"], "word_count": saved["word_count"],
                    "quality": saved["quality"], "discovered_from": p["discovered_from"],
                })
            except Exception as e:
                fail_count += 1
                last_err = str(e)
                log.append({
                    "url": p["url"], "source_type": p["source_type"], "status": "failed",
                    "discovered_from": p["discovered_from"], "error": str(e),
                })

        if comp_id:
            now = datetime.now(timezone.utc).isoformat()
            with db() as con:
                con.execute(
                    "UPDATE competitors SET status=?, last_error=?, last_collected_at=? WHERE id=?",
                    ["completed" if seed_ok > 0 else "failed", None if seed_ok > 0 else last_err, now, comp_id],
                )

    if ok_count > 0:
        bump_research_version(pid)
    return log, ok_count, fail_count


@app.post("/projects/{pid}/collect")
def collect(pid: str, options: Optional[CollectOptions] = Body(default=None)):
    opts = options or CollectOptions()
    log, _, _ = _run_collection_for_project(pid, opts)
    return log


def _update_job(job_id: str, state: str, current_task: str, completed: list[str], failed: list[dict], error: str | None = None, done: bool = False):
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        con.execute(
            "UPDATE research_jobs SET state=?, current_task=?, completed_tasks_json=?, failed_tasks_json=?, "
            "error_message=?, completed_at=? WHERE id=?",
            [state, current_task, json.dumps(completed), json.dumps(failed), error, now if done else None, job_id],
        )


@app.post("/projects/{pid}/run")
def run_research_pipeline(pid: str, options: Optional[CollectOptions] = Body(default=None)):
    """Execute the full PRD 7-step research plan with explicit job state transitions (PR-003, PR-015)."""
    project = load(pid)
    opts = options or CollectOptions()
    job_id = uuid.uuid4().hex
    started = datetime.now(timezone.utc).isoformat()
    plan = [
        "1. Validate competitor URLs",
        "2. Collect public homepage and key subpages",
        "3. Clean, chunk, and embed research sources",
        "4. Extract structured competitor facts",
        "5. Check uploaded customer review analysis",
        "6. Build grounded comparison report",
        "7. Validate citations and coverage",
    ]
    completed: list[str] = []
    failed: list[dict] = []

    with db() as con:
        con.execute(
            "INSERT INTO research_jobs(id, project_id, state, current_task, plan_json, completed_tasks_json, "
            "failed_tasks_json, retry_count, started_at) VALUES (?,?,?,?,?,?,?,?,?)",
            [job_id, pid, "CREATED", plan[0], json.dumps(plan), "[]", "[]", 0, started],
        )

    try:
        _update_job(job_id, "PLANNING", plan[0], completed, failed)
        _update_job(job_id, "VALIDATING", plan[0], completed, failed)
        if not project.get("competitor_urls"):
            raise ValueError("No competitor URLs configured.")
        completed.append(plan[0])

        _update_job(job_id, "COLLECTING", plan[1], completed, failed)
        log, ok_count, fail_count = _run_collection_for_project(pid, opts)
        for entry in log:
            if entry["status"] == "failed":
                failed.append({"step": plan[1], "url": entry["url"], "error": entry["error"]})
        if ok_count == 0:
            _update_job(job_id, "FAILED", "No web pages collected", completed, failed, error="All URLs failed to collect.", done=True)
            return get_job(pid, job_id)
        completed.append(plan[1])
        completed.append(plan[2])

        _update_job(job_id, "EXTRACTING", plan[3], completed, failed)
        rv = get_research_version(pid)
        fact_res = extract_facts_for_project(pid, research_version=rv, use_llm=True)
        completed.append(plan[3])

        _update_job(job_id, "ANALYZING_REVIEWS", plan[4], completed, failed)
        rev_summary = get_review_analysis(pid)
        completed.append(plan[4])

        _update_job(job_id, "GENERATING_REPORT", plan[5], completed, failed)
        completed.append(plan[5])

        _update_job(job_id, "VALIDATING_REPORT", plan[6], completed, failed)
        completed.append(plan[6])

        final_state = "PARTIALLY_COMPLETED" if fail_count > 0 else "COMPLETED"
        _update_job(job_id, final_state, "Done", completed, failed, done=True)
        return {
            **get_job(pid, job_id),
            "collection_log": log,
            "facts_extracted": fact_res["extracted_count"],
            "facts_method": fact_res["method"],
            "reviews_analyzed": rev_summary["total_reviews"],
            "research_version": rv,
        }
    except Exception as e:
        logger.exception("Research job %s failed", job_id)
        _update_job(job_id, "FAILED", "Failed", completed, failed, error=str(e), done=True)
        return get_job(pid, job_id)


@app.get("/projects/{pid}/jobs")
def list_jobs(pid: str):
    load(pid)
    with db() as con:
        rows = con.execute(
            "SELECT id, state, current_task, plan_json, completed_tasks_json, failed_tasks_json, "
            "retry_count, error_message, started_at, completed_at "
            "FROM research_jobs WHERE project_id=? ORDER BY started_at DESC LIMIT 10",
            [pid],
        ).fetchall()
    return [
        {
            "job_id": r[0], "project_id": pid, "state": r[1], "current_task": r[2],
            "plan": json.loads(r[3]) if r[3] else [],
            "completed_tasks": json.loads(r[4]) if r[4] else [],
            "failed_tasks": json.loads(r[5]) if r[5] else [],
            "retry_count": r[6], "error_message": r[7], "started_at": r[8], "completed_at": r[9],
        }
        for r in rows
    ]


@app.get("/projects/{pid}/jobs/{job_id}")
def get_job(pid: str, job_id: str):
    load(pid)
    with db() as con:
        r = con.execute(
            "SELECT id, state, current_task, plan_json, completed_tasks_json, failed_tasks_json, "
            "retry_count, error_message, started_at, completed_at "
            "FROM research_jobs WHERE project_id=? AND id=?",
            [pid, job_id],
        ).fetchone()
    if not r:
        raise HTTPException(404, "Job not found")
    return {
        "job_id": r[0], "project_id": pid, "state": r[1], "current_task": r[2],
        "plan": json.loads(r[3]) if r[3] else [],
        "completed_tasks": json.loads(r[4]) if r[4] else [],
        "failed_tasks": json.loads(r[5]) if r[5] else [],
        "retry_count": r[6], "error_message": r[7], "started_at": r[8], "completed_at": r[9],
    }


@app.get("/projects/{pid}/sources")
def get_sources(pid: str):
    load(pid)
    with db() as con:
        return _list_project_sources(con, pid)


@app.post("/projects/{pid}/sources/csv")
def add_csv_source(pid: str, body: CsvSourceRequest):
    load(pid)
    try:
        sid = uuid.uuid4().hex
        parsed_rows, summary = analyze_csv_reviews(pid, sid, body.content, column_map=body.column_map)
        # Bundle analyzed review entries into RAG-ready chunks preserving row numbers & sentiment
        entries = [
            f"Review #{r['row_index']} | Sentiment: {r['sentiment']} | Topics: {', '.join(r['topics'])}"
            + (f" | Rating: {r['rating']}" if r["rating"] is not None else "")
            + (f" | Title: {r['title']}" if r["title"] else "")
            + f" | Review: {r['text']}"
            for r in parsed_rows
        ]
        chunks_out: list[str] = []
        buf: list[str] = []
        bw = 0
        for e in entries:
            ew = len(e.split())
            if buf and bw + ew > 200:
                chunks_out.append("\n".join(buf))
                buf, bw = [], 0
            buf.append(e)
            bw += ew
        if buf:
            chunks_out.append("\n".join(buf))

        label = body.source_label.strip() or f"Reviews CSV: {body.filename}"
        url_key = f"csv://{sid[:8]}/{body.filename}"
        meta = {**summary, "filename": body.filename, "rows_parsed": summary["rows_analyzed"]}
        saved = _store_source(pid=pid, source_type="csv", label=label, url=url_key, parts=chunks_out, meta=meta, source_id=sid)
        bump_research_version(pid)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return saved


@app.post("/projects/{pid}/reviews")
def upload_reviews_alias(pid: str, body: CsvSourceRequest):
    return add_csv_source(pid, body)


@app.get("/projects/{pid}/reviews/analysis")
def review_analysis(pid: str):
    load(pid)
    return get_review_analysis(pid)


@app.post("/projects/{pid}/sources/text")
def add_text_source(pid: str, body: TextSourceRequest):
    load(pid)
    cleaned = clean_extracted_text(body.text)
    if len(cleaned.split()) < 10:
        raise HTTPException(400, "Please paste at least 10 readable words.")
    parts = chunk(cleaned)
    raw_url = body.url.strip()
    url_key = raw_url if raw_url.startswith(("http://", "https://")) else f"note://{uuid.uuid4().hex[:8]}"
    saved = _store_source(
        pid=pid, source_type="manual", label=body.label.strip(), url=url_key,
        parts=parts, word_count=len(cleaned.split()),
        meta={"source_url": raw_url} if raw_url else {},
    )
    bump_research_version(pid)
    return saved


@app.delete("/projects/{pid}/sources/{source_id:path}")
def delete_source(pid: str, source_id: str):
    load(pid)
    with db() as con:
        if source_id.startswith("legacy:"):
            legacy_url = source_id[len("legacy:"):]
            cur = con.execute("DELETE FROM chunks WHERE project_id=? AND source_id IS NULL AND url=?", [pid, legacy_url])
            if cur.rowcount == 0:
                raise HTTPException(404, "Source not found")
        else:
            cur = con.execute("DELETE FROM sources WHERE project_id=? AND id=?", [pid, source_id])
            if cur.rowcount == 0:
                raise HTTPException(404, "Source not found")
            con.execute("DELETE FROM chunks WHERE project_id=? AND source_id=?", [pid, source_id])
            con.execute("DELETE FROM reviews WHERE project_id=? AND source_id=?", [pid, source_id])
            con.execute("DELETE FROM review_themes WHERE project_id=? AND source_id=?", [pid, source_id])
            con.execute("DELETE FROM facts WHERE project_id=? AND source_id=?", [pid, source_id])
    bump_research_version(pid)
    return {"deleted": source_id, "research_version": get_research_version(pid)}


@app.post("/projects/{pid}/facts/extract")
def run_fact_extraction(pid: str, use_llm: bool = Query(default=True)):
    load(pid)
    rv = get_research_version(pid)
    res = extract_facts_for_project(pid, research_version=rv, use_llm=use_llm)
    bump_research_version(pid)
    return res


@app.get("/projects/{pid}/facts")
def get_facts(pid: str, category: Optional[str] = None, competitor_id: Optional[str] = None):
    load(pid)
    return list_project_facts(pid, category=category, competitor_id=competitor_id)


@app.get("/projects/{pid}/suggestions")
def get_suggestions(pid: str):
    project = load(pid)
    return {
        "coverage": get_coverage(pid),
        "follow_ups": build_default_suggestions(pid, project=project, limit=5),
        "cache": get_cache_stats(pid),
        "metrics": get_metrics(pid),
    }


@app.post("/projects/{pid}/follow-up/skip")
def skip_follow_up(pid: str, body: SkipFollowUpRequest):
    project = load(pid)
    skip_followup(pid, body.category, body.question)
    return {
        "coverage": get_coverage(pid),
        "follow_ups": build_default_suggestions(pid, project=project, limit=5),
    }


@app.get("/projects/{pid}/cache")
def cache_stats(pid: str):
    load(pid)
    return get_cache_stats(pid)


@app.delete("/projects/{pid}/cache")
def purge_cache(pid: str):
    load(pid)
    return {"cleared": clear_cache(pid)}


@app.get("/projects/{pid}/activity")
def project_activity(pid: str, limit: int = Query(default=40, ge=1, le=200)):
    load(pid)
    return list_activity(pid, limit=limit)


@app.get("/projects/{pid}/metrics")
def project_metrics(pid: str):
    load(pid)
    return get_metrics(pid)


@app.post("/projects/{pid}/feedback")
def submit_feedback(pid: str, body: FeedbackRequest):
    load(pid)
    fid = uuid.uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        con.execute(
            "INSERT INTO feedback(id, project_id, finding_id, rating, comment, created_at) VALUES (?,?,?,?,?,?)",
            [fid, pid, body.finding_id, body.rating, body.comment.strip(), now],
        )
    return {"id": fid, "rating": body.rating}


@app.get("/projects/{pid}/findings")
def list_findings(pid: str):
    load(pid)
    with db() as con:
        return _list_findings(con, pid)


@app.delete("/projects/{pid}/findings/{fid}")
def delete_finding(pid: str, fid: str):
    load(pid)
    with db() as con:
        cur = con.execute("DELETE FROM findings WHERE project_id=? AND id=?", [pid, fid])
        if cur.rowcount == 0:
            raise HTTPException(404, "Finding not found")
    return {"deleted": fid}


@app.post("/projects/{pid}/ask")
def ask(pid: str, body: Question):
    project = load(pid)
    result = answer(pid, body.question, project=project, force_refresh=body.force_refresh)
    finding_id = None
    if result.get("ok") and not result.get("cached"):
        finding_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        with db() as con:
            con.execute(
                "INSERT INTO findings(id, project_id, category, question, answer, sources_json, model, "
                "prompt_version, citation_report_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    finding_id, pid, result.get("category") or "general", body.question,
                    result["answer"], json.dumps(result.get("sources") or []),
                    result.get("model"), result.get("prompt_version") or CHAT_PROMPT_VERSION,
                    json.dumps(result.get("citation_report") or {}), now,
                ],
            )
    result["finding_id"] = finding_id
    result["coverage"] = get_coverage(pid)
    result["cache"] = get_cache_stats(pid)
    return result


@app.get("/projects/{pid}/report/validated")
def validated_report(pid: str):
    """Structured PRD PR-011 / PR-016 report separating facts, customer signals, interpretations, and hypotheses."""
    p = load(pid)
    with db() as con:
        sources = _list_project_sources(con, pid)
        findings = _list_findings(con, pid)
    facts = list_project_facts(pid)
    rev = get_review_analysis(pid)
    known_ids = {s["id"] for s in sources}

    by_cat: dict[str, list[dict]] = {}
    for f in facts:
        by_cat.setdefault(f["category"], []).append(f)

    pricing_facts = by_cat.get("pricing", []) + by_cat.get("plan", [])
    feature_facts = by_cat.get("feature", []) + by_cat.get("product", []) + by_cat.get("service", [])
    faq_facts = by_cat.get("faq", [])
    aud_facts = by_cat.get("target_audience", [])

    opportunity_hypotheses = []
    if rev["negative_themes"]:
        top_neg = rev["negative_themes"][0]
        opportunity_hypotheses.append(
            f"Possible opportunity to investigate: {top_neg['count']} uploaded review(s) mention negative feedback on '{top_neg['topic']}'. Validate whether addressing this gap differentiates your offering."
        )
    if not faq_facts:
        opportunity_hypotheses.append(
            "Possible opportunity to investigate: competitor return/warranty/FAQ terms were not clearly stated in collected pages — clear policies could reduce buyer hesitation."
        )

    sections = [
        {
            "key": "business_context", "label": "Business Context", "kind": "context",
            "body": f"{p['name']}: {p['business_idea']}" + (f" (Target: {p['target_customer']})" if p.get("target_customer") else ""),
            "source_ids": [], "requires_citation": False, "is_incomplete": False,
        },
        {
            "key": "pricing", "label": "Pricing Comparison", "kind": "verified_fact",
            "body": "\n".join(f"- {f['claim']} ({f['evidence_level']} confidence)" for f in pricing_facts[:10]),
            "source_ids": list({f["source_id"] for f in pricing_facts[:10]}),
            "requires_citation": True, "is_incomplete": len(pricing_facts) == 0,
        },
        {
            "key": "features", "label": "Feature & Product Comparison", "kind": "verified_fact",
            "body": "\n".join(f"- {f['claim']} ({f['evidence_level']} confidence)" for f in feature_facts[:12]),
            "source_ids": list({f["source_id"] for f in feature_facts[:12]}),
            "requires_citation": True, "is_incomplete": len(feature_facts) == 0,
        },
        {
            "key": "target_audience", "label": "Target Audience", "kind": "verified_fact",
            "body": "\n".join(f"- {f['claim']}" for f in aud_facts[:6]),
            "source_ids": list({f["source_id"] for f in aud_facts[:6]}),
            "requires_citation": True, "is_incomplete": len(aud_facts) == 0,
        },
        {
            "key": "faqs", "label": "FAQs & Policies", "kind": "verified_fact",
            "body": "\n".join(f"- {f['claim']}" for f in faq_facts[:8]),
            "source_ids": list({f["source_id"] for f in faq_facts[:8]}),
            "requires_citation": True, "is_incomplete": len(faq_facts) == 0,
        },
        {
            "key": "review_sentiment", "label": "Customer Signals (Reviews)", "kind": "customer_signal",
            "body": (
                f"Analyzed {rev['total_reviews']} reviews (avg rating {rev['avg_rating']}): "
                f"{rev['sentiment_distribution']['positive']} positive, "
                f"{rev['sentiment_distribution']['neutral']} neutral, "
                f"{rev['sentiment_distribution']['negative']} negative. {rev['dataset_note']}"
                if rev["total_reviews"] > 0 else ""
            ),
            "source_ids": [s["id"] for s in sources if s["source_type"] == "csv"],
            "requires_citation": True, "is_incomplete": rev["total_reviews"] == 0,
        },
        {
            "key": "opportunities", "label": "Opportunity Hypotheses (Validate Further)", "kind": "opportunity_hypothesis",
            "body": "\n".join(f"- {h}" for h in opportunity_hypotheses),
            "source_ids": [], "requires_citation": False, "is_incomplete": len(opportunity_hypotheses) == 0,
        },
    ]

    validation = validate_report_sections(sections, known_ids, has_pricing_fact=len(pricing_facts) > 0)
    return {
        "project": p["name"],
        "research_version": get_research_version(pid),
        "prompt_versions": {"chat": CHAT_PROMPT_VERSION, "facts": FACT_PROMPT_VERSION, "report": REPORT_PROMPT_VERSION},
        "validation": validation,
        "sections": sections,
        "findings_count": len(findings),
    }


@app.get("/projects/{pid}/report", response_class=PlainTextResponse)
def report(pid: str):
    p = load(pid)
    topics = {
        "Pricing": "pricing plans cost price fee free trial rupee discount EMI",
        "Features": "product features services offerings membership delivery warranty benefits",
        "Audience": "who this product is for target customer buyers users shoppers",
        "Sentiment": "review rating pros cons complaint issue praise liked disliked",
    }
    with db() as con:
        sources = _list_project_sources(con, pid)

    out = [f"# {p['name']}", f"Business idea: {p['business_idea']}", ""]
    if not sources:
        for url in p["competitor_urls"]:
            out.append(f"## {url}")
            out.append("Not collected yet.\n")
        return "\n".join(out)

    for s in sources:
        heading = f"{s['url']}" if s["label"] == s["url"] else f"{s['label']} [{s['source_type'].upper()}]"
        out.append(f"## {s['url']}")
        if s["label"] != s["url"]:
            out.append(f"**Source:** {heading} ({s['word_count'] or '?'} words · {s['chunks_count']} chunks)\n")
        active_topics = ("Sentiment", "Features", "Pricing") if s["source_type"] == "csv" else ("Pricing", "Features", "Audience")
        for title in active_topics:
            hits = search(pid, topics[title], url=s["url"], k=2)
            if hits:
                snippet = " | ".join(h["text"][:260].rstrip() for h in hits)
                found = f"{snippet}… [source]({s['url']})"
            else:
                found = "Not found in collected text."
            out.append(f"**{title}:** {found}\n")
    out.append("_Excerpts are matched automatically and may be incomplete. Check each source._")
    return "\n".join(out)


@app.get("/projects/{pid}/export")
def export_report(pid: str, format: str = Query(default="md", pattern="^(md|pdf|docx)$")):
    p = load(pid)
    with db() as con:
        sources = _list_project_sources(con, pid)
        findings = _list_findings(con, pid)
    facts = list_project_facts(pid)
    rev = get_review_analysis(pid)
    cov = get_coverage(pid)

    data = build_report_data(
        project=p,
        research_version=get_research_version(pid),
        prompt_versions={"chat": CHAT_PROMPT_VERSION, "facts": FACT_PROMPT_VERSION, "report": REPORT_PROMPT_VERSION},
        coverage=cov,
        sources=sources,
        facts=facts,
        reviews=rev,
        findings=findings,
        dimensions=REPORT_DIMENSIONS,
    )
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in p["name"].lower().strip()).strip("_") or "rivalscope"

    if format == "pdf":
        return Response(
            content=render_pdf(data),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_report.pdf"'},
        )
    if format == "docx":
        return Response(
            content=render_docx(data),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_report.docx"'},
        )
    return PlainTextResponse(
        render_markdown(data),
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_report.md"'},
    )


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(
        Path(__file__).parent / "static" / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )
