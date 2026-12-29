"""Structured competitor fact extraction & citation validation (PR-006, PR-016)."""

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from .chain import build_llm, build_qa_chain
from .db import db
from .prompts import FACT_EXTRACTION_SYSTEM_PROMPT, FACT_PROMPT_VERSION

FactCategory = Literal[
    "product", "service", "pricing", "plan", "feature",
    "target_audience", "value_prop", "faq", "strength", "complaint",
]
EvidenceLevel = Literal["high", "medium", "low"]

VALID_CATEGORIES = {
    "product", "service", "pricing", "plan", "feature",
    "target_audience", "value_prop", "faq", "strength", "complaint",
}

CURRENCY_RE = re.compile(
    r"(?:₹|Rs\.?\s?|INR\s?|USD\s?|\$|€|£)\s?\d[\d,]*(?:\.\d{1,2})?"
    r"(?:\s?(?:/|per\s?)(?:month|mo|year|yr|user|seat|day|order))?",
    re.IGNORECASE,
)


class ExtractedFact(BaseModel):
    category: FactCategory
    claim: str = Field(min_length=3, max_length=280)
    evidence: str = Field(min_length=3, max_length=400)
    source_id: str
    source_url: str
    evidence_level: EvidenceLevel = "high"


def extract_currency_mentions(text: str) -> list[str]:
    """Extract explicit currency/price strings without inventing values."""
    seen = set()
    out = []
    for m in CURRENCY_RE.finditer(text or ""):
        val = " ".join(m.group(0).split())
        if val.lower() not in seen:
            seen.add(val.lower())
            out.append(val)
    return out


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [" ".join(p.split()) for p in parts if 20 <= len(p.strip()) <= 360]


def heuristic_extract_facts(source_id: str, source_url: str, source_type: str, text: str) -> list[ExtractedFact]:
    """Deterministic evidence-grounded extractor so facts populate even without LLM."""
    sentences = _split_sentences(text)
    facts: list[ExtractedFact] = []
    seen_claims: set[str] = set()

    def add_fact(cat: FactCategory, claim: str, evidence: str, level: EvidenceLevel = "high"):
        sig = (cat + ":" + claim.lower()[:80])
        if sig in seen_claims or len(facts) >= 18:
            return
        seen_claims.add(sig)
        facts.append(ExtractedFact(
            category=cat,
            claim=claim[:260],
            evidence=evidence[:360],
            source_id=source_id,
            source_url=source_url,
            evidence_level=level,
        ))

    if source_type == "csv":
        for s in sentences:
            sl = s.lower()
            if any(k in sl for k in ("rating: 1", "rating: 2", "cons:", "slow", "broken", "damaged", "late", "poor", "refund issue", "bug")):
                add_fact("complaint", s[:160], s, "medium")
            elif any(k in sl for k in ("rating: 5", "rating: 4", "pros:", "great", "love", "fast", "affordable", "helpful")):
                add_fact("strength", s[:160], s, "medium")
        return facts

    for s in sentences:
        sl = s.lower()
        prices = extract_currency_mentions(s)
        if prices:
            add_fact("pricing", f"Mentions pricing/amount: {', '.join(prices[:3])}", s, "high")
        if any(k in sl for k in ("plan", "subscription", "membership", "free trial", "freemium", "tier", "emi")):
            add_fact("plan", s[:160], s, "high")
        if any(k in sl for k in ("return", "refund", "warranty", "exchange", "cancel", "faq", "support", "24/7")):
            add_fact("faq", s[:160], s, "high")
        if any(k in sl for k in ("for beginners", "for students", "for teams", "target", "designed for", "built for", "perfect for")):
            add_fact("target_audience", s[:160], s, "high")
        if any(k in sl for k in ("delivery", "cashback", "mentor", "analytics", "api", "dashboard", "live session", "courses", "certification", "supercoin", "minutes")):
            add_fact("feature", s[:160], s, "high")
        if any(k in sl for k in ("trusted", "fastest", "largest", "leading", "no-cost", "guaranteed", "all-in-one")):
            add_fact("value_prop", s[:160], s, "medium")
    return facts


def _parse_llm_facts(raw: str, allowed_sources: dict[str, str]) -> list[ExtractedFact]:
    """Validate LLM-returned JSON facts strictly; reject any invented source_id/source_url."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        items = json.loads(cleaned[start:end + 1])
    except Exception:
        return []
    if not isinstance(items, list):
        return []

    valid: list[ExtractedFact] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("source_id") or "").strip()
        if sid not in allowed_sources:
            continue
        # Force canonical URL from DB so LLM can never invent a URL
        canonical_url = allowed_sources[sid]
        cat = str(item.get("category") or "").strip().lower()
        if cat not in VALID_CATEGORIES:
            continue
        level = str(item.get("evidence_level") or "high").strip().lower()
        if level not in ("high", "medium", "low"):
            level = "medium"
        try:
            fact = ExtractedFact(
                category=cat,
                claim=str(item.get("claim") or "").strip(),
                evidence=str(item.get("evidence") or "").strip(),
                source_id=sid,
                source_url=canonical_url,
                evidence_level=level,
            )
            valid.append(fact)
        except Exception:
            continue
    return valid


def extract_facts_for_project(project_id: str, research_version: int, use_llm: bool = True) -> dict:
    """Extract & store Pydantic-validated facts across all indexed sources."""
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
    with db() as con:
        src_rows = con.execute(
            "SELECT id, url, source_type, label, competitor_id FROM sources WHERE project_id=?",
            [project_id],
        ).fetchall()
        chunk_rows = con.execute(
            "SELECT COALESCE(source_id, 'legacy:' || url), url, text FROM chunks WHERE project_id=?",
            [project_id],
        ).fetchall()

    # Group chunks per source
    source_texts: dict[str, str] = {}
    source_meta: dict[str, dict] = {}
    for sid, url, stype, label, comp_id in src_rows:
        source_meta[sid] = {"url": url, "source_type": stype, "label": label, "competitor_id": comp_id}
    for sid, url, txt in chunk_rows:
        if sid not in source_meta:
            source_meta[sid] = {"url": url, "source_type": "web", "label": url, "competitor_id": None}
        prev = source_texts.get(sid, "")
        if len(prev) < 6000:
            source_texts[sid] = (prev + "\n\n" + txt).strip()[:6000]

    if not source_texts:
        return {"extracted_count": 0, "method": "none", "facts": []}

    allowed_sources = {sid: meta["url"] for sid, meta in source_meta.items()}
    extracted: list[ExtractedFact] = []
    method = "heuristic"

    key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "").strip().rstrip("/")
    model_name = (os.getenv("LLM_MODEL") or "").strip()

    if use_llm and key and base_url and model_name:
        try:
            prompt_blocks = []
            for sid, text in list(source_texts.items())[:8]:
                meta = source_meta[sid]
                prompt_blocks.append(
                    f"source_id: {sid}\nsource_url: {meta['url']}\nsource_type: {meta['source_type']}\ncontent:\n{text[:2500]}"
                )
            llm = build_llm(base_url=base_url, api_key=key, model=model_name, temperature=0.0)
            chain = build_qa_chain(llm, system_prompt=FACT_EXTRACTION_SYSTEM_PROMPT)
            ai_msg = chain.invoke({"user_message": "\n\n---\n\n".join(prompt_blocks)})
            raw = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            llm_facts = _parse_llm_facts(raw, allowed_sources)
            if llm_facts:
                extracted = llm_facts
                method = f"llm ({model_name})"
        except Exception:
            extracted = []

    if not extracted:
        for sid, text in source_texts.items():
            meta = source_meta[sid]
            extracted.extend(heuristic_extract_facts(sid, meta["url"], meta["source_type"], text))
        method = "heuristic_grounded"

    now = datetime.now(timezone.utc).isoformat()
    saved = []
    with db() as con:
        con.execute("DELETE FROM facts WHERE project_id=?", [project_id])
        for f in extracted:
            fid = uuid.uuid4().hex
            comp_id = (source_meta.get(f.source_id) or {}).get("competitor_id")
            con.execute(
                "INSERT INTO facts(id, project_id, competitor_id, category, claim, evidence, source_id, source_url, "
                "evidence_level, prompt_version, research_version, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    fid, project_id, comp_id, f.category, f.claim, f.evidence,
                    f.source_id, f.source_url, f.evidence_level, FACT_PROMPT_VERSION, research_version, now,
                ],
            )
            saved.append({"id": fid, "competitor_id": comp_id, **f.model_dump(), "prompt_version": FACT_PROMPT_VERSION})

    return {"extracted_count": len(saved), "method": method, "prompt_version": FACT_PROMPT_VERSION, "facts": saved}


def list_project_facts(project_id: str, category: str | None = None, competitor_id: str | None = None) -> list[dict]:
    sql = (
        "SELECT id, competitor_id, category, claim, evidence, source_id, source_url, "
        "evidence_level, prompt_version, research_version, created_at FROM facts WHERE project_id=?"
    )
    args: list = [project_id]
    if category:
        sql += " AND category=?"
        args.append(category)
    if competitor_id:
        sql += " AND competitor_id=?"
        args.append(competitor_id)
    sql += " ORDER BY category, evidence_level"
    with db() as con:
        rows = con.execute(sql, args).fetchall()
    return [
        {
            "id": r[0], "competitor_id": r[1], "category": r[2], "claim": r[3],
            "evidence": r[4], "source_id": r[5], "source_url": r[6],
            "evidence_level": r[7], "prompt_version": r[8], "research_version": r[9], "created_at": r[10],
        }
        for r in rows
    ]


def validate_citations(text: str, sources: list[dict]) -> dict:
    """Validate [n] citations in an LLM answer against retrieved source list (PR-016)."""
    if not text:
        return {"cited_ids": [], "invalid_ids": [], "missing_citations": True, "citation_accuracy": 0.0, "status": "empty"}
    cited = sorted({int(m) for m in re.findall(r"\[(\d+)\]", text)})
    max_id = len(sources)
    invalid = [i for i in cited if i < 1 or i > max_id]
    valid = [i for i in cited if 1 <= i <= max_id]
    insufficient = any(
        phrase in text.lower()
        for phrase in ("not found in collected sources", "insufficient evidence", "cannot determine", "no matching excerpts")
    )
    missing = (len(valid) == 0) and (not insufficient) and (max_id > 0)
    accuracy = round(len(valid) / len(cited), 3) if cited else (1.0 if insufficient else 0.0)
    status = "pass"
    if invalid:
        status = "invalid_citations"
    elif missing:
        status = "missing_citations"
    elif insufficient and not valid:
        status = "limited_evidence"
    return {
        "cited_ids": cited,
        "valid_ids": valid,
        "invalid_ids": invalid,
        "missing_citations": missing,
        "insufficient_noted": insufficient,
        "citation_accuracy": accuracy,
        "status": status,
    }


def validate_report_sections(sections: list[dict], known_source_ids: set[str], has_pricing_fact: bool) -> dict:
    """Run PR-016 quality checks across generated report sections."""
    empty_sections = []
    invalid_source_refs = []
    missing_citation_sections = []

    for sec in sections:
        body = (sec.get("body") or "").strip()
        sids = sec.get("source_ids") or []
        if not body:
            empty_sections.append(sec["key"])
        for sid in sids:
            if sid not in known_source_ids:
                invalid_source_refs.append({"section": sec["key"], "source_id": sid})
        if sec.get("requires_citation") and not sids and not sec.get("is_incomplete"):
            missing_citation_sections.append(sec["key"])

    ok = (not invalid_source_refs) and (not missing_citation_sections)
    return {
        "status": "pass" if ok else "incomplete",
        "empty_sections": empty_sections,
        "invalid_source_ids": invalid_source_refs,
        "missing_citation_sections": missing_citation_sections,
        "has_pricing_evidence": has_pricing_fact,
    }
