"""Unit and integration tests for MarketScout AI (PRD Section 9)."""

import asyncio
import json
import uuid
from datetime import datetime, timezone

import httpx

from app.collect import (
    chunk,
    clean_extracted_text,
    discover_subpages,
    validate_url,
)
from app.db import db
from app.extract import (
    ExtractedFact,
    extract_currency_mentions,
    heuristic_extract_facts,
    validate_citations,
)
from app.main import app
from app.rag import (
    bump_research_version,
    clear_cache,
    lookup_cache,
    save_cache,
    search,
    skip_followup,
    build_default_suggestions,
)
from app.reviews import classify_sentiment, classify_topics


def test_url_validation_blocks_private_and_bad_schemes():
    for bad in ("http://127.0.0.1:8000", "http://localhost/admin", "ftp://example.com", "file:///etc/passwd"):
        try:
            validate_url(bad)
            raise AssertionError(f"Should have rejected {bad}")
        except ValueError:
            pass


def test_html_cleaning_removes_seo_glue():
    raw = (
        "Welcome to Acme. We ship within 48 hours.\n"
        "Top Stories :Brand Directory Best Selling on FlipkartGoogle Pixel 10aInfinix Note EdgeMotorola SignatureOppo K14x 5GOppo Reno 15 Pro\n\n"
        "Pro plan costs ₹499/month."
    )
    cleaned = clean_extracted_text(raw)
    assert "Pixel 10aInfinix" not in cleaned
    assert "₹499/month" in cleaned


def test_subpage_discovery_ranks_high_value_pages():
    html = (
        '<a href="/login">Login</a><a href="/pricing">Pricing</a>'
        '<a href="/features/analytics">Features</a><a href="/faq">FAQ</a>'
        '<a href="/doc.pdf">PDF</a><a href="https://other.com/pricing">Other</a>'
    )
    found = discover_subpages(html, "https://acme.com/", limit=3)
    assert found == ["https://acme.com/pricing", "https://acme.com/features/analytics", "https://acme.com/faq"]


def test_chunking_preserves_paragraphs():
    text = "Paragraph one with several words about pricing plans.\n\nParagraph two with several words about refund policies."
    parts = chunk(text, size=60, overlap_words=5)
    assert len(parts) == 1
    assert "pricing plans" in parts[0] and "refund policies" in parts[0]


def test_currency_extraction():
    txt = "Plans: ₹499/month, $15/month, or Rs 2,999/year."
    got = extract_currency_mentions(txt)
    assert any("499" in x for x in got)
    assert any("15" in x for x in got)
    assert any("2,999" in x for x in got)


def test_pydantic_fact_validation_and_heuristics():
    f = ExtractedFact(
        category="feature",
        claim="Offers weekly live mentor sessions",
        evidence="Students receive weekly live mentor sessions.",
        source_id="src_1",
        source_url="https://example.com/features",
        evidence_level="high",
    )
    assert f.evidence_level == "high"
    hs = heuristic_extract_facts("src_1", "https://example.com", "web", "Student plan costs ₹499/month with weekly live mentor sessions and 14-day refund policy.")
    cats = {x.category for x in hs}
    assert "pricing" in cats and "faq" in cats


def test_sentiment_and_topic_classification():
    assert classify_sentiment("Amazing mentor sessions and great value", rating=5) == "positive"
    assert classify_sentiment("Code editor crashes and support is terrible", rating=1) == "negative"
    assert classify_sentiment("It is not good for beginners", rating=3) == "negative"
    assert "price" in classify_topics("Feels overpriced at Rs 2999/month")
    assert "delivery" in classify_topics("Shipping was delayed by 10 days")


def test_citation_validation():
    srcs = [{"url": "https://a.com"}, {"url": "https://b.com"}]
    assert validate_citations("Pro costs $10 [1] and includes API [2].", srcs)["status"] == "pass"
    assert validate_citations("Claim [9].", srcs)["status"] == "invalid_citations"
    assert validate_citations("Unsupported claim with no cite.", srcs)["status"] == "missing_citations"
    assert validate_citations("Not found in collected sources: traffic missing.", srcs)["status"] == "limited_evidence"


def test_integration_full_workflow_and_cache_versioning():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Health
            h = await client.get("/api/health")
            assert h.status_code == 200 and h.json() == {"status": "ok", "version": "0.1.0"}

            # Create project & edit
            created = (await client.post("/projects", json={
                "name": "__pytest_proj__",
                "business_idea": "Low-cost coding platform for Indian students",
                "competitor_urls": ["https://example.com"],
            })).json()
            pid = created["id"]
            try:
                patched = (await client.patch(f"/projects/{pid}", json={"industry": "EdTech", "location": "India"})).json()
                assert patched["industry"] == "EdTech"

                # Upload review CSV
                csv_content = "rating,title,review,date\n1,Slow support,Support reply took 5 days,2026-11-01\n5,Great price,Affordable Rs 499/month plan,2026-11-02\n"
                r_csv = await client.post(f"/projects/{pid}/reviews", json={"filename": "r.csv", "content": csv_content})
                assert r_csv.status_code == 200
                rev = (await client.get(f"/projects/{pid}/reviews/analysis")).json()
                assert rev["total_reviews"] == 2
                assert rev["sentiment_distribution"]["negative"] == 1
                assert rev["sentiment_distribution"]["positive"] == 1

                # Add manual pricing text
                r_txt = await client.post(f"/projects/{pid}/sources/text", json={
                    "label": "Pricing Note",
                    "url": "https://example.com/pricing",
                    "text": "Starter costs ₹499/month with 14-day refund policy and weekly live mentor sessions for beginners.",
                })
                assert r_txt.status_code == 200

                # Extract structured facts (deterministic)
                ext = (await client.post(f"/projects/{pid}/facts/extract?use_llm=false")).json()
                assert ext["extracted_count"] >= 2
                facts = (await client.get(f"/projects/{pid}/facts")).json()
                assert any(f["category"] == "pricing" for f in facts)

                # Cache key & research_version invalidation
                save_cache(pid, "What is pricing?", "test-model", {
                    "answer": "₹499/month [1].",
                    "sources": [{"source_id": "s1", "url": "https://example.com/pricing"}],
                    "follow_ups": [], "category": "pricing", "model": "test-model",
                })
                assert lookup_cache(pid, "  what IS pricing? ", "test-model") is not None
                bump_research_version(pid)
                assert lookup_cache(pid, "What is pricing?", "test-model") is None

                # Follow-up skip rule
                sugs = (await client.get(f"/projects/{pid}/suggestions")).json()["follow_ups"]
                first = sugs[0]
                after_skip = (await client.post(f"/projects/{pid}/follow-up/skip", json={"category": first["category"], "question": first["question"]})).json()
                assert first["category"] not in [x["category"] for x in after_skip["follow_ups"]]

                # Validated report & metrics & feedback
                val_rep = (await client.get(f"/projects/{pid}/report/validated")).json()
                assert "validation" in val_rep and "sections" in val_rep
                metrics = (await client.get(f"/projects/{pid}/metrics")).json()
                assert metrics["reviews_count"] == 2 and metrics["facts_count"] >= 2
                fb = await client.post(f"/projects/{pid}/feedback", json={"rating": 1, "comment": "Useful"})
                assert fb.status_code == 200
            finally:
                await client.delete(f"/projects/{pid}")

    asyncio.run(run())
