import csv
import io
import ipaddress
import os
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura

AGENT = "RivalScopeBot/0.1"
MAX_FETCH_BYTES = int(os.getenv("MAX_FETCH_BYTES", str(2 * 1024 * 1024)))
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE_WORDS", "180"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP_WORDS", "30"))

HIGH_VALUE_PATH_TERMS = {
    "pricing": 10, "price": 10, "plans": 9, "plan": 8,
    "features": 9, "feature": 8, "product": 6, "products": 6,
    "solutions": 6, "services": 6, "compare": 9, "comparison": 9,
    "about": 5, "faq": 8, "help": 4, "support": 4,
    "policy": 6, "refund": 7, "return": 6, "returns": 6, "warranty": 7,
    "shipping": 6, "delivery": 6, "membership": 8, "plus": 5, "prime": 5,
    "emi": 7, "offers": 6, "deals": 5, "reviews": 8, "customers": 6,
    "specs": 8, "specifications": 8, "enterprise": 6, "security": 5,
}

SKIP_PATH_TERMS = {
    "login", "signin", "sign-in", "signup", "sign-up", "register", "logout",
    "cart", "checkout", "basket", "account", "profile", "settings", "wishlist",
    "privacy", "cookie", "cookies", "legal", "gdpr", "careers", "jobs", "press",
    "investors", "sitemap", "cdn-cgi", "wp-admin", "wp-login",
}

SKIP_EXTENSIONS = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico",
    ".css", ".js", ".json", ".xml", ".zip", ".gz", ".mp4", ".mp3", ".woff", ".woff2",
)


def validate_url(url: str):
    """Allow only public http(s) addresses (SSRF protection)."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError("URL must start with http:// or https://")
    try:
        infos = socket.getaddrinfo(p.hostname, None)
    except socket.gaierror as e:
        raise ValueError(f"Could not resolve host '{p.hostname}'") from e
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("Private or local addresses are not allowed")


def _normalize_url(url: str) -> str:
    clean, _ = urldefrag(url.strip())
    p = urlparse(clean)
    path = p.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return f"{p.scheme.lower()}://{p.netloc.lower()}{path}" + (f"?{p.query}" if p.query else "")


def _get(client: httpx.Client, url: str) -> httpx.Response:
    for _ in range(5):
        validate_url(url)
        r = client.get(url)
        if not r.has_redirect_location:
            return r
        url = str(r.next_request.url)
    raise ValueError("Too many redirects")


def _get_robot_parser(client: httpx.Client, url: str, cache: dict[str, RobotFileParser | None]) -> RobotFileParser | None:
    origin = f"{urlparse(url).scheme}://{urlparse(url).netloc}".lower()
    if origin in cache:
        return cache[origin]
    robots_url = urljoin(origin, "/robots.txt")
    robots = _get(client, robots_url)
    if robots.status_code in (401, 403) or robots.status_code >= 500:
        raise ValueError(f"Could not confirm robots.txt permission (HTTP {robots.status_code})")
    if robots.status_code == 200:
        rules = RobotFileParser()
        rules.parse(robots.text.splitlines())
        cache[origin] = rules
        return rules
    cache[origin] = None
    return None


class _PageParser(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url
        self.in_title = False
        self.title_parts: list[str] = []
        self._current_href: str | None = None
        self._anchor_parts: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "title":
            self.in_title = True
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self._current_href = href.strip()
                self._anchor_parts = []

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        if self._current_href is not None:
            self._anchor_parts.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "title":
            self.in_title = False
        elif tag == "a" and self._current_href is not None:
            full = urljoin(self.base_url, self._current_href)
            text = " ".join(" ".join(self._anchor_parts).split())
            self.links.append((full, text))
            self._current_href = None
            self._anchor_parts = []

    @property
    def title(self) -> str:
        return " ".join(" ".join(self.title_parts).split())[:140]


def _score_candidate(url: str, anchor: str, seed_host: str) -> int:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return -1
    if p.netloc.lower() != seed_host.lower():
        return -1
    path_lower = p.path.lower()
    if path_lower.endswith(SKIP_EXTENSIONS):
        return -1
    if len(url) > 220 or path_lower.count("/") > 4:
        return -1

    path_tokens = set(re.findall(r"[a-z]+", path_lower))
    anchor_tokens = set(re.findall(r"[a-z]+", anchor.lower()))
    if (path_tokens | anchor_tokens) & SKIP_PATH_TERMS:
        return -1

    score = 0
    for term, weight in HIGH_VALUE_PATH_TERMS.items():
        if term in path_tokens:
            score += weight
        elif term in anchor_tokens:
            score += max(2, weight // 2)

    # Prefer cleaner, shallower URLs without noisy query strings
    if p.query:
        score -= 4
    if path_lower.count("/") <= 2:
        score += 2
    return score


def discover_subpages(html: str, seed_url: str, limit: int = 3) -> list[str]:
    if limit <= 0:
        return []
    parser = _PageParser(seed_url)
    try:
        parser.feed(html)
    except Exception:
        return []

    seed_norm = _normalize_url(seed_url)
    seed_host = urlparse(seed_url).netloc.lower()
    scored: dict[str, int] = {}

    for raw_href, anchor in parser.links:
        try:
            norm = _normalize_url(raw_href)
        except Exception:
            continue
        if norm == seed_norm:
            continue
        s = _score_candidate(norm, anchor, seed_host)
        if s >= 5:
            scored[norm] = max(scored.get(norm, 0), s)

    ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
    return [u for u, _ in ranked[:limit]]


def _is_noisy_line(line: str) -> bool:
    """Drop giant SEO link dumps (e.g. concatenated brand directories)."""
    if len(line) < 100:
        return False
    words = line.split()
    if not words:
        return True
    avg_word_len = sum(len(w) for w in words) / len(words)
    # Normal English averages ~4.5-6 chars/word; glued nav/SEO strings jump way higher
    if avg_word_len > 14:
        return True
    # Detect glued words like "FlipkartGoogle", "10aInfinix", "SignatureOppo"
    glued = re.findall(r"[a-z0-9][A-Z][a-z]", line)
    if len(glued) >= 4:
        return True
    return False


def clean_extracted_text(text: str) -> str:
    kept = []
    seen = set()
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if _is_noisy_line(line):
            continue
        sig = line.lower()
        if len(line) > 40 and sig in seen:
            continue
        seen.add(sig)
        kept.append(line)
    return "\n".join(kept).strip()


def quality_label(word_count: int) -> str:
    if word_count >= 250:
        return "rich"
    if word_count >= 60:
        return "ok"
    return "thin"


def _friendly_http_error(code: int) -> str:
    if code in (401, 403):
        return f"HTTP {code} (blocked / bot protection). Try pasting the page text or uploading a CSV instead."
    if code == 404:
        return "HTTP 404 (page not found)."
    if code == 429:
        return "HTTP 429 (site rate-limited the request)."
    return f"HTTP {code} error while fetching page."


def _extract_readable(html: str) -> str:
    text = trafilatura.extract(
        html,
        include_tables=True,
        include_comments=False,
        favor_precision=True,
        deduplicate=True,
    ) or ""
    cleaned = clean_extracted_text(text)
    if len(cleaned.split()) < 80:
        fallback = trafilatura.extract(
            html,
            include_tables=True,
            include_comments=False,
            favor_recall=True,
            deduplicate=True,
        ) or ""
        fb_cleaned = clean_extracted_text(fallback)
        if len(fb_cleaned.split()) > len(cleaned.split()):
            cleaned = fb_cleaned
    return cleaned


def _fetch_single_page(client: httpx.Client, url: str, robots_cache: dict) -> tuple[str, str, str, str, int]:
    """Returns (final_url, title, clean_text, raw_html, http_status) or raises ValueError."""
    rules = _get_robot_parser(client, url, robots_cache)
    if rules and not rules.can_fetch(AGENT, url):
        raise ValueError("Blocked by robots.txt (respecting site policy — paste text or upload CSV if authorized).")
    page = _get(client, url)
    if page.status_code >= 400:
        raise ValueError(_friendly_http_error(page.status_code))
    if len(page.content) > MAX_FETCH_BYTES:
        raise ValueError(f"Page exceeds response size limit ({MAX_FETCH_BYTES // 1024} KB).")
    ctype = (page.headers.get("content-type") or "").lower()
    if ctype and "html" not in ctype and "text" not in ctype:
        raise ValueError(f"Unsupported content type: {ctype}")

    parser = _PageParser(str(page.url))
    try:
        parser.feed(page.text)
    except Exception:
        pass
    title = parser.title
    text = _extract_readable(page.text)
    if not text:
        raise ValueError("No readable static text found (page may be JavaScript-rendered — paste text or upload CSV instead).")
    return str(page.url), title, text, page.text, page.status_code


def collect_webpage(url: str) -> str:
    """Backwards-compatible single-page fetch returning cleaned text."""
    with httpx.Client(timeout=20, headers={"User-Agent": AGENT}) as client:
        _, _, text, _, _ = _fetch_single_page(client, url, {})
        return text


def collect_site(url: str, discover_subpages_enabled: bool = True, max_pages: int = 4) -> list[dict]:
    """Fetch a seed URL and optionally discover high-value same-domain subpages."""
    max_pages = max(1, min(int(max_pages), 8))
    results: list[dict] = []
    robots_cache: dict = {}

    with httpx.Client(timeout=20, headers={"User-Agent": AGENT}) as client:
        try:
            final_url, title, text, raw_html, status_code = _fetch_single_page(client, url, robots_cache)
        except Exception as e:
            return [{
                "url": url,
                "source_type": "web",
                "title": "",
                "status": "failed",
                "http_status": None,
                "text": "",
                "word_count": 0,
                "quality": "empty",
                "discovered_from": None,
                "error": str(e),
            }]

        wc = len(text.split())
        results.append({
            "url": _normalize_url(final_url),
            "source_type": "web",
            "title": title,
            "status": "completed",
            "http_status": status_code,
            "text": text,
            "word_count": wc,
            "quality": quality_label(wc),
            "discovered_from": None,
            "error": None,
        })

        if discover_subpages_enabled and max_pages > 1:
            candidates = discover_subpages(raw_html, final_url, limit=max_pages - 1)
            for sub_url in candidates:
                try:
                    sub_final, sub_title, sub_text, _, sub_status = _fetch_single_page(client, sub_url, robots_cache)
                    sub_wc = len(sub_text.split())
                    if sub_wc < 30:
                        continue
                    norm_sub = _normalize_url(sub_final)
                    if any(r["url"] == norm_sub for r in results):
                        continue
                    results.append({
                        "url": norm_sub,
                        "source_type": "subpage",
                        "title": sub_title,
                        "status": "completed",
                        "http_status": sub_status,
                        "text": sub_text,
                        "word_count": sub_wc,
                        "quality": quality_label(sub_wc),
                        "discovered_from": _normalize_url(final_url),
                        "error": None,
                    })
                except Exception as e:
                    results.append({
                        "url": sub_url,
                        "source_type": "subpage",
                        "title": "",
                        "status": "failed",
                        "http_status": None,
                        "text": "",
                        "word_count": 0,
                        "quality": "empty",
                        "discovered_from": _normalize_url(final_url),
                        "error": str(e),
                    })
    return results


def chunk(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap_words: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Paragraph-aware chunking so sentences and tables stay coherent."""
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for para in paragraphs:
        pwords = para.split()
        if len(pwords) > size:
            # Flush current buffer first
            if current:
                chunks.append("\n".join(current))
                current, current_words = [], 0
            # Window very long paragraphs cleanly
            step = max(1, size - overlap_words)
            for i in range(0, len(pwords), step):
                part = " ".join(pwords[i:i + size])
                if len(part.split()) >= 12 or not chunks:
                    chunks.append(part)
            continue

        if current and current_words + len(pwords) > size:
            chunks.append("\n".join(current))
            # Carry tail overlap words for continuity
            tail = " ".join(" ".join(current).split()[-overlap_words:]) if overlap_words > 0 else ""
            current = [tail] if tail else []
            current_words = len(tail.split()) if tail else 0

        current.append(para)
        current_words += len(pwords)

    if current:
        joined = "\n".join(current)
        if len(joined.split()) >= 12 or not chunks:
            chunks.append(joined)
    return chunks


# --- Review CSV parsing ---

_REVIEW_TEXT_COLS = ("review", "reviews", "text", "comment", "comments", "body", "feedback", "content", "description")
_REVIEW_TITLE_COLS = ("title", "headline", "summary")
_REVIEW_RATING_COLS = ("rating", "ratings", "stars", "score")
_REVIEW_DATE_COLS = ("date", "created_at", "timestamp", "reviewed_at")
_REVIEW_PROS_COLS = ("pros", "liked", "good")
_REVIEW_CONS_COLS = ("cons", "disliked", "bad", "issues")
_REVIEW_PRODUCT_COLS = ("product", "competitor", "company", "brand", "source")


def _find_col(headers_map: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in headers_map:
            return headers_map[c]
    for h_lower, orig in headers_map.items():
        if any(c in h_lower for c in candidates):
            return orig
    return None


def parse_reviews_csv(csv_text: str, max_rows: int = 300) -> tuple[list[str], dict]:
    """Parse customer reviews CSV into citation-ready text chunks + summary stats."""
    cleaned = csv_text.lstrip("\ufeff").strip()
    if not cleaned:
        raise ValueError("CSV content is empty.")

    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise ValueError("CSV must include a header row.")

    headers_map = {h.strip().lower(): h for h in reader.fieldnames if h and h.strip()}
    text_col = _find_col(headers_map, _REVIEW_TEXT_COLS)
    pros_col = _find_col(headers_map, _REVIEW_PROS_COLS)
    cons_col = _find_col(headers_map, _REVIEW_CONS_COLS)
    title_col = _find_col(headers_map, _REVIEW_TITLE_COLS)
    rating_col = _find_col(headers_map, _REVIEW_RATING_COLS)
    date_col = _find_col(headers_map, _REVIEW_DATE_COLS)
    product_col = _find_col(headers_map, _REVIEW_PRODUCT_COLS)

    if not text_col and not pros_col and not cons_col:
        # Fallback: join all non-empty columns per row
        use_all_cols = True
    else:
        use_all_cols = False

    entries: list[str] = []
    ratings: list[float] = []
    row_count = 0

    for row in reader:
        if row_count >= max_rows:
            break
        parts = []
        if use_all_cols:
            vals = [f"{k.strip()}: {v.strip()}" for k, v in row.items() if k and v and v.strip()]
            if not vals:
                continue
            entries.append(f"Row {row_count + 1} | " + " | ".join(vals))
            row_count += 1
            continue

        if product_col and (row.get(product_col) or "").strip():
            parts.append(f"Product: {row[product_col].strip()}")
        if rating_col and (row.get(rating_col) or "").strip():
            r_raw = row[rating_col].strip()
            parts.append(f"Rating: {r_raw}")
            m = re.search(r"(\d+(?:\.\d+)?)", r_raw)
            if m:
                val = float(m.group(1))
                if 0 <= val <= 10:
                    ratings.append(val)
        if date_col and (row.get(date_col) or "").strip():
            parts.append(f"Date: {row[date_col].strip()}")
        if title_col and (row.get(title_col) or "").strip():
            parts.append(f"Title: {row[title_col].strip()}")
        if text_col and (row.get(text_col) or "").strip():
            parts.append(f"Review: {' '.join(row[text_col].split())}")
        if pros_col and (row.get(pros_col) or "").strip():
            parts.append(f"Pros: {' '.join(row[pros_col].split())}")
        if cons_col and (row.get(cons_col) or "").strip():
            parts.append(f"Cons: {' '.join(row[cons_col].split())}")

        if not parts:
            continue
        entries.append(f"Review #{row_count + 1} | " + " | ".join(parts))
        row_count += 1

    if not entries:
        raise ValueError("No readable review rows found in CSV.")

    # Bundle ~3-5 reviews per chunk keeping each review intact under ~200 words
    chunks: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for entry in entries:
        ew = len(entry.split())
        if buf and buf_words + ew > 200:
            chunks.append("\n".join(buf))
            buf, buf_words = [], 0
        buf.append(entry)
        buf_words += ew
    if buf:
        chunks.append("\n".join(buf))

    avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else None
    meta = {
        "rows_parsed": row_count,
        "columns": list(headers_map.values()),
        "avg_rating": avg_rating,
        "rated_rows": len(ratings),
    }
    return chunks, meta
