import os
import sqlite3
from contextlib import contextmanager

DEFAULT_DB = "/tmp/rivalscope.db" if os.getenv("VERCEL") else "marketscout.db"
DB_PATH = os.getenv("DATABASE_PATH", DEFAULT_DB)


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH)
    try:
        with con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS projects("
                "id TEXT PRIMARY KEY, data TEXT, created_at TEXT, research_version INTEGER DEFAULT 1, updated_at TEXT)"
            )
            pcols = {r[1] for r in con.execute("PRAGMA table_info(projects)").fetchall()}
            if "created_at" not in pcols:
                con.execute("ALTER TABLE projects ADD COLUMN created_at TEXT")
            if "research_version" not in pcols:
                con.execute("ALTER TABLE projects ADD COLUMN research_version INTEGER DEFAULT 1")
            if "updated_at" not in pcols:
                con.execute("ALTER TABLE projects ADD COLUMN updated_at TEXT")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS competitors(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    name TEXT,
                    homepage_url TEXT,
                    pricing_url TEXT,
                    features_url TEXT,
                    faq_url TEXT,
                    status TEXT,
                    last_error TEXT,
                    last_collected_at TEXT
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_competitors_project ON competitors(project_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS sources(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    source_type TEXT,
                    label TEXT,
                    url TEXT,
                    word_count INTEGER,
                    chunks_count INTEGER,
                    quality TEXT,
                    collected_at TEXT,
                    meta_json TEXT,
                    http_status INTEGER,
                    competitor_id TEXT
                )
                """
            )
            scols = {r[1] for r in con.execute("PRAGMA table_info(sources)").fetchall()}
            if "http_status" not in scols:
                con.execute("ALTER TABLE sources ADD COLUMN http_status INTEGER")
            if "competitor_id" not in scols:
                con.execute("ALTER TABLE sources ADD COLUMN competitor_id TEXT")
            con.execute("CREATE INDEX IF NOT EXISTS idx_sources_project ON sources(project_id)")

            con.execute(
                "CREATE TABLE IF NOT EXISTS chunks("
                "project_id TEXT, url TEXT, text TEXT, collected_at TEXT, vec BLOB, source_id TEXT)"
            )
            ccols = {r[1] for r in con.execute("PRAGMA table_info(chunks)").fetchall()}
            if "source_id" not in ccols:
                con.execute("ALTER TABLE chunks ADD COLUMN source_id TEXT")
            con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_project ON chunks(project_id)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS facts(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    competitor_id TEXT,
                    category TEXT,
                    claim TEXT,
                    evidence TEXT,
                    source_id TEXT,
                    source_url TEXT,
                    evidence_level TEXT,
                    prompt_version TEXT,
                    research_version INTEGER,
                    created_at TEXT
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_facts_project ON facts(project_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    source_id TEXT,
                    row_index INTEGER,
                    product TEXT,
                    rating REAL,
                    review_date TEXT,
                    title TEXT,
                    text TEXT,
                    sentiment TEXT,
                    topics_json TEXT,
                    created_at TEXT
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_reviews_project ON reviews(project_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS review_themes(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    source_id TEXT,
                    theme_type TEXT,
                    topic TEXT,
                    count INTEGER,
                    examples_json TEXT,
                    created_at TEXT
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_themes_project ON review_themes(project_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS research_jobs(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    state TEXT,
                    current_task TEXT,
                    plan_json TEXT,
                    completed_tasks_json TEXT,
                    failed_tasks_json TEXT,
                    retry_count INTEGER DEFAULT 0,
                    error_message TEXT,
                    started_at TEXT,
                    completed_at TEXT
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_jobs_project ON research_jobs(project_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS findings(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    category TEXT,
                    question TEXT,
                    answer TEXT,
                    sources_json TEXT,
                    model TEXT,
                    prompt_version TEXT,
                    citation_report_json TEXT,
                    created_at TEXT
                )
                """
            )
            fcols = {r[1] for r in con.execute("PRAGMA table_info(findings)").fetchall()}
            if "prompt_version" not in fcols:
                con.execute("ALTER TABLE findings ADD COLUMN prompt_version TEXT")
            if "citation_report_json" not in fcols:
                con.execute("ALTER TABLE findings ADD COLUMN citation_report_json TEXT")
            con.execute("CREATE INDEX IF NOT EXISTS idx_findings_project ON findings(project_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS question_cache(
                    cache_key TEXT PRIMARY KEY,
                    project_id TEXT,
                    research_version INTEGER,
                    prompt_version TEXT,
                    question TEXT,
                    answer TEXT,
                    sources_json TEXT,
                    follow_ups_json TEXT,
                    category TEXT,
                    model TEXT,
                    hits INTEGER DEFAULT 0,
                    created_at TEXT
                )
                """
            )
            qcols = {r[1] for r in con.execute("PRAGMA table_info(question_cache)").fetchall()}
            if "research_version" not in qcols:
                con.execute("ALTER TABLE question_cache ADD COLUMN research_version INTEGER")
            if "prompt_version" not in qcols:
                con.execute("ALTER TABLE question_cache ADD COLUMN prompt_version TEXT")
            con.execute("CREATE INDEX IF NOT EXISTS idx_cache_project ON question_cache(project_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS skipped_followups(
                    project_id TEXT,
                    category TEXT,
                    question_norm TEXT,
                    created_at TEXT,
                    PRIMARY KEY (project_id, question_norm)
                )
                """
            )

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS activity_events(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    job_id TEXT,
                    operation TEXT,
                    model TEXT,
                    prompt_version TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    latency_ms INTEGER,
                    cache_hit INTEGER,
                    retrieved_chunks INTEGER,
                    source_ids_json TEXT,
                    error TEXT,
                    created_at TEXT
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_activity_project ON activity_events(project_id)")

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback(
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    finding_id TEXT,
                    rating INTEGER,
                    comment TEXT,
                    created_at TEXT
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_feedback_project ON feedback(project_id)")
            yield con
    finally:
        con.close()
