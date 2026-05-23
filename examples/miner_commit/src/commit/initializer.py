"""Historical Fingerprinter submission: SQLite schema and connection setup for the linker."""

import logging
import sqlite3
from pathlib import Path
import contextlib

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "database.db"


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    """Fast, safe-enough pragmas for scoring replay (many sequential requests)."""
    cur = conn.cursor()
    for stmt in (
        "PRAGMA journal_mode=WAL",
        "PRAGMA synchronous=NORMAL",
        "PRAGMA temp_store=MEMORY",
        "PRAGMA cache_size=-32000",
        "PRAGMA mmap_size=67108864",
        "PRAGMA busy_timeout=3000",
    ):
        with contextlib.suppress(sqlite3.OperationalError):
            cur.execute(stmt)


def initialize_db(db_path: str | None = None) -> sqlite3.Connection:
    if db_path is None:
        db_path = str(DB_PATH)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _apply_pragmas(conn)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS fingerprints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fingerprint TEXT UNIQUE NOT NULL,
            visitor_id TEXT,
            user_agent TEXT,
            ip_address TEXT,
            architecture TEXT,
            canvas_geometry TEXT,
            canvas_text TEXT,
            canvas_winding INTEGER,
            audio_hash TEXT,
            audio_time_sum TEXT,
            color_depth INTEGER,
            color_gamut TEXT,
            contrast INTEGER,
            cookies_enabled INTEGER,
            cpu_class TEXT,
            device_memory INTEGER,
            fonts TEXT,
            font_preferences TEXT,
            forced_colors INTEGER,
            hardware_concurrency INTEGER,
            hdr INTEGER,
            indexed_db INTEGER,
            inverted_colors INTEGER,
            languages TEXT,
            local_storage INTEGER,
            math_signature TEXT,
            monochrome INTEGER,
            open_database INTEGER,
            os_cpu TEXT,
            os TEXT,
            pdf_viewer_enabled INTEGER,
            platform TEXT,
            plugins_count INTEGER,
            reduced_motion INTEGER,
            screen_frame TEXT,
            screen_resolution TEXT,
            session_storage INTEGER,
            timezone TEXT,
            max_touch_points INTEGER,
            vendor TEXT,
            vendor_flavors TEXT,
            gpu_renderer TEXT,
            gpu_vendor TEXT,
            browser_name TEXT,
            browser_version TEXT,
            css_signature TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    with contextlib.suppress(sqlite3.OperationalError):
        cursor.execute("ALTER TABLE fingerprints ADD COLUMN css_signature TEXT")

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_fp_gpu_cores_mem
        ON fingerprints(gpu_renderer, gpu_vendor, hardware_concurrency, device_memory)
        """
    )
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_fp_fingerprint ON fingerprints(fingerprint)")
    # Aligns with linker fuzzy filter on canvas prefix + GPU pair.
    with contextlib.suppress(sqlite3.OperationalError):
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_fp_gpu_vendor_canvas52
            ON fingerprints(
                gpu_renderer,
                gpu_vendor,
                substr(canvas_geometry, 1, 52)
            )
            """
        )

    conn.commit()
    logger.info("Database initialized at %s", db_path)

    return conn


__all__ = ["initialize_db"]
