"""SQLite persistence layer for NSE & BSE listed company fundamentals."""

from __future__ import annotations

import gzip
import os
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.environ.get("FUNDAMENTALS_DB_PATH", str(DATA_DIR / "fundamentals.db")))

COMPANY_COLUMNS = [
    "company_key",
    "isin",
    "company_name",
    "nse_symbol",
    "bse_code",
    "bse_id",
    "exchanges",
    "series",
    "bse_group",
    "nifty500",
    "sector",
    "industry",
    "face_value",
    "market_cap_cr",
    "current_price",
    "high_52w",
    "low_52w",
    "eps",
    "revenue_growth_yoy",
    "revenue_growth_3y",
    "net_profit_growth_yoy",
    "net_profit_growth_3y",
    "roe",
    "roce",
    "debt_to_equity",
    "opm_pct",
    "pe_ratio",
    "pb_ratio",
    "free_cash_flow_cr",
    "promoter_holding_pct",
    "promoter_pledge_pct",
    "promoter_pledge_total_pct",
    "dividend_yield_pct",
    "book_value",
    "data_sources",
    "sync_status",
    "sync_error",
    "last_synced_at",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_UNPACK_LOCK = threading.Lock()


def ensure_db_unpacked(db_path: Path | None = None) -> None:
    """Thread-safely decompress <name>.db.gz into <name>.db when missing, empty/corrupt, or older."""
    target = db_path or DB_PATH
    gz_path = target.with_suffix(target.suffix + ".gz")
    if not gz_path.exists():
        return
    with _UNPACK_LOCK:
        gz_stat = gz_path.stat()
        needs_unpack = (
            not target.exists()
            or target.stat().st_size < gz_stat.st_size
            or (gz_stat.st_mtime > target.stat().st_mtime + 2.0)
        )
        if needs_unpack:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_suffix(".db.unpacking")
            with gzip.open(gz_path, "rb") as src, tmp_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            # Clear stale WAL/SHM/journal sidecars from any previous empty DB before swapping in snapshot
            for suffix in ("-wal", "-shm", "-journal"):
                sidecar = Path(str(target) + suffix)
                if sidecar.exists():
                    try:
                        sidecar.unlink()
                    except OSError:
                        pass
            os.utime(tmp_path, None)
            os.replace(tmp_path, target)


def export_compressed_snapshot(db_path: Path | None = None) -> Path:
    """Checkpoint WAL, vacuum SQLite, and write a gzipped snapshot for GitHub/Cloud."""
    target = db_path or DB_PATH
    conn = sqlite3.connect(str(target), timeout=60.0)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("VACUUM;")
    finally:
        conn.close()
    gz_path = target.with_suffix(target.suffix + ".gz")
    with target.open("rb") as src, gzip.open(gz_path, "wb", compresslevel=9) as dst:
        shutil.copyfileobj(src, dst)
    # Keep target mtime at least as fresh as gz_path so local runs skip redundant unpacking
    os.utime(target, None)
    return gz_path


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL mode and row factory."""
    target = db_path or DB_PATH
    ensure_db_unpacked(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and closes the SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create tables and indexes if they do not already exist."""
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS companies (
                company_key TEXT PRIMARY KEY,
                isin TEXT,
                company_name TEXT NOT NULL,
                nse_symbol TEXT,
                bse_code TEXT,
                bse_id TEXT,
                exchanges TEXT NOT NULL,
                series TEXT,
                bse_group TEXT,
                nifty500 INTEGER DEFAULT 0,
                sector TEXT,
                industry TEXT,
                face_value REAL,
                market_cap_cr REAL,
                current_price REAL,
                high_52w REAL,
                low_52w REAL,
                eps REAL,
                revenue_growth_yoy REAL,
                revenue_growth_3y REAL,
                net_profit_growth_yoy REAL,
                net_profit_growth_3y REAL,
                roe REAL,
                roce REAL,
                debt_to_equity REAL,
                opm_pct REAL,
                pe_ratio REAL,
                pb_ratio REAL,
                free_cash_flow_cr REAL,
                promoter_holding_pct REAL,
                promoter_pledge_pct REAL,
                promoter_pledge_total_pct REAL,
                dividend_yield_pct REAL,
                book_value REAL,
                data_sources TEXT,
                sync_status TEXT DEFAULT 'pending',
                sync_error TEXT,
                last_synced_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_companies_isin ON companies(isin);
            CREATE INDEX IF NOT EXISTS idx_companies_nse_symbol ON companies(nse_symbol);
            CREATE INDEX IF NOT EXISTS idx_companies_bse_code ON companies(bse_code);
            CREATE INDEX IF NOT EXISTS idx_companies_sync_status ON companies(sync_status);
            CREATE INDEX IF NOT EXISTS idx_companies_mcap ON companies(market_cap_cr DESC);
            CREATE INDEX IF NOT EXISTS idx_companies_nifty500 ON companies(nifty500);

            CREATE TABLE IF NOT EXISTS financial_history (
                company_key TEXT NOT NULL,
                section TEXT NOT NULL,
                metric TEXT NOT NULL,
                period TEXT NOT NULL,
                period_order INTEGER NOT NULL,
                value REAL,
                PRIMARY KEY (company_key, section, metric, period)
            );

            CREATE INDEX IF NOT EXISTS idx_fin_hist_company ON financial_history(company_key, section);

            CREATE TABLE IF NOT EXISTS sync_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                mode TEXT NOT NULL,
                total_processed INTEGER DEFAULT 0,
                succeeded INTEGER DEFAULT 0,
                failed INTEGER DEFAULT 0,
                notes TEXT
            );
            """
        )


def upsert_universe_rows(rows: list[dict[str, Any]], db_path: Path | None = None) -> int:
    """Upsert master NSE & BSE universe records without overwriting enriched fundamentals."""
    if not rows:
        return 0
    sql = """
    INSERT INTO companies (
        company_key, isin, company_name, nse_symbol, bse_code, bse_id,
        exchanges, series, bse_group, nifty500, sector, industry,
        face_value, market_cap_cr, data_sources, sync_status
    ) VALUES (
        :company_key, :isin, :company_name, :nse_symbol, :bse_code, :bse_id,
        :exchanges, :series, :bse_group, :nifty500, :sector, :industry,
        :face_value, :market_cap_cr, :data_sources, COALESCE(:sync_status, 'pending')
    )
    ON CONFLICT(company_key) DO UPDATE SET
        isin = COALESCE(excluded.isin, companies.isin),
        company_name = COALESCE(excluded.company_name, companies.company_name),
        nse_symbol = COALESCE(excluded.nse_symbol, companies.nse_symbol),
        bse_code = COALESCE(excluded.bse_code, companies.bse_code),
        bse_id = COALESCE(excluded.bse_id, companies.bse_id),
        exchanges = excluded.exchanges,
        series = COALESCE(excluded.series, companies.series),
        bse_group = COALESCE(excluded.bse_group, companies.bse_group),
        nifty500 = MAX(companies.nifty500, excluded.nifty500),
        sector = COALESCE(companies.sector, excluded.sector),
        industry = COALESCE(excluded.industry, companies.industry),
        face_value = COALESCE(excluded.face_value, companies.face_value),
        market_cap_cr = COALESCE(excluded.market_cap_cr, companies.market_cap_cr),
        data_sources = COALESCE(companies.data_sources, excluded.data_sources);
    """
    with db_session(db_path) as conn:
        conn.executemany(sql, rows)
    return len(rows)


def apply_bulk_shareholding_updates(
    updates: list[dict[str, Any]], db_path: Path | None = None
) -> int:
    """Update promoter holding percentages from NSE bulk shareholding feed."""
    if not updates:
        return 0
    sql = """
    UPDATE companies
    SET promoter_holding_pct = COALESCE(:promoter_holding_pct, promoter_holding_pct)
    WHERE (isin IS NOT NULL AND isin = :isin)
       OR (nse_symbol IS NOT NULL AND nse_symbol = :nse_symbol);
    """
    with db_session(db_path) as conn:
        cur = conn.executemany(sql, updates)
        return cur.rowcount


def apply_bulk_pledge_updates(
    updates: list[dict[str, Any]], db_path: Path | None = None
) -> int:
    """Update promoter pledging percentages from NSE bulk pledge feed."""
    if not updates:
        return 0
    sql = """
    UPDATE companies
    SET promoter_pledge_pct = COALESCE(:promoter_pledge_pct, promoter_pledge_pct),
        promoter_pledge_total_pct = COALESCE(:promoter_pledge_total_pct, promoter_pledge_total_pct),
        promoter_holding_pct = COALESCE(promoter_holding_pct, :promoter_holding_pct)
    WHERE UPPER(TRIM(company_name)) = :norm_name
       OR UPPER(REPLACE(REPLACE(TRIM(company_name), ' LIMITED', ''), ' LTD.', '')) = :short_name;
    """
    with db_session(db_path) as conn:
        cur = conn.executemany(sql, updates)
        return cur.rowcount


def update_company_fundamentals(
    company_key: str,
    fields: dict[str, Any],
    history_rows: list[tuple[str, str, str, int, float | None]] | None = None,
    db_path: Path | None = None,
) -> None:
    """Persist enriched fundamental fields and optional historical time series for one company."""
    allowed = {k: v for k, v in fields.items() if k in COMPANY_COLUMNS and k != "company_key"}
    if not allowed:
        return

    assignments = ", ".join(f"{col} = :{col}" for col in allowed)
    allowed["company_key"] = company_key

    with db_session(db_path) as conn:
        conn.execute(
            f"UPDATE companies SET {assignments} WHERE company_key = :company_key",
            allowed,
        )
        if history_rows:
            conn.execute(
                "DELETE FROM financial_history WHERE company_key = ?",
                (company_key,),
            )
            conn.executemany(
                """
                INSERT INTO financial_history (
                    company_key, section, metric, period, period_order, value
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (company_key, sec, met, per, order, val)
                    for sec, met, per, order, val in history_rows
                ],
            )


def select_companies_to_enrich(
    scope: str = "top_mcap",
    limit: int = 100,
    include_synced: bool = False,
    symbols: list[str] | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Select ordered companies queued for fundamental enrichment."""
    with db_session(db_path) as conn:
        if symbols:
            placeholders = ",".join("?" for _ in symbols)
            upper_syms = [s.strip().upper() for s in symbols if s.strip()]
            rows = conn.execute(
                f"""
                SELECT * FROM companies
                WHERE UPPER(COALESCE(nse_symbol, '')) IN ({placeholders})
                   OR UPPER(COALESCE(bse_code, '')) IN ({placeholders})
                   OR UPPER(company_key) IN ({placeholders})
                """,
                upper_syms * 3,
            ).fetchall()
            return [dict(r) for r in rows]

        status_filter = "" if include_synced else "AND COALESCE(sync_status, 'pending') != 'synced'"

        if scope == "nifty500":
            query = f"""
                SELECT * FROM companies
                WHERE nifty500 = 1 {status_filter}
                ORDER BY COALESCE(market_cap_cr, 0) DESC, company_name ASC
                LIMIT ?
            """
        elif scope == "pending_all":
            query = f"""
                SELECT * FROM companies
                WHERE 1=1 {status_filter}
                ORDER BY nifty500 DESC, COALESCE(market_cap_cr, 0) DESC, company_name ASC
                LIMIT ?
            """
        else:
            query = f"""
                SELECT * FROM companies
                WHERE 1=1 {status_filter}
                ORDER BY COALESCE(market_cap_cr, 0) DESC, nifty500 DESC, company_name ASC
                LIMIT ?
            """
        rows = conn.execute(query, (limit,)).fetchall()
        return [dict(r) for r in rows]


def load_companies_df(db_path: Path | None = None) -> pd.DataFrame:
    """Load the full companies table into a pandas DataFrame."""
    init_db(db_path)
    with db_session(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT * FROM companies
            ORDER BY
                CASE WHEN sync_status = 'synced' THEN 0 ELSE 1 END,
                COALESCE(market_cap_cr, 0) DESC,
                company_name ASC
            """,
            conn,
        )
    return df


def load_company_history_df(company_key: str, db_path: Path | None = None) -> pd.DataFrame:
    """Load historical annual/quarterly series for a single company."""
    with db_session(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT section, metric, period, period_order, value
            FROM financial_history
            WHERE company_key = ?
            ORDER BY section ASC, period_order ASC
            """,
            conn,
            params=(company_key,),
        )


def get_sync_stats(db_path: Path | None = None) -> dict[str, Any]:
    """Return aggregate coverage counts across the NSE & BSE universe."""
    init_db(db_path)
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN nse_symbol IS NOT NULL AND nse_symbol != '' THEN 1 ELSE 0 END) AS nse_count,
                SUM(CASE WHEN bse_code IS NOT NULL AND bse_code != '' THEN 1 ELSE 0 END) AS bse_count,
                SUM(CASE WHEN exchanges = 'NSE & BSE' THEN 1 ELSE 0 END) AS both_count,
                SUM(CASE WHEN nifty500 = 1 THEN 1 ELSE 0 END) AS nifty500_count,
                SUM(CASE WHEN sync_status = 'synced' THEN 1 ELSE 0 END) AS synced_count,
                SUM(CASE WHEN sync_status = 'error' THEN 1 ELSE 0 END) AS error_count,
                SUM(CASE WHEN promoter_holding_pct IS NOT NULL THEN 1 ELSE 0 END) AS shp_count,
                SUM(CASE WHEN promoter_pledge_pct IS NOT NULL THEN 1 ELSE 0 END) AS pledge_count,
                MAX(last_synced_at) AS last_synced_at
            FROM companies
            """
        ).fetchone()
        runs = conn.execute(
            "SELECT * FROM sync_runs ORDER BY id DESC LIMIT 10"
        ).fetchall()
    stats = dict(row) if row else {}
    for k in [
        "total",
        "nse_count",
        "bse_count",
        "both_count",
        "nifty500_count",
        "synced_count",
        "error_count",
        "shp_count",
        "pledge_count",
    ]:
        stats[k] = int(stats.get(k) or 0)
    stats["recent_runs"] = [dict(r) for r in runs]
    return stats


def record_sync_run(
    started_at: str,
    mode: str,
    total_processed: int,
    succeeded: int,
    failed: int,
    notes: str = "",
    db_path: Path | None = None,
) -> None:
    """Insert a sync run entry for auditability."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sync_runs (
                started_at, finished_at, mode, total_processed, succeeded, failed, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (started_at, utc_now_iso(), mode, total_processed, succeeded, failed, notes),
        )
