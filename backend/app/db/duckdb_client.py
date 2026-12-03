"""DuckDB analytical store client for A-share time-series, PIT fundamentals and factors."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

import duckdb
import pandas as pd

from app.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

DUCKDB_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS stock_basic (
    ts_code VARCHAR PRIMARY KEY,
    symbol VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    board VARCHAR NOT NULL,
    list_date DATE,
    delist_date DATE,
    sw_l1_code VARCHAR,
    sw_l1_name VARCHAR,
    is_st_latest BOOLEAN DEFAULT FALSE,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS trade_calendar (
    trade_date DATE PRIMARY KEY,
    is_open BOOLEAN NOT NULL DEFAULT TRUE,
    prev_trade_date DATE,
    next_trade_date DATE
);

CREATE TABLE IF NOT EXISTS daily_bars (
    ts_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    pre_close DOUBLE,
    volume DOUBLE,
    amount DOUBLE,
    turnover_rate DOUBLE,
    amplitude DOUBLE,
    adj_factor DOUBLE DEFAULT 1.0,
    is_st BOOLEAN DEFAULT FALSE,
    is_suspended BOOLEAN DEFAULT FALSE,
    limit_up DOUBLE,
    limit_down DOUBLE,
    pe_ttm DOUBLE,
    pb DOUBLE,
    total_mv DOUBLE,
    circ_mv DOUBLE,
    source VARCHAR DEFAULT 'akshare',
    PRIMARY KEY (ts_code, trade_date)
);

CREATE TABLE IF NOT EXISTS index_daily (
    index_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    pre_close DOUBLE,
    volume DOUBLE,
    amount DOUBLE,
    pct_chg DOUBLE,
    source VARCHAR DEFAULT 'akshare',
    PRIMARY KEY (index_code, trade_date)
);

CREATE TABLE IF NOT EXISTS capital_flow_daily (
    ts_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    main_net_inflow DOUBLE,
    main_net_inflow_ratio DOUBLE,
    super_large_net DOUBLE,
    large_net DOUBLE,
    status VARCHAR DEFAULT 'OK',
    source VARCHAR DEFAULT 'akshare',
    PRIMARY KEY (ts_code, trade_date)
);

CREATE TABLE IF NOT EXISTS financial_pit (
    ts_code VARCHAR NOT NULL,
    ann_date DATE NOT NULL,
    end_date DATE NOT NULL,
    net_profit_cum DOUBLE,
    net_profit_q DOUBLE,
    total_share DOUBLE,
    bps DOUBLE,
    eps_ttm DOUBLE,
    roe_ttm DOUBLE,
    np_yoy_q DOUBLE,
    revenue_yoy_q DOUBLE,
    source VARCHAR DEFAULT 'akshare_yjbb',
    PRIMARY KEY (ts_code, ann_date, end_date)
);

CREATE TABLE IF NOT EXISTS universe_daily (
    ts_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    is_eligible BOOLEAN NOT NULL,
    exclude_reason VARCHAR DEFAULT '',
    avg_amount_20d DOUBLE,
    mcap_pct_rank DOUBLE,
    list_days INTEGER,
    PRIMARY KEY (ts_code, trade_date)
);

CREATE TABLE IF NOT EXISTS factor_values (
    ts_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    factor_name VARCHAR NOT NULL,
    raw_value DOUBLE,
    std_value DOUBLE,
    is_degraded BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (ts_code, trade_date, factor_name)
);

CREATE TABLE IF NOT EXISTS factor_ic_daily (
    trade_date DATE NOT NULL,
    factor_name VARCHAR NOT NULL,
    horizon INTEGER NOT NULL DEFAULT 5,
    ic DOUBLE,
    rank_ic DOUBLE,
    sample_size INTEGER,
    q1_ret DOUBLE,
    q2_ret DOUBLE,
    q3_ret DOUBLE,
    q4_ret DOUBLE,
    q5_ret DOUBLE,
    ls_ret DOUBLE,
    PRIMARY KEY (trade_date, factor_name, horizon)
);

CREATE TABLE IF NOT EXISTS market_regime_daily (
    trade_date DATE PRIMARY KEY,
    csi1000_close DOUBLE,
    csi1000_ma20 DOUBLE,
    csi1000_ma60 DOUBLE,
    breadth_above_ma20 DOUBLE,
    regime VARCHAR NOT NULL,
    target_exposure DOUBLE NOT NULL,
    style_mode VARCHAR DEFAULT 'ALL_CAP',
    min_mcap_quantile DOUBLE DEFAULT 0.0,
    csi300_close DOUBLE,
    csi300_ma20 DOUBLE,
    csi300_ma60 DOUBLE
);

CREATE TABLE IF NOT EXISTS corporate_actions (
    ts_code VARCHAR NOT NULL,
    ex_date DATE NOT NULL,
    bonus_ratio DOUBLE DEFAULT 0.0,
    transfer_ratio DOUBLE DEFAULT 0.0,
    cash_div DOUBLE DEFAULT 0.0,
    rights_ratio DOUBLE DEFAULT 0.0,
    rights_price DOUBLE DEFAULT 0.0,
    split_mult DOUBLE DEFAULT 1.0,
    raw_content VARCHAR DEFAULT '',
    source VARCHAR DEFAULT 'tencent',
    PRIMARY KEY (ts_code, ex_date)
);

-- Isolated ETF Data Layer (strictly separated from A-share stock_basic & daily_bars!)
CREATE TABLE IF NOT EXISTS etf_basic (
    ts_code VARCHAR PRIMARY KEY,
    symbol VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    category VARCHAR NOT NULL DEFAULT 'BROAD_EQ',
    is_t0 BOOLEAN DEFAULT FALSE,
    is_safe_haven BOOLEAN DEFAULT FALSE,
    list_date DATE,
    updated_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS etf_daily_bars (
    ts_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    pre_close DOUBLE,
    hfq_open DOUBLE,
    hfq_close DOUBLE,
    volume DOUBLE,
    amount DOUBLE,
    pct_chg DOUBLE,
    source VARCHAR DEFAULT 'tencent',
    PRIMARY KEY (ts_code, trade_date)
);
"""


class _RWLock:
    """Reentrant-writer reader-writer lock enabling concurrent DuckDB read cursors & exclusive writes."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer_tid: int | None = None
        self._writer_depth = 0
        self._writers_waiting = 0

    def acquire_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._writer_depth += 1
                return
            while self._writer_tid is not None or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1

    def release_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._writer_depth -= 1
                return
            self._readers -= 1
            if self._readers == 0:
                self._cond.notify_all()

    def acquire_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._writer_depth += 1
                return
            self._writers_waiting += 1
            try:
                while self._writer_tid is not None or self._readers > 0:
                    self._cond.wait()
                self._writer_tid = tid
                self._writer_depth = 1
            finally:
                self._writers_waiting -= 1

    def release_write(self) -> None:
        with self._cond:
            self._writer_depth -= 1
            if self._writer_depth == 0:
                self._writer_tid = None
                self._cond.notify_all()


class DuckDBClient:
    """Thread-safe DuckDB wrapper with concurrent per-thread read cursors & exclusive transactional upserts."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else Path(settings.duckdb_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._rw = _RWLock()
        self._conn = duckdb.connect(str(self.db_path))
        self.init_schema()

    def init_schema(self) -> None:
        self._rw.acquire_write()
        try:
            self._conn.execute(DUCKDB_SCHEMA_SQL)
            for col_sql in (
                "ALTER TABLE financial_pit ADD COLUMN IF NOT EXISTS net_profit_cum DOUBLE",
                "ALTER TABLE financial_pit ADD COLUMN IF NOT EXISTS net_profit_q DOUBLE",
                "ALTER TABLE financial_pit ADD COLUMN IF NOT EXISTS total_share DOUBLE",
                "ALTER TABLE financial_pit ADD COLUMN IF NOT EXISTS bps DOUBLE",
                "ALTER TABLE financial_pit ADD COLUMN IF NOT EXISTS eps_ttm DOUBLE",
                "ALTER TABLE market_regime_daily ADD COLUMN IF NOT EXISTS style_mode VARCHAR DEFAULT 'ALL_CAP'",
                "ALTER TABLE market_regime_daily ADD COLUMN IF NOT EXISTS min_mcap_quantile DOUBLE DEFAULT 0.0",
                "ALTER TABLE market_regime_daily ADD COLUMN IF NOT EXISTS csi300_close DOUBLE",
                "ALTER TABLE market_regime_daily ADD COLUMN IF NOT EXISTS csi300_ma20 DOUBLE",
                "ALTER TABLE market_regime_daily ADD COLUMN IF NOT EXISTS csi300_ma60 DOUBLE",
            ):
                self._conn.execute(col_sql)
        finally:
            self._rw.release_write()

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        self._rw.acquire_write()
        try:
            if params is not None:
                self._conn.execute(sql, list(params))
            else:
                self._conn.execute(sql)
        finally:
            self._rw.release_write()

    def query_df(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        self._rw.acquire_read()
        cur = None
        try:
            cur = self._conn.cursor()
            if params is not None:
                return cur.execute(sql, list(params)).df()
            return cur.execute(sql).df()
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:  # noqa: BLE001
                    pass
            self._rw.release_read()

    def query_scalar(self, sql: str, params: Sequence[Any] | None = None) -> Any:
        self._rw.acquire_read()
        cur = None
        try:
            cur = self._conn.cursor()
            row = (
                cur.execute(sql, list(params)).fetchone()
                if params is not None
                else cur.execute(sql).fetchone()
            )
            return row[0] if row else None
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:  # noqa: BLE001
                    pass
            self._rw.release_read()

    def upsert_df(self, table_name: str, df: pd.DataFrame, chunk_size: int = 200_000) -> int:
        """Idempotently upsert DataFrame rows using INSERT OR REPLACE matching table columns.

        Large DataFrames (> chunk_size) are committed in chunks with brief lock yields
        between batches so concurrent read requests (Dashboard / Workflow / APIs) never freeze.
        """
        if df is None or df.empty:
            return 0
        self._rw.acquire_read()
        cur = None
        try:
            cur = self._conn.cursor()
            table_cols_df = cur.execute(f"PRAGMA table_info('{table_name}')").df()
            table_cols = list(table_cols_df["name"])
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:  # noqa: BLE001
                    pass
            self._rw.release_read()
        use_cols = [c for c in df.columns if c in table_cols]
        if not use_cols:
            raise ValueError(f"No matching columns for table {table_name}: {list(df.columns)}")
        clean_df = df[use_cols].copy()
        cols_sql = ", ".join(use_cols)
        total = len(clean_df)
        step = max(10_000, int(chunk_size))

        for start_i in range(0, total, step):
            chunk = clean_df.iloc[start_i : start_i + step]
            tmp_view = f"tmp_{uuid.uuid4().hex[:12]}"
            self._rw.acquire_write()
            try:
                self._conn.register(tmp_view, chunk)
                try:
                    self._conn.execute(
                        f"INSERT OR REPLACE INTO {table_name} ({cols_sql}) SELECT {cols_sql} FROM {tmp_view}"
                    )
                finally:
                    self._conn.unregister(tmp_view)
            finally:
                self._rw.release_write()
            if start_i + step < total:
                time.sleep(0.01)
        return total

    def close(self) -> None:
        self._rw.acquire_write()
        try:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
        finally:
            self._rw.release_write()


_duckdb_singleton: DuckDBClient | None = None
_singleton_lock = threading.Lock()


def get_duckdb() -> DuckDBClient:
    global _duckdb_singleton
    with _singleton_lock:
        if _duckdb_singleton is None:
            _duckdb_singleton = DuckDBClient()
        return _duckdb_singleton


def reset_duckdb_singleton() -> None:
    global _duckdb_singleton
    with _singleton_lock:
        if _duckdb_singleton is not None:
            _duckdb_singleton.close()
            _duckdb_singleton = None
