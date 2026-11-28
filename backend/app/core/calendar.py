"""A-Share trading calendar utilities backed by DuckDB trade_calendar table."""

from __future__ import annotations

from datetime import date, datetime, time, timezone, timedelta
from typing import Sequence

import pandas as pd

CN_TZ = timezone(timedelta(hours=8))


def now_cn() -> datetime:
    return datetime.now(CN_TZ)


def today_cn() -> date:
    return now_cn().date()


def is_trading_session(dt: datetime | None = None) -> bool:
    """Check if current Beijing time is inside A-share continuous trading hours (Mon-Fri only)."""
    cur = dt or now_cn()
    if cur.weekday() >= 5:
        return False
    t = cur.time()
    morning = time(9, 25) <= t <= time(11, 31)
    afternoon = time(13, 0) <= t <= time(15, 1)
    return morning or afternoon


def is_market_open_on(db, d: date) -> bool:
    """Determine if A-share market is open on date `d`, accurately treating absent dates
    within the covered `trade_calendar` range as official public holidays (closed)."""
    if d.weekday() >= 5:
        return False
    try:
        val = db.query_scalar("SELECT is_open FROM trade_calendar WHERE trade_date = ?", [d])
        if val is not None:
            return bool(val)
        bounds = db.query_df("SELECT MIN(trade_date) AS mn, MAX(trade_date) AS mx FROM trade_calendar")
        if not bounds.empty and pd.notna(bounds.iloc[0]["mn"]) and pd.notna(bounds.iloc[0]["mx"]):
            mn = pd.to_datetime(bounds.iloc[0]["mn"]).date()
            mx = pd.to_datetime(bounds.iloc[0]["mx"]).date()
            if mn <= d <= mx:
                # Covered by synced exchange calendar and not marked open -> national holiday!
                return False
    except Exception:  # noqa: BLE001
        pass
    return d.weekday() < 5


def count_open_days_between(db, d_start: date, d_end: date) -> int:
    """Count open trading days in (d_start, d_end], falling back to weekday count if calendar lags."""
    if d_end <= d_start:
        return 0
    try:
        mx_raw = db.query_scalar("SELECT MAX(trade_date) FROM trade_calendar")
        if mx_raw is not None and pd.to_datetime(mx_raw).date() >= d_end:
            cnt = db.query_scalar(
                "SELECT COUNT(*) FROM trade_calendar WHERE is_open AND trade_date > ? AND trade_date <= ?",
                [d_start, d_end],
            )
            return int(cnt or 0)
    except Exception:  # noqa: BLE001
        pass
    import numpy as np

    return int(np.busday_count(d_start.isoformat(), d_end.isoformat()))


def get_trading_dates(
    dates_pool: Sequence[date],
    start: date | None = None,
    end: date | None = None,
) -> list[date]:
    sorted_dates = sorted(set(dates_pool))
    if start is not None:
        sorted_dates = [d for d in sorted_dates if d >= start]
    if end is not None:
        sorted_dates = [d for d in sorted_dates if d <= end]
    return sorted_dates


def offset_trading_date(sorted_dates: Sequence[date], base_date: date, offset: int) -> date | None:
    """Return trading date shifted by `offset` trading days from `base_date`."""
    if not sorted_dates:
        return None
    idx = pd.Index(sorted_dates).searchsorted(base_date, side="left")
    if idx >= len(sorted_dates) or sorted_dates[idx] != base_date:
        if offset <= 0:
            idx = max(0, idx - 1)
        else:
            idx = min(len(sorted_dates) - 1, idx)
    target = idx + offset
    if 0 <= target < len(sorted_dates):
        return sorted_dates[target]
    return None
