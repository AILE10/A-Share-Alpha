"""Factor Lab endpoints: single-factor IC/ICIR ranking, 5-quantile NAV curves, correlation heatmap & recompute."""

from __future__ import annotations

import json
from datetime import date
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.constants import (
    ALL_FACTOR_META_MAP,
    ALL_FACTOR_NAMES,
    V5_FEATURE_NAMES,
    get_factor_meta,
)
from app.core.task_manager import action_task_manager
from app.db.duckdb_client import get_duckdb
from app.factors.service import FactorEngine, to_jsonable

router = APIRouter(prefix="/factors", tags=["Factor Lab"])


class ComputeFactorsRequest(BaseModel):
    horizon: int = Field(default=20, ge=1, le=40)
    include_v5: bool = True
    all_horizons: bool = True
    start_date: date | None = None
    end_date: date | None = None


def _sample_codes_or_all() -> list[str] | None:
    """Analyze ALL stocks synced in DuckDB (full-market Plan A default)."""
    return None


def _library_names(library: str) -> list[str]:
    return list(V5_FEATURE_NAMES) if library == "v5_42" else list(ALL_FACTOR_NAMES)


@router.get("/meta")
def get_factors_metadata() -> dict:
    """Return full Chinese metadata map for all V3 + V4/V5 42 factors."""
    return to_jsonable({
        "v3_20": list(ALL_FACTOR_NAMES),
        "v5_42": list(V5_FEATURE_NAMES),
        "meta": ALL_FACTOR_META_MAP,
    })


@router.get("/summary")
def get_factors_summary(
    horizon: Annotated[int, Query(ge=1, le=40)] = 5,
    decay_window: Annotated[int, Query(ge=5, le=60)] = 20,
    library: Annotated[Literal["v3_20", "v5_42"], Query()] = "v3_20",
) -> dict:
    """Fast read-only single-factor IC/ICIR summary (never blocks HTTP GET on full-market compute)."""
    db = get_duckdb()
    target_names = _library_names(library)
    ic_df = db.query_df(
        "SELECT * FROM factor_ic_daily WHERE horizon = ? ORDER BY factor_name, trade_date", [horizon]
    )
    needs_compute = ic_df.empty or (
        library == "v5_42" and not set(target_names).intersection(set(ic_df["factor_name"].unique().tolist()))
    )

    deg_df = db.query_df(
        "WITH recent_dates AS ("
        "  SELECT DISTINCT trade_date FROM factor_values ORDER BY trade_date DESC LIMIT 60"
        ") "
        "SELECT fv.factor_name, AVG(CAST(fv.is_degraded AS DOUBLE)) AS deg_ratio, COUNT(*) AS rows "
        "FROM factor_values fv JOIN recent_dates rd ON fv.trade_date = rd.trade_date "
        "GROUP BY 1"
    )
    deg_map = dict(zip(deg_df["factor_name"], deg_df["deg_ratio"])) if not deg_df.empty else {}

    periods_per_year = 252.0 / horizon
    items = []
    for fname in target_names:
        grp = ic_df[ic_df["factor_name"] == fname].sort_values("trade_date") if not ic_df.empty else pd.DataFrame()
        meta = get_factor_meta(fname)
        deg_ratio = float(deg_map.get(fname, 0.0))
        data_status = "DEGRADED_MISSING" if deg_ratio >= 0.99 else ("PARTIAL_DEGRADED" if deg_ratio > 0.30 else "OK")
        cov_60d = round(max(0.0, 1.0 - deg_ratio), 4)
        if grp.empty:
            items.append({
                "factor_name": fname,
                "label": meta.get("label", fname),
                "dimension": meta.get("dimension", ""),
                "ic_mean": None, "rank_ic_mean": None, "icir": None, "rank_icir": None,
                "t_stat": None, "ic_win_rate": None, "recent_rank_ic_20d": None,
                "ls_annual_return": None, "decay_status": "NOT_COMPUTED",
                "n_periods": 0, "data_status": data_status, "coverage_recent_60d": cov_60d,
            })
            continue

        nov = grp.iloc[::horizon]
        ic_nov = nov["ic"].dropna()
        ric_nov = nov["rank_ic"].dropna()
        ic_m = float(ic_nov.mean()) if len(ic_nov) else np.nan
        ic_s = float(ic_nov.std(ddof=1)) if len(ic_nov) > 1 else np.nan
        ric_m = float(ric_nov.mean()) if len(ric_nov) else np.nan
        ric_s = float(ric_nov.std(ddof=1)) if len(ric_nov) > 1 else np.nan
        icir = ic_m / ic_s if ic_s and ic_s > 1e-12 else np.nan
        ricir = ric_m / ric_s if ric_s and ric_s > 1e-12 else np.nan
        t_stat = ricir * np.sqrt(len(ric_nov)) if pd.notna(ricir) else np.nan
        win = float((ric_nov > 0).mean()) if len(ric_nov) else np.nan
        recent = grp["rank_ic"].dropna().tail(decay_window)
        rec_m = float(recent.mean()) if len(recent) else np.nan
        if pd.isna(ric_m) or pd.isna(rec_m) or len(ric_nov) < 5:
            decay = "INSUFFICIENT"
        elif np.sign(rec_m) != np.sign(ric_m) and abs(ric_m) > 0.01:
            decay = "REVERSED"
        elif abs(rec_m) < 0.5 * abs(ric_m):
            decay = "DECAYING"
        else:
            decay = "STABLE"
        ls_s = grp["ls_ret"].dropna()
        ls_prod = float((1.0 + ls_s).prod()) if len(ls_s) else np.nan
        ls_ann = (
            float(ls_prod ** (periods_per_year / max(1, len(ls_s))) - 1.0)
            if (len(ls_s) and np.isfinite(ls_prod) and ls_prod > 0.0)
            else np.nan
        )

        items.append({
            "factor_name": fname,
            "label": meta.get("label", fname),
            "dimension": meta.get("dimension", ""),
            "ic_mean": ic_m,
            "rank_ic_mean": ric_m,
            "icir": icir,
            "rank_icir": ricir,
            "t_stat": t_stat,
            "ic_win_rate": win,
            "recent_rank_ic_20d": rec_m,
            "ls_annual_return": ls_ann,
            "decay_status": decay,
            "n_periods": int(len(ric_nov)),
            "data_status": data_status,
            "coverage_recent_60d": cov_60d,
        })

    items.sort(key=lambda x: abs(x["rank_icir"]) if x["rank_icir"] is not None and not np.isnan(x["rank_icir"]) else -1.0, reverse=True)
    has_missing = any(x["n_periods"] == 0 for x in items)
    return to_jsonable({
        "horizon": horizon,
        "library": library,
        "needs_compute": bool(needs_compute or has_missing),
        "factors": items,
    })


@router.get("/correlation")
def get_factor_correlation(library: Annotated[Literal["v3_20", "v5_42"], Query()] = "v3_20") -> dict:
    """Compute cross-sectional Spearman correlation on SQL-sampled recent dates (80% less RAM/IO)."""
    db = get_duckdb()
    target_names = _library_names(library)
    labels = [get_factor_meta(n)["label"] for n in target_names]

    # Sample every 5th date within the trailing 60 persisted trading days inside DuckDB SQL!
    df = db.query_df(
        """
        WITH recent_dates AS (
            SELECT trade_date, ROW_NUMBER() OVER (ORDER BY trade_date DESC) AS rn
            FROM (SELECT DISTINCT trade_date FROM factor_values WHERE std_value IS NOT NULL) t
            ORDER BY trade_date DESC
            LIMIT 60
        ),
        sampled_dates AS (
            SELECT trade_date FROM recent_dates WHERE (rn - 1) % 5 = 0
        )
        SELECT fv.trade_date, fv.ts_code, fv.factor_name, fv.std_value
        FROM factor_values fv
        JOIN sampled_dates sd ON fv.trade_date = sd.trade_date
        WHERE fv.std_value IS NOT NULL
        """
    )
    if df.empty:
        return {"library": library, "factors": target_names, "labels": labels, "matrix": []}

    df = df[df["factor_name"].isin(target_names)]
    if df.empty:
        return {"library": library, "factors": target_names, "labels": labels, "matrix": []}

    k = len(target_names)
    acc = np.zeros((k, k), dtype=float)
    pcnt = np.zeros((k, k), dtype=float)
    for _, grp in df.groupby("trade_date"):
        piv = grp.pivot(index="ts_code", columns="factor_name", values="std_value").reindex(columns=target_names)
        if len(piv) < 10:
            continue
        for col in target_names:
            if piv[col].std() < 1e-12:
                piv[col] = np.nan
        c = piv.rank().corr().to_numpy(dtype=float)
        valid = ~np.isnan(c)
        acc[valid] += c[valid]
        pcnt[valid] += 1.0
    mat = np.where(pcnt > 0, acc / np.maximum(pcnt, 1.0), 0.0).round(4)
    return to_jsonable({
        "library": library,
        "factors": target_names,
        "labels": labels,
        "matrix": mat.tolist(),
    })


@router.get("/{factor_name}/detail")
def get_factor_detail(factor_name: str, horizon: Annotated[int, Query(ge=1, le=40)] = 5) -> dict:
    if factor_name not in ALL_FACTOR_META_MAP:
        raise HTTPException(status_code=404, detail=f"Unknown factor: {factor_name}")
    meta = get_factor_meta(factor_name)
    db = get_duckdb()
    df = db.query_df(
        "SELECT * FROM factor_ic_daily WHERE factor_name = ? AND horizon = ? ORDER BY trade_date",
        [factor_name, horizon],
    )
    if df.empty:
        return {"factor_name": factor_name, "meta": meta, "ic_series": [], "quintile_nav": []}

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["cum_rank_ic"] = df["rank_ic"].fillna(0.0).cumsum()
    df["rolling_20d_ic"] = df["rank_ic"].rolling(20, min_periods=5).mean()

    ic_series = [
        {
            "date": str(r["trade_date"].date()),
            "ic": r["ic"],
            "rank_ic": r["rank_ic"],
            "cum_rank_ic": r["cum_rank_ic"],
            "rolling_20d_ic": r["rolling_20d_ic"],
        }
        for _, r in df.iterrows()
    ]

    q_df = df.dropna(subset=["q1_ret", "q5_ret"]).copy()
    quintile_nav = []
    if not q_df.empty:
        nav_cols = {}
        for q in ("q1_ret", "q2_ret", "q3_ret", "q4_ret", "q5_ret", "ls_ret"):
            nav_cols[q] = (1.0 + q_df[q].fillna(0.0)).cumprod().to_numpy()
        for i, dt in enumerate(q_df["trade_date"]):
            quintile_nav.append({
                "date": str(dt.date()),
                "Q1": nav_cols["q1_ret"][i],
                "Q2": nav_cols["q2_ret"][i],
                "Q3": nav_cols["q3_ret"][i],
                "Q4": nav_cols["q4_ret"][i],
                "Q5": nav_cols["q5_ret"][i],
                "LS": nav_cols["ls_ret"][i],
            })

    return to_jsonable({
        "factor_name": factor_name,
        "meta": meta,
        "ic_series": ic_series,
        "quintile_nav": quintile_nav,
    })


def _compute_and_persist_factors(req: ComputeFactorsRequest, emit=None) -> dict:
    def _emit(msg: str, p: float) -> None:
        if emit is not None:
            emit(msg, p)

    from app.factors.analyzer import analyze_factors
    from app.factors.definitions import compute_factors, forward_returns
    from app.factors.panel import load_market_panel
    from app.factors.pipeline import standardize_panel
    from app.factors.service import FactorRunResult
    from app.factors.universe import apply_universe_filter
    from app.factors.v5_features import build_v5_features
    from app.strategy.regime import compute_market_regime, persist_market_regime

    db = get_duckdb()
    eng = FactorEngine(db)
    _emit("正在加载全市场行情面板与 PIT 财报公告数据...", 0.10)
    panel = load_market_panel(_sample_codes_or_all(), req.start_date, req.end_date, db=db)
    _emit(f"正在过滤动态股票池并计算 {len(panel.codes)} 只真股基础 20 因子...", 0.28)
    universe = apply_universe_filter(panel, None, eng.all_trade_dates())
    factors = compute_factors(panel)
    _emit("正在执行 MAD 去极值与申万行业+对数市值 OLS 中性化...", 0.46)
    std = standardize_panel(factors.raw, universe.eligible, panel.industry_of(), panel.total_mv)

    extra_raw = None
    extra_std = None
    if req.include_v5:
        _emit("正在构建 V5-P10+ 扩展 25 因子（42 因子完整库 + 风格坐标）...", 0.56)
        v5_b = build_v5_features(panel, universe.eligible, std_base=std)
        extra_std = {k: v for k, v in v5_b.features_42.items() if k not in std}
        extra_raw = {**v5_b.raw_extra, **{k: v for k, v in v5_b.raw_style_z.items() if k in extra_std}}

    target_horizons = sorted({5, 10, 20, 40, int(req.horizon)}) if req.all_horizons else [int(req.horizon)]
    all_std = {**std, **(extra_std or {})}
    ic_parts: list[pd.DataFrame] = []
    primary_analysis = None
    for idx, h in enumerate(target_horizons):
        pct = 0.60 + 0.25 * (idx / max(1, len(target_horizons)))
        _emit(f"正在计算全库 {len(all_std)} 因子 RankIC / ICIR 与 5 分层净值 (未来 {h} 日)...", pct)
        fwd = forward_returns(panel, h)
        an = analyze_factors(
            all_std,
            fwd,
            universe.eligible,
            horizon=h,
            status=factors.status,
            compute_correlation=False,
        )
        if not an.ic_daily.empty:
            ic_parts.append(an.ic_daily)
        if h == int(req.horizon) or primary_analysis is None:
            primary_analysis = an

    if primary_analysis is not None and len(ic_parts) > 1:
        primary_analysis.ic_daily = pd.concat(ic_parts, ignore_index=True)

    res = FactorRunResult(panel=panel, universe=universe, factors=factors, std=std, analysis=primary_analysis)
    _emit("正在落盘全量因子值、全周期 IC 序列与最新大盘状态至 DuckDB...", 0.88)
    persisted = eng.persist(
        res,
        extra_raw=extra_raw,
        extra_std=extra_std,
        extra_analysis=None,
    )
    if req.start_date is None and req.end_date is None:
        persist_market_regime(compute_market_regime(panel), db)
    return {
        "ok": True,
        "horizon": req.horizon,
        "horizons": target_horizons,
        "include_v5": req.include_v5,
        "universe": res.universe.summary(),
        "persisted": persisted,
        "factor_status": res.factors.status,
    }


@router.post("/compute")
def recompute_factors(req: ComputeFactorsRequest) -> dict:
    return to_jsonable(_compute_and_persist_factors(req))


@router.post("/compute-async")
def recompute_factors_async(req: ComputeFactorsRequest) -> dict:
    """Non-blocking full-market V5 42-factor + V3 20-factor recomputation with live progress bar."""
    scope = "全周期(5/10/20/40日)" if req.all_horizons else f"未来{req.horizon}日"
    label = f"全市场 {'V5 42因子' if req.include_v5 else '四维 20因子'} 重算与单因子检验 ({scope})"
    return action_task_manager.submit(
        kind="factors_compute",
        title=label,
        fn=lambda emit: _compute_and_persist_factors(req, emit=emit),
    )
