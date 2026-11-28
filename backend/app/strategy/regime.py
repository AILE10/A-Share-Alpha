"""Market Regime timing engine (CSI 1000 MA20/MA60 + market breadth + CSI 300 dual-index style awareness)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from app.core.constants import (
    BENCHMARK_CSI1000,
    BENCHMARK_CSI300,
    DEFAULT_BULL_MOM_H120_WEIGHT,
    DEFAULT_BULL_MOM_RET20_WEIGHT,
    DEFAULT_DUAL_RESCUE_MIN_MCAP_QUANTILE,
    DEFAULT_NON_BULL_BP250_WEIGHT,
    DEFAULT_NON_BULL_DL250_WEIGHT,
    DEFAULT_REGIME_PROFILE,
)
from app.db.duckdb_client import DuckDBClient
from app.factors.panel import MarketPanel

RegimeProfile = Literal["v5_floor30", "v3_legacy"]


@dataclass
class RegimeConfig:
    regime_profile: RegimeProfile = DEFAULT_REGIME_PROFILE  # type: ignore[assignment]
    # Champion V5-P10 (G5_BearOnly_Floor30 + L3_DivQualTrend Rescue):
    # Stays 98% invested in normal/bull markets, rotates to 80% Top-25% large-cap core rescue when
    # CSI 1000 enters confirmed bear while CSI 300 stays > MA60, and holds 30% floor in systemic bear
    # (eliminating panic-bottom 0% liquidations and whipsaw drag).
    v5_bear_floor_exposure: float = 0.30
    v5_rescue_exposure: float = 0.80
    offensive_exposure: float = 0.98          # 强牛/正常进攻满仓 98%
    bull_hold_exposure: float = 0.75          # Legacy V3：金叉结构牛/顶部安全区仓位
    bull_pullback_exposure: float = 0.45      # Legacy V3：金叉回踩破位预警仓位
    neutral_exposure: float = 0.30            # Legacy V3：死叉震荡/熊市反弹中性仓位
    defensive_exposure: float = 0.10          # Legacy V3：确认弱势防守轻仓
    extreme_exposure: float = 0.0             # Legacy V3：极端风险/深度熊市空仓保护（0%）
    breadth_bull: float = 0.55                # Legacy V3：非金叉期强牛宽度门槛
    breadth_golden_bull: float = 0.50         # Legacy V3：金叉多头期强牛宽度门槛
    breadth_bull_hold: float = 0.40           # Legacy V3：金叉结构牛续持宽度门槛
    breadth_bear: float = 0.35                # 确认熊市宽度门槛 (<35%)
    breadth_deep_bear: float = 0.25           # Legacy V3：深度熊市空仓宽度门槛
    extreme_breadth: float = 0.18             # Legacy V3：极端冰点空仓宽度门槛
    extreme_drop_5d: float = -0.07            # Legacy V3：中证1000 5日急跌>7%
    top_safe_ma20_ratio: float = 0.985        # Legacy V3：金叉顶部安全线
    # Dual-Index "二八分化" Large-Cap Rescue:
    dual_rescue_enabled: bool = True
    dual_rescue_exposure: float = 0.60        # Legacy V3 rescue exposure (V5 uses v5_rescue_exposure=0.80)
    dual_rescue_min_mcap_quantile: float = DEFAULT_DUAL_RESCUE_MIN_MCAP_QUANTILE
    dual_rescue_trigger_max_exp: float = 0.30
    dual_csi300_crash_5d: float = -0.05


def classify_regime_detail(
    close: float,
    ma20: float,
    ma60: float,
    breadth: float,
    ret_5d: float,
    config: RegimeConfig | None = None,
    csi300_close: float | None = None,
    csi300_ma20: float | None = None,
    csi300_ma60: float | None = None,
    csi300_ret_5d: float | None = None,
) -> tuple[str, float, str, float]:
    """Classify a single point into (regime, target_exposure, style_mode, min_mcap_quantile).

    Asymmetric Golden-Cross TopSafe Timing + Dual-Index Large-Cap Rescue (shared identically by
    backtest & live realtime regime):
      - Bull structure (MA20 > MA60): captures 98% in strong bull & 75% in healthy bull hold,
        dropping promptly to 45% if price breaks below MA20 * 0.985 (top-crash protection).
      - Bear structure (MA20 <= MA60): caps dead-cat-bounce neutral exposure at 30%,
        10% in confirmed bear, and 0% full cash on deep bear (<25% breadth) or crash (<-7% 5d / <18% breadth).
      - Dual-Index "二八分化" Rescue: if CSI 1000 is weak (<=30%) without systemic crash
        (CSI1000 5d > -7%, CSI300 5d > -5%, breadth >= 18%) while CSI 300 is above BOTH MA20 & MA60,
        hold 60% exposure in top-50% large/mid-cap stocks (`style_mode="LARGE_CAP_RESCUE"`).
    """
    cfg = config or RegimeConfig()
    if pd.isna(ma60) or pd.isna(close):
        if cfg.regime_profile == "v5_floor30":
            return ("OFFENSIVE", 0.95, "ALL_CAP", 0.0)
        return ("NEUTRAL", 0.55, "ALL_CAP", 0.0)

    b = float(breadth) if pd.notna(breadth) else 0.5
    r5 = float(ret_5d) if pd.notna(ret_5d) else 0.0

    # Champion V5-P10 (G5_BearOnly_Floor30): strictly causal, zero panic-bottom dump!
    if cfg.regime_profile == "v5_floor30":
        if pd.isna(ma20):
            return ("OFFENSIVE", 0.95, "ALL_CAP", 0.0)
        c1_bear = (float(close) < float(ma20)) and (float(close) < float(ma60)) and (float(ma20) < float(ma60)) and (b < cfg.breadth_bear)
        c3_ok = (
            csi300_close is not None
            and csi300_ma60 is not None
            and pd.notna(csi300_close)
            and pd.notna(csi300_ma60)
            and (float(csi300_close) > float(csi300_ma60))
        )
        if c1_bear and (not c3_ok):
            return ("DEFENSIVE", cfg.v5_bear_floor_exposure, "ALL_CAP", 0.0)
        if c1_bear and c3_ok and cfg.dual_rescue_enabled:
            return ("NEUTRAL", cfg.v5_rescue_exposure, "LARGE_CAP_RESCUE", cfg.dual_rescue_min_mcap_quantile)
        return ("OFFENSIVE", cfg.offensive_exposure, "ALL_CAP", 0.0)

    if pd.isna(ma20):
        return ("NEUTRAL", 0.55, "ALL_CAP", 0.0)
    golden_cross = ma20 > ma60
    bearish = (close < ma20) and (close < ma60) and (b < cfg.breadth_bear)
    extreme_or_deep_bear = (
        (r5 <= cfg.extreme_drop_5d)
        or (b < cfg.extreme_breadth)
        or (bearish and b < cfg.breadth_deep_bear)
    )

    if extreme_or_deep_bear:
        reg, exp = "DEFENSIVE", cfg.extreme_exposure
    elif bearish:
        reg, exp = "DEFENSIVE", cfg.defensive_exposure
    else:
        bull_thresh = cfg.breadth_golden_bull if golden_cross else cfg.breadth_bull
        if (close > ma20) and (close > ma60) and (b >= bull_thresh):
            reg, exp = "OFFENSIVE", cfg.offensive_exposure
        elif golden_cross and (close > ma60) and (close >= ma20 * cfg.top_safe_ma20_ratio) and (b >= cfg.breadth_bull_hold):
            reg, exp = "NEUTRAL", cfg.bull_hold_exposure
        elif golden_cross and (close > ma60):
            reg, exp = "NEUTRAL", cfg.bull_pullback_exposure
        else:
            reg, exp = "NEUTRAL", cfg.neutral_exposure

    if (
        cfg.dual_rescue_enabled
        and exp <= cfg.dual_rescue_trigger_max_exp + 1e-6
        and csi300_close is not None
        and csi300_ma20 is not None
        and csi300_ma60 is not None
        and pd.notna(csi300_close)
        and pd.notna(csi300_ma20)
        and pd.notna(csi300_ma60)
    ):
        r5_300 = float(csi300_ret_5d) if (csi300_ret_5d is not None and pd.notna(csi300_ret_5d)) else 0.0
        non_crash = (r5 > cfg.extreme_drop_5d) and (r5_300 > cfg.dual_csi300_crash_5d) and (b >= cfg.extreme_breadth)
        csi300_bull = (float(csi300_close) > float(csi300_ma20)) and (float(csi300_close) > float(csi300_ma60))
        if non_crash and csi300_bull:
            return ("NEUTRAL", max(exp, cfg.dual_rescue_exposure), "LARGE_CAP_RESCUE", cfg.dual_rescue_min_mcap_quantile)

    return (reg, exp, "ALL_CAP", 0.0)


def classify_regime_point(
    close: float,
    ma20: float,
    ma60: float,
    breadth: float,
    ret_5d: float,
    config: RegimeConfig | None = None,
    csi300_close: float | None = None,
    csi300_ma20: float | None = None,
    csi300_ma60: float | None = None,
    csi300_ret_5d: float | None = None,
) -> tuple[str, float]:
    """Backwards-compatible (regime, target_exposure) classifier delegating to `classify_regime_detail`."""
    reg, exp, _, _ = classify_regime_detail(
        close=close,
        ma20=ma20,
        ma60=ma60,
        breadth=breadth,
        ret_5d=ret_5d,
        config=config,
        csi300_close=csi300_close,
        csi300_ma20=csi300_ma20,
        csi300_ma60=csi300_ma60,
        csi300_ret_5d=csi300_ret_5d,
    )
    return (reg, exp)


def compute_market_regime(panel: MarketPanel, config: RegimeConfig | None = None) -> pd.DataFrame:
    """Compute daily market regime, target exposure & dual-index style mode using ONLY day-t close."""
    cfg = config or RegimeConfig()
    dates = panel.dates
    hc = panel.hfq_close
    ma20_stocks = hc.rolling(20, min_periods=15).mean()
    active = (~panel.is_suspended) & ma20_stocks.notna()
    breadth = ((hc > ma20_stocks) & active).sum(axis=1) / active.sum(axis=1).replace(0, np.nan)
    breadth = breadth.fillna(0.5)

    idx = panel.index_close.get(BENCHMARK_CSI1000)
    if idx is None or idx.dropna().empty:
        # Fallback to equal-weighted market proxy if index missing
        idx = hc.pct_change(fill_method=None).mean(axis=1).fillna(0.0).add(1.0).cumprod() * 1000.0
    else:
        idx = idx.reindex(dates).ffill()

    ma20 = idx.rolling(20, min_periods=15).mean()
    ma60 = idx.rolling(60, min_periods=30).mean()
    ret_5d = idx / idx.shift(5) - 1.0

    idx300 = panel.index_close.get(BENCHMARK_CSI300)
    if idx300 is not None and not idx300.dropna().empty:
        idx300 = idx300.reindex(dates).ffill()
        ma20_300 = idx300.rolling(20, min_periods=15).mean()
        ma60_300 = idx300.rolling(60, min_periods=30).mean()
        ret_5d_300 = idx300 / idx300.shift(5) - 1.0
    else:
        idx300 = pd.Series(np.nan, index=dates, dtype=float)
        ma20_300 = pd.Series(np.nan, index=dates, dtype=float)
        ma60_300 = pd.Series(np.nan, index=dates, dtype=float)
        ret_5d_300 = pd.Series(0.0, index=dates, dtype=float)

    regimes = []
    exposures = []
    style_modes = []
    min_mcap_qs = []
    for dt in dates:
        reg, exp, style_m, min_q = classify_regime_detail(
            float(idx.loc[dt]) if pd.notna(idx.loc[dt]) else np.nan,
            float(ma20.loc[dt]) if pd.notna(ma20.loc[dt]) else np.nan,
            float(ma60.loc[dt]) if pd.notna(ma60.loc[dt]) else np.nan,
            float(breadth.loc[dt]),
            float(ret_5d.loc[dt]) if pd.notna(ret_5d.loc[dt]) else 0.0,
            cfg,
            csi300_close=float(idx300.loc[dt]) if pd.notna(idx300.loc[dt]) else None,
            csi300_ma20=float(ma20_300.loc[dt]) if pd.notna(ma20_300.loc[dt]) else None,
            csi300_ma60=float(ma60_300.loc[dt]) if pd.notna(ma60_300.loc[dt]) else None,
            csi300_ret_5d=float(ret_5d_300.loc[dt]) if pd.notna(ret_5d_300.loc[dt]) else 0.0,
        )
        regimes.append(reg)
        exposures.append(exp)
        style_modes.append(style_m)
        min_mcap_qs.append(min_q)

    return pd.DataFrame(
        {
            "trade_date": dates.date,
            "csi1000_close": idx.to_numpy(dtype=float),
            "csi1000_ma20": ma20.to_numpy(dtype=float),
            "csi1000_ma60": ma60.to_numpy(dtype=float),
            "breadth_above_ma20": breadth.to_numpy(dtype=float),
            "regime": regimes,
            "target_exposure": exposures,
            "style_mode": style_modes,
            "min_mcap_quantile": min_mcap_qs,
            "csi300_close": idx300.to_numpy(dtype=float),
            "csi300_ma20": ma20_300.to_numpy(dtype=float),
            "csi300_ma60": ma60_300.to_numpy(dtype=float),
        },
        index=dates,
    )


def persist_market_regime(regime_df: pd.DataFrame, db: DuckDBClient) -> int:
    return db.upsert_df("market_regime_daily", regime_df.reset_index(drop=True))


def _row_zscore_frame(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def compute_bull_momentum_zscores(
    panel: MarketPanel,
    eligible: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal cross-sectional z-scores of 120d-high proximity & 20d momentum (day-t close only)."""
    hc = panel.hfq_close
    raw_h120 = hc / hc.rolling(120, min_periods=40).max() - 1.0
    raw_r20 = hc / hc.shift(20) - 1.0
    z_h120 = _row_zscore_frame(raw_h120.where(eligible))
    z_r20 = _row_zscore_frame(raw_r20.where(eligible))
    return z_h120, z_r20


def apply_bull_momentum_overlay(
    scores: pd.Series,
    regime: str,
    z_h120_row: pd.Series | None,
    z_r20_row: pd.Series | None,
    w_h120: float = DEFAULT_BULL_MOM_H120_WEIGHT,
    w_r20: float = DEFAULT_BULL_MOM_RET20_WEIGHT,
) -> pd.Series:
    """Apply mild momentum breakout tilt ONLY in confirmed OFFENSIVE bull regimes (zero effect otherwise).

    Shared identically by AShareBacktestEngine and live RecommendationEngine so backtest and
    14:40 live paper trading stay 100% aligned with zero look-ahead.
    """
    if regime != "OFFENSIVE" or (w_h120 <= 0.0 and w_r20 <= 0.0):
        return scores
    valid_mask = scores.notna()
    if int(valid_mask.sum()) < 2:
        return scores

    s_mu = float(scores.mean())
    s_sd = float(scores.std())
    base_z = (scores - s_mu) / s_sd if (np.isfinite(s_sd) and s_sd > 1e-12) else scores.copy()

    adj = base_z.copy()
    if w_h120 > 0.0 and z_h120_row is not None:
        adj = adj + float(w_h120) * z_h120_row.reindex(scores.index).fillna(0.0)
    if w_r20 > 0.0 and z_r20_row is not None:
        adj = adj + float(w_r20) * z_r20_row.reindex(scores.index).fillna(0.0)
    adj = adj.where(valid_mask)

    a_mu = float(adj.mean())
    a_sd = float(adj.std())
    if np.isfinite(a_sd) and a_sd > 1e-12:
        return (adj - a_mu) / a_sd
    return adj


def compute_non_bull_lowpos_zscores(
    panel: MarketPanel,
    eligible: pd.DataFrame,
    window: int = 250,
    min_periods: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal cross-sectional z-scores of 250d long-cycle low-position anchors (day-t close only):
      * z_dl250 : log(hfq_close / rolling_250d_min(hfq_low)) -> lower = closer to 1-year price floor
      * z_bp250 : rolling 250d percentile rank of BP (1/PB)  -> higher = historically cheaper valuation
    """
    hc = panel.hfq_close
    hl = panel.hfq_low
    eff_min = min(min_periods, max(20, len(hc) // 3)) if len(hc) < min_periods else min_periods
    low_n = hl.rolling(window, min_periods=eff_min).min()
    raw_dl250 = np.log((hc / low_n.where(low_n > 1e-6)).clip(lower=1e-4))
    bp_raw = (1.0 / panel.pb.where(panel.pb.abs() > 1e-6)).replace([np.inf, -np.inf], np.nan)
    raw_bp250 = bp_raw.rolling(window, min_periods=eff_min).rank(pct=True)
    z_dl250 = _row_zscore_frame(raw_dl250.where(eligible))
    z_bp250 = _row_zscore_frame(raw_bp250.where(eligible))
    return z_dl250, z_bp250


def apply_non_bull_lowpos_overlay(
    scores: pd.Series,
    regime: str,
    z_dl250_row: pd.Series | None,
    z_bp250_row: pd.Series | None,
    w_dl250: float = DEFAULT_NON_BULL_DL250_WEIGHT,
    w_bp250: float = DEFAULT_NON_BULL_BP250_WEIGHT,
) -> pd.Series:
    """Apply 250-day long-cycle low-position safety anchor ONLY in Non-Bull (NEUTRAL / DEFENSIVE) regimes.

    Complements `apply_bull_momentum_overlay` (OFFENSIVE-only breakout tilt) to form Champion V2's
    regime-symmetric Dual-Anchor architecture. Shared identically by AShareBacktestEngine and live
    RecommendationEngine with zero look-ahead.
    """
    if regime == "OFFENSIVE" or (w_dl250 <= 0.0 and w_bp250 <= 0.0):
        return scores
    valid_mask = scores.notna()
    if int(valid_mask.sum()) < 2:
        return scores

    s_mu = float(scores.mean())
    s_sd = float(scores.std())
    base_z = (scores - s_mu) / s_sd if (np.isfinite(s_sd) and s_sd > 1e-12) else scores.copy()

    adj = base_z.copy()
    if w_dl250 > 0.0 and z_dl250_row is not None:
        adj = adj - float(w_dl250) * z_dl250_row.reindex(scores.index).fillna(0.0)
    if w_bp250 > 0.0 and z_bp250_row is not None:
        adj = adj + float(w_bp250) * z_bp250_row.reindex(scores.index).fillna(0.0)
    adj = adj.where(valid_mask)

    a_mu = float(adj.mean())
    a_sd = float(adj.std())
    if np.isfinite(a_sd) and a_sd > 1e-12:
        return (adj - a_mu) / a_sd
    return adj


def compute_l3_rescue_scores(
    raw_style_z: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    columns: list[str] | pd.Index,
) -> pd.DataFrame:
    """Champion V5 L3_DivQualTrend Large-Cap Rescue composite score (strictly causal day-t close):
    0.25*DivYield + 0.25*QualityValue + 0.25*Sharpe60 + 0.25*High250Prox.
    """
    divy = raw_style_z["raw_z_div_yield"].reindex(index=index, columns=columns).fillna(0.0)
    qv = raw_style_z["raw_z_qv"].reindex(index=index, columns=columns).fillna(0.0)
    sh60 = raw_style_z["raw_z_sharpe60"].reindex(index=index, columns=columns).fillna(0.0)
    h250 = raw_style_z["raw_z_high250"].reindex(index=index, columns=columns).fillna(0.0)
    return 0.25 * divy + 0.25 * qv + 0.25 * sh60 + 0.25 * h250


def apply_l3_rescue_routing(
    ml_scores: pd.DataFrame,
    regime_df: pd.DataFrame,
    raw_style_z: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Strictly causal day-t score routing: replaces scores ONLY on LARGE_CAP_RESCUE days with L3_DivQualTrend."""
    if "style_mode" not in regime_df.columns:
        return ml_scores
    idx = ml_scores.index
    cols = ml_scores.columns
    rescue_days = (regime_df["style_mode"].reindex(idx) == "LARGE_CAP_RESCUE").to_numpy(dtype=bool)
    if not rescue_days.any():
        return ml_scores
    r_score = compute_l3_rescue_scores(raw_style_z, idx, cols)
    out_np = ml_scores.to_numpy(dtype=float, copy=True)
    valid = ml_scores.notna()
    r_np = r_score.where(valid).to_numpy(dtype=float)
    out_np[rescue_days] = r_np[rescue_days]
    return pd.DataFrame(out_np, index=idx, columns=cols)
