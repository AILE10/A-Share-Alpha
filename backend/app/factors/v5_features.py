"""V5-P10 42-Factor Institutional Feature Library, Style Coordinates & Causal Risk Matrices.

Strictly causal (every value at date t uses ONLY information up to and including day-t close):
  * 17 clean V3 neutralized factors (reused from FactorEngine)
  *  9 V4 orthogonal dividend / intraday-reversal / lottery-exclusion / quality-value factors
  * 11 V5 orthogonal low-vol / microstructure / bear-resilient alpha factors
  *  5 raw non-neutralized style coordinates (Dividend, LowVol, BP, 250d-High, Log-MCap)
  *  8 raw style z-scores (including L3_DivQualTrend large-cap rescue engine inputs)
  *  Causal 20-day annualized realized volatility (`vol20_ann`) & cross-sectional rank (`vol20_pct`)
     for Score x InvVol position sizing and High-Vol Casino Tail Filtering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core.constants import (
    ALL_FACTOR_NAMES,
    V5_DROPPED_NOISY_FACTORS,
    V5_FEATURE_NAMES,
    V5_STYLE_FEATURE_NAMES,
)
from app.factors.definitions import compute_factors, rolling_corr_frame
from app.factors.panel import MarketPanel
from app.factors.pipeline import standardize_panel


@dataclass
class V5FeatureBundle:
    features_42: dict[str, pd.DataFrame]     # 42 standardized / style features (float32)
    raw_extra: dict[str, pd.DataFrame]       # 20 raw V4+V5 factors (for explainable attribution display)
    raw_style_z: dict[str, pd.DataFrame]     # 8 cross-sectional style z-scores (includes L3 rescue inputs)
    vol20_ann: pd.DataFrame                  # 20-day annualized realized volatility (float32)
    vol20_pct: pd.DataFrame                  # Cross-sectional vol20 percentile rank in [0, 1] (float32)


def _row_winsor_z(df: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal per-date 1%/99% winsorized cross-sectional Z-score within eligible universe."""
    sub = df.where(eligible)
    lo = sub.quantile(0.01, axis=1)
    hi = sub.quantile(0.99, axis=1)
    clipped = sub.clip(lower=lo, upper=hi, axis=0)
    mu = clipped.mean(axis=1)
    sd = clipped.std(axis=1).replace(0.0, np.nan)
    return clipped.sub(mu, axis=0).div(sd, axis=0)


def compute_vol20_matrices(panel: MarketPanel, eligible: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal 20-day annualized realized volatility & cross-sectional percentile rank."""
    vol20_ann = (panel.returns.rolling(20, min_periods=15).std() * np.sqrt(252.0)).clip(0.08, 1.50).astype(np.float32)
    vol20_pct = vol20_ann.where(eligible).rank(axis=1, pct=True).astype(np.float32)
    return vol20_ann, vol20_pct


def compute_v5_raw_extra_and_style(
    panel: MarketPanel,
    eligible: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Compute the 20 raw V4+V5 factors, 8 raw style z-scores, and vol20 matrices (strictly causal)."""
    hc = panel.hfq_close
    ho = panel.hfq_open
    hh = panel.hfq_high
    hl = panel.hfq_low
    ret = panel.returns
    active = ~panel.is_suspended
    vol = panel.volume.where(active)
    turn = panel.turnover.where(active)
    prev_hc = hc.shift(1)

    intra_r = (hc / ho.where(ho > 1e-6) - 1.0).clip(-0.20, 0.20)
    over_r = (ho / prev_hc.where(prev_hc > 1e-6) - 1.0).clip(-0.20, 0.20)
    rng = (hh - hl).where((hh - hl) > 1e-9)

    raw_extra: dict[str, pd.DataFrame] = {}

    # --- V4 9 orthogonal factors ---
    if panel.cash_div is not None and not panel.cash_div.empty:
        # Split-invariant trailing-12m dividend yield: scale each ex-date cash_div by prior adj_factor
        # and divide by current HFQ close so a 10-for-10 split never creates a 2x fake dividend spike!
        adj_mat = panel.adj.reindex_like(hc)
        adj_prev = adj_mat.shift(1).fillna(adj_mat).fillna(1.0)
        div_hfq_12m = (panel.cash_div.reindex_like(hc).fillna(0.0) * adj_prev).rolling(252, min_periods=60).sum()
        raw_extra["div_yield_12m"] = (div_hfq_12m / hc.where(hc > 0.5)).clip(0.0, 0.25).where(active)
    else:
        raw_extra["div_yield_12m"] = pd.DataFrame(0.0, index=hc.index, columns=hc.columns)

    raw_extra["neg_intra_20d"] = (-intra_r.rolling(20, min_periods=15).sum()).where(active)
    turn_20 = turn.rolling(20, min_periods=15).mean().clip(lower=0.0)
    raw_extra["neg_turn_20d"] = (-np.log1p(turn_20)).where(active)
    raw_extra["neg_max_ret_20d"] = (-ret.rolling(20, min_periods=15).max()).where(active)
    high_250_max = hh.rolling(250, min_periods=min(120, max(20, len(hc) // 3))).max()
    raw_extra["high_250d_prox"] = (hc / high_250_max.where(high_250_max > 1e-6)).where(active)

    pe_pos = panel.pe_ttm.where(panel.pe_ttm > 0.5)
    raw_extra["ep_pos_only"] = (1.0 / pe_pos).replace([np.inf, -np.inf], np.nan).fillna(0.0).where(active)
    raw_extra["neg_skew_20d"] = (-ret.rolling(20, min_periods=15).skew()).where(active)
    vol60 = ret.rolling(60, min_periods=40).std()
    raw_extra["sharpe_60d"] = ((hc / hc.shift(60) - 1.0) / vol60.where(vol60 > 1e-4)).clip(-15.0, 15.0).where(active)

    pb_pos = panel.pb.where(panel.pb > 0.1)
    bp_pos = (1.0 / pb_pos).clip(0.0, 5.0)
    roe_df = panel.fundamentals.get("roe_ttm")
    roe_c = roe_df.reindex_like(hc).clip(-1.0, 1.0) if (roe_df is not None and not roe_df.empty) else pd.DataFrame(0.0, index=hc.index, columns=hc.columns)
    qv_raw = (
        roe_c.where(eligible).rank(axis=1, pct=True).fillna(0.5)
        + raw_extra["ep_pos_only"].where(eligible).rank(axis=1, pct=True).fillna(0.5)
        + bp_pos.where(eligible).rank(axis=1, pct=True).fillna(0.5)
        + raw_extra["div_yield_12m"].where(eligible).rank(axis=1, pct=True).fillna(0.5)
    )
    raw_extra["quality_value"] = qv_raw.where(active)

    # --- V5 11 orthogonal low-vol / microstructure / bear-resilient factors ---
    tr_pct = np.maximum(
        (hh - hl) / prev_hc.where(prev_hc > 1e-6),
        np.maximum((hh - prev_hc).abs() / prev_hc.where(prev_hc > 1e-6), (hl - prev_hc).abs() / prev_hc.where(prev_hc > 1e-6)),
    ).clip(0.0, 0.30)
    vwap_proxy = (hh + hl + hc) / 3.0
    vol_chg = np.log1p(vol.clip(lower=0.0)) - np.log1p(vol.shift(1).clip(lower=0.0))
    up_vol = vol.where(ret > 0, 0.0).rolling(20, min_periods=15).sum()
    dn_vol = vol.where(ret < 0, 0.0).rolling(20, min_periods=15).sum()

    raw_extra["neg_turn_std_20d"] = (-np.log1p(turn.rolling(20, min_periods=15).std().clip(lower=0.0))).where(active)
    raw_extra["neg_amp_20d"] = (-tr_pct.rolling(20, min_periods=15).mean()).where(active)
    raw_extra["neg_intra_vol_20d"] = (-intra_r.rolling(20, min_periods=15).std()).where(active)
    raw_extra["neg_overnight_vol_20d"] = (-over_r.rolling(20, min_periods=15).std()).where(active)
    raw_extra["neg_vol_of_vol_60d"] = (-(ret.rolling(10, min_periods=8).std().rolling(60, min_periods=40).std())).where(active)
    raw_extra["neg_ret_volchg_corr_20d"] = (-rolling_corr_frame(ret, vol_chg.fillna(0.0), 20)).where(active)
    raw_extra["rev_10d"] = (-(hc / hc.shift(10) - 1.0)).where(active)
    raw_extra["turn_adj_rev_20d"] = (-(hc / hc.shift(20) - 1.0) / np.log1p(turn_20.clip(lower=0.1))).where(active)
    raw_extra["up_minus_dn_vol_20d"] = ((dn_vol - up_vol) / (dn_vol + up_vol + 1e-6)).where(active)
    raw_extra["close_vs_vwap_20d"] = (-((hc - vwap_proxy) / rng).rolling(20, min_periods=15).mean()).where(active)

    if panel.circ_mv is not None and not panel.circ_mv.empty and panel.circ_mv.notna().any().any():
        cmv = panel.circ_mv.reindex_like(hc)
        fr = (cmv / panel.total_mv.where(panel.total_mv > 0.0)).clip(0.05, 1.0).where(active)
        raw_extra["float_ratio"] = fr
    else:
        raw_extra["float_ratio"] = pd.DataFrame(1.0, index=hc.index, columns=hc.columns).where(active)

    # --- 8 Raw Style Z-Scores (5 style features + L3_DivQualTrend rescue engine inputs) ---
    raw_style_z = {
        "raw_z_div_yield": _row_winsor_z(raw_extra["div_yield_12m"], eligible).astype(np.float32),
        "raw_z_high250": _row_winsor_z(raw_extra["high_250d_prox"], eligible).astype(np.float32),
        "raw_z_bp": _row_winsor_z(bp_pos, eligible).astype(np.float32),
        "raw_z_qv": _row_winsor_z(raw_extra["quality_value"], eligible).astype(np.float32),
        "raw_z_log_mcap": _row_winsor_z(np.log(panel.total_mv.where(panel.total_mv > 1e6)), eligible).astype(np.float32),
        "raw_z_sharpe60": _row_winsor_z(raw_extra["sharpe_60d"], eligible).astype(np.float32),
        "raw_z_neg_vol20": _row_winsor_z(-ret.rolling(20, min_periods=15).std(), eligible).astype(np.float32),
        "raw_z_ep_pos": _row_winsor_z(raw_extra["ep_pos_only"], eligible).astype(np.float32),
    }
    vol20_ann, vol20_pct = compute_vol20_matrices(panel, eligible)
    return raw_extra, raw_style_z, vol20_ann, vol20_pct


def build_v5_features(
    panel: MarketPanel,
    eligible: pd.DataFrame,
    std_base: dict[str, pd.DataFrame] | None = None,
) -> V5FeatureBundle:
    """Build complete 42-feature V5 dataset, style z-scores & causal volatility matrices."""
    ind = panel.industry_of()
    if std_base is None:
        base_raw = compute_factors(panel).raw
        base_clean = {k: base_raw[k] for k in ALL_FACTOR_NAMES if k not in V5_DROPPED_NOISY_FACTORS}
        std_base = standardize_panel(base_clean, eligible, ind, panel.total_mv)

    raw_extra, raw_style_z, vol20_ann, vol20_pct = compute_v5_raw_extra_and_style(panel, eligible)
    std_extra = standardize_panel(raw_extra, eligible, ind, panel.total_mv)

    features_42: dict[str, pd.DataFrame] = {}
    for k in ALL_FACTOR_NAMES:
        if k not in V5_DROPPED_NOISY_FACTORS:
            features_42[k] = std_base[k].astype(np.float32)
    for k, df in std_extra.items():
        features_42[k] = df.astype(np.float32)
    for k in V5_STYLE_FEATURE_NAMES:
        features_42[k] = raw_style_z[k].astype(np.float32)

    # Guarantee exact canonical ordering matching V5_FEATURE_NAMES (42 features)
    ordered = {k: features_42[k] for k in V5_FEATURE_NAMES}
    return V5FeatureBundle(
        features_42=ordered,
        raw_extra=raw_extra,
        raw_style_z=raw_style_z,
        vol20_ann=vol20_ann,
        vol20_pct=vol20_pct,
    )


def forward_tradeable_open_excess(
    panel: MarketPanel,
    eligible: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Strictly tradeable Open[t+1] -> Open[t+1+h] excess return vs eligible equal-weight mean (LABEL ONLY)."""
    ho = panel.hfq_open
    ret = ho.shift(-(horizon + 1)) / ho.shift(-1) - 1.0
    return ret.sub(ret.where(eligible).mean(axis=1), axis=0)
