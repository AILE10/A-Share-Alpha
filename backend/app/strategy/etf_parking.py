"""Causal Low-Churn Safe-Haven ETF Cash-Parking Engine (shared by Backtest & Live Paper).

Architecture & Guardrails:
  * Strictly isolated from the 4,111 A-share stock universe & V5-P10+ stock signals (reads ONLY `etf_daily_bars`).
  * Strictly causal (zero look-ahead): all MA20/MA60, 20d/60d momentum, volatility & dynamic listing-age
    checks (`>= 60` trading days after true first bar) use strictly `<= t-1` closing data.
  * Low-churn institutional execution discipline (empirically verified on 10-year 2017-2026 stress test):
      - Triggered ONLY when idle cash >= `min_idle_trigger` (default 20%, e.g., DEFENSIVE bear or Soft Brake).
      - Reserves `cash_buffer_pct` (5%) liquid cash buffer.
      - Resize deadband `>= 10%` and monthly `20`-trading-day ETF rotation cadence to eliminate fee churn.
      - Exact A-share ETF fee schedule: 0% stamp duty, 0% transfer fee, 0 commission on money ETF (`511880.SH`),
        1.5 bps (min ¥5) commission on Bond/Gold/Cross-border ETFs, and 5 bps slippage (1 bp on money ETF).
  * Live cross-border premium guard: skips QDII ETFs (`513100.SH`, `513500.SH`) when real market price exceeds
    published unit NAV by > `max_cross_border_premium_pct` (default 2.0%), falling back to domestic safe havens.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from app.backtest.engine import BacktestResult
from app.backtest.metrics import compute_backtest_metrics
from app.core.constants import (
    BENCHMARK_CSI1000,
    BENCHMARK_CSI300,
    COMMISSION_RATE,
    CORE_ETF_META_MAP,
    MIN_COMMISSION,
    SAFE_HAVEN_ETF_CODES,
    is_cross_border_etf,
    is_money_etf,
)
from app.db.duckdb_client import DuckDBClient

EtfParkingMode = Literal["off", "money_only", "domestic_bond_gold", "global_safe_haven"]

MONEY_ETF = "511880.SH"
DOMESTIC_BOND_ETFS: tuple[str, ...] = ("511010.SH", "511260.SH", "511090.SH")
GOLD_ETF = "518880.SH"
US_EQ_ETFS: tuple[str, ...] = ("513100.SH", "513500.SH")

ETF_PARKING_MODE_LABELS: dict[str, str] = {
    "off": "关闭 (闲置现金 0%)",
    "money_only": "仅货币 ETF (银华日利 511880)",
    "domestic_bond_gold": "纯境内避险 (国债+黄金 MA20过滤)",
    "global_safe_haven": "全球避险动量 (国债+黄金+美股 · 含溢价保护)",
}


@dataclass(frozen=True)
class EtfParkingConfig:
    mode: EtfParkingMode = "off"
    min_idle_trigger: float = 0.20          # 仅当闲置现金 >= 20% 时启动泊车
    cash_buffer_pct: float = 0.05           # 始终保留 5% 现金缓冲应付股票微调与费用
    resize_deadband: float = 0.10           # 变动 >= 10% 才调仓，杜绝小额频繁换手
    rebalance_interval: int = 20            # 月度（20 交易日）低频避险轮动
    etf_slippage_bps: float = 5.0           # 非货币 ETF 滑点 5 bps
    money_spread_bps: float = 1.0           # 银华日利 0 佣金 + ~1 bp 盘口价差
    etf_comm_rate: float = COMMISSION_RATE  # 万 1.5（免印花税、免过户费）
    min_listed_days: int = 60               # 上市满 60 个交易日后才动态入池（防未来函数）
    max_cross_border_premium_pct: float = 0.02  # 实盘跨境 ETF 场内溢价 > 2% 自动跳过


def load_etf_price_matrices(
    db: DuckDBClient,
    all_dates: pd.DatetimeIndex,
    codes: tuple[str, ...] = SAFE_HAVEN_ETF_CODES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load real ETF `hfq_open`, `hfq_close`, and unadjusted `close` from DuckDB `etf_daily_bars`.

    Strictly forward-fills ONLY after each ETF's real first trading date (NEVER backfills before listing!).
    """
    if len(all_dates) == 0:
        empty = pd.DataFrame(columns=list(codes))
        return empty, empty, empty

    min_d = (pd.Timestamp(all_dates[0]) - pd.Timedelta(days=180)).date()
    max_d = pd.Timestamp(all_dates[-1]).date()
    df = db.query_df(
        """
        SELECT ts_code, trade_date, open, close, hfq_open, hfq_close
        FROM etf_daily_bars
        WHERE ts_code IN (SELECT UNNEST(?)) AND trade_date BETWEEN ? AND ?
        ORDER BY trade_date, ts_code
        """,
        [list(codes), min_d, max_d],
    )
    if df.empty:
        empty = pd.DataFrame(np.nan, index=all_dates, columns=list(codes))
        return empty, empty, empty

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    full_idx = pd.DatetimeIndex(sorted(set(all_dates).union(set(df["trade_date"].unique()))))

    opens: dict[str, pd.Series] = {}
    closes: dict[str, pd.Series] = {}
    raw_closes: dict[str, pd.Series] = {}
    for code in codes:
        sub = df[df["ts_code"] == code].drop_duplicates("trade_date", keep="last").set_index("trade_date").sort_index()
        if sub.empty:
            opens[code] = pd.Series(np.nan, index=full_idx, dtype=float)
            closes[code] = pd.Series(np.nan, index=full_idx, dtype=float)
            raw_closes[code] = pd.Series(np.nan, index=full_idx, dtype=float)
            continue
        first_dt = sub.index[0]
        listed_mask = full_idx >= first_dt
        o = sub["hfq_open"].where(sub["hfq_open"].notna() & (sub["hfq_open"] > 0), sub["open"]).reindex(full_idx)
        c = sub["hfq_close"].where(sub["hfq_close"].notna() & (sub["hfq_close"] > 0), sub["close"]).reindex(full_idx)
        rc = sub["close"].reindex(full_idx)
        opens[code] = o.where(~listed_mask, o.ffill())
        closes[code] = c.where(~listed_mask, c.ffill())
        raw_closes[code] = rc.where(~listed_mask, rc.ffill())

    return (
        pd.DataFrame(opens, index=full_idx),
        pd.DataFrame(closes, index=full_idx),
        pd.DataFrame(raw_closes, index=full_idx),
    )


def compute_etf_target_weights_for_row(
    mode: EtfParkingMode,
    c_prev: pd.Series,
    ma20_prev: pd.Series,
    r20_prev: pd.Series,
    r60_prev: pd.Series,
    v20_prev: pd.Series,
    days_listed_prev: pd.Series,
    cfg: EtfParkingConfig,
    premium_map: dict[str, dict] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    """Compute strictly causal target weights (summing to 1.0 within the idle cash sleeve) + per-ETF rationale."""
    codes = list(SAFE_HAVEN_ETF_CODES)
    w = {c: 0.0 for c in codes}
    reasons: dict[str, str] = {}

    if mode == "off":
        return w, reasons

    if mode == "money_only":
        w[MONEY_ETF] = 1.0
        reasons[MONEY_ETF] = "闲置现金零风险泊入银华日利货币 ETF"
        return w, reasons

    def _is_listed(c: str) -> bool:
        return bool(c in days_listed_prev.index and float(days_listed_prev.get(c, 0) or 0) >= cfg.min_listed_days)

    def _above_ma20(c: str) -> bool:
        cp = c_prev.get(c, np.nan)
        m20 = ma20_prev.get(c, np.nan)
        return bool(pd.notna(cp) and pd.notna(m20) and float(cp) > float(m20))

    if mode == "domestic_bond_gold":
        # Classic domestic safe-haven 50% Treasury Bond (5y + 10y) + 50% Gold, MA20 trend-guarded -> fallback 511880
        bonds = [c for c in ("511010.SH", "511260.SH") if _is_listed(c)]
        bond_slot = 0.50 / max(1, len(bonds))
        for c in bonds:
            if _above_ma20(c):
                w[c] += bond_slot
                reasons[c] = "站上 MA20 趋势线，承担境内利率债避险仓"
            else:
                w[MONEY_ETF] += bond_slot
                reasons[c] = "跌破 MA20，额度暂退回货币 ETF"
        if _is_listed(GOLD_ETF) and _above_ma20(GOLD_ETF):
            w[GOLD_ETF] += 0.50
            reasons[GOLD_ETF] = "站上 MA20 趋势线，承担黄金抗通胀/危机对冲仓"
        else:
            w[MONEY_ETF] += 0.50
            reasons[GOLD_ETF] = "跌破 MA20，额度暂退回货币 ETF"
        if w[MONEY_ETF] > 0:
            reasons[MONEY_ETF] = "承接未站上 MA20 避险资产的防御兜底额度"
        return w, reasons

    # mode == "global_safe_haven"
    pool = ("511010.SH", "511260.SH", "511090.SH", GOLD_ETF, *US_EQ_ETFS)
    scored: list[tuple[str, float]] = []
    for c in pool:
        if not _is_listed(c):
            reasons[c] = "上市未满 60 个交易日，暂不入池"
            continue
        # Live cross-border premium protection (never chase > 2% QDII market premium!)
        if premium_map is not None and is_cross_border_etf(c):
            pinfo = premium_map.get(c)
            if pinfo is None or pinfo.get("status") != "OK" or pinfo.get("premium_pct") is None:
                reasons[c] = "跨境净值数据降级缺失，保守跳过以防高溢价风险"
                continue
            prem = float(pinfo["premium_pct"])
            if prem > cfg.max_cross_border_premium_pct:
                reasons[c] = f"场内溢价 {prem*100:+.2f}% 超过 {cfg.max_cross_border_premium_pct*100:.1f}% 红线，自动风控跳过"
                continue
        cp = c_prev.get(c, np.nan)
        m20 = ma20_prev.get(c, np.nan)
        r20 = r20_prev.get(c, np.nan)
        r60 = r60_prev.get(c, np.nan)
        v20 = v20_prev.get(c, np.nan)
        if not (pd.notna(cp) and pd.notna(m20) and pd.notna(r20) and pd.notna(r60) and pd.notna(v20) and float(v20) > 1e-4):
            reasons[c] = "行情预热样本不足"
            continue
        if float(cp) > float(m20) and float(r20) > 0.0:
            score = (0.5 * float(r20) + 0.5 * float(r60)) / max(float(v20), 0.03)
            scored.append((c, score))
        else:
            reasons[c] = "未站上 MA20 或 20 日动量转负，回避趋势下行"

    scored.sort(key=lambda x: x[1], reverse=True)
    top2 = scored[:2]
    if len(top2) == 2:
        w[top2[0][0]] = 0.50
        w[top2[1][0]] = 0.50
        reasons[top2[0][0]] = f"全球避险动量第 1 名 (风险调整分 {top2[0][1]:.2f})"
        reasons[top2[1][0]] = f"全球避险动量第 2 名 (风险调整分 {top2[1][1]:.2f})"
    elif len(top2) == 1:
        w[top2[0][0]] = 0.50
        w[MONEY_ETF] = 0.50
        reasons[top2[0][0]] = f"全球避险动量唯一达标标的 (分 {top2[0][1]:.2f})"
        reasons[MONEY_ETF] = "另一半防御额度泊入货币 ETF 兜底"
    else:
        w[MONEY_ETF] = 1.0
        reasons[MONEY_ETF] = "全部避险资产均处弱势/溢价超限，100% 泊入银华日利货币 ETF"
    return w, reasons


def compute_etf_parking_weight_matrix(
    etf_close: pd.DataFrame,
    eval_dates: pd.DatetimeIndex,
    cfg: EtfParkingConfig,
) -> pd.DataFrame:
    """Vectorized historical weight schedule for backtests using ONLY `<= t-1` closing bars."""
    ret1 = etf_close.pct_change(fill_method=None)
    ma20 = etf_close.rolling(20, min_periods=20).mean()
    ret20 = etf_close / etf_close.shift(20) - 1.0
    ret60 = etf_close / etf_close.shift(60) - 1.0
    vol20 = ret1.rolling(20, min_periods=15).std() * np.sqrt(252.0)
    days_listed = etf_close.notna().cumsum()

    # Strict 1-day shift: decision for Open[t] sees ONLY Close[<= t-1]!
    c_prev = etf_close.shift(1).reindex(eval_dates)
    ma20_prev = ma20.shift(1).reindex(eval_dates)
    r20_prev = ret20.shift(1).reindex(eval_dates)
    r60_prev = ret60.shift(1).reindex(eval_dates)
    v20_prev = vol20.shift(1).reindex(eval_dates)
    dl_prev = days_listed.shift(1).fillna(0).reindex(eval_dates)

    weights = pd.DataFrame(0.0, index=eval_dates, columns=list(SAFE_HAVEN_ETF_CODES))
    for dt in eval_dates:
        w, _ = compute_etf_target_weights_for_row(
            mode=cfg.mode,
            c_prev=c_prev.loc[dt],
            ma20_prev=ma20_prev.loc[dt],
            r20_prev=r20_prev.loc[dt],
            r60_prev=r60_prev.loc[dt],
            v20_prev=v20_prev.loc[dt],
            days_listed_prev=dl_prev.loc[dt],
            cfg=cfg,
            premium_map=None,
        )
        for c, val in w.items():
            weights.loc[dt, c] = val
    return weights


def apply_etf_parking_overlay(
    bt: BacktestResult,
    db: DuckDBClient,
    bench_1000: pd.Series | None,
    bench_300: pd.Series | None,
    cfg: EtfParkingConfig,
) -> BacktestResult:
    """Apply strictly causal, low-churn safe-haven ETF cash-parking overlay onto a finished stock BacktestResult.

    Preserves 100% of the underlying stock signals & trades untouched; invests ONLY the idle cash sleeve
    when `idle_cash >= cfg.min_idle_trigger`, with exact Open[t] execution and ETF fee rules.
    """
    if cfg.mode == "off" or not bt.equity_curve:
        bt.metrics["etf_parking_mode"] = "off"
        return bt

    eq_df = pd.DataFrame(bt.equity_curve)
    eq_df["date_ts"] = pd.to_datetime(eq_df["date"])
    eq_df = eq_df.sort_values("date_ts").reset_index(drop=True)
    eval_dates = pd.DatetimeIndex(eq_df["date_ts"])

    etf_open, etf_close, _ = load_etf_price_matrices(db, eval_dates, codes=SAFE_HAVEN_ETF_CODES)
    if etf_close.dropna(how="all").empty:
        raise ValueError("独立 ETF 数据库 `etf_daily_bars` 尚未同步，请先在仪表盘点击「同步 ETF 数据」后再开启避险 ETF 现金泊车回测。")

    tw_df = compute_etf_parking_weight_matrix(etf_close, eval_dates, cfg)

    base_eq = eq_df["equity"].to_numpy(dtype=float)
    base_cash = eq_df["cash"].to_numpy(dtype=float)
    n_days = len(eval_dates)
    n_etf = len(SAFE_HAVEN_ETF_CODES)
    money_idx = list(SAFE_HAVEN_ETF_CODES).index(MONEY_ETF)

    stock_ret_contrib = np.zeros(n_days, dtype=float)
    stock_ret_contrib[1:] = (base_eq[1:] - base_eq[:-1]) / np.maximum(base_eq[:-1], 1.0)

    # Strictly causal idle cash ratio known immediately after Open[t] stock orders fill (denominator = prev close equity)
    prev_eq_ref = np.empty_like(base_eq)
    prev_eq_ref[0] = base_eq[0]
    prev_eq_ref[1:] = base_eq[:-1]
    raw_idle = np.clip(base_cash / np.maximum(prev_eq_ref, 1.0), 0.0, 1.0)
    parkable = np.clip(raw_idle - cfg.cash_buffer_pct, 0.0, 1.0)

    o_mat = etf_open.reindex(eval_dates).to_numpy(dtype=float)
    c_mat = etf_close.reindex(eval_dates).to_numpy(dtype=float)
    tw_mat = tw_df.reindex(eval_dates).fillna(0.0).to_numpy(dtype=float)

    equity = float(base_eq[0])
    etf_val = np.zeros(n_etf, dtype=float)
    eq_hist = np.zeros(n_days, dtype=float)
    etf_mv_hist = np.zeros(n_days, dtype=float)
    eq_hist[0] = equity

    total_etf_turnover = 0.0
    total_etf_comm = 0.0
    total_etf_slip = 0.0
    total_etf_cost = 0.0
    etf_trade_days = 0
    days_since_rot = cfg.rebalance_interval
    alloc_sum = np.zeros(n_etf, dtype=float)

    for i in range(1, n_days):
        prev_eq = equity
        ov_mult = np.where(
            (c_mat[i - 1] > 0) & (o_mat[i] > 0) & np.isfinite(c_mat[i - 1]) & np.isfinite(o_mat[i]),
            o_mat[i] / c_mat[i - 1],
            1.0,
        )
        etf_val_open = etf_val * ov_mult
        ov_pnl = float((etf_val_open - etf_val).sum())
        open_eq = max(prev_eq + ov_pnl, 1.0)

        cur_etf_frac = float(etf_val_open.sum()) / open_eq
        max_allowed = float(parkable[i])
        days_since_rot += 1

        must_free_cash = cur_etf_frac > float(raw_idle[i]) - 0.005
        want_deploy = (float(raw_idle[i]) >= cfg.min_idle_trigger) and (max_allowed - cur_etf_frac >= cfg.resize_deadband)
        want_rotate = (days_since_rot >= cfg.rebalance_interval) and (cur_etf_frac >= 0.12)

        do_trade = False
        desired_val = etf_val_open
        if must_free_cash:
            desired_val = np.zeros(n_etf, dtype=float) if max_allowed < 0.05 else (open_eq * max_allowed * tw_mat[i])
            do_trade = float(np.abs(desired_val - etf_val_open).sum()) > 100.0
        elif want_deploy or want_rotate:
            tgt_frac = max_allowed if want_deploy else min(cur_etf_frac, max_allowed)
            cand = open_eq * tgt_frac * tw_mat[i]
            if float(np.abs(cand - etf_val_open).sum()) / open_eq >= cfg.resize_deadband:
                desired_val = cand
                do_trade = True
                if want_rotate:
                    days_since_rot = 0

        trade_cost = 0.0
        if do_trade:
            deltas = np.abs(desired_val - etf_val_open)
            leg_comm = np.zeros(n_etf, dtype=float)
            leg_slip = np.zeros(n_etf, dtype=float)
            for j in range(n_etf):
                if deltas[j] <= 1.0:
                    continue
                if j == money_idx:
                    leg_slip[j] = deltas[j] * (cfg.money_spread_bps / 10_000.0)
                else:
                    leg_comm[j] = max(deltas[j] * cfg.etf_comm_rate, MIN_COMMISSION)
                    leg_slip[j] = deltas[j] * (cfg.etf_slippage_bps / 10_000.0)
            c_day = float(leg_comm.sum())
            s_day = float(leg_slip.sum())
            trade_cost = c_day + s_day
            total_etf_turnover += float(deltas.sum())
            total_etf_comm += c_day
            total_etf_slip += s_day
            total_etf_cost += trade_cost
            etf_trade_days += 1
            etf_val_after_open = desired_val
        else:
            etf_val_after_open = etf_val_open

        intra_mult = np.where(
            (o_mat[i] > 0) & (c_mat[i] > 0) & np.isfinite(o_mat[i]) & np.isfinite(c_mat[i]),
            c_mat[i] / o_mat[i],
            1.0,
        )
        etf_val_close = etf_val_after_open * intra_mult
        intra_pnl = float((etf_val_close - etf_val_after_open).sum())

        stock_pnl = prev_eq * float(stock_ret_contrib[i])
        equity = prev_eq + stock_pnl + ov_pnl + intra_pnl - trade_cost
        eq_hist[i] = equity
        etf_mv_hist[i] = float(etf_val_close.sum())
        etf_val = etf_val_close
        alloc_sum += etf_val_close / max(equity, 1.0)

    nav_series = pd.Series(eq_hist, index=eval_dates)
    base_tot = float(bt.metrics.get("total_return", 0.0))
    base_ann = float(bt.metrics.get("annualized_return", 0.0))
    base_mdd = float(bt.metrics.get("max_drawdown", 0.0))

    new_metrics, dd_series = compute_backtest_metrics(
        nav_series=nav_series,
        bench_1000=bench_1000,
        bench_300=bench_300,
        trades=bt.trades,
        total_turnover_notional=float(bt.metrics.get("annualized_turnover", 0.0)) * float(nav_series.mean()) * 2.0 * (len(eval_dates) / 252.0) + total_etf_turnover,
        total_commission=float(bt.metrics.get("total_commission", 0.0)) + total_etf_comm,
        total_stamp_duty=float(bt.metrics.get("total_stamp_duty", 0.0)),
        total_transfer_fee=float(bt.metrics.get("total_transfer_fee", 0.0)),
        total_slippage=float(bt.metrics.get("total_slippage", 0.0)) + total_etf_slip,
    )
    # Carry over strategy metadata keys from baseline metrics
    for k in (
        "avg_hold_days", "holding_mode", "weight_method", "n_tranches", "tranche_step_days",
        "max_vol_pct", "score_alpha", "inv_vol_beta", "min_mcap_yi", "equity_budget_scale",
        "enable_soft_dd_brake", "soft_dd_warn_pct", "soft_dd_hard_pct", "soft_dd_floor_mult",
        "soft_dd_peak_window", "cash_yield_rate", "total_cash_interest",
    ):
        if k in bt.metrics:
            new_metrics[k] = bt.metrics[k]

    avg_alloc = {
        SAFE_HAVEN_ETF_CODES[j]: round(float(alloc_sum[j] / max(n_days - 1, 1)), 4)
        for j in range(n_etf)
        if alloc_sum[j] / max(n_days - 1, 1) >= 0.001
    }
    new_metrics["etf_parking_mode"] = cfg.mode
    new_metrics["etf_parking_label"] = ETF_PARKING_MODE_LABELS.get(cfg.mode, cfg.mode)
    new_metrics["etf_parking_trade_days"] = etf_trade_days
    new_metrics["etf_parking_cost"] = round(total_etf_cost, 2)
    new_metrics["etf_parking_avg_weight"] = round(float(np.mean(etf_mv_hist / np.maximum(eq_hist, 1.0))), 4)
    new_metrics["etf_parking_alloc_breakdown"] = avg_alloc
    new_metrics["etf_parking_delta"] = {
        "base_total_return": round(base_tot, 6),
        "base_annualized_return": round(base_ann, 6),
        "base_max_drawdown": round(base_mdd, 6),
        "delta_total_return": round(float(new_metrics["total_return"]) - base_tot, 6),
        "delta_annualized_return": round(float(new_metrics["annualized_return"]) - base_ann, 6),
        "delta_max_drawdown": round(float(new_metrics["max_drawdown"]) - base_mdd, 6),
    }

    norm_strat = nav_series / nav_series.iloc[0]
    new_eq_curve: list[dict] = []
    new_dd_curve: list[dict] = []
    for idx_i, orig_row in enumerate(bt.equity_curve):
        eq_i = float(eq_hist[idx_i])
        etf_mv_i = float(etf_mv_hist[idx_i])
        stock_mv_i = round(eq_i * float(orig_row.get("exposure", 0.0)), 2)
        cash_i = round(max(0.0, eq_i - stock_mv_i - etf_mv_i), 2)
        s_val = float(norm_strat.iloc[idx_i])
        b1_val = float(orig_row.get("csi1000_nav", 1.0))
        new_eq_curve.append({
            **orig_row,
            "equity": round(eq_i, 2),
            "cash": cash_i,
            "market_value": stock_mv_i,
            "etf_market_value": round(etf_mv_i, 2),
            "etf_exposure": round(etf_mv_i / max(eq_i, 1.0), 4),
            "nav": round(s_val, 5),
            "excess_1000": round(s_val - b1_val, 5),
        })
        new_dd_curve.append({
            "date": orig_row["date"],
            "drawdown": round(float(dd_series.iloc[idx_i]), 5),
        })

    new_cfg = {**bt.config, "etf_parking_mode": cfg.mode}
    return BacktestResult(
        config=new_cfg,
        metrics=new_metrics,
        equity_curve=new_eq_curve,
        drawdown_curve=new_dd_curve,
        trades=bt.trades,
        rejected_orders=bt.rejected_orders,
        daily_nav=nav_series,
        regime_history=bt.regime_history,
    )


def build_live_etf_parking_snapshot(
    db: DuckDBClient,
    mode: EtfParkingMode = "global_safe_haven",
    fetch_live_premium: bool = True,
    provider=None,
) -> dict:
    """Build real-time explainable status of the 7 safe-haven ETFs, trend filters, QDII premium guard & target weights."""
    from app.data.akshare_provider import AKShareProvider

    cfg = EtfParkingConfig(mode=mode)
    latest_d = db.query_scalar("SELECT MAX(trade_date) FROM etf_daily_bars")
    if latest_d is None:
        return {
            "synced": False,
            "mode": mode,
            "mode_label": ETF_PARKING_MODE_LABELS.get(mode, mode),
            "as_of_date": "",
            "items": [],
            "target_weights": {},
            "note": "尚未同步独立 ETF 数据，请先点击「同步 ETF 数据」。",
        }

    end_ts = pd.Timestamp(latest_d)
    start_ts = end_ts - pd.Timedelta(days=180)
    dates_df = db.query_df(
        "SELECT DISTINCT trade_date FROM etf_daily_bars WHERE trade_date BETWEEN ? AND ? ORDER BY trade_date",
        [start_ts.date(), end_ts.date()],
    )
    eval_dates = pd.DatetimeIndex(pd.to_datetime(dates_df["trade_date"]))
    _, etf_close, raw_close = load_etf_price_matrices(db, eval_dates, codes=SAFE_HAVEN_ETF_CODES)

    ret1 = etf_close.pct_change(fill_method=None)
    ma20 = etf_close.rolling(20, min_periods=20).mean()
    ret20 = etf_close / etf_close.shift(20) - 1.0
    ret60 = etf_close / etf_close.shift(60) - 1.0
    vol20 = ret1.rolling(20, min_periods=15).std() * np.sqrt(252.0)

    # Full-history listed days count from DB
    cnt_df = db.query_df(
        "SELECT ts_code, COUNT(*) AS cnt, MIN(trade_date) AS first_d FROM etf_daily_bars GROUP BY ts_code"
    )
    listed_days = pd.Series(
        {str(r["ts_code"]): int(r["cnt"]) for _, r in cnt_df.iterrows()}
    )
    first_map = {str(r["ts_code"]): str(pd.to_datetime(r["first_d"]).date()) for _, r in cnt_df.iterrows()}

    premium_map: dict[str, dict] | None = None
    if fetch_live_premium:
        own_p = provider is None
        p = provider or AKShareProvider()
        try:
            premium_map = p.get_etf_premium_map(list(SAFE_HAVEN_ETF_CODES))
        except Exception:  # noqa: BLE001
            premium_map = None
        finally:
            if own_p and hasattr(p, "close"):
                p.close()

    last_dt = eval_dates[-1]
    weights, reasons = compute_etf_target_weights_for_row(
        mode=mode,
        c_prev=etf_close.loc[last_dt],
        ma20_prev=ma20.loc[last_dt],
        r20_prev=ret20.loc[last_dt],
        r60_prev=ret60.loc[last_dt],
        v20_prev=vol20.loc[last_dt],
        days_listed_prev=listed_days,
        cfg=cfg,
        premium_map=premium_map,
    )

    items = []
    for c in SAFE_HAVEN_ETF_CODES:
        meta = CORE_ETF_META_MAP.get(c, {})
        cp = etf_close.loc[last_dt, c] if c in etf_close.columns else np.nan
        rc = raw_close.loc[last_dt, c] if c in raw_close.columns else np.nan
        m20 = ma20.loc[last_dt, c] if c in ma20.columns else np.nan
        r20 = ret20.loc[last_dt, c] if c in ret20.columns else np.nan
        r60 = ret60.loc[last_dt, c] if c in ret60.columns else np.nan
        v20 = vol20.loc[last_dt, c] if c in vol20.columns else np.nan
        pinfo = (premium_map or {}).get(c, {})
        prem = pinfo.get("premium_pct")
        items.append({
            "ts_code": c,
            "name": str(meta.get("name", c)),
            "category": str(meta.get("category", "")),
            "is_t0": bool(meta.get("is_t0", True)),
            "is_cross_border": is_cross_border_etf(c),
            "close": round(float(pinfo["price"]), 3) if pinfo.get("price") else (round(float(rc), 3) if pd.notna(rc) else None),
            "above_ma20": bool(pd.notna(cp) and pd.notna(m20) and float(cp) > float(m20)),
            "ret_20d": round(float(r20), 4) if pd.notna(r20) else None,
            "ret_60d": round(float(r60), 4) if pd.notna(r60) else None,
            "vol_20d": round(float(v20), 4) if pd.notna(v20) else None,
            "premium_pct": prem,
            "premium_blocked": bool(is_cross_border_etf(c) and (prem is None or float(prem) > cfg.max_cross_border_premium_pct)),
            "nav_date": pinfo.get("nav_date", ""),
            "first_date": first_map.get(c, ""),
            "target_weight_in_idle": round(float(weights.get(c, 0.0)), 4),
            "reason": reasons.get(c, ""),
        })

    return {
        "synced": True,
        "mode": mode,
        "mode_label": ETF_PARKING_MODE_LABELS.get(mode, mode),
        "as_of_date": str(last_dt.date()),
        "rules": {
            "min_idle_trigger": cfg.min_idle_trigger,
            "cash_buffer_pct": cfg.cash_buffer_pct,
            "resize_deadband": cfg.resize_deadband,
            "rebalance_interval": cfg.rebalance_interval,
            "max_cross_border_premium_pct": cfg.max_cross_border_premium_pct,
        },
        "target_weights": {k: round(v, 4) for k, v in weights.items() if v > 0},
        "items": items,
    }
