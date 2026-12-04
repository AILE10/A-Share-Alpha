"""Explainable real-time stock recommendation engine with TreeSHAP Top-3 factor attribution,
technical resonance pattern tags, target weight, and stop-loss / take-profit levels."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from app.api.ws_manager import ws_manager
from app.broker.drawdown_fuse import SoftDrawdownBrakeConfig, compute_soft_dd_brake
from app.core.calendar import count_open_days_between, today_cn
from app.core.constants import (
    ALL_FACTOR_NAMES,
    DEFAULT_BLOCK_NEW_ENTRY_BULL_HOLD,
    DEFAULT_BUFFER_RANK,
    DEFAULT_BULL_MOM_H120_WEIGHT,
    DEFAULT_BULL_MOM_RET20_WEIGHT,
    DEFAULT_EQUITY_BUDGET_SCALE,
    DEFAULT_INV_VOL_BETA,
    DEFAULT_KEEP_VOL_PCT_PAD,
    DEFAULT_MAX_VOL_PCT,
    DEFAULT_MIN_MCAP_YI,
    DEFAULT_MIN_PRICE,
    DEFAULT_N_TRANCHES,
    DEFAULT_NON_BULL_BP250_WEIGHT,
    DEFAULT_NON_BULL_DL250_WEIGHT,
    DEFAULT_SCORE_ALPHA,
    DEFAULT_TARGET_HOLDINGS,
    DEFAULT_TRANCHE_STEP_DAYS,
    DEFAULT_WARN_EXPOSURE_MULT,
    FACTOR_META_MAP,
    get_factor_meta,
)
from app.core.logging import get_logger
from app.db.duckdb_client import DuckDBClient, get_duckdb
from app.db.models import PaperAccount, PaperNavDaily, PaperOrder, PaperPosition, SignalRecommendation, TrancheState
from app.db.sqlite_client import SQLiteDatabase, get_sqlite_db
from app.factors.service import FactorEngine, to_jsonable
from app.factors.v5_features import build_v5_features
from app.ml.lgbm_scorer import LGBMConfig, LGBMScorer, build_ml_dataset
from app.ml.model_registry import ModelRegistry
from app.ml.v5_ensemble import V5HeteroEnsembleModel
from app.strategy.dynamic_holding import (
    DynamicHoldingConfig,
    HeldPositionState,
    compute_dynamic_stop_price,
    select_dynamic_portfolio,
)
from app.strategy.optimizer import (
    PortfolioConfig,
    _project_constraints,
    select_portfolio_names,
    solve_portfolio_weights,
)
from app.strategy.regime import (
    apply_bull_momentum_overlay,
    apply_non_bull_lowpos_overlay,
    compute_bull_momentum_zscores,
    compute_l3_rescue_scores,
    compute_market_regime,
    compute_non_bull_lowpos_zscores,
    persist_market_regime,
)
from app.strategy.technical import compute_technical_signals

logger = get_logger(__name__)


@dataclass
class RecommendationBundle:
    trade_date: str
    regime: dict
    model_version_id: str
    recommendations: list[dict]
    top_candidates_codes: list[str]
    model_type: str = "v5_hetero"
    pending_tranche_commit: dict | None = None


class RecommendationEngine:
    """Produces explainable BUY / SELL / HOLD recommendations using active LightGBM + real prices."""

    def __init__(
        self,
        duckdb_client: DuckDBClient | None = None,
        sqlite_db: SQLiteDatabase | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        self.db = duckdb_client or get_duckdb()
        self.sqlite = sqlite_db or get_sqlite_db()
        self.registry = registry or ModelRegistry(self.sqlite)

    def _ensure_active_model(self, codes: list[str] | None = None):
        try:
            return self.registry.load_active_booster()
        except FileNotFoundError:
            logger.info("No active model in registry yet; training initial production V5-P10 Heterogeneous snapshot")
            self.registry.retrain_and_register(
                codes=codes,
                model_type="v5_hetero",
                notes="首次初始化训练快照 (V5-P11 M2: H2040 TopTail 2.5x · 10日严格隔离)",
                duckdb_client=self.db,
            )
            return self.registry.load_active_booster()

    def generate(
        self,
        account_id: str = "default_paper",
        codes: list[str] | None = None,
        live_quotes: pd.DataFrame | None = None,
        fetch_live_quotes_fn: Callable[[list[str]], pd.DataFrame | None] | None = None,
        portfolio_config: PortfolioConfig | None = None,
        dynamic_config: DynamicHoldingConfig | None = None,
        use_dynamic_holding: bool = True,
        hard_stop_pct: float = 0.08,
        atr_mult: float = 2.5,
        persist: bool = True,
        broadcast: bool = True,
        refresh_realtime_regime: bool | None = None,
        factor_run=None,
        commit_tranche: bool = False,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> RecommendationBundle:
        def _emit(stage: str, pct: float) -> None:
            if progress_cb is not None:
                progress_cb(stage, pct)

        _emit("正在加载当前激活生产选股模型...", 0.06)
        booster, model_meta = self._ensure_active_model(codes=codes)
        is_v5 = isinstance(booster, V5HeteroEnsembleModel) or str(model_meta.get("model_type", "")) == "v5_hetero"
        feats = model_meta.get("feature_list") or list(ALL_FACTOR_NAMES)

        if factor_run is not None:
            f_run = factor_run
        else:
            # Fast live inference path: load only trailing ~360 trading days (sufficient for all 250d
            # rolling factors, MA60 & 250d price/BP anchors -> ~70% less RAM & latency at 14:40!)
            live_start = None
            try:
                td_df = self.db.query_df(
                    "SELECT DISTINCT trade_date FROM daily_bars ORDER BY trade_date DESC LIMIT 360"
                )
                if not td_df.empty:
                    live_start = pd.to_datetime(td_df["trade_date"].iloc[-1]).date()
            except Exception:  # noqa: BLE001
                live_start = None
            _emit("正在加载近 360 个交易日全市场面板并计算正交因子...", 0.16)
            f_run = FactorEngine(self.db).build(codes=codes, start=live_start, compute_analysis=False)
        panel = f_run.panel
        v5_feat = build_v5_features(panel, f_run.universe.eligible, std_base=f_run.std) if is_v5 else None
        _emit(f"正在计算 {len(panel.codes)} 只真股技术面防追高共振与大盘择时...", 0.36)
        tech = compute_technical_signals(panel)
        regime_df = compute_market_regime(panel)
        if codes is None and not regime_df.empty:
            persist_market_regime(regime_df.tail(5), self.db)

        latest_dt = panel.dates[-1]
        latest_str = str(latest_dt.date())
        reg_row = regime_df.loc[latest_dt]
        regime_info = {
            "trade_date": latest_str,
            "regime": str(reg_row["regime"]),
            "target_exposure": round(float(reg_row["target_exposure"]), 4),
            "style_mode": str(reg_row["style_mode"]) if ("style_mode" in reg_row.index and pd.notna(reg_row["style_mode"])) else "ALL_CAP",
            "min_mcap_quantile": float(reg_row["min_mcap_quantile"]) if ("min_mcap_quantile" in reg_row.index and pd.notna(reg_row["min_mcap_quantile"])) else 0.0,
            "csi1000_close": round(float(reg_row["csi1000_close"]), 2),
            "csi1000_ma20": round(float(reg_row["csi1000_ma20"]), 2) if pd.notna(reg_row["csi1000_ma20"]) else None,
            "csi1000_ma60": round(float(reg_row["csi1000_ma60"]), 2) if pd.notna(reg_row["csi1000_ma60"]) else None,
            "csi300_close": round(float(reg_row["csi300_close"]), 2) if ("csi300_close" in reg_row.index and pd.notna(reg_row["csi300_close"])) else None,
            "breadth_above_ma20": round(float(reg_row["breadth_above_ma20"]), 4),
            "is_realtime": False,
        }
        # During live 14:40 rebalance / live signal refresh, align target exposure with real-time intraday regime
        use_live_regime = (
            bool(refresh_realtime_regime)
            if refresh_realtime_regime is not None
            else ((live_quotes is not None) or (fetch_live_quotes_fn is not None))
        )
        if use_live_regime:
            try:
                from app.strategy.realtime_regime import get_realtime_regime_service

                _emit("正在同步全市场实时大盘状态与宽度 (含沪深300二八分化)...", 0.48)
                rt_svc = get_realtime_regime_service()
                rt_snap = rt_svc.get_cached(max_age_seconds=90.0) or rt_svc.refresh(db=self.db, broadcast=True)
                if rt_snap and rt_snap.get("trade_date", "") >= latest_str:
                    regime_info = {
                        **regime_info,
                        "trade_date": rt_snap["trade_date"],
                        "quote_time": rt_snap.get("quote_time", ""),
                        "updated_at": rt_snap.get("updated_at", rt_snap["trade_date"]),
                        "is_realtime": bool(rt_snap.get("is_realtime", True)),
                        "regime": str(rt_snap["regime"]),
                        "target_exposure": round(float(rt_snap["target_exposure"]), 4),
                        "style_mode": str(rt_snap.get("style_mode", "ALL_CAP")),
                        "min_mcap_quantile": float(rt_snap.get("min_mcap_quantile", 0.0)),
                        "csi1000_close": rt_snap["csi1000_close"],
                        "csi1000_pct_chg": rt_snap.get("csi1000_pct_chg"),
                        "csi1000_ma20": rt_snap["csi1000_ma20"],
                        "csi1000_ma60": rt_snap["csi1000_ma60"],
                        "csi300_close": rt_snap.get("csi300_close"),
                        "csi300_pct_chg": rt_snap.get("csi300_pct_chg"),
                        "breadth_above_ma20": rt_snap["breadth_above_ma20"],
                    }
            except Exception as exc:  # noqa: BLE001
                logger.warning("Live realtime regime overlay skipped; falling back to EOD regime: %s", exc)

        # Score latest cross-section + exact per-stock additive SHAP contributions
        _emit("正在执行多周期异构模型截面推理与精确可加 SHAP 归因..." if is_v5 else "正在执行 6-Seed LightGBM 截面推理与 TreeSHAP 归因...", 0.60)
        feat_source = v5_feat.features_42 if (is_v5 and v5_feat is not None) else f_run.std
        latest_df = build_ml_dataset(
            feat_source,
            f_run.universe.eligible,
            fwd_excess=None,
            feature_names=feats,
            dates_filter=pd.DatetimeIndex([latest_dt]),
        )
        if latest_df.empty:
            raise ValueError(f"No eligible stocks with standardized factors on {latest_str}")

        if is_v5 and isinstance(booster, V5HeteroEnsembleModel):
            scores_arr, shap_df = booster.predict_df_with_shap(latest_df)
            scorer = None
        else:
            scorer = LGBMScorer(LGBMConfig(mode=model_meta.get("model_type", "lambdarank"), feature_names=feats))
            scores_arr, shap_df = scorer.predict_with_shap(latest_df, booster)
        latest_df = latest_df.copy()
        latest_df["score"] = scores_arr

        score_series = pd.Series(scores_arr, index=latest_df["ts_code"].to_numpy())
        shap_by_code = shap_df.copy()
        shap_by_code.index = latest_df["ts_code"].to_numpy()
        live_regime_label = str(regime_info["regime"])
        live_style_mode = str(regime_info.get("style_mode", "ALL_CAP"))
        if is_v5 and v5_feat is not None:
            # V5-P10: Route to L3_DivQualTrend exclusively on LARGE_CAP_RESCUE days & emit exact L3 attributions!
            if live_style_mode == "LARGE_CAP_RESCUE":
                l3_row = compute_l3_rescue_scores(v5_feat.raw_style_z, pd.DatetimeIndex([latest_dt]), score_series.index).loc[latest_dt]
                score_series = l3_row.reindex(score_series.index).fillna(0.0)
                latest_df["score"] = score_series.to_numpy()
                l3_cols = ["raw_z_div_yield", "raw_z_qv", "raw_z_sharpe60", "raw_z_high250"]
                l3_attr = pd.DataFrame(0.0, index=score_series.index, columns=l3_cols)
                for col in l3_cols:
                    if col in v5_feat.raw_style_z and latest_dt in v5_feat.raw_style_z[col].index:
                        l3_attr[col] = 0.25 * v5_feat.raw_style_z[col].loc[latest_dt].reindex(score_series.index).fillna(0.0)
                shap_by_code = l3_attr
            z_h120_df = z_r20_df = z_dl250_df = z_bp250_df = None
        else:
            z_h120_df, z_r20_df = compute_bull_momentum_zscores(panel, f_run.universe.eligible)
            z_dl250_df, z_bp250_df = compute_non_bull_lowpos_zscores(panel, f_run.universe.eligible)
            if live_regime_label == "OFFENSIVE":
                score_series = apply_bull_momentum_overlay(
                    scores=score_series,
                    regime=live_regime_label,
                    z_h120_row=z_h120_df.loc[latest_dt],
                    z_r20_row=z_r20_df.loc[latest_dt],
                    w_h120=DEFAULT_BULL_MOM_H120_WEIGHT,
                    w_r20=DEFAULT_BULL_MOM_RET20_WEIGHT,
                )
                latest_df["score"] = score_series.to_numpy()
            else:
                score_series = apply_non_bull_lowpos_overlay(
                    scores=score_series,
                    regime=live_regime_label,
                    z_dl250_row=z_dl250_df.loc[latest_dt],
                    z_bp250_row=z_bp250_df.loc[latest_dt],
                    w_dl250=DEFAULT_NON_BULL_DL250_WEIGHT,
                    w_bp250=DEFAULT_NON_BULL_BP250_WEIGHT,
                )
                latest_df["score"] = score_series.to_numpy()

        # Current holdings, account equity, strictly prior EOD NAV curve & live drawdown fuse state
        today_d = today_cn()
        with self.sqlite.session_scope() as session:
            acct_row = session.get(PaperAccount, account_id)
            acct_cash = float(acct_row.cash) if acct_row is not None else 0.0
            acct_equity = float(acct_row.total_equity) if acct_row is not None else 0.0
            acct_fuse = str(acct_row.fuse_status) if acct_row is not None else "NORMAL"
            fuse_reset_s = str(acct_row.fuse_reset_date or "") if acct_row is not None else ""
            pos_rows = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
            # Strictly exclude today's intraday PaperNavDaily row so today is NEVER double-counted in MA10/peak!
            nav_q = session.query(PaperNavDaily.total_equity).filter(
                PaperNavDaily.account_id == account_id,
                PaperNavDaily.trade_date < today_d,
            )
            if fuse_reset_s:
                nav_q = nav_q.filter(PaperNavDaily.trade_date >= pd.to_datetime(fuse_reset_s).date())
            nav_hist_equities = [float(r[0]) for r in nav_q.order_by(PaperNavDaily.trade_date.asc()).all() if r[0] and r[0] > 0]
        from app.core.constants import is_etf_code

        # Exclude safe-haven ETF parking positions from A-share stock ranking/tranches while retaining their value in total equity!
        etf_held_map = {p.ts_code: p for p in pos_rows if p.total_shares > 0 and is_etf_code(p.ts_code)}
        held_map = {p.ts_code: p for p in pos_rows if p.total_shares > 0 and not is_etf_code(p.ts_code)}
        held_set = set(held_map.keys())

        # Pre-filter candidates by static/regime eligibility (especially LARGE_CAP_RESCUE top-25% mcap!)
        # BEFORE slicing Top-100 for live L1 quote fetch, so rescue picks NEVER miss live quotes!
        elig_pre = f_run.universe.eligible.loc[latest_dt].copy()
        close_pre = panel.close.loc[latest_dt].reindex(elig_pre.index).astype(float).fillna(0.0)
        is_held_pre = pd.Series(elig_pre.index.isin(held_set), index=elig_pre.index)
        if DEFAULT_MIN_PRICE > 0.0:
            elig_pre = elig_pre & ((close_pre >= DEFAULT_MIN_PRICE) | is_held_pre)
        if DEFAULT_MIN_MCAP_YI > 0.0 and latest_dt in panel.total_mv.index:
            mcap_yi_pre = (panel.total_mv.loc[latest_dt].reindex(elig_pre.index) / 1e8).fillna(0.0)
            elig_pre = elig_pre & ((mcap_yi_pre >= DEFAULT_MIN_MCAP_YI) | is_held_pre)
        min_mcap_q_pre = float(regime_info.get("min_mcap_quantile") or 0.0)
        if min_mcap_q_pre > 0.0 and latest_dt in f_run.universe.mcap_pct_rank.index:
            mcap_ok_pre = f_run.universe.mcap_pct_rank.loc[latest_dt].reindex(elig_pre.index) >= min_mcap_q_pre
            elig_pre = elig_pre & mcap_ok_pre.fillna(False)

        # Single-pass live quote fetch for holdings + filtered Top-100 scored candidates
        elig_scored = score_series[elig_pre.reindex(score_series.index).fillna(False)]
        top_candidates = list(elig_scored.sort_values(ascending=False).index[:100])
        if len(top_candidates) < 20:
            top_candidates = list(score_series.sort_values(ascending=False).index[:100])
        if live_quotes is None and fetch_live_quotes_fn is not None:
            watch_codes = list(dict.fromkeys([*held_set, *etf_held_map.keys(), *top_candidates]))[:100]
            _emit(f"正在拉取持仓与 Top-{len(watch_codes)} 候选股盘中实时 L1 行情快照...", 0.72)
            try:
                live_quotes = fetch_live_quotes_fn(watch_codes)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Single-pass live quote fetch failed, falling back to DuckDB EOD close: %s", exc)
                live_quotes = None
        _emit(
            "正在执行 V5 4批错峰轮动、高波过滤与 Score×逆波加权..."
            if is_v5
            else "正在执行动态持有过滤、风控仓位校验与风险平价优化...",
            0.84,
        )

        # Optional live quote price overlay (real Top-100 snapshot!)
        quote_map: dict[str, dict] = {}
        if live_quotes is not None and not live_quotes.empty:
            for _, r in live_quotes.iterrows():
                quote_map[str(r["ts_code"])] = r.to_dict()

        def _ref_price(code: str) -> float:
            q = quote_map.get(code)
            if q and pd.notna(q.get("last_price")) and float(q["last_price"]) > 0:
                return float(q["last_price"])
            if code in panel.close.columns and pd.notna(panel.close.loc[latest_dt, code]):
                return float(panel.close.loc[latest_dt, code])
            return held_map[code].current_price if code in held_map else 0.0

        # Compute fresh post-MTM live equity ONCE (stocks + safe-haven ETFs + cash) and append to strictly historical nav_hist_equities
        etf_live_mv = sum(
            pos.total_shares * (float(quote_map[c]["last_price"]) if (c in quote_map and pd.notna(quote_map[c].get("last_price")) and float(quote_map[c]["last_price"]) > 0) else float(pos.current_price or pos.avg_cost or 0.0))
            for c, pos in etf_held_map.items()
        )
        live_acct_equity = (
            acct_cash + etf_live_mv + sum(pos.total_shares * _ref_price(c) for c, pos in held_map.items())
            if (held_map or etf_held_map)
            else acct_equity
        )
        if live_acct_equity > 0:
            acct_equity = live_acct_equity
            nav_hist_equities.append(live_acct_equity)

        dyn_cfg = dynamic_config or DynamicHoldingConfig()
        stopped_out: set[str] = set()
        stop_reasons: dict[str, str] = {}
        for code, pos in held_map.items():
            px = _ref_price(code)
            atr = float(tech.atr_14_raw.loc[latest_dt, code]) if (code in tech.atr_14_raw.columns and pd.notna(tech.atr_14_raw.loc[latest_dt, code])) else 0.0
            hi_since = max(pos.highest_price_since_entry, px)
            if use_dynamic_holding:
                hard_stop, atr_stop, trail_label = compute_dynamic_stop_price(
                    avg_cost=pos.avg_cost,
                    highest_price=hi_since,
                    atr_raw=atr,
                    hard_stop_pct=hard_stop_pct,
                    atr_stop_mult=atr_mult,
                    dyn_cfg=dyn_cfg,
                )
            else:
                hard_stop = pos.avg_cost * (1.0 - hard_stop_pct)
                atr_stop = hi_since - atr_mult * atr if atr > 0 else 0.0
                trail_label = f"ATR移动止损({atr_mult}xATR)"
            if px > 0 and px <= hard_stop:
                stopped_out.add(code)
                stop_reasons[code] = f"触发个股硬止损(-{hard_stop_pct:.0%})"
            elif px > 0 and atr_stop > 0 and px <= atr_stop:
                stopped_out.add(code)
                stop_reasons[code] = f"触发{trail_label}"

        base_cfg = portfolio_config or PortfolioConfig(buffer_rank=dyn_cfg.buffer_rank if use_dynamic_holding else 25)
        target_exp = float(regime_info["target_exposure"])
        eff_max_single = float(base_cfg.max_single_weight)

        # Champion V5-P10+ Soft Drawdown Brake (100% parity with AShareBacktestEngine._run_tranche!)
        soft_dd_step = compute_soft_dd_brake(nav_hist_equities, SoftDrawdownBrakeConfig()) if is_v5 else None
        if soft_dd_step is not None:
            regime_info["soft_dd_status"] = soft_dd_step.status
            regime_info["soft_dd_mult"] = soft_dd_step.exposure_mult

        # Align recommended exposure & single-stock cap with RiskMiddleware fuse + Soft Drawdown Brake
        if acct_fuse == "HALTED":
            target_exp = 0.0
        else:
            eff_mult = 1.0
            if soft_dd_step is not None and soft_dd_step.exposure_mult < 1.0:
                eff_mult = min(eff_mult, float(soft_dd_step.exposure_mult))
            if acct_fuse == "WARNING":
                # When V5 Soft Brake is already governing MA10 fast recovery (rec_floor=0.80),
                # avoid legacy WARNING (0.70) crushing recovery below soft brake's intended level.
                if soft_dd_step is None or soft_dd_step.status != "BRAKE_RECOVERING":
                    eff_mult = min(eff_mult, float(DEFAULT_WARN_EXPOSURE_MULT))
                eff_max_single = round(eff_max_single * DEFAULT_WARN_EXPOSURE_MULT, 4)
            target_exp = round(float(np.clip(target_exp * eff_mult, 0.0, 0.98)), 4)
        regime_info["target_exposure"] = target_exp

        regime_label = str(regime_info["regime"])
        eff_holdings = base_cfg.target_holdings
        eligible_for_sel = f_run.universe.eligible.loc[latest_dt].copy()
        # Vectorized price series (avoids 8,000+ scalar .loc lookups)
        close_row = panel.close.loc[latest_dt].reindex(eligible_for_sel.index).astype(float)
        if quote_map:
            live_px_s = pd.Series(
                {c: float(q["last_price"]) for c, q in quote_map.items() if pd.notna(q.get("last_price")) and float(q["last_price"]) > 0}
            )
            raw_px_s = live_px_s.reindex(eligible_for_sel.index).combine_first(close_row).fillna(0.0)
        else:
            raw_px_s = close_row.fillna(0.0)
        is_held_s = pd.Series(eligible_for_sel.index.isin(held_set), index=eligible_for_sel.index)

        if DEFAULT_MIN_PRICE > 0.0:
            eligible_for_sel = eligible_for_sel & ((raw_px_s >= DEFAULT_MIN_PRICE) | is_held_s)
        if DEFAULT_MIN_MCAP_YI > 0.0 and latest_dt in panel.total_mv.index:
            mcap_yi_s = (panel.total_mv.loc[latest_dt].reindex(eligible_for_sel.index) / 1e8).fillna(0.0)
            eligible_for_sel = eligible_for_sel & ((mcap_yi_s >= DEFAULT_MIN_MCAP_YI) | is_held_s)
        min_mcap_q = float(regime_info.get("min_mcap_quantile") or 0.0)
        if min_mcap_q > 0.0 and latest_dt in f_run.universe.mcap_pct_rank.index:
            mcap_ok = f_run.universe.mcap_pct_rank.loc[latest_dt].reindex(eligible_for_sel.index) >= min_mcap_q
            eligible_for_sel = eligible_for_sel & mcap_ok.fillna(False)
        if acct_equity > 0 and target_exp > 1e-5:
            target_budget = acct_equity * target_exp
            min_slots_for_cap = max(1, int(np.ceil(target_exp / max(eff_max_single, 1e-6))))
            if target_budget < base_cfg.target_holdings * 10_000.0:
                eff_holdings = max(
                    min_slots_for_cap,
                    min(base_cfg.target_holdings, max(2, int(round(target_budget / 10_000.0)))),
                )
            if held_set and len(held_set) <= base_cfg.target_holdings:
                eff_holdings = max(eff_holdings, len(held_set))
            # For V5 4-tranche accounts, a brand-new stock enters via 1 of 4 tranches (~1/4 of a full slot)
            tranche_div = float(DEFAULT_N_TRANCHES) if (is_v5 and len(held_set) > 0) else 1.0
            slot_budget = min(acct_equity * eff_max_single, (target_budget / max(eff_holdings, 1)) / tranche_div * 1.15)
            max_lot_px = slot_budget / 100.0
            if max_lot_px > 0:
                affordable = (raw_px_s > 0) & (raw_px_s <= max_lot_px)
                filtered = eligible_for_sel & (affordable | is_held_s)
                if int(filtered.sum()) >= eff_holdings:
                    eligible_for_sel = filtered

        p_cfg = PortfolioConfig(
            top_candidates=base_cfg.top_candidates,
            target_holdings=eff_holdings,
            buffer_rank=base_cfg.buffer_rank,
            max_single_weight=eff_max_single,
            max_industry_weight=base_cfg.max_industry_weight,
            weight_method=base_cfg.weight_method,
            cov_window=base_cfg.cov_window,
        )
        industries = panel.industry_of()
        names = panel.name_of()

        hold_reasons: dict[str, str] = {}
        sell_reasons: dict[str, str] = {}
        buy_reasons: dict[str, str] = {}
        signal_date_str = str(regime_info.get("trade_date") or latest_str)

        if is_v5 and v5_feat is not None:
            # Champion V5-P10 Aggressive: 4-Tranche 20d Netted Rotation + CasinoFilter (vol<=75%) + Score x InvVol
            v20_ann_row = v5_feat.vol20_ann.loc[latest_dt]
            v20_pct_row = v5_feat.vol20_pct.loc[latest_dt]
            elig_scores = score_series[eligible_for_sel.reindex(score_series.index).fillna(False)].dropna()
            ordered_codes = elig_scores.sort_values(ascending=False).index.tolist()
            rank_map = {c: i + 1 for i, c in enumerate(ordered_codes)}
            s_mu = float(elig_scores.mean()) if len(elig_scores) else 0.0
            s_sd = float(elig_scores.std()) if len(elig_scores) > 1 else 1.0
            s_sd = s_sd if (np.isfinite(s_sd) and s_sd > 1e-9) else 1.0

            n_tranches = DEFAULT_N_TRANCHES
            step_days = DEFAULT_TRANCHE_STEP_DAYS
            h_per_t = eff_holdings
            buf_rk = DEFAULT_BUFFER_RANK
            max_v_pct = DEFAULT_MAX_VOL_PCT
            keep_v_cap = min(1.0, max_v_pct + DEFAULT_KEEP_VOL_PCT_PAD)
            max_names_per_ind = max(2, int(np.ceil(p_cfg.max_industry_weight / max(p_cfg.max_single_weight, 1e-6))) + 1)

            def _select_tranche_v5(cur_codes: set[str]) -> dict[str, float]:
                sel_t: list[str] = []
                icnt: dict[str, int] = {}
                kept = sorted([c for c in cur_codes if rank_map.get(c, 9999) <= buf_rk], key=lambda c: rank_map[c])
                for c in kept:
                    if len(sel_t) >= h_per_t:
                        break
                    vp = float(v20_pct_row.get(c, np.nan)) if c in v20_pct_row.index else np.nan
                    if np.isfinite(vp) and vp > keep_v_cap:
                        continue
                    ind = str(industries.get(c, "未分类"))
                    if icnt.get(ind, 0) < max_names_per_ind:
                        sel_t.append(c); icnt[ind] = icnt.get(ind, 0) + 1
                cand_lim = max(40, h_per_t * 4)
                for c in ordered_codes[:cand_lim]:
                    if len(sel_t) >= h_per_t:
                        break
                    if c in sel_t or not bool(tech.passed.loc[latest_dt].get(c, False)):
                        continue
                    # Live intraday anti-chase guard: block brand-new entry at 14:40 if stock already surged >7% today
                    q_live = quote_map.get(c)
                    if q_live:
                        lp = float(q_live.get("last_price") or 0.0)
                        pc_l = float(q_live.get("pre_close") or 0.0)
                        if lp > 0 and pc_l > 0 and (lp / pc_l - 1.0) > 0.07:
                            continue
                    vp = float(v20_pct_row.get(c, np.nan)) if c in v20_pct_row.index else np.nan
                    if np.isfinite(vp) and vp > max_v_pct:
                        continue
                    ind = str(industries.get(c, "未分类"))
                    if icnt.get(ind, 0) < max_names_per_ind:
                        sel_t.append(c); icnt[ind] = icnt.get(ind, 0) + 1
                if not sel_t:
                    return {}
                z_vals = np.array([np.clip((float(elig_scores.get(c, 0.0)) - s_mu) / s_sd, -2.5, 3.5) for c in sel_t], dtype=float)
                z_rel = z_vals - float(np.mean(z_vals))
                v_vals = np.array(
                    [
                        float(v20_ann_row.get(c, 0.35))
                        if (c in v20_ann_row.index and np.isfinite(v20_ann_row.get(c, np.nan)) and float(v20_ann_row.get(c, 0.0)) > 0.05)
                        else 0.35
                        for c in sel_t
                    ],
                    dtype=float,
                )
                raw_w = np.exp(DEFAULT_SCORE_ALPHA * z_rel) / np.power(v_vals, DEFAULT_INV_VOL_BETA)
                w_sum = float(np.sum(raw_w))
                if w_sum <= 1e-12:
                    raw_w = np.ones(len(sel_t), dtype=float)
                    w_sum = float(len(sel_t))
                return {c: float(w / w_sum) for c, w in zip(sel_t, raw_w)}

            # Load persistent 4-tranche state for this account
            with self.sqlite.session_scope() as session:
                ts_row = session.get(TrancheState, account_id)
                if ts_row is not None and ts_row.tranches_json:
                    tranches: list[dict[str, float]] = json.loads(ts_row.tranches_json)
                    t_counter = int(ts_row.tranche_counter or 0)
                    last_rot = str(ts_row.last_rotate_date or "")
                    prev_target_exp = float(ts_row.last_target_exp) if ts_row.last_target_exp is not None else -1.0
                else:
                    tranches = []
                    t_counter = 0
                    last_rot = ""
                    prev_target_exp = -1.0

            rotated_now = False
            pending_tranche_commit: dict | None = None
            if len(tranches) != n_tranches or not any(tranches) or not held_set:
                init_w = _select_tranche_v5(set())
                tranches = [dict(init_w) for _ in range(n_tranches)]
                t_counter = 1
                rotated_now = True
            elif last_rot != signal_date_str:
                days_since = step_days
                if last_rot:
                    try:
                        d_last = pd.to_datetime(last_rot).date()
                        d_now = pd.to_datetime(signal_date_str).date()
                        days_since = count_open_days_between(self.db, d_last, d_now)
                    except Exception:  # noqa: BLE001
                        days_since = step_days
                if days_since >= step_days:
                    slot = t_counter % n_tranches
                    tranches[slot] = _select_tranche_v5(set(tranches[slot].keys()))
                    t_counter += 1
                    rotated_now = True

            # Aggregate across active tranches, scale by target_exp * equity_budget_scale & project onto 12%/25% caps
            eff_exp = min(0.98, target_exp * DEFAULT_EQUITY_BUDGET_SCALE)
            regime_info["target_exposure"] = round(float(eff_exp), 4)
            cur_exp_live = (
                sum(pos.total_shares * _ref_price(c) for c, pos in held_map.items()) / max(acct_equity, 1.0)
                if (held_map and acct_equity > 0)
                else 0.0
            )
            exp_changed = (prev_target_exp >= 0.0) and (abs(eff_exp - prev_target_exp) > 0.05)
            need_delever = cur_exp_live > eff_exp + 0.05
            need_relever = (eff_exp > cur_exp_live + 0.08) and bool(held_set)
            should_rebalance = bool(
                rotated_now or exp_changed or need_delever or need_relever or acct_fuse == "HALTED" or (not held_set)
            )
            regime_info["is_tranche_day"] = bool(rotated_now)
            regime_info["exp_changed"] = bool(exp_changed)
            regime_info["pre_sell_exposure"] = round(float(cur_exp_live), 4)
            regime_info["should_rebalance"] = should_rebalance

            if (rotated_now or exp_changed) and eff_exp > 1e-6:
                pending_tranche_commit = {
                    "n_tranches": n_tranches,
                    "step_days": step_days,
                    "tranche_counter": t_counter,
                    "tranches": tranches,
                    "last_rotate_date": signal_date_str if rotated_now else last_rot,
                    "last_target_exp": float(eff_exp),
                }
                if persist and commit_tranche:
                    self.commit_tranche_state(account_id, pending_tranche_commit)
            agg: dict[str, float] = {}
            active_k = sum(1 for tr in tranches if tr)
            if active_k > 0 and eff_exp > 1e-6:
                for tr in tranches:
                    for c, w in tr.items():
                        agg[c] = agg.get(c, 0.0) + w / active_k
            if agg and eff_exp > 1e-6:
                c_list = sorted(agg.keys())
                raw_w = np.array([agg[c] for c in c_list], dtype=float)
                ind_list = [str(industries.get(c, "未分类")) for c in c_list]
                proj_w = _project_constraints(raw_w, ind_list, eff_exp, p_cfg.max_single_weight, p_cfg.max_industry_weight)
                target_weights = {c: round(float(w), 6) for c, w in zip(c_list, proj_w) if w > 1e-4}
            else:
                target_weights = {}

            selected = sorted(target_weights.keys(), key=lambda c: (-target_weights[c], rank_map.get(c, 9999)))
            mode_tag = "L3红利质量趋势大盘救生艇" if live_style_mode == "LARGE_CAP_RESCUE" else "V5-P11(M2) H2040 TopTail·4批错峰"
            for c in selected:
                rk = rank_map.get(c, 0)
                vp_val = float(v20_pct_row.get(c, np.nan)) if c in v20_pct_row.index else np.nan
                vp_txt = f"，低波分位 {vp_val:.0%}" if np.isfinite(vp_val) else ""
                if c in held_set:
                    hold_reasons[c] = f"{mode_tag} 续持（排名 #{rk}{vp_txt}，Score×逆波权重 {target_weights[c]:.1%}）"
                else:
                    buy_reasons[c] = f"{mode_tag} 买入（排名 #{rk}{vp_txt}，通过高波赌场过滤与防追高共振）"
            for c in held_set:
                if c not in target_weights:
                    sell_reasons[c] = f"{mode_tag} 4批错峰到期调出（当前排名 #{rank_map.get(c, 999)}）"
            stopped_out = set()
        elif use_dynamic_holding:
            # Compute live trading-day holding duration & consecutive weak-rank streak for existing holdings
            today_d = today_cn()
            held_states: dict[str, HeldPositionState] = {}
            streak_by_code: dict[str, int] = {c: 0 for c in held_map}
            if held_map:
                trail_dates = panel.dates[-max(1, dyn_cfg.exit_confirm_days):]
                trail_df = build_ml_dataset(
                    f_run.std, f_run.universe.eligible, fwd_excess=None, feature_names=feats, dates_filter=trail_dates
                )
                if not trail_df.empty:
                    trail_df = trail_df.copy()
                    trail_df["score"] = scorer.predict(trail_df, booster)
                    for td, grp in trail_df.groupby("trade_date", sort=True):
                        ts_td = pd.Timestamp(td)
                        td_scores = pd.Series(grp["score"].to_numpy(dtype=float), index=grp["ts_code"].to_numpy())
                        td_reg = str(regime_df.loc[ts_td, "regime"]) if ts_td in regime_df.index else "NEUTRAL"
                        if td_reg == "OFFENSIVE" and ts_td in z_h120_df.index:
                            td_scores = apply_bull_momentum_overlay(
                                scores=td_scores,
                                regime=td_reg,
                                z_h120_row=z_h120_df.loc[ts_td],
                                z_r20_row=z_r20_df.loc[ts_td],
                                w_h120=DEFAULT_BULL_MOM_H120_WEIGHT,
                                w_r20=DEFAULT_BULL_MOM_RET20_WEIGHT,
                            )
                        elif td_reg != "OFFENSIVE" and ts_td in z_dl250_df.index:
                            td_scores = apply_non_bull_lowpos_overlay(
                                scores=td_scores,
                                regime=td_reg,
                                z_dl250_row=z_dl250_df.loc[ts_td],
                                z_bp250_row=z_bp250_df.loc[ts_td],
                                w_dl250=DEFAULT_NON_BULL_DL250_WEIGHT,
                                w_bp250=DEFAULT_NON_BULL_BP250_WEIGHT,
                            )
                        ordered_codes = td_scores.sort_values(ascending=False).index.tolist()
                        rm = {c: i + 1 for i, c in enumerate(ordered_codes)}
                        for c in held_map:
                            if rm.get(c, 9999) > dyn_cfg.buffer_rank:
                                streak_by_code[c] += 1
                            else:
                                streak_by_code[c] = 0

                for code, pos in held_map.items():
                    h_days = 0
                    if pos.entry_date:
                        try:
                            ed = pd.to_datetime(pos.entry_date).date()
                            cnt_d = self.db.query_scalar(
                                "SELECT COUNT(*) FROM trade_calendar WHERE is_open AND trade_date > ? AND trade_date <= ?",
                                [ed, today_d],
                            )
                            h_days = int(cnt_d or 0)
                        except Exception:  # noqa: BLE001
                            h_days = 0
                    px = _ref_price(code)
                    abv = bool(tech.above_ma20.loc[latest_dt, code]) if code in tech.above_ma20.columns else True
                    div = bool(tech.macd_top_div.loc[latest_dt, code]) if code in tech.macd_top_div.columns else False
                    held_states[code] = HeldPositionState(
                        ts_code=code,
                        hold_days=h_days,
                        avg_cost=pos.avg_cost,
                        current_price=px,
                        highest_price=max(pos.highest_price_since_entry, px),
                        above_ma20=abv,
                        macd_top_div=div,
                        weak_rank_streak=streak_by_code.get(code, 0),
                    )

            # Live post-stop cooldown & Champion V3 (E9) NEUTRAL 75% bull-hold rollover protection
            # (keep holding existing winners without chasing brand-new entries when bull momentum cools)
            style_mode_live = str(regime_info.get("style_mode", "ALL_CAP"))
            in_bull_hold_rollover = (
                DEFAULT_BLOCK_NEW_ENTRY_BULL_HOLD
                and regime_label == "NEUTRAL"
                and style_mode_live != "LARGE_CAP_RESCUE"
                and abs(target_exp - 0.75) < 0.02
            )
            allow_new_entries = not in_bull_hold_rollover
            if allow_new_entries and regime_label != "OFFENSIVE" and dyn_cfg.stop_cooldown_days > 0:
                with self.sqlite.session_scope() as session:
                    recent_stop = (
                        session.query(PaperOrder)
                        .filter(
                            PaperOrder.account_id == account_id,
                            PaperOrder.side == "SELL",
                            PaperOrder.status == "FILLED",
                            PaperOrder.reason_summary.contains("止损"),
                        )
                        .order_by(PaperOrder.created_at.desc())
                        .first()
                    )
                if recent_stop is not None and recent_stop.created_at is not None:
                    stop_d = recent_stop.created_at.date()
                    days_since_stop = int(
                        self.db.query_scalar(
                            "SELECT COUNT(*) FROM trade_calendar WHERE is_open AND trade_date > ? AND trade_date <= ?",
                            [stop_d, today_d],
                        )
                        or 0
                    )
                    if days_since_stop < dyn_cfg.stop_cooldown_days:
                        allow_new_entries = False

            dyn_res = select_dynamic_portfolio(
                scores=score_series,
                tech_passed=tech.passed.loc[latest_dt],
                eligible=eligible_for_sel,
                held_states=held_states,
                stopped_out=stopped_out,
                port_cfg=p_cfg,
                dyn_cfg=dyn_cfg,
                industries=industries,
                regime=regime_label,
                target_exposure=target_exp,
                allow_new_entries=allow_new_entries,
            )
            selected = dyn_res.selected
            rank_map = dyn_res.rank_map
            hold_reasons = dyn_res.hold_reasons
            sell_reasons = dyn_res.sell_reasons
            buy_reasons = dyn_res.buy_reasons
        else:
            selected, rank_map = select_portfolio_names(
                scores=score_series,
                tech_passed=tech.passed.loc[latest_dt],
                eligible=eligible_for_sel,
                current_holdings=held_set,
                stopped_out=stopped_out,
                config=p_cfg,
                industries=industries,
            )

        if not (is_v5 and v5_feat is not None):
            target_weights = solve_portfolio_weights(
                selected=selected,
                returns_window=panel.returns,
                industries=industries,
                target_exposure=target_exp,
                config=p_cfg,
            )

        def _top3_factors(code: str) -> list[dict]:
            if code not in shap_by_code.index:
                return []
            s_row = shap_by_code.loc[code]
            ordered = s_row.reindex(s_row.abs().sort_values(ascending=False).index)
            items = []
            raw_pool = {**f_run.factors.raw, **(v5_feat.raw_extra if v5_feat is not None else {})}
            std_pool = (
                {**v5_feat.features_42, **v5_feat.raw_style_z}
                if (is_v5 and v5_feat is not None)
                else f_run.std
            )
            for fname in ordered.index[:3]:
                meta = get_factor_meta(str(fname))
                raw_v = (
                    float(raw_pool[fname].loc[latest_dt, code])
                    if fname in raw_pool and code in raw_pool[fname].columns and pd.notna(raw_pool[fname].loc[latest_dt, code])
                    else None
                )
                std_v = (
                    float(std_pool[fname].loc[latest_dt, code])
                    if fname in std_pool and code in std_pool[fname].columns and pd.notna(std_pool[fname].loc[latest_dt, code])
                    else None
                )
                items.append({
                    "name": fname,
                    "label": str(meta.get("label", fname)),
                    "dimension": str(meta.get("dimension", "")),
                    "raw_value": round(raw_v, 4) if raw_v is not None else None,
                    "std_value": round(std_v, 4) if std_v is not None else None,
                    "shap": round(float(s_row[fname]), 5),
                })
            return items

        recommendations: list[dict] = []

        # 1) BUY & HOLD targets (if target_exposure == 0 on extreme crash/HALTED day, surface Top-5
        #    non-held watch candidates with 0% weight so held positions only emit SELL, never duplicate HOLD+SELL)
        display_codes = (
            selected
            if selected
            else [c for c in score_series.sort_values(ascending=False).index if c not in held_set][:5]
        )
        for code in display_codes:
            tw = target_weights.get(code, 0.0)
            if tw <= 1e-5 and target_exp > 1e-5:
                continue
            px = _ref_price(code)
            atr = (
                float(tech.atr_14_raw.loc[latest_dt, code])
                if (code in tech.atr_14_raw.columns and pd.notna(tech.atr_14_raw.loc[latest_dt, code]))
                else px * 0.03
            )
            stop_loss = round(max(px * (1.0 - hard_stop_pct), px - atr_mult * atr), 2) if px > 0 else 0.0
            take_profit = round(max(px * 1.15, px + 3.5 * atr), 2) if px > 0 else 0.0
            action = "HOLD" if (code in held_set or tw <= 1e-5) else "BUY"
            patterns = tech.describe_stock(latest_dt, code)
            top3 = _top3_factors(code)
            rk = int(rank_map.get(code, 0))
            if action == "HOLD":
                rationale = hold_reasons.get(code, f"模型综合排名 #{rk}（缓冲带保留）")
            else:
                rationale = buy_reasons.get(code, f"模型综合排名 #{rk}，通过技术面共振筛选")
            if patterns:
                rationale += f"，触发形态：{'、'.join(patterns[:2])}"

            recommendations.append({
                "signal_id": f"sig_{uuid.uuid4().hex[:12]}",
                "trade_date": signal_date_str,
                "ts_code": code,
                "name": str(names.get(code, code)),
                "sw_l1_name": str(industries.get(code, "未分类")),
                "action": action,
                "composite_rank": rk,
                "model_score": round(float(score_series.get(code, 0.0)), 5),
                "suggested_weight": round(tw, 4),
                "ref_price": round(px, 2),
                "stop_loss_price": stop_loss,
                "take_profit_price": take_profit,
                "top_factors": top3,
                "tech_patterns": patterns,
                "rationale": rationale,
                "status": "ACTIVE",
            })

        # 2) SELL recommendations (currently held, dropped from target or stopped out)
        selected_set = set(selected)
        for code, pos in held_map.items():
            if code in selected_set and code not in stopped_out:
                continue
            px = _ref_price(code)
            rk = int(rank_map.get(code, 999))
            patterns = tech.describe_stock(latest_dt, code)
            top3 = _top3_factors(code)
            reason = (
                stop_reasons.get(code, "触发个股止损红线(-8% / 2.5×ATR)")
                if code in stopped_out
                else sell_reasons.get(code, f"模型排名滑落至 #{rk}（跌出前 {p_cfg.buffer_rank} 缓冲带）")
            )
            recommendations.append({
                "signal_id": f"sig_{uuid.uuid4().hex[:12]}",
                "trade_date": signal_date_str,
                "ts_code": code,
                "name": pos.name or str(names.get(code, code)),
                "sw_l1_name": pos.sw_l1_name or str(industries.get(code, "未分类")),
                "action": "SELL",
                "composite_rank": rk,
                "model_score": round(float(score_series.get(code, 0.0)), 5),
                "suggested_weight": 0.0,
                "ref_price": round(px, 2),
                "stop_loss_price": pos.stop_loss_price,
                "take_profit_price": 0.0,
                "top_factors": top3,
                "tech_patterns": patterns,
                "rationale": reason,
                "status": "ACTIVE",
            })

        # Order: BUY -> SELL -> HOLD sorted by rank
        action_prio = {"BUY": 0, "SELL": 1, "HOLD": 2}
        recommendations.sort(key=lambda r: (action_prio.get(r["action"], 9), r["composite_rank"]))

        if persist:
            _emit("正在落盘可解释推荐清单并推送实时信号...", 0.94)
            with self.sqlite.session_scope() as session:
                session.query(SignalRecommendation).filter(SignalRecommendation.status == "ACTIVE").update(
                    {SignalRecommendation.status: "ARCHIVED"}
                )
                for rec in recommendations:
                    session.add(
                        SignalRecommendation(
                            signal_id=rec["signal_id"],
                            trade_date=rec["trade_date"],
                            ts_code=rec["ts_code"],
                            name=rec["name"],
                            sw_l1_name=rec["sw_l1_name"],
                            action=rec["action"],
                            composite_rank=rec["composite_rank"],
                            model_score=rec["model_score"],
                            suggested_weight=rec["suggested_weight"],
                            ref_price=rec["ref_price"],
                            stop_loss_price=rec["stop_loss_price"],
                            take_profit_price=rec["take_profit_price"],
                            top_factors_json=json.dumps(to_jsonable(rec["top_factors"]), ensure_ascii=False),
                            tech_patterns_json=json.dumps(rec["tech_patterns"], ensure_ascii=False),
                            rationale=rec["rationale"],
                            status="ACTIVE",
                        )
                    )

        if broadcast:
            ws_manager.broadcast_threadsafe(
                "recommendations",
                to_jsonable({
                    "trade_date": signal_date_str,
                    "regime": regime_info,
                    "model_version_id": model_meta["version_id"],
                    "items": recommendations,
                }),
            )
            ws_manager.broadcast_threadsafe("market_regime", to_jsonable(regime_info))

        return RecommendationBundle(
            trade_date=signal_date_str,
            regime=regime_info,
            model_version_id=model_meta["version_id"],
            recommendations=recommendations,
            top_candidates_codes=top_candidates,
            model_type="v5_hetero" if is_v5 else str(model_meta.get("model_type", "regression")),
            pending_tranche_commit=pending_tranche_commit if (is_v5 and v5_feat is not None) else None,
        )

    def commit_tranche_state(self, account_id: str, payload: dict | None) -> bool:
        """Persist virtual 4-tranche rotation state (called strictly AFTER rebalance order execution)."""
        if not payload:
            return False
        with self.sqlite.session_scope() as session:
            ts_row = session.get(TrancheState, account_id)
            if ts_row is None:
                ts_row = TrancheState(account_id=account_id)
                session.add(ts_row)
            ts_row.n_tranches = int(payload["n_tranches"])
            ts_row.step_days = int(payload["step_days"])
            ts_row.tranche_counter = int(payload["tranche_counter"])
            ts_row.tranches_json = json.dumps(payload["tranches"], ensure_ascii=False)
            ts_row.last_rotate_date = str(payload["last_rotate_date"])
            ts_row.last_target_exp = float(payload["last_target_exp"])
        return True

    def get_latest_persisted(self) -> list[dict]:
        with self.sqlite.session_scope() as session:
            rows = (
                session.query(SignalRecommendation)
                .filter(SignalRecommendation.status == "ACTIVE")
                .order_by(SignalRecommendation.composite_rank.asc())
                .all()
            )
            return [
                {
                    "signal_id": r.signal_id,
                    "trade_date": r.trade_date,
                    "generated_at": r.generated_at.isoformat() if r.generated_at else "",
                    "ts_code": r.ts_code,
                    "name": r.name,
                    "sw_l1_name": r.sw_l1_name,
                    "action": r.action,
                    "composite_rank": r.composite_rank,
                    "model_score": r.model_score,
                    "suggested_weight": r.suggested_weight,
                    "ref_price": r.ref_price,
                    "stop_loss_price": r.stop_loss_price,
                    "take_profit_price": r.take_profit_price,
                    "top_factors": json.loads(r.top_factors_json or "[]"),
                    "tech_patterns": json.loads(r.tech_patterns_json or "[]"),
                    "rationale": r.rationale,
                    "status": r.status,
                }
                for r in rows
            ]
