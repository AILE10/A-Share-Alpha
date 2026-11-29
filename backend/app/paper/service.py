"""Live paper trading service: T+1 unlock, Top-100 intraday mark-to-market & stop-loss monitor,
14:40 automated rebalance execution through BrokerGateway (RiskMiddleware -> Paper/Assisted/QMT),
and daily NAV ledger persistence."""

from __future__ import annotations

from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from app.api.ws_manager import ws_manager
from app.backtest.matching import round_buy_lots
from app.broker.base import BrokerMode, OrderRequest
from app.broker.gateway import BrokerGateway, get_broker_gateway
from app.broker.paper_adapter import PaperBrokerAdapter
from app.core.calendar import is_market_open_on, today_cn
from app.core.constants import BENCHMARK_CSI1000, BENCHMARK_CSI300, LOT_SIZE, calc_limit_prices
from app.core.logging import get_logger
from app.data.sync_service import DataSyncService
from app.db.duckdb_client import DuckDBClient, get_duckdb
from app.db.models import (
    PaperAccount,
    PaperNavDaily,
    PaperOrder,
    PaperPosition,
    RiskAuditLog,
    SignalRecommendation,
    TrancheState,
    WeeklyReview,
)
from app.db.sqlite_client import SQLiteDatabase, get_sqlite_db
from app.factors.service import to_jsonable
from app.paper.recommender import RecommendationEngine

logger = get_logger(__name__)


class PaperTradingService:
    def __init__(
        self,
        duckdb_client: DuckDBClient | None = None,
        sqlite_db: SQLiteDatabase | None = None,
        gateway: BrokerGateway | None = None,
        sync_service: DataSyncService | None = None,
    ) -> None:
        self.db = duckdb_client or get_duckdb()
        self.sqlite = sqlite_db or get_sqlite_db()
        self.gateway = gateway or get_broker_gateway(
            self.sqlite,
            on_stage_order=lambda payload: ws_manager.broadcast_threadsafe("assisted_order", payload),
        )
        self.sync_service = sync_service or DataSyncService(self.db)
        self.recommender = RecommendationEngine(self.db, self.sqlite)

    def reset_account(
        self,
        initial_cash: float = 300_000.0,
        account_id: str = "default_paper",
        clear_reviews: bool = True,
        clear_signals: bool = True,
        clear_audit_logs: bool = True,
    ) -> dict:
        """Reset paper trading ledger cleanly to a fresh formal starting capital (e.g., 300,000 CNY)."""
        import json

        cash_val = round(float(initial_cash), 2)
        if cash_val < 10_000.0:
            raise ValueError("初始本金不能低于 10,000 元")

        with self.gateway.risk.get_account_lock(account_id):
            with self.sqlite.session_scope() as session:
                acct = session.get(PaperAccount, account_id)
                if acct is None:
                    acct = PaperAccount(account_id=account_id, name="A-Share Alpha 默认模拟账户", broker_mode="PAPER")
                    session.add(acct)

                deleted_positions = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).delete()
                deleted_orders = session.query(PaperOrder).filter(PaperOrder.account_id == account_id).delete()
                deleted_nav = session.query(PaperNavDaily).filter(PaperNavDaily.account_id == account_id).delete()
                session.query(TrancheState).filter(TrancheState.account_id == account_id).delete()
                deleted_signals = session.query(SignalRecommendation).delete() if clear_signals else 0
                deleted_reviews = session.query(WeeklyReview).delete() if clear_reviews else 0
                deleted_logs = session.query(RiskAuditLog).delete() if clear_audit_logs else 0

                acct.initial_cash = cash_val
                acct.cash = cash_val
                acct.total_equity = cash_val
                acct.peak_equity = cash_val
                acct.current_drawdown = 0.0
                acct.fuse_status = "NORMAL"
                acct.fuse_reset_date = ""
                acct.fuse_state_json = ""

                session.add(
                    RiskAuditLog(
                        order_id="",
                        ts_code="",
                        side="RESET",
                        rule_name="PAPER_ACCOUNT_RESET",
                        decision="PASS",
                        detail_json=json.dumps(
                            {
                                "account_id": account_id,
                                "initial_cash": cash_val,
                                "start_date": today_cn().isoformat(),
                                "cleared": {
                                    "positions": deleted_positions,
                                    "orders": deleted_orders,
                                    "nav": deleted_nav,
                                    "signals": deleted_signals,
                                    "reviews": deleted_reviews,
                                    "audit_logs": deleted_logs,
                                },
                            },
                            ensure_ascii=False,
                        ),
                    )
                )

        state = self.gateway.paper.get_account_state(account_id)
        ws_manager.broadcast_threadsafe("paper_nav", to_jsonable(state["account"]))
        logger.info("Paper account %s cleanly reset to %.2f CNY", account_id, cash_val)
        return {
            "ok": True,
            "account": state["account"],
            "cleared": {
                "positions": deleted_positions,
                "orders": deleted_orders,
                "nav": deleted_nav,
                "signals": deleted_signals,
                "reviews": deleted_reviews,
                "audit_logs": deleted_logs,
            },
        }

    def close(self) -> None:
        """Close underlying HTTP provider pools when an ephemeral PaperTradingService finishes."""
        try:
            self.sync_service.close()
        except Exception:  # noqa: BLE001
            pass

    def apply_corporate_actions(
        self,
        account_id: str = "default_paper",
        as_of_date: date | None = None,
        live_quote_map: dict[str, dict] | None = None,
    ) -> int:
        """Idempotent CSDC pre-open / intraday ex-dividend / split / bonus accounting for live paper positions.
        Mirrors AShareBacktestEngine corporate-action accounting to prevent phantom losses or false stops."""
        eff_date = as_of_date or today_cn()
        eff_date_s = eff_date.isoformat()
        applied = 0

        def _apply_ratio_fallback(acct_obj: PaperAccount, pos_obj: PaperPosition, c_prev: float, pc_cur: float, ex_s: str) -> None:
            ratio = pc_cur / c_prev
            if ratio < 0.85:
                sm = round(c_prev / pc_cur, 4)
                old_sh = int(pos_obj.total_shares)
                exact_sh = old_sh * sm
                new_sh = max(1, int(np.floor(exact_sh + 1e-9)))
                frac_sh = max(0.0, exact_sh - new_sh)
                if frac_sh > 1e-6:
                    acct_obj.cash = round(float(acct_obj.cash) + frac_sh * pc_cur, 2)
                pos_obj.total_shares = new_sh
                pos_obj.sellable_shares = min(new_sh, int(np.floor(pos_obj.sellable_shares * sm + 1e-9)))
                if pos_obj.locked_today_shares > 0:
                    pos_obj.locked_today_shares = min(new_sh, int(np.floor(pos_obj.locked_today_shares * sm + 1e-9)))
            else:
                div_est = max(0.0, c_prev - pc_cur)
                acct_obj.cash = round(float(acct_obj.cash) + int(pos_obj.total_shares) * div_est, 2)
            pos_obj.avg_cost = round(pos_obj.avg_cost * ratio, 4)
            pos_obj.highest_price_since_entry = round(pos_obj.highest_price_since_entry * ratio, 2)
            pos_obj.current_price = round(pc_cur, 2)
            if pos_obj.stop_loss_price > 0:
                pos_obj.stop_loss_price = round(pos_obj.stop_loss_price * ratio, 2)
            if pos_obj.atr_stop_price > 0:
                pos_obj.atr_stop_price = round(pos_obj.atr_stop_price * ratio, 2)
            pos_obj.last_ca_date = ex_s

        with self.gateway.risk.get_account_lock(account_id):
            with self.sqlite.session_scope() as session:
                acct = session.get(PaperAccount, account_id)
                if acct is None:
                    return 0
                positions = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
                for p in positions:
                    if p.total_shares <= 0 or (p.last_ca_date and p.last_ca_date >= eff_date_s):
                        continue
                    # 1) Query authoritative DuckDB corporate_actions on eff_date (or since last_ca_date/entry_date)
                    since_s = p.last_ca_date or p.entry_date or eff_date_s
                    ca_df = self.db.query_df(
                        """
                        SELECT ex_date, split_mult, cash_div
                        FROM corporate_actions
                        WHERE ts_code = ? AND ex_date > ? AND ex_date <= ?
                        ORDER BY ex_date ASC
                        """,
                        [p.ts_code, since_s, eff_date_s],
                    )
                    if not ca_df.empty:
                        for _, ca in ca_df.iterrows():
                            sm = float(ca["split_mult"]) if pd.notna(ca["split_mult"]) and float(ca["split_mult"]) > 0 else 1.0
                            cd = float(ca["cash_div"]) if pd.notna(ca["cash_div"]) and float(ca["cash_div"]) > 0 else 0.0
                            if abs(sm - 1.0) <= 1e-6 and cd <= 1e-6:
                                continue
                            ex_d = pd.to_datetime(ca["ex_date"]).date()
                            old_sh = int(p.total_shares)
                            # Source pre-ex close strictly < ex_date from DuckDB so intraday ex-right prices never distort ratio!
                            prior_c = self.db.query_scalar(
                                "SELECT close FROM daily_bars WHERE ts_code = ? AND trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                                [p.ts_code, ex_d],
                            )
                            old_px = float(prior_c) if (prior_c is not None and float(prior_c) > 0) else float(p.current_price or p.avg_cost or 0.0)
                            if cd > 0.0:
                                acct.cash = round(float(acct.cash) + old_sh * cd, 2)
                            if abs(sm - 1.0) > 1e-6:
                                exact_sh = old_sh * sm
                                new_sh = max(1, int(np.floor(exact_sh + 1e-9)))
                                frac_sh = max(0.0, exact_sh - new_sh)
                                ex_ref = max((old_px - cd) / sm, 0.01) if old_px > 0 else 0.0
                                if frac_sh > 1e-6 and ex_ref > 0:
                                    acct.cash = round(float(acct.cash) + frac_sh * ex_ref, 2)
                                p.total_shares = new_sh
                                p.sellable_shares = min(new_sh, int(np.floor(p.sellable_shares * sm + 1e-9)))
                                if p.locked_today_shares > 0:
                                    p.locked_today_shares = min(new_sh, int(np.floor(p.locked_today_shares * sm + 1e-9)))
                            if old_px > 0:
                                ex_ref = max((old_px - cd) / sm, 0.01)
                                ratio = ex_ref / old_px
                                p.avg_cost = round(p.avg_cost * ratio, 4)
                                p.highest_price_since_entry = round(p.highest_price_since_entry * ratio, 2)
                                p.current_price = round(ex_ref, 2)
                                if p.stop_loss_price > 0:
                                    p.stop_loss_price = round(p.stop_loss_price * ratio, 2)
                                if p.atr_stop_price > 0:
                                    p.atr_stop_price = round(p.atr_stop_price * ratio, 2)
                            p.last_ca_date = ex_d.isoformat()
                            applied += 1
                    else:
                        # 2) Fallback: check daily_bars pre_close vs prior close if corporate_actions not yet backfilled
                        matched_fallback = False
                        bars2 = self.db.query_df(
                            """
                            SELECT trade_date, close, pre_close
                            FROM daily_bars
                            WHERE ts_code = ? AND trade_date <= ?
                            ORDER BY trade_date DESC
                            LIMIT 2
                            """,
                            [p.ts_code, eff_date],
                        )
                        if len(bars2) == 2:
                            b_cur, b_prev = bars2.iloc[0], bars2.iloc[1]
                            cur_d_s = str(pd.to_datetime(b_cur["trade_date"]).date())
                            if cur_d_s > since_s and pd.notna(b_cur["pre_close"]) and pd.notna(b_prev["close"]):
                                pc_cur = float(b_cur["pre_close"])
                                c_prev = float(b_prev["close"])
                                if c_prev > 0 and pc_cur > 0 and abs(c_prev - pc_cur) / c_prev > 0.015:
                                    _apply_ratio_fallback(acct, p, c_prev, pc_cur, cur_d_s)
                                    applied += 1
                                    matched_fallback = True

                        # 3) Live intraday ex-right detection BEFORE 15:30 EOD sync populates corporate_actions/daily_bars
                        if not matched_fallback and live_quote_map and eff_date_s > since_s:
                            q = live_quote_map.get(p.ts_code)
                            q_pc = float(q["pre_close"]) if (q and pd.notna(q.get("pre_close")) and float(q["pre_close"]) > 0) else 0.0
                            if q_pc > 0:
                                prior_c = self.db.query_scalar(
                                    "SELECT close FROM daily_bars WHERE ts_code = ? AND trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                                    [p.ts_code, eff_date],
                                )
                                c_prev = float(prior_c) if (prior_c is not None and float(prior_c) > 0) else 0.0
                                if c_prev > 0 and abs(c_prev - q_pc) / c_prev > 0.015:
                                    _apply_ratio_fallback(acct, p, c_prev, q_pc, eff_date_s)
                                    applied += 1
                if applied > 0:
                    PaperBrokerAdapter._recompute_account_equity(session, acct)
                    logger.info("Applied %d corporate action adjustment(s) for account %s", applied, account_id)
        return applied

    def pre_market_unlock(
        self,
        account_id: str = "default_paper",
        as_of_date: date | None = None,
    ) -> int:
        """09:26 job: apply pre-open corporate actions & unlock T+1 sellable shares strictly bought before as_of_date."""
        eff_date = as_of_date or today_cn()
        eff_date_s = eff_date.isoformat()
        self.apply_corporate_actions(account_id=account_id, as_of_date=eff_date)
        unlocked = 0
        with self.gateway.risk.get_account_lock(account_id):
            with self.sqlite.session_scope() as session:
                positions = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
                for p in positions:
                    locked_d = str(p.locked_date or "")
                    locked_sh = int(p.locked_today_shares or 0)
                    # Guardrail #2: NEVER unlock shares bought on the SAME trading day!
                    if locked_d >= eff_date_s and locked_sh > 0:
                        allowed_sellable = max(0, int(p.total_shares) - locked_sh)
                        if p.sellable_shares < allowed_sellable:
                            p.sellable_shares = allowed_sellable
                            unlocked += 1
                        continue
                    if p.sellable_shares < p.total_shares or locked_sh > 0:
                        p.sellable_shares = p.total_shares
                        p.locked_today_shares = 0
                        p.locked_date = ""
                        unlocked += 1
        logger.info("Pre-market T+1 unlock completed (%s): %d positions unlocked", eff_date_s, unlocked)
        return unlocked

    def intraday_refresh(
        self,
        account_id: str = "default_paper",
        candidate_codes: list[str] | None = None,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> dict:
        """Intraday job: fetch real quotes ONLY for held positions + candidate Top 100,
        mark-to-market positions, detect hard/ATR stop-loss triggers, update drawdown & fuse."""
        def _emit(stage: str, pct: float) -> None:
            if progress_cb is not None:
                progress_cb(stage, pct)

        _emit("正在读取当前持仓与 Top-100 关注股票池...", 0.12)
        with self.sqlite.session_scope() as session:
            positions = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
            held_codes = [p.ts_code for p in positions if p.total_shares > 0]

        rec_codes = [r["ts_code"] for r in self.recommender.get_latest_persisted()]
        watch_codes = list(dict.fromkeys([*held_codes, *rec_codes, *(candidate_codes or [])]))[:100]
        if not watch_codes:
            df_c = self.db.query_df(
                "SELECT ts_code FROM daily_bars GROUP BY ts_code ORDER BY MAX(amount) DESC LIMIT 100"
            )
            watch_codes = df_c["ts_code"].tolist()

        quotes_df = pd.DataFrame()
        if watch_codes:
            _emit(f"正在拉取 {len(watch_codes)} 只持仓与候选股盘中实时 L1 行情...", 0.30)
            try:
                quotes_df = self.sync_service.snapshot_top(watch_codes, max_n=100)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Intraday snapshot_top failed, using latest DuckDB close: %s", exc)

        _emit("正在更新持仓实时盯市、止损红线与回撤熔断水位...", 0.55)
        quote_map = {str(r["ts_code"]): r.to_dict() for _, r in quotes_df.iterrows()} if not quotes_df.empty else {}
        self.apply_corporate_actions(account_id=account_id, live_quote_map=quote_map)
        risk_cfg = self.gateway.risk.get_config()
        stop_alerts: list[dict] = []

        with self.gateway.risk.get_account_lock(account_id):
            with self.sqlite.session_scope() as session:
                acct = session.get(PaperAccount, account_id)
                if acct is None:
                    return {"ok": False, "error": "account_not_found"}
                positions = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
                for p in positions:
                    q = quote_map.get(p.ts_code)
                    px = float(q["last_price"]) if (q and pd.notna(q.get("last_price")) and float(q["last_price"]) > 0) else 0.0
                    if px <= 0:
                        last_c = self.db.query_scalar(
                            "SELECT close FROM daily_bars WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1", [p.ts_code]
                        )
                        px = float(last_c) if last_c else p.current_price
                    if px > 0:
                        p.current_price = round(px, 2)
                        if px > p.highest_price_since_entry:
                            p.highest_price_since_entry = round(px, 2)
                        hard_stop = round(p.avg_cost * (1.0 - risk_cfg["stock_hard_stop_pct"]), 2)
                        p.stop_loss_price = hard_stop
                        if px <= hard_stop or (p.atr_stop_price > 0 and px <= p.atr_stop_price):
                            stop_alerts.append({
                                "ts_code": p.ts_code,
                                "name": p.name,
                                "current_price": px,
                                "stop_loss_price": max(hard_stop, p.atr_stop_price),
                                "sellable_shares": p.sellable_shares,
                            })

                PaperBrokerAdapter._recompute_account_equity(session, acct)

        state = self.gateway.paper.get_account_state(account_id)
        _emit("正在刷新全市场实时大盘状态与宽度...", 0.75)
        self.record_daily_nav(account_id)

        # Also refresh full-market real-time Market Regime if stale (>90s) during live refresh
        realtime_regime = None
        try:
            from app.strategy.realtime_regime import get_realtime_regime_service

            rt_svc = get_realtime_regime_service()
            realtime_regime = rt_svc.get_cached(max_age_seconds=90.0)
            if realtime_regime is None:
                realtime_regime = rt_svc.refresh(db=self.db, broadcast=True)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Optional realtime regime refresh skipped during intraday_refresh: %s", exc)

        _emit("正在广播最新账户净值与告警状态...", 0.94)
        ws_manager.broadcast_threadsafe("paper_nav", to_jsonable({**state["account"], "stop_alerts": stop_alerts}))
        if stop_alerts:
            ws_manager.broadcast_threadsafe("risk_alert", {"type": "STOP_LOSS_TRIGGERED", "alerts": stop_alerts})
        return {
            "ok": True,
            "quoted_count": len(quote_map),
            "account": state["account"],
            "positions": state["positions"],
            "stop_alerts": stop_alerts,
            "realtime_regime": realtime_regime,
        }

    def run_rebalance(
        self,
        account_id: str = "default_paper",
        codes: list[str] | None = None,
        override_mode: BrokerMode | None = None,
        fetch_live_quotes: bool = True,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> dict:
        """14:40 rebalance workflow (single-pass factor/SHAP scoring -> Top-100 L1 quotes -> RiskMiddleware execution)."""
        def _emit(stage: str, pct: float) -> None:
            if progress_cb is not None:
                progress_cb(stage, pct)

        captured_quotes: list[pd.DataFrame] = []

        def _fetch_quotes(watch_codes: list[str]) -> pd.DataFrame | None:
            if not fetch_live_quotes or not watch_codes:
                return None
            df = self.sync_service.snapshot_top(watch_codes, max_n=100)
            if df is not None and not df.empty:
                captured_quotes.append(df)
            return df

        with self.gateway.risk.get_account_lock(account_id):
            self.apply_corporate_actions(account_id=account_id)
            bundle = self.recommender.generate(
                account_id=account_id,
                codes=codes,
                live_quotes=None,
                fetch_live_quotes_fn=_fetch_quotes if fetch_live_quotes else None,
                persist=True,
                broadcast=True,
                commit_tranche=False,  # Commit ONLY after execution succeeds!
                progress_cb=lambda msg, p: _emit(msg, 0.72 * p),
            )
            live_quotes = captured_quotes[0] if captured_quotes else pd.DataFrame()
            _emit("正在以最新盯市价刷新持仓并经前置风控中间件执行调仓指令...", 0.78)

            quote_map = {str(r["ts_code"]): r.to_dict() for _, r in live_quotes.iterrows()} if not live_quotes.empty else {}
            if quote_map:
                # Detect same-day ex-split / ex-dividend from live L1 pre_close BEFORE marking positions to market!
                self.apply_corporate_actions(account_id=account_id, live_quote_map=quote_map)
            # Mark live SQLite positions to latest live quotes BEFORE sizing orders or checking caps!
            if quote_map:
                with self.sqlite.session_scope() as session:
                    acct_m = session.get(PaperAccount, account_id)
                    if acct_m is not None:
                        pos_m = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
                        for pm in pos_m:
                            qm = quote_map.get(pm.ts_code)
                            if qm and pd.notna(qm.get("last_price")) and float(qm["last_price"]) > 0:
                                px_m = round(float(qm["last_price"]), 2)
                                pm.current_price = px_m
                                if px_m > pm.highest_price_since_entry:
                                    pm.highest_price_since_entry = px_m
                        PaperBrokerAdapter._recompute_account_equity(session, acct_m)

            state = self.gateway.paper.get_account_state(account_id)
            total_equity = float(state["account"]["total_equity"])
            pos_map = {p["ts_code"]: p for p in state["positions"]}

            # Preload ST flags from stock_basic once for accurate 5% ST limit detection on live quotes
            st_map: dict[str, bool] = {}
            try:
                st_df = self.db.query_df("SELECT ts_code, name, is_st_latest FROM stock_basic")
                for _, sr in st_df.iterrows():
                    st_map[str(sr["ts_code"])] = bool(sr["is_st_latest"]) or ("ST" in str(sr["name"] or "").upper())
            except Exception:  # noqa: BLE001
                pass

            def _quote_fields(ts_code: str, fallback_px: float) -> dict:
                q = quote_map.get(ts_code, {})
                if q and pd.notna(q.get("last_price")) and float(q["last_price"]) > 0:
                    last_p = float(q["last_price"])
                    pre_c = float(q["pre_close"]) if (pd.notna(q.get("pre_close")) and float(q["pre_close"]) > 0) else last_p
                    vol_val = float(q["volume"]) if pd.notna(q.get("volume")) else 0.0
                    q_name = str(q.get("name") or "")
                    is_st = ("ST" in q_name.upper()) or st_map.get(ts_code, False)
                    lu, ld = calc_limit_prices(pre_c, ts_code, is_st)
                    return {
                        "ref_price": last_p,
                        "pre_close": pre_c,
                        "ask1": float(q["ask1"]) if (pd.notna(q.get("ask1")) and float(q["ask1"]) > 0) else last_p,
                        "bid1": float(q["bid1"]) if (pd.notna(q.get("bid1")) and float(q["bid1"]) > 0) else last_p,
                        "open_price": float(q["open"]) if (pd.notna(q.get("open")) and float(q["open"]) > 0) else last_p,
                        "high_price": float(q["high"]) if (pd.notna(q.get("high")) and float(q["high"]) > 0) else last_p,
                        "low_price": float(q["low"]) if (pd.notna(q.get("low")) and float(q["low"]) > 0) else last_p,
                        "volume": vol_val,
                        "is_st": is_st,
                        "is_suspended": bool(vol_val <= 0),
                        "limit_up": lu,
                        "limit_down": ld,
                    }
                row = self.db.query_df(
                    "SELECT open, high, low, close, pre_close, volume, is_st, is_suspended, limit_up, limit_down "
                    "FROM daily_bars WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1",
                    [ts_code],
                )
                if not row.empty:
                    r = row.iloc[0]
                    px = float(r["close"]) if pd.notna(r["close"]) else fallback_px
                    pre_c = float(r["pre_close"]) if (pd.notna(r["pre_close"]) and float(r["pre_close"]) > 0) else px
                    vol_val = float(r["volume"]) if pd.notna(r["volume"]) else 0.0
                    is_st = bool(r["is_st"]) if pd.notna(r["is_st"]) else st_map.get(ts_code, False)
                    lu = float(r["limit_up"]) if (pd.notna(r["limit_up"]) and float(r["limit_up"]) > 0) else 0.0
                    ld = float(r["limit_down"]) if (pd.notna(r["limit_down"]) and float(r["limit_down"]) > 0) else 0.0
                    if (lu <= 0 or ld <= 0) and pre_c > 0:
                        lu, ld = calc_limit_prices(pre_c, ts_code, is_st)
                    return {
                        "ref_price": px,
                        "pre_close": pre_c,
                        "ask1": px,
                        "bid1": px,
                        "open_price": float(r["open"]) if pd.notna(r["open"]) else px,
                        "high_price": float(r["high"]) if pd.notna(r["high"]) else px,
                        "low_price": float(r["low"]) if pd.notna(r["low"]) else px,
                        "volume": vol_val,
                        "is_st": is_st,
                        "is_suspended": bool(r["is_suspended"]) if pd.notna(r["is_suspended"]) else (vol_val <= 0),
                        "limit_up": lu,
                        "limit_down": ld,
                    }
                return {"ref_price": fallback_px, "pre_close": fallback_px, "ask1": fallback_px, "bid1": fallback_px, "volume": 0.0, "is_suspended": True}

            receipts: list[dict] = []

            # 1) Execute SELLs first to release cash (clamped to T+1 sellable_shares for all modes!)
            for rec in [r for r in bundle.recommendations if r["action"] == "SELL"]:
                pos = pos_map.get(rec["ts_code"])
                if not pos or int(pos["sellable_shares"]) <= 0:
                    continue
                qf = _quote_fields(rec["ts_code"], rec["ref_price"])
                req = OrderRequest(
                    account_id=account_id,
                    ts_code=rec["ts_code"],
                    name=rec["name"],
                    sw_l1_name=rec["sw_l1_name"],
                    side="SELL",
                    qty=int(pos["sellable_shares"]),
                    signal_id=rec["signal_id"],
                    stop_loss_price=rec["stop_loss_price"],
                    take_profit_price=rec["take_profit_price"],
                    suggested_weight=0.0,
                    reason_summary=rec["rationale"],
                    top_factors=rec["top_factors"],
                    tech_patterns=rec["tech_patterns"],
                    **qf,
                )
                receipt = self.gateway.submit_order(req, override_mode=override_mode)
                receipts.append(receipt.to_dict())

            # Refresh equity after full SELLs
            state = self.gateway.paper.get_account_state(account_id)
            total_equity = float(state["account"]["total_equity"])
            pos_map = {p["ts_code"]: p for p in state["positions"]}

            # 1b) Macro-deleveraging trim for HOLD positions when Regime drops sharply (cur_exp > target_exp + 5%)
            cur_mv = sum(float(p["market_value"]) for p in pos_map.values())
            cur_total_exp = cur_mv / max(total_equity, 1.0)
            target_exp = float(bundle.regime.get("target_exposure", 0.55))
            macro_deleveraging = cur_total_exp > target_exp + 0.05
            is_v5_model = (bundle.model_type == "v5_hetero") or ("v5_hetero" in str(bundle.model_version_id))
            eff_trim_tol = (0.002 if is_v5_model else 0.01) if macro_deleveraging else (0.015 if is_v5_model else 0.06)
            soft_dd_st = str(bundle.regime.get("soft_dd_status", "NORMAL"))
            for rec in [r for r in bundle.recommendations if r["action"] == "HOLD"]:
                pos = pos_map.get(rec["ts_code"])
                if not pos or pos["sellable_shares"] < LOT_SIZE:
                    continue
                tw = float(rec["suggested_weight"])
                cur_w = float(pos["market_value"]) / max(total_equity, 1.0)
                if cur_w - tw > eff_trim_tol:
                    qf = _quote_fields(rec["ts_code"], rec["ref_price"])
                    px = qf["ref_price"]
                    trim_qty = min(int(pos["sellable_shares"]), round_buy_lots(int(((cur_w - tw) * total_equity) / max(px, 0.01))))
                    if trim_qty >= LOT_SIZE:
                        tag = (
                            "净值软刹车减仓"
                            if soft_dd_st in ("BRAKE_SOFT", "BRAKE_HARD")
                            else ("大盘降仓风控减持" if macro_deleveraging else "仓位再平衡降权")
                        )
                        req = OrderRequest(
                            account_id=account_id,
                            ts_code=rec["ts_code"],
                            name=rec["name"],
                            sw_l1_name=rec["sw_l1_name"],
                            side="SELL",
                            qty=trim_qty,
                            signal_id=rec["signal_id"],
                            stop_loss_price=rec["stop_loss_price"],
                            take_profit_price=rec["take_profit_price"],
                            suggested_weight=tw,
                            reason_summary=f"{tag}至{tw:.1%}",
                            top_factors=rec["top_factors"],
                            tech_patterns=rec["tech_patterns"],
                            **qf,
                        )
                        receipt = self.gateway.submit_order(req, override_mode=override_mode)
                        receipts.append(receipt.to_dict())

            # Refresh equity after trims
            state = self.gateway.paper.get_account_state(account_id)
            total_equity = float(state["account"]["total_equity"])
            pos_map = {p["ts_code"]: p for p in state["positions"]}

            # 2) Execute BUYs (new entries or significantly underweight targets)
            for rec in [r for r in bundle.recommendations if r["action"] in ("BUY", "HOLD")]:
                tw = float(rec["suggested_weight"])
                if tw <= 0:
                    continue
                qf = _quote_fields(rec["ts_code"], rec["ref_price"])
                px = qf["ref_price"]
                if px <= 0:
                    continue
                is_held = rec["ts_code"] in pos_map
                cur_val = float(pos_map[rec["ts_code"]]["market_value"]) if is_held else 0.0
                cur_w = cur_val / max(total_equity, 1.0)
                add_tol_live = (
                    (0.008 if target_exp > cur_total_exp + 0.08 else 0.015)
                    if is_v5_model
                    else 0.03
                )
                if is_held and (tw - cur_w) < add_tol_live:
                    continue
                delta_val = total_equity * tw - cur_val
                if delta_val < px * LOT_SIZE:
                    continue
                qty = round_buy_lots(int(delta_val / (px * 1.002)))
                if qty < LOT_SIZE:
                    continue
                req = OrderRequest(
                    account_id=account_id,
                    ts_code=rec["ts_code"],
                    name=rec["name"],
                    sw_l1_name=rec["sw_l1_name"],
                    side="BUY",
                    qty=qty,
                    signal_id=rec["signal_id"],
                    stop_loss_price=rec["stop_loss_price"],
                    take_profit_price=rec["take_profit_price"],
                    suggested_weight=tw,
                    reason_summary=rec["rationale"],
                    top_factors=rec["top_factors"],
                    tech_patterns=rec["tech_patterns"],
                    **qf,
                )
                receipt = self.gateway.submit_order(req, override_mode=override_mode)
                receipts.append(receipt.to_dict())

            # Commit V5 4-tranche state strictly AFTER execution succeeds (never on HALTED or total failure!)
            final_state = self.gateway.paper.get_account_state(account_id)
            any_accepted = any(r.get("status") in ("FILLED", "PENDING_CONFIRM", "SUBMITTED") for r in receipts)
            if (
                bundle.pending_tranche_commit
                and final_state["account"].get("fuse_status") != "HALTED"
                and (any_accepted or len(final_state["positions"]) > 0 or len(receipts) == 0)
            ):
                self.recommender.commit_tranche_state(account_id, bundle.pending_tranche_commit)

            _emit("正在落盘当日模拟盘净值并推送最新持仓...", 0.94)
            nav_point = self.record_daily_nav(account_id, regime=bundle.regime["regime"])
            final_state = self.gateway.paper.get_account_state(account_id)
            ws_manager.broadcast_threadsafe("paper_nav", to_jsonable(final_state["account"]))

            return {
                "trade_date": bundle.trade_date,
                "model_version_id": bundle.model_version_id,
                "regime": bundle.regime,
                "recommendations_count": len(bundle.recommendations),
                "orders_executed": receipts,
                "account": final_state["account"],
                "positions_count": len(final_state["positions"]),
                "nav_snapshot": nav_point,
            }

    def mark_to_market_eod(self, account_id: str = "default_paper") -> dict:
        """Revalue all paper positions to finalized DuckDB closing prices before post-market NAV booking."""
        self.apply_corporate_actions(account_id=account_id)
        with self.gateway.risk.get_account_lock(account_id):
            with self.sqlite.session_scope() as session:
                acct = session.get(PaperAccount, account_id)
                if acct is None:
                    return {}
                positions = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
                for p in positions:
                    last_c = self.db.query_scalar(
                        "SELECT close FROM daily_bars WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1",
                        [p.ts_code],
                    )
                    if last_c is not None and float(last_c) > 0:
                        px = round(float(last_c), 2)
                        p.current_price = px
                        if px > p.highest_price_since_entry:
                            p.highest_price_since_entry = px
                PaperBrokerAdapter._recompute_account_equity(session, acct)
                return {"account_id": account_id, "total_equity": acct.total_equity, "positions": len(positions)}

    def record_daily_nav(self, account_id: str = "default_paper", regime: str | None = None) -> dict:
        """Persist daily NAV snapshot into SQLite paper_nav_daily aligned with real benchmark indices."""
        latest_db_date = self.db.query_scalar("SELECT MAX(trade_date) FROM daily_bars")
        if regime is None:
            reg_val = self.db.query_scalar("SELECT regime FROM market_regime_daily ORDER BY trade_date DESC LIMIT 1")
            regime = str(reg_val) if reg_val else "NEUTRAL"
        today = today_cn()
        if is_market_open_on(self.db, today):
            nav_date = today
        elif latest_db_date is not None:
            nav_date = pd.to_datetime(latest_db_date).date()
        else:
            nav_date = today

        # Optional live index overlay so intraday benchmark cum_return never lags by 1 trading day
        live_idx_prices: dict[str, float] = {}
        try:
            from app.strategy.realtime_regime import get_realtime_regime_service

            rt_snap = get_realtime_regime_service().get_cached(max_age_seconds=3600.0)
            if rt_snap and str(rt_snap.get("trade_date", "")) == nav_date.isoformat():
                if rt_snap.get("csi1000_close"):
                    live_idx_prices[BENCHMARK_CSI1000] = float(rt_snap["csi1000_close"])
                if rt_snap.get("csi300_close"):
                    live_idx_prices[BENCHMARK_CSI300] = float(rt_snap["csi300_close"])
        except Exception:  # noqa: BLE001
            pass

        with self.sqlite.session_scope() as session:
            acct = session.get(PaperAccount, account_id)
            if acct is None:
                return {}
            prev_rows = (
                session.query(PaperNavDaily)
                .filter(PaperNavDaily.account_id == account_id, PaperNavDaily.trade_date < nav_date)
                .order_by(PaperNavDaily.trade_date.asc())
                .all()
            )
            prev_eq = prev_rows[-1].total_equity if prev_rows else acct.initial_cash
            first_date = prev_rows[0].trade_date if prev_rows else nav_date

            daily_ret = round(acct.total_equity / max(prev_eq, 1.0) - 1.0, 6)
            cum_ret = round(acct.total_equity / max(acct.initial_cash, 1.0) - 1.0, 6)

            def _bench_cum(index_code: str) -> float:
                df = self.db.query_df(
                    "SELECT trade_date, close FROM index_daily WHERE index_code = ? AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
                    [index_code, first_date, nav_date],
                )
                live_c = live_idx_prices.get(index_code)
                if not df.empty and df["close"].iloc[0] > 0:
                    start_c = float(df["close"].iloc[0])
                    last_d = pd.to_datetime(df["trade_date"].iloc[-1]).date()
                    if live_c is not None and live_c > 0 and nav_date > last_d:
                        return round(float(live_c / start_c - 1.0), 6)
                    if len(df) >= 2:
                        return round(float(df["close"].iloc[-1] / start_c - 1.0), 6)
                return 0.0

            b1000 = _bench_cum(BENCHMARK_CSI1000)
            b300 = _bench_cum(BENCHMARK_CSI300)

            existing = (
                session.query(PaperNavDaily)
                .filter(PaperNavDaily.account_id == account_id, PaperNavDaily.trade_date == nav_date)
                .first()
            )
            if existing is None:
                existing = PaperNavDaily(account_id=account_id, trade_date=nav_date)
                session.add(existing)
            existing.total_equity = acct.total_equity
            existing.cash = acct.cash
            existing.market_value = round(acct.total_equity - acct.cash, 2)
            existing.daily_return = daily_ret
            existing.cum_return = cum_ret
            existing.csi1000_cum_return = b1000
            existing.csi300_cum_return = b300
            existing.excess_return_1000 = round(cum_ret - b1000, 6)
            existing.drawdown = acct.current_drawdown
            existing.regime = regime
            session.flush()
            return {
                "trade_date": nav_date.isoformat(),
                "total_equity": existing.total_equity,
                "cum_return": existing.cum_return,
                "csi1000_cum_return": existing.csi1000_cum_return,
                "csi300_cum_return": existing.csi300_cum_return,
                "excess_return_1000": existing.excess_return_1000,
                "drawdown": existing.drawdown,
                "regime": existing.regime,
            }

    def get_nav_history(self, account_id: str = "default_paper") -> list[dict]:
        with self.sqlite.session_scope() as session:
            rows = (
                session.query(PaperNavDaily)
                .filter(PaperNavDaily.account_id == account_id)
                .order_by(PaperNavDaily.trade_date.asc())
                .all()
            )
            return [
                {
                    "trade_date": r.trade_date.isoformat(),
                    "total_equity": r.total_equity,
                    "cash": r.cash,
                    "market_value": r.market_value,
                    "daily_return": r.daily_return,
                    "cum_return": r.cum_return,
                    "nav": round(1.0 + r.cum_return, 5),
                    "csi1000_nav": round(1.0 + r.csi1000_cum_return, 5),
                    "csi300_nav": round(1.0 + r.csi300_cum_return, 5),
                    "excess_return_1000": r.excess_return_1000,
                    "drawdown": r.drawdown,
                    "regime": r.regime,
                }
                for r in rows
            ]
