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
                from app.core.constants import is_etf_code

                for p in positions:
                    if p.total_shares <= 0 or is_etf_code(p.ts_code) or (p.last_ca_date and p.last_ca_date >= eff_date_s):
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
                        #    Strictly require the stored DuckDB bar to be the exact previous open trading day (t-1);
                        #    otherwise a missed yesterday sync (bar on t-2) would mint phantom dividends/splits!
                        if not matched_fallback and live_quote_map and eff_date_s > since_s:
                            q = live_quote_map.get(p.ts_code)
                            q_pc = float(q["pre_close"]) if (q and pd.notna(q.get("pre_close")) and float(q["pre_close"]) > 0) else 0.0
                            if q_pc > 0:
                                prev_open_raw = self.db.query_scalar(
                                    "SELECT MAX(trade_date) FROM trade_calendar WHERE is_open = TRUE AND trade_date < ?",
                                    [eff_date],
                                )
                                prev_open_d = pd.to_datetime(prev_open_raw).date() if prev_open_raw is not None else None
                                prior_bar = self.db.query_df(
                                    "SELECT trade_date, close FROM daily_bars WHERE ts_code = ? AND trade_date < ? ORDER BY trade_date DESC LIMIT 1",
                                    [p.ts_code, eff_date],
                                )
                                if not prior_bar.empty:
                                    bar_d = pd.to_datetime(prior_bar["trade_date"].iloc[0]).date()
                                    c_prev = float(prior_bar["close"].iloc[0]) if pd.notna(prior_bar["close"].iloc[0]) else 0.0
                                    is_strict_prev = (prev_open_d is None and (eff_date - bar_d).days <= 4) or (
                                        prev_open_d is not None and bar_d == prev_open_d
                                    )
                                    if is_strict_prev and c_prev > 0 and abs(c_prev - q_pc) / c_prev > 0.015:
                                        _apply_ratio_fallback(acct, p, c_prev, q_pc, eff_date_s)
                                        applied += 1
                                    elif not is_strict_prev and c_prev > 0 and abs(c_prev - q_pc) / c_prev > 0.015:
                                        logger.warning(
                                            "Skipping heuristic ex-right for %s: DuckDB latest bar %s != prev open day %s (stale EOD sync)",
                                            p.ts_code,
                                            bar_d,
                                            prev_open_d,
                                        )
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
                from app.core.constants import is_etf_code, is_safe_haven_etf

                positions = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
                for p in positions:
                    etf_pos = is_etf_code(p.ts_code)
                    q = quote_map.get(p.ts_code)
                    px = float(q["last_price"]) if (q and pd.notna(q.get("last_price")) and float(q["last_price"]) > 0) else 0.0
                    if px <= 0:
                        tbl = "etf_daily_bars" if etf_pos else "daily_bars"
                        last_c = self.db.query_scalar(
                            f"SELECT close FROM {tbl} WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1", [p.ts_code]
                        )
                        px = float(last_c) if last_c else p.current_price
                    if px > 0:
                        dec = 3 if etf_pos else 2
                        p.current_price = round(px, dec)
                        if px > p.highest_price_since_entry:
                            p.highest_price_since_entry = round(px, dec)
                        if is_safe_haven_etf(p.ts_code):
                            p.stop_loss_price = 0.0
                            continue
                        hard_stop = round(p.avg_cost * (1.0 - risk_cfg["stock_hard_stop_pct"]), dec)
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
            ws_manager.broadcast_threadsafe(
                "risk_alert",
                {
                    "type": "STOP_LOSS_ADVISORY",
                    "alerts": stop_alerts,
                    "note": "盘中波动预警（V5 错峰模式下不触发盘中机械砍仓，14:40 按错峰轮动+软刹车统一执行）",
                },
            )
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
            # Idempotent pre-market T+1 unlock & corporate action catch-up: guarantees late server starts
            # after 09:31 NEVER leave yesterday's buys locked with sellable_shares=0 at 14:40!
            self.pre_market_unlock(account_id=account_id)
            if fetch_live_quotes:
                try:
                    today_d = today_cn()
                    prev_open_raw = self.db.query_scalar(
                        "SELECT MAX(trade_date) FROM trade_calendar WHERE is_open = TRUE AND trade_date < ?",
                        [today_d],
                    )
                    db_max_raw = self.db.query_scalar("SELECT MAX(trade_date) FROM daily_bars")
                    if prev_open_raw is not None and db_max_raw is not None:
                        prev_open_d = pd.to_datetime(prev_open_raw).date()
                        db_max_d = pd.to_datetime(db_max_raw).date()
                        if db_max_d < prev_open_d:
                            logger.warning(
                                "DuckDB daily_bars latest date (%s) lags previous trading day (%s); "
                                "yesterday's 15:30 post-market sync may have been missed!",
                                db_max_d,
                                prev_open_d,
                            )
                            ws_manager.broadcast_threadsafe(
                                "risk_alert",
                                {
                                    "type": "DATA_STALE_WARNING",
                                    "message": f"DuckDB 最新日线 ({db_max_d}) 落后于上一交易日 ({prev_open_d})，请尽快补跑收盘同步",
                                },
                            )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Data staleness precheck skipped: %s", exc)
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
                        from app.core.constants import is_etf_code as _mtm_is_etf

                        pos_m = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
                        for pm in pos_m:
                            qm = quote_map.get(pm.ts_code)
                            if qm and pd.notna(qm.get("last_price")) and float(qm["last_price"]) > 0:
                                px_m = round(float(qm["last_price"]), 3 if _mtm_is_etf(pm.ts_code) else 2)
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
                if fetch_live_quotes:
                    # Live mode guard: NEVER silently fill live orders at stale t-1 DuckDB close
                    # when live L1 quote is unavailable (could bypass today's halt or limit-up/down lock!).
                    logger.warning(
                        "Missing live L1 quote for %s during live rebalance; marking suspended to prevent stale t-1 fill",
                        ts_code,
                    )
                    return {
                        "ref_price": fallback_px,
                        "pre_close": fallback_px,
                        "ask1": fallback_px,
                        "bid1": fallback_px,
                        "volume": 0.0,
                        "is_suspended": True,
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

            # 1b) Macro-deleveraging trim & rebalance parity with AShareBacktestEngine._run_tranche:
            #     use pre-sell exposure (matching engine.py:1330) and skip quiet non-rotation days!
            from app.core.constants import is_etf_code as _is_etf_code

            cur_mv = sum(float(p["market_value"]) for p in pos_map.values() if not _is_etf_code(p["ts_code"]))
            pre_sell_exp = bundle.regime.get("pre_sell_exposure")
            cur_total_exp = (
                float(pre_sell_exp)
                if (pre_sell_exp is not None and float(pre_sell_exp) >= 0.0)
                else (cur_mv / max(total_equity, 1.0))
            )
            target_exp = float(bundle.regime.get("target_exposure", 0.55))
            macro_deleveraging = cur_total_exp > target_exp + 0.05
            is_v5_model = (bundle.model_type == "v5_hetero") or ("v5_hetero" in str(bundle.model_version_id))
            should_rebal_weights = bool(bundle.regime.get("should_rebalance", True)) if is_v5_model else True
            eff_trim_tol = (0.002 if is_v5_model else 0.01) if macro_deleveraging else (0.015 if is_v5_model else 0.06)
            soft_dd_st = str(bundle.regime.get("soft_dd_status", "NORMAL"))
            if should_rebal_weights:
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

            # 1c) If account holds safe-haven T+0 ETFs and stock BUYs require more cash than current cash,
            #     liquidate the needed safe-haven ETF shares FIRST to free cash for stock entries!
            from app.core.constants import is_safe_haven_etf

            if should_rebal_weights:
                est_stock_buy_need = 0.0
                for rec in [r for r in bundle.recommendations if r["action"] in ("BUY", "HOLD")]:
                    tw = float(rec["suggested_weight"])
                    if tw <= 0:
                        continue
                    is_held = rec["ts_code"] in pos_map
                    cur_val = float(pos_map[rec["ts_code"]]["market_value"]) if is_held else 0.0
                    cur_w = cur_val / max(total_equity, 1.0)
                    add_tol_est = (0.008 if target_exp > cur_total_exp + 0.08 else 0.015) if is_v5_model else 0.03
                    if is_held and (tw - cur_w) < add_tol_est:
                        continue
                    est_stock_buy_need += max(0.0, total_equity * tw - cur_val)
                cur_cash_avail = float(state["account"]["cash"])
                etf_held_list = [p for p in state["positions"] if is_safe_haven_etf(p["ts_code"]) and int(p["sellable_shares"]) >= LOT_SIZE]
                if etf_held_list and est_stock_buy_need > cur_cash_avail:
                    shortfall = (est_stock_buy_need - cur_cash_avail) * 1.01
                    etf_q_df = self.sync_service.snapshot_top([p["ts_code"] for p in etf_held_list], max_n=20) if fetch_live_quotes else pd.DataFrame()
                    etf_q_map = {str(r["ts_code"]): r.to_dict() for _, r in etf_q_df.iterrows()} if not etf_q_df.empty else {}
                    for ep in etf_held_list:
                        if shortfall <= 100.0:
                            break
                        eq_item = etf_q_map.get(ep["ts_code"], {})
                        epx = float(eq_item.get("last_price") or ep["current_price"] or ep["avg_cost"] or 0.0)
                        if epx <= 0:
                            continue
                        epc = float(eq_item.get("pre_close") or epx)
                        evol = float(eq_item.get("volume") or 1e8)
                        sell_sh = min(int(ep["sellable_shares"]), round_buy_lots(int(shortfall / epx) + LOT_SIZE))
                        if sell_sh < LOT_SIZE:
                            sell_sh = int(ep["sellable_shares"])
                        req_etf_sell = OrderRequest(
                            account_id=account_id,
                            ts_code=ep["ts_code"],
                            name=ep["name"],
                            sw_l1_name="避险ETF",
                            side="SELL",
                            qty=sell_sh,
                            ref_price=epx,
                            pre_close=epc,
                            bid1=float(eq_item.get("bid1") or epx),
                            ask1=float(eq_item.get("ask1") or epx),
                            volume=evol,
                            is_suspended=bool(evol <= 0),
                            reason_summary="释放避险 ETF 泊车资金以支持股票建仓",
                        )
                        rec_es = self.gateway.submit_order(req_etf_sell, override_mode=override_mode)
                        receipts.append(rec_es.to_dict())
                        if rec_es.status == "FILLED" and rec_es.filled_qty > 0:
                            shortfall -= float(rec_es.filled_qty) * float(rec_es.avg_fill_price or epx)
                    state = self.gateway.paper.get_account_state(account_id)
                    total_equity = float(state["account"]["total_equity"])
                    pos_map = {p["ts_code"]: p for p in state["positions"]}

            # 2) Execute BUYs (new entries or significantly underweight targets on active rebalance days)
            if should_rebal_weights:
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

            # 3) Optional Low-Churn Safe-Haven ETF Cash Parking (strictly opt-in; default mode='off'!)
            etf_mode = self.get_etf_parking_mode(account_id)
            if etf_mode != "off":
                _emit(f"正在检查闲置现金避险 ETF 泊车 ({etf_mode})...", 0.89)
                etf_receipts = self._rebalance_etf_parking_sleeve(
                    account_id=account_id,
                    mode=etf_mode,
                    fetch_live_quotes=fetch_live_quotes,
                    override_mode=override_mode,
                )
                receipts.extend(etf_receipts)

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
                "etf_parking_mode": etf_mode,
                "nav_snapshot": nav_point,
            }

    def get_etf_parking_mode(self, account_id: str = "default_paper") -> str:
        from app.db.models import TrancheState

        with self.sqlite.session_scope() as session:
            row = session.get(TrancheState, account_id)
            mode = str(row.etf_parking_mode or "off") if row is not None else "off"
            return mode if mode in ("off", "money_only", "domestic_bond_gold", "global_safe_haven") else "off"

    def set_etf_parking_mode(self, mode: str, account_id: str = "default_paper") -> dict:
        from app.db.models import TrancheState
        from app.strategy.etf_parking import ETF_PARKING_MODE_LABELS

        if mode not in ("off", "money_only", "domestic_bond_gold", "global_safe_haven"):
            raise ValueError(f"Unsupported etf_parking_mode: {mode}")
        with self.sqlite.session_scope() as session:
            row = session.get(TrancheState, account_id)
            if row is None:
                row = TrancheState(account_id=account_id, etf_parking_mode=mode)
                session.add(row)
            else:
                row.etf_parking_mode = mode
            session.flush()
            return {
                "account_id": account_id,
                "etf_parking_mode": mode,
                "mode_label": ETF_PARKING_MODE_LABELS.get(mode, mode),
                "etf_last_rotate_date": str(row.etf_last_rotate_date or ""),
            }

    def _rebalance_etf_parking_sleeve(
        self,
        account_id: str,
        mode: str,
        fetch_live_quotes: bool = True,
        override_mode: str | None = None,
    ) -> list[dict]:
        """Execute strictly disciplined low-churn safe-haven ETF parking (trigger >=20%, deadband >=10%, 20d rotation)."""
        from app.core.constants import CORE_ETF_META_MAP, SAFE_HAVEN_ETF_CODES, is_safe_haven_etf
        from app.db.models import TrancheState
        from app.strategy.etf_parking import EtfParkingConfig, build_live_etf_parking_snapshot

        cfg = EtfParkingConfig(mode=mode)  # type: ignore[arg-type]
        state = self.gateway.paper.get_account_state(account_id)
        if not state:
            return []
        total_equity = max(float(state["account"]["total_equity"]), 1.0)
        cash = float(state["account"]["cash"])
        etf_pos = {p["ts_code"]: p for p in state["positions"] if is_safe_haven_etf(p["ts_code"]) and int(p["total_shares"]) > 0}
        cur_etf_mv = sum(float(p["market_value"]) for p in etf_pos.values())
        non_stock_frac = (cash + cur_etf_mv) / total_equity
        cur_etf_frac = cur_etf_mv / total_equity
        parkable_frac = max(0.0, non_stock_frac - cfg.cash_buffer_pct)

        today_d = today_cn()
        with self.sqlite.session_scope() as session:
            trow = session.get(TrancheState, account_id)
            last_etf_rot = str(trow.etf_last_rotate_date or "") if trow is not None else ""

        days_since_rot = cfg.rebalance_interval
        if last_etf_rot:
            try:
                last_d = date.fromisoformat(last_etf_rot[:10])
                cnt_d = self.db.query_scalar(
                    "SELECT COUNT(*) FROM trade_calendar WHERE is_open = TRUE AND trade_date > ? AND trade_date <= ?",
                    [last_d, today_d],
                )
                days_since_rot = int(cnt_d) if cnt_d is not None else max(0, (today_d - last_d).days)
            except Exception:  # noqa: BLE001
                days_since_rot = cfg.rebalance_interval

        want_deploy = (non_stock_frac >= cfg.min_idle_trigger) and (parkable_frac - cur_etf_frac >= cfg.resize_deadband)
        want_rotate = (days_since_rot >= cfg.rebalance_interval) and (cur_etf_frac >= 0.12)
        if not (want_deploy or want_rotate):
            return []

        snap = build_live_etf_parking_snapshot(
            self.db,
            mode=mode,  # type: ignore[arg-type]
            fetch_live_premium=fetch_live_quotes,
            provider=self.sync_service.primary if fetch_live_quotes else None,
        )
        if not snap.get("synced") or not snap.get("target_weights"):
            return []

        tgt_frac = parkable_frac if want_deploy else min(cur_etf_frac, parkable_frac)
        tw_map: dict[str, float] = {c: float(w) * tgt_frac for c, w in snap["target_weights"].items() if float(w) > 0}

        # Check deadband across all target & held ETFs before submitting any order
        all_etfs = sorted(set(tw_map.keys()) | set(etf_pos.keys()))
        delta_sum = 0.0
        for c in all_etfs:
            cur_v = float(etf_pos[c]["market_value"]) if c in etf_pos else 0.0
            des_v = total_equity * tw_map.get(c, 0.0)
            delta_sum += abs(des_v - cur_v)
        if delta_sum / total_equity < cfg.resize_deadband:
            return []

        etf_q_df = self.sync_service.snapshot_top(all_etfs, max_n=20) if fetch_live_quotes else pd.DataFrame()
        etf_q_map = {str(r["ts_code"]): r.to_dict() for _, r in etf_q_df.iterrows()} if not etf_q_df.empty else {}
        item_reason = {it["ts_code"]: it.get("reason", "") for it in snap.get("items", [])}

        def _etf_quote(code: str) -> tuple[float, float, float, float, float]:
            q = etf_q_map.get(code, {})
            if q and pd.notna(q.get("last_price")) and float(q["last_price"]) > 0:
                lp = float(q["last_price"])
                pc = float(q.get("pre_close") or lp)
                b1 = float(q.get("bid1") or lp)
                a1 = float(q.get("ask1") or lp)
                vol = float(q.get("volume") or 1e8)
                return lp, pc, b1, a1, vol
            row = self.db.query_df(
                "SELECT close, pre_close, volume FROM etf_daily_bars WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1",
                [code],
            )
            if not row.empty:
                lp = float(row["close"].iloc[0])
                pc = float(row["pre_close"].iloc[0]) if pd.notna(row["pre_close"].iloc[0]) else lp
                vol = float(row["volume"].iloc[0]) if pd.notna(row["volume"].iloc[0]) else 1e8
                return lp, pc, lp, lp, vol
            return 0.0, 0.0, 0.0, 0.0, 0.0

        etf_receipts: list[dict] = []
        # 1) SELL overweight / rotated-out ETFs first
        for c, pos in list(etf_pos.items()):
            des_v = total_equity * tw_map.get(c, 0.0)
            cur_v = float(pos["market_value"])
            if cur_v - des_v <= max(500.0, total_equity * 0.02):
                continue
            lp, pc, b1, a1, vol = _etf_quote(c)
            if lp <= 0 or int(pos["sellable_shares"]) <= 0:
                continue
            sell_qty = int(pos["sellable_shares"]) if des_v < lp * LOT_SIZE else min(int(pos["sellable_shares"]), round_buy_lots(int((cur_v - des_v) / lp)))
            if sell_qty <= 0:
                continue
            req_s = OrderRequest(
                account_id=account_id,
                ts_code=c,
                name=str(CORE_ETF_META_MAP.get(c, {}).get("name", pos["name"])),
                sw_l1_name="避险ETF",
                side="SELL",
                qty=sell_qty,
                ref_price=lp,
                pre_close=pc,
                bid1=b1,
                ask1=a1,
                volume=vol,
                is_suspended=bool(vol <= 0),
                reason_summary=f"避险ETF低频轮动卖出 ({mode}): {item_reason.get(c, '调出')}",
            )
            etf_receipts.append(self.gateway.submit_order(req_s, override_mode=override_mode).to_dict())

        # 2) BUY underweight / target safe-haven ETFs
        state = self.gateway.paper.get_account_state(account_id)
        total_equity = max(float(state["account"]["total_equity"]), 1.0)
        pos_map2 = {p["ts_code"]: p for p in state["positions"]}
        for c, tw in tw_map.items():
            cur_v = float(pos_map2[c]["market_value"]) if c in pos_map2 else 0.0
            des_v = total_equity * tw
            if des_v - cur_v <= max(500.0, total_equity * 0.02):
                continue
            lp, pc, b1, a1, vol = _etf_quote(c)
            if lp <= 0:
                continue
            buy_qty = round_buy_lots(int((des_v - cur_v) / (lp * 1.001)))
            if buy_qty < LOT_SIZE:
                continue
            req_b = OrderRequest(
                account_id=account_id,
                ts_code=c,
                name=str(CORE_ETF_META_MAP.get(c, {}).get("name", c)),
                sw_l1_name="避险ETF",
                side="BUY",
                qty=buy_qty,
                ref_price=lp,
                pre_close=pc,
                bid1=b1,
                ask1=a1,
                volume=vol,
                is_suspended=bool(vol <= 0),
                suggested_weight=tw,
                reason_summary=f"避险ETF闲置现金泊车 ({mode}): {item_reason.get(c, '达标配置')}",
            )
            etf_receipts.append(self.gateway.submit_order(req_b, override_mode=override_mode).to_dict())

        if any(r.get("status") in ("FILLED", "PENDING_CONFIRM", "SUBMITTED") for r in etf_receipts):
            with self.sqlite.session_scope() as session:
                trow = session.get(TrancheState, account_id)
                if trow is None:
                    trow = TrancheState(account_id=account_id, etf_parking_mode=mode, etf_last_rotate_date=today_d.isoformat())
                    session.add(trow)
                else:
                    trow.etf_last_rotate_date = today_d.isoformat()
        return etf_receipts

    def mark_to_market_eod(self, account_id: str = "default_paper") -> dict:
        """Revalue all paper positions (stocks via daily_bars, ETFs via etf_daily_bars) before NAV booking."""
        from app.core.constants import is_etf_code

        self.apply_corporate_actions(account_id=account_id)
        with self.gateway.risk.get_account_lock(account_id):
            with self.sqlite.session_scope() as session:
                acct = session.get(PaperAccount, account_id)
                if acct is None:
                    return {}
                positions = session.query(PaperPosition).filter(PaperPosition.account_id == account_id).all()
                for p in positions:
                    etf_pos = is_etf_code(p.ts_code)
                    tbl = "etf_daily_bars" if etf_pos else "daily_bars"
                    last_c = self.db.query_scalar(
                        f"SELECT close FROM {tbl} WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1",
                        [p.ts_code],
                    )
                    if last_c is not None and float(last_c) > 0:
                        px = round(float(last_c), 3 if etf_pos else 2)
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

            def _load_index_map(index_code: str) -> dict[date, float]:
                df = self.db.query_df(
                    "SELECT trade_date, close FROM index_daily WHERE index_code = ? AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
                    [index_code, first_date, nav_date],
                )
                out: dict[date, float] = {}
                if not df.empty:
                    for _, row in df.iterrows():
                        if pd.notna(row["close"]) and float(row["close"]) > 0:
                            out[pd.to_datetime(row["trade_date"]).date()] = float(row["close"])
                return out

            idx1000_map = _load_index_map(BENCHMARK_CSI1000)
            idx300_map = _load_index_map(BENCHMARK_CSI300)

            # If DuckDB index_daily doesn't yet have nav_date (e.g. intraday 14:40 or after cache clear),
            # fetch targeted real-time spot for CSI1000 & CSI300 so benchmark NEVER lags by 1 trading day.
            missing_live = [
                code
                for code, mp in ((BENCHMARK_CSI1000, idx1000_map), (BENCHMARK_CSI300, idx300_map))
                if (nav_date not in mp) and (code not in live_idx_prices)
            ]
            if missing_live and nav_date == today:
                try:
                    spot_idx = self.sync_service.primary.get_realtime_spot(missing_live)
                    if spot_idx is not None and not spot_idx.empty:
                        for _, sr in spot_idx.iterrows():
                            sc = str(sr["ts_code"])
                            lp = float(sr["last_price"]) if pd.notna(sr.get("last_price")) else 0.0
                            if lp > 0:
                                live_idx_prices[sc] = lp
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Targeted live index quote lookup skipped: %s", exc)

            def _bench_cum_on(index_code: str, mp: dict[date, float], target_d: date) -> float:
                if not mp:
                    return 0.0
                sorted_dates = sorted(mp.keys())
                start_c = mp[sorted_dates[0]]
                if start_c <= 0:
                    return 0.0
                if target_d in mp:
                    return round(float(mp[target_d] / start_c - 1.0), 6)
                if target_d == nav_date:
                    live_c = live_idx_prices.get(index_code)
                    if live_c is not None and live_c > 0:
                        return round(float(live_c / start_c - 1.0), 6)
                prior = [d for d in sorted_dates if d <= target_d]
                if len(prior) >= 2:
                    return round(float(mp[prior[-1]] / start_c - 1.0), 6)
                return 0.0

            # Reconcile prior PaperNavDaily rows once finalized EOD index_daily bars exist
            for pr in prev_rows:
                if pr.trade_date in idx1000_map:
                    true_1000 = _bench_cum_on(BENCHMARK_CSI1000, idx1000_map, pr.trade_date)
                    if abs(float(pr.csi1000_cum_return or 0.0) - true_1000) > 1e-6:
                        pr.csi1000_cum_return = true_1000
                        pr.excess_return_1000 = round(float(pr.cum_return or 0.0) - true_1000, 6)
                if pr.trade_date in idx300_map:
                    true_300 = _bench_cum_on(BENCHMARK_CSI300, idx300_map, pr.trade_date)
                    if abs(float(pr.csi300_cum_return or 0.0) - true_300) > 1e-6:
                        pr.csi300_cum_return = true_300

            b1000 = _bench_cum_on(BENCHMARK_CSI1000, idx1000_map, nav_date)
            b300 = _bench_cum_on(BENCHMARK_CSI300, idx300_map, nav_date)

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
