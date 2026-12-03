"""Unified pre-trade RiskMiddleware (Guardrail #4).

Every order destined for PaperBrokerAdapter, AssistedSignalAdapter or CompliantQMTAdapter
MUST pass through RiskMiddleware.check_and_route() before reaching any execution adapter.
Checks:
  1. Order frequency rate limiting (sliding 1-minute & daily counters)
  2. Portfolio drawdown circuit breaker (blocks BUY when HALTED, halves single cap on WARNING)
  3. Basic A-share sanity (100-share lots for BUY, T+1 sellable check for SELL, price > 0)
  4. Single-stock position weight cap (default <= 12%)
  5. Shenwan L1 industry concentration cap (default <= 25%)
Every decision (PASS / REJECT / CLIPPED) is persisted to SQLite risk_audit_logs.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass

from app.broker.base import BaseBrokerAdapter, OrderReceipt, OrderRequest
from app.core.calendar import today_cn
from app.core.constants import (
    DEFAULT_WARN_EXPOSURE_MULT,
    LOT_SIZE,
    is_cross_border_etf,
    is_etf_code,
    is_money_etf,
    is_safe_haven_etf,
)
from app.core.logging import get_logger
from app.db.models import PaperAccount, PaperOrder, PaperPosition, RiskAuditLog, RiskConfig
from app.db.sqlite_client import SQLiteDatabase, get_sqlite_db

logger = get_logger(__name__)


@dataclass
class RiskCheckResult:
    passed: bool
    decision: str         # PASS / REJECT / CLIPPED
    rule_name: str
    reason: str
    detail: dict


class RiskMiddleware:
    """Pre-trade risk enforcement & audit middleware wrapping all broker adapters."""

    def __init__(self, sqlite_db: SQLiteDatabase | None = None) -> None:
        self.sqlite = sqlite_db or get_sqlite_db()
        self._lock = threading.Lock()
        self._acct_locks_guard = threading.Lock()
        self._acct_locks: dict[str, threading.RLock] = {}
        self._minute_window: deque[float] = deque()
        self._day_key: str = ""
        self._day_count: int = 0

    def get_account_lock(self, account_id: str) -> threading.RLock:
        with self._acct_locks_guard:
            lk = self._acct_locks.get(account_id)
            if lk is None:
                lk = threading.RLock()
                self._acct_locks[account_id] = lk
            return lk

    def reset_rate_counters(self) -> None:
        with self._lock:
            self._minute_window.clear()
            self._day_count = 0

    def get_config(self) -> dict:
        with self.sqlite.session_scope() as session:
            cfg = session.get(RiskConfig, 1)
            if cfg is None:
                cfg = RiskConfig(id=1)
                session.add(cfg)
                session.flush()
            return {
                "max_single_weight": cfg.max_single_weight,
                "max_industry_weight": cfg.max_industry_weight,
                "stock_hard_stop_pct": cfg.stock_hard_stop_pct,
                "stock_atr_mult": cfg.stock_atr_mult,
                "drawdown_warn_pct": cfg.drawdown_warn_pct,
                "drawdown_halt_pct": cfg.drawdown_halt_pct,
                "max_orders_per_min": cfg.max_orders_per_min,
                "max_orders_per_day": cfg.max_orders_per_day,
            }

    def update_config(self, updates: dict) -> dict:
        allowed = {
            "max_single_weight", "max_industry_weight", "stock_hard_stop_pct", "stock_atr_mult",
            "drawdown_warn_pct", "drawdown_halt_pct", "max_orders_per_min", "max_orders_per_day",
        }
        with self.sqlite.session_scope() as session:
            cfg = session.get(RiskConfig, 1)
            if cfg is None:
                cfg = RiskConfig(id=1)
                session.add(cfg)
            for k, v in updates.items():
                if k in allowed and v is not None:
                    setattr(cfg, k, v)
            session.flush()
        return self.get_config()

    def _log_audit(self, order_id: str, req: OrderRequest, res: RiskCheckResult) -> None:
        with self.sqlite.session_scope() as session:
            session.add(
                RiskAuditLog(
                    order_id=order_id,
                    ts_code=req.ts_code,
                    side=req.side,
                    rule_name=res.rule_name,
                    decision=res.decision,
                    detail_json=json.dumps({"reason": res.reason, **res.detail}, ensure_ascii=False),
                )
            )

    def _check_rate_limit(self, max_per_min: int, max_per_day: int) -> RiskCheckResult | None:
        now = time.monotonic()
        today_key = today_cn().isoformat()
        with self._lock:
            if self._day_key != today_key:
                self._day_key = today_key
                self._day_count = 0
            while self._minute_window and now - self._minute_window[0] > 60.0:
                self._minute_window.popleft()
            if len(self._minute_window) >= max_per_min:
                return RiskCheckResult(
                    False, "REJECT", "RATE_LIMIT_MINUTE",
                    f"1分钟报撤单频率超限 ({len(self._minute_window)}/{max_per_min})",
                    {"count_1m": len(self._minute_window), "limit_1m": max_per_min},
                )
            if self._day_count >= max_per_day:
                return RiskCheckResult(
                    False, "REJECT", "RATE_LIMIT_DAILY",
                    f"当日报撤单总次数超限 ({self._day_count}/{max_per_day})",
                    {"count_day": self._day_count, "limit_day": max_per_day},
                )
            self._minute_window.append(now)
            self._day_count += 1
        return None

    def validate(self, req: OrderRequest, order_id: str = "") -> RiskCheckResult:
        cfg = self.get_config()

        # 1) Order frequency rate limit
        rate_err = self._check_rate_limit(cfg["max_orders_per_min"], cfg["max_orders_per_day"])
        if rate_err is not None:
            self._log_audit(order_id, req, rate_err)
            return rate_err

        # 2) Basic order validity
        if req.ref_price <= 0 or req.qty <= 0:
            res = RiskCheckResult(
                False, "REJECT", "ORDER_SANITY",
                f"无效委托价格({req.ref_price})或数量({req.qty})",
                {"ref_price": req.ref_price, "qty": req.qty},
            )
            self._log_audit(order_id, req, res)
            return res

        if req.side == "BUY" and (req.qty < LOT_SIZE or req.qty % LOT_SIZE != 0):
            res = RiskCheckResult(
                False, "REJECT", "LOT_SIZE_RULE",
                f"A股买入数量必须为100股整数倍，当前委托 {req.qty} 股",
                {"qty": req.qty, "lot_size": LOT_SIZE},
            )
            self._log_audit(order_id, req, res)
            return res

        # Load current account, positions & staged PENDING_CONFIRM orders in a single non-nested session
        res: RiskCheckResult | None = None
        with self.sqlite.session_scope() as session:
            acct = session.get(PaperAccount, req.account_id)
            if acct is None:
                res = RiskCheckResult(False, "REJECT", "ACCOUNT_NOT_FOUND", f"账户不存在: {req.account_id}", {})
            else:
                positions = session.query(PaperPosition).filter(PaperPosition.account_id == req.account_id).all()
                pos_map = {p.ts_code: p for p in positions}
                pending_buys = (
                    session.query(PaperOrder)
                    .filter(
                        PaperOrder.account_id == req.account_id,
                        PaperOrder.status.in_(("PENDING_CONFIRM", "SUBMITTED")),
                        PaperOrder.side == "BUY",
                    )
                    .all()
                )
                pending_sells = (
                    session.query(PaperOrder)
                    .filter(
                        PaperOrder.account_id == req.account_id,
                        PaperOrder.status.in_(("PENDING_CONFIRM", "SUBMITTED")),
                        PaperOrder.side == "SELL",
                        PaperOrder.ts_code == req.ts_code,
                    )
                    .all()
                    if req.side == "SELL"
                    else []
                )
                total_equity = max(float(acct.total_equity), float(acct.cash), 1.0)
                cur_dd = float(acct.current_drawdown)
                fuse = str(acct.fuse_status)

                # 3) SELL checks (always permitted even under drawdown fuse so exposure can be reduced,
                #    strictly enforces position existence, T+1 sellable shares & staged pending sells)
                if req.side == "SELL":
                    pos = pos_map.get(req.ts_code)
                    staged_sell_qty = sum(int(o.request_qty or 0) for o in pending_sells)
                    if pos is None or pos.total_shares <= 0:
                        res = RiskCheckResult(
                            False, "REJECT", "NO_POSITION_PRECHECK",
                            f"账户未持有 {req.ts_code}，禁止裸卖空/无持仓卖出",
                            {"request_qty": req.qty},
                        )
                    elif pos.sellable_shares <= 0 or (req.qty + staged_sell_qty) > pos.sellable_shares:
                        avail_sell = max(0, int(pos.sellable_shares) - staged_sell_qty)
                        res = RiskCheckResult(
                            False, "REJECT", "T_PLUS_1_PRECHECK",
                            f"{req.ts_code} T+1 可卖股数不足（申报 {req.qty} + 待成交 {staged_sell_qty} > 可卖 {pos.sellable_shares} / 总持仓 {pos.total_shares}），禁止卖出",
                            {
                                "request_qty": req.qty,
                                "staged_sell_qty": staged_sell_qty,
                                "available_sellable": avail_sell,
                                "total_shares": pos.total_shares,
                                "sellable_shares": pos.sellable_shares,
                            },
                        )
                    else:
                        res = RiskCheckResult(True, "PASS", "PRE_TRADE_OK", "卖出风控放行", {"side": "SELL"})
                # 4) Portfolio drawdown circuit breaker (blocks stock BUY & non-cash/bond ETF BUY)
                elif (fuse == "HALTED" or cur_dd <= -cfg["drawdown_halt_pct"]) and not (
                    is_safe_haven_etf(req.ts_code) and not is_cross_border_etf(req.ts_code)
                ):
                    res = RiskCheckResult(
                        False, "REJECT", "DRAWDOWN_CIRCUIT_BREAKER",
                        f"组合回撤触发熔断 ({cur_dd:.2%} <= -{cfg['drawdown_halt_pct']:.2%})，禁止新增买入",
                        {"current_drawdown": cur_dd, "halt_threshold": -cfg["drawdown_halt_pct"], "fuse_status": fuse},
                    )
                elif is_safe_haven_etf(req.ts_code):
                    # Dedicated Safe-Haven ETF Cash-Parking Caps (never loosens A-share stock 12%/25% redlines!)
                    order_notional = req.qty * req.ref_price
                    existing_mv = float(pos_map[req.ts_code].market_value) if req.ts_code in pos_map else 0.0
                    staged_single_mv = sum(
                        float(o.request_qty) * float(o.limit_price)
                        for o in pending_buys
                        if o.ts_code == req.ts_code
                    )
                    proj_single_w = (existing_mv + staged_single_mv + order_notional) / total_equity
                    etf_single_cap = 0.85 if is_money_etf(req.ts_code) else 0.50
                    existing_etf_mv = sum(float(p.market_value) for p in positions if is_safe_haven_etf(p.ts_code))
                    staged_etf_mv = sum(
                        float(o.request_qty) * float(o.limit_price)
                        for o in pending_buys
                        if is_safe_haven_etf(o.ts_code)
                    )
                    proj_etf_sleeve_w = (existing_etf_mv + staged_etf_mv + order_notional) / total_equity
                    if proj_single_w > etf_single_cap + 1e-4:
                        res = RiskCheckResult(
                            False, "REJECT", "SAFE_HAVEN_ETF_SINGLE_CAP",
                            f"避险 ETF {req.ts_code} 买入后占比 {proj_single_w:.2%} 超出上限 {etf_single_cap:.2%}",
                            {"projected_weight": round(proj_single_w, 4), "limit": etf_single_cap},
                        )
                    elif proj_etf_sleeve_w > 0.90 + 1e-4:
                        res = RiskCheckResult(
                            False, "REJECT", "SAFE_HAVEN_ETF_SLEEVE_CAP",
                            f"避险 ETF 泊车总仓位 {proj_etf_sleeve_w:.2%} 超出上限 90.00%",
                            {"projected_etf_sleeve": round(proj_etf_sleeve_w, 4), "limit": 0.90},
                        )
                    else:
                        res = RiskCheckResult(
                            True, "PASS", "SAFE_HAVEN_ETF_OK", "避险 ETF 现金泊车前置风控通过",
                            {
                                "projected_single_weight": round(proj_single_w, 4),
                                "projected_etf_sleeve": round(proj_etf_sleeve_w, 4),
                                "is_safe_haven_etf": True,
                            },
                        )
                else:
                    order_notional = req.qty * req.ref_price
                    in_warn = (fuse == "WARNING") or (cur_dd <= -cfg["drawdown_warn_pct"])

                    # 5) Single-stock weight cap (includes staged PENDING_CONFIRM BUYs; scaled 0.70x under WARNING)
                    eff_single_cap = cfg["max_single_weight"] * (DEFAULT_WARN_EXPOSURE_MULT if in_warn else 1.0)
                    existing_mv = float(pos_map[req.ts_code].market_value) if req.ts_code in pos_map else 0.0
                    staged_single_mv = sum(
                        float(o.request_qty) * float(o.limit_price)
                        for o in pending_buys
                        if o.ts_code == req.ts_code
                    )
                    proj_single_w = (existing_mv + staged_single_mv + order_notional) / total_equity
                    if proj_single_w > eff_single_cap + 1e-4:
                        res = RiskCheckResult(
                            False, "REJECT", "SINGLE_STOCK_CAP",
                            f"{req.ts_code} 买入后单票仓位 {proj_single_w:.2%} 超出上限 {eff_single_cap:.2%}",
                            {"projected_weight": round(proj_single_w, 4), "limit": eff_single_cap, "fuse_status": fuse},
                        )
                    else:
                        # 6) Shenwan L1 industry concentration cap (includes staged PENDING_CONFIRM BUYs)
                        ind_name = req.sw_l1_name or "未分类"
                        existing_ind_mv = sum(
                            float(p.market_value) for p in positions if (p.sw_l1_name or "未分类") == ind_name
                        )
                        staged_ind_mv = sum(
                            float(o.request_qty) * float(o.limit_price)
                            for o in pending_buys
                            if (o.sw_l1_name or "未分类") == ind_name
                        )
                        proj_ind_w = (existing_ind_mv + staged_ind_mv + order_notional) / total_equity
                        if proj_ind_w > cfg["max_industry_weight"] + 1e-4:
                            res = RiskCheckResult(
                                False, "REJECT", "INDUSTRY_CONCENTRATION_CAP",
                                f"行业[{ind_name}]买入后集中度 {proj_ind_w:.2%} 超出上限 {cfg['max_industry_weight']:.2%}",
                                {"industry": ind_name, "projected_weight": round(proj_ind_w, 4), "limit": cfg["max_industry_weight"]},
                            )
                        else:
                            res = RiskCheckResult(
                                True, "PASS", "PRE_TRADE_OK", "前置风控全部通过",
                                {
                                    "projected_single_weight": round(proj_single_w, 4),
                                    "projected_industry_weight": round(proj_ind_w, 4),
                                    "current_drawdown": round(cur_dd, 4),
                                },
                            )

        assert res is not None
        self._log_audit(order_id, req, res)
        return res

    def execute(self, adapter: BaseBrokerAdapter, req: OrderRequest) -> OrderReceipt:
        """Atomically validate through RiskMiddleware & submit under a per-account lock (no TOCTOU race)."""
        acct_lock = self.get_account_lock(req.account_id)
        with acct_lock:
            pre_id = f"ord_{uuid.uuid4().hex[:12]}"
            check = self.validate(req, order_id=pre_id)
            if not check.passed:
                logger.warning("RiskMiddleware REJECTED %s %s qty=%d: %s", req.side, req.ts_code, req.qty, check.reason)
                return OrderReceipt(
                    order_id=pre_id,
                    ts_code=req.ts_code,
                    side=req.side,
                    broker_mode=adapter.mode,
                    status="REJECTED_RISK",
                    requested_qty=req.qty,
                    reject_reason=f"[{check.rule_name}] {check.reason}",
                    extra={"risk_detail": check.detail},
                )
            return adapter.submit_order(req)

    def validate_and_cancel(self, adapter: BaseBrokerAdapter, order_id: str) -> dict:
        """Apply rate limiting, per-account locking & audit logging before cancelling an order."""
        acct_id = "default_paper"
        ts_code = ""
        name = ""
        sw_l1 = ""
        side = "SELL"
        with self.sqlite.session_scope() as session:
            row = session.get(PaperOrder, order_id)
            if row is not None:
                acct_id = str(row.account_id or "default_paper")
                ts_code = str(row.ts_code or "")
                name = str(row.name or "")
                sw_l1 = str(row.sw_l1_name or "")
                side = str(row.side or "SELL")

        audit_req = OrderRequest(
            account_id=acct_id,
            ts_code=ts_code,
            name=name,
            sw_l1_name=sw_l1,
            side=side,  # type: ignore[arg-type]
            qty=0,
            ref_price=0.0,
        )
        with self.get_account_lock(acct_id):
            cfg = self.get_config()
            rate_err = self._check_rate_limit(cfg["max_orders_per_min"], cfg["max_orders_per_day"])
            if rate_err is not None:
                self._log_audit(order_id, audit_req, rate_err)
                return {"ok": False, "order_id": order_id, "reason": f"[{rate_err.rule_name}] {rate_err.reason}"}
            res = adapter.cancel_order(order_id)
            audit = RiskCheckResult(
                bool(res.get("ok")),
                "PASS" if res.get("ok") else "REJECT",
                "ORDER_CANCEL",
                "撤单完成" if res.get("ok") else str(res.get("reason", "撤单失败")),
                {"mode": adapter.mode},
            )
            self._log_audit(order_id, audit_req, audit)
            return res

    def get_audit_logs(self, limit: int = 100) -> list[dict]:
        with self.sqlite.session_scope() as session:
            rows = session.query(RiskAuditLog).order_by(RiskAuditLog.timestamp.desc()).limit(limit).all()
            return [
                {
                    "id": r.id,
                    "timestamp": r.timestamp.isoformat(),
                    "order_id": r.order_id,
                    "ts_code": r.ts_code,
                    "side": r.side,
                    "rule_name": r.rule_name,
                    "decision": r.decision,
                    "detail": json.loads(r.detail_json or "{}"),
                }
                for r in rows
            ]
