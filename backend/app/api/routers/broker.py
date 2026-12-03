"""Broker Gateway (Paper / Assisted / Compliant QMT) & Pre-Trade RiskMiddleware endpoints."""

from __future__ import annotations

import json
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from app.api.ws_manager import ws_manager
from app.broker.base import OrderRequest
from app.broker.gateway import BrokerGateway, get_broker_gateway
from app.core.calendar import today_cn
from app.core.constants import calc_limit_prices, normalize_ts_code
from app.db.duckdb_client import get_duckdb
from app.db.models import PaperAccount, RiskAuditLog
from app.db.sqlite_client import get_sqlite_db
from app.factors.service import to_jsonable

router = APIRouter(tags=["Broker & Risk Control"])


class BrokerConfigUpdate(BaseModel):
    active_mode: str | None = Field(default=None, pattern="^(PAPER|ASSISTED|QMT)$")
    wecom_webhook_url: str | None = None
    dingtalk_webhook_url: str | None = None
    dingtalk_secret: str | None = None
    qmt_userdata_path: str | None = None
    qmt_account_id: str | None = None
    qmt_dry_run: bool | None = None


class RiskConfigUpdate(BaseModel):
    max_single_weight: float | None = Field(default=None, ge=0.02, le=0.50)
    max_industry_weight: float | None = Field(default=None, ge=0.05, le=0.80)
    stock_hard_stop_pct: float | None = Field(default=None, ge=0.02, le=0.30)
    stock_atr_mult: float | None = Field(default=None, ge=0.5, le=6.0)
    drawdown_warn_pct: float | None = Field(default=None, ge=0.02, le=0.30)
    drawdown_halt_pct: float | None = Field(default=None, ge=0.05, le=0.40)
    max_orders_per_min: int | None = Field(default=None, ge=1, le=200)
    max_orders_per_day: int | None = Field(default=None, ge=1, le=2000)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> "RiskConfigUpdate":
        if (
            self.drawdown_warn_pct is not None
            and self.drawdown_halt_pct is not None
            and self.drawdown_warn_pct >= self.drawdown_halt_pct
        ):
            raise ValueError("drawdown_warn_pct 必须严格小于 drawdown_halt_pct")
        return self


class ConfirmFillRequest(BaseModel):
    filled_qty: int = Field(gt=0)
    avg_fill_price: float = Field(gt=0)
    commission: float | None = Field(default=None, ge=0)
    stamp_duty: float | None = Field(default=None, ge=0)
    transfer_fee: float | None = Field(default=None, ge=0)


class ManualOrderRequest(BaseModel):
    ts_code: str
    side: str = Field(pattern="^(BUY|SELL)$")
    qty: int = Field(gt=0)
    ref_price: float | None = None
    reason_summary: str = "人工通过工作台下单"


def _gateway() -> BrokerGateway:
    return get_broker_gateway(
        get_sqlite_db(),
        on_stage_order=lambda payload: ws_manager.broadcast_threadsafe("assisted_order", payload),
    )


@router.get("/broker/config")
def get_broker_config() -> dict:
    return to_jsonable(_gateway().get_config())


@router.put("/broker/config")
def update_broker_config(req: BrokerConfigUpdate) -> dict:
    cfg = _gateway().update_config(req.model_dump(exclude_none=True))
    ws_manager.broadcast_threadsafe("broker_config", to_jsonable({"active_mode": cfg["active_mode"]}))
    return to_jsonable(cfg)


@router.post("/broker/webhook/test")
def test_broker_webhooks() -> dict:
    return to_jsonable({"results": _gateway().test_webhooks()})


@router.get("/broker/assisted/pending")
def list_assisted_pending() -> list[dict]:
    return to_jsonable(_gateway().assisted.list_pending())


@router.post("/broker/assisted/{order_id}/confirm-fill")
def confirm_assisted_fill(order_id: str, req: ConfirmFillRequest) -> dict:
    gw = _gateway()
    try:
        with gw.risk.get_account_lock("default_paper"):
            res = gw.assisted.confirm_manual_fill(
                order_id=order_id,
                filled_qty=req.filled_qty,
                avg_fill_price=req.avg_fill_price,
                commission=req.commission,
                stamp_duty=req.stamp_duty,
                transfer_fee=req.transfer_fee,
            )
        ws_manager.broadcast_threadsafe("paper_nav", gw.paper.get_account_state().get("account", {}))
        return to_jsonable(res)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/broker/assisted/{order_id}/cancel")
def cancel_assisted_order(order_id: str) -> dict:
    return to_jsonable(_gateway().cancel_order(order_id, override_mode="ASSISTED"))


@router.post("/broker/manual-order")
def submit_manual_order(req: ManualOrderRequest) -> dict:
    """Route a manual workbench order through RiskMiddleware -> active BrokerAdapter."""
    from app.core.constants import is_etf_code, is_safe_haven_etf

    code = normalize_ts_code(req.ts_code)
    db = get_duckdb()
    if is_etf_code(code):
        ebasic = db.query_df("SELECT name, category FROM etf_basic WHERE ts_code = ?", [code])
        name = str(ebasic.iloc[0]["name"]) if not ebasic.empty else code
        ind = "避险ETF" if is_safe_haven_etf(code) else "宽基ETF"
        basic_is_st = False
        last_bar = db.query_df(
            "SELECT open, high, low, close, pre_close, volume, FALSE AS is_st, (volume <= 0) AS is_suspended, "
            "NULL AS limit_up, NULL AS limit_down "
            "FROM etf_daily_bars WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1",
            [code],
        )
    else:
        basic = db.query_df("SELECT name, sw_l1_name, is_st_latest FROM stock_basic WHERE ts_code = ?", [code])
        name = str(basic.iloc[0]["name"]) if not basic.empty else code
        ind = str(basic.iloc[0]["sw_l1_name"]) if not basic.empty else "未分类"
        basic_is_st = bool(basic.iloc[0]["is_st_latest"]) if (not basic.empty and pd.notna(basic.iloc[0]["is_st_latest"])) else ("ST" in name.upper())
        last_bar = db.query_df(
            "SELECT open, high, low, close, pre_close, volume, is_st, is_suspended, limit_up, limit_down "
            "FROM daily_bars WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1",
            [code],
        )

    def _fval(row, col: str, default: float) -> float:
        v = row[col]
        return float(v) if pd.notna(v) and float(v) > 0 else default

    if not last_bar.empty:
        r = last_bar.iloc[0]
        close_px = _fval(r, "close", 0.0)
        px = float(req.ref_price) if (req.ref_price is not None and req.ref_price > 0) else close_px
        if px <= 0:
            raise HTTPException(status_code=400, detail=f"找不到 {code} 有效行情价格，请指定 ref_price")
        pre_c = _fval(r, "pre_close", px)
        open_p = _fval(r, "open", px)
        high_p = _fval(r, "high", px)
        low_p = _fval(r, "low", px)
        vol = float(r["volume"]) if pd.notna(r["volume"]) else 0.0
        is_st = bool(r["is_st"]) if pd.notna(r["is_st"]) else basic_is_st
        is_susp = bool(r["is_suspended"]) if pd.notna(r["is_suspended"]) else (vol <= 0)
        lu = _fval(r, "limit_up", 0.0)
        ld = _fval(r, "limit_down", 0.0)
        if (lu <= 0 or ld <= 0) and pre_c > 0:
            lu, ld = calc_limit_prices(pre_c, code, is_st)
    elif req.ref_price is not None and req.ref_price > 0:
        px = float(req.ref_price)
        pre_c = px
        open_p = high_p = low_p = px
        vol = 100_000.0
        is_st = basic_is_st
        is_susp = False
        lu, ld = calc_limit_prices(pre_c, code, is_st)
    else:
        raise HTTPException(status_code=400, detail=f"找不到 {code} 行情价格，请指定 ref_price")

    order_req = OrderRequest(
        account_id="default_paper",
        ts_code=code,
        name=name,
        sw_l1_name=ind,
        side=req.side,  # type: ignore[arg-type]
        qty=req.qty,
        ref_price=px,
        pre_close=pre_c,
        open_price=open_p,
        high_price=high_p,
        low_price=low_p,
        volume=vol,
        is_st=is_st,
        is_suspended=is_susp,
        limit_up=lu,
        limit_down=ld,
        ask1=px,
        bid1=px,
        reason_summary=req.reason_summary,
    )
    gw = _gateway()
    receipt = gw.submit_order(order_req)
    if receipt.status == "FILLED":
        ws_manager.broadcast_threadsafe("paper_nav", to_jsonable(gw.paper.get_account_state().get("account", {})))
    return to_jsonable(receipt.to_dict())


@router.get("/risk/config")
def get_risk_config() -> dict:
    return to_jsonable(_gateway().risk.get_config())


@router.put("/risk/config")
def update_risk_config(req: RiskConfigUpdate) -> dict:
    updates = req.model_dump(exclude_none=True)
    cur = _gateway().risk.get_config()
    eff_warn = float(updates.get("drawdown_warn_pct", cur["drawdown_warn_pct"]))
    eff_halt = float(updates.get("drawdown_halt_pct", cur["drawdown_halt_pct"]))
    if eff_warn >= eff_halt:
        raise HTTPException(status_code=400, detail="drawdown_warn_pct 必须严格小于 drawdown_halt_pct")
    return to_jsonable(_gateway().risk.update_config(updates))


@router.post("/risk/fuse-reset")
def reset_drawdown_fuse() -> dict:
    sqlite = get_sqlite_db()
    gw = _gateway()
    today_s = today_cn().isoformat()
    with gw.risk.get_account_lock("default_paper"):
        with sqlite.session_scope() as session:
            acct = session.get(PaperAccount, "default_paper")
            if acct is None:
                raise HTTPException(status_code=404, detail="default_paper account not found")
            prev_status = str(acct.fuse_status)
            prev_peak = float(acct.peak_equity)
            acct.fuse_status = "NORMAL"
            acct.peak_equity = round(float(acct.total_equity), 2)
            acct.current_drawdown = 0.0
            acct.fuse_reset_date = today_s
            acct.fuse_state_json = ""
            session.add(
                RiskAuditLog(
                    order_id="",
                    ts_code="",
                    side="RESET",
                    rule_name="FUSE_MANUAL_RESET",
                    decision="PASS",
                    detail_json=json.dumps(
                        {
                            "prev_status": prev_status,
                            "prev_peak_equity": prev_peak,
                            "reanchored_peak_equity": acct.peak_equity,
                            "fuse_reset_date": today_s,
                        },
                        ensure_ascii=False,
                    ),
                )
            )
            session.flush()
            result = {
                "ok": True,
                "fuse_status": acct.fuse_status,
                "total_equity": acct.total_equity,
                "peak_equity": acct.peak_equity,
                "fuse_reset_date": today_s,
            }
    ws_manager.broadcast_threadsafe("paper_nav", to_jsonable(gw.paper.get_account_state().get("account", {})))
    return result


@router.get("/risk/audit-logs")
def get_risk_audit_logs(limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict]:
    return to_jsonable(_gateway().risk.get_audit_logs(limit=limit))
