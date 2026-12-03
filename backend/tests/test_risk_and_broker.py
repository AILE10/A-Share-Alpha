"""M5 tests: Unified RiskMiddleware interceptions (single stock <=12%, SW industry <=25%,
portfolio drawdown circuit breaker, order rate limiter, lot size), AssistedSignalAdapter
staging & manual fill reconciliation, and CompliantQMTAdapter dry-run & health diagnostics."""

from __future__ import annotations

import pytest

from app.broker.base import OrderRequest
from app.broker.gateway import BrokerGateway
from app.db.models import PaperAccount
from app.db.sqlite_client import SQLiteDatabase


def _make_req(**overrides) -> OrderRequest:
    base = dict(
        account_id="default_paper",
        ts_code="000001.SZ",
        name="平安银行",
        sw_l1_name="银行",
        side="BUY",
        qty=1000,
        ref_price=10.0,
        pre_close=10.0,
        ask1=10.0,
        bid1=9.99,
    )
    base.update(overrides)
    return OrderRequest(**base)


class TestRiskMiddleware:
    def test_single_stock_12pct_cap_blocks_oversized_buy(self, tmp_path):
        sqlite = SQLiteDatabase(tmp_path / "risk1.db", initial_cash=1_000_000.0)
        try:
            gw = BrokerGateway(sqlite)
            # Initial equity = 1,000,000 -> 12% cap = 120,000. Try buying 150,000 -> REJECT!
            res = gw.submit_order(_make_req(qty=15_000, ref_price=10.0), override_mode="PAPER")
            assert res.status == "REJECTED_RISK"
            assert "SINGLE_STOCK_CAP" in res.reject_reason
            logs = gw.risk.get_audit_logs()
            assert any(l["rule_name"] == "SINGLE_STOCK_CAP" and l["decision"] == "REJECT" for l in logs)
        finally:
            sqlite.close()

    def test_industry_25pct_cap_blocks_concentration(self, tmp_path):
        sqlite = SQLiteDatabase(tmp_path / "risk2.db", initial_cash=1_000_000.0)
        try:
            gw = BrokerGateway(sqlite)
            # Buy 100k + 100k in same industry "电子" -> 20% OK; third stock 80k -> 28% > 25% REJECT!
            r1 = gw.submit_order(_make_req(ts_code="002475.SZ", sw_l1_name="电子", qty=10_000, ref_price=10.0), "PAPER")
            r2 = gw.submit_order(_make_req(ts_code="002241.SZ", sw_l1_name="电子", qty=10_000, ref_price=10.0), "PAPER")
            assert r1.status == "FILLED" and r2.status == "FILLED"
            r3 = gw.submit_order(_make_req(ts_code="300750.SZ", sw_l1_name="电子", qty=8_000, ref_price=10.0), "PAPER")
            assert r3.status == "REJECTED_RISK"
            assert "INDUSTRY_CONCENTRATION_CAP" in r3.reject_reason
        finally:
            sqlite.close()

    def test_drawdown_circuit_breaker_halts_buys(self, tmp_path):
        sqlite = SQLiteDatabase(tmp_path / "risk3.db", initial_cash=1_000_000.0)
        try:
            with sqlite.session_scope() as s:
                acct = s.get(PaperAccount, "default_paper")
                acct.current_drawdown = -0.14
                acct.fuse_status = "HALTED"
            gw = BrokerGateway(sqlite)
            res = gw.submit_order(_make_req(qty=1000, ref_price=10.0), "PAPER")
            assert res.status == "REJECTED_RISK"
            assert "DRAWDOWN_CIRCUIT_BREAKER" in res.reject_reason
        finally:
            sqlite.close()

    def test_order_rate_limiter_blocks_burst(self, tmp_path):
        sqlite = SQLiteDatabase(tmp_path / "risk4.db", initial_cash=1_000_000.0)
        try:
            gw = BrokerGateway(sqlite)
            gw.risk.update_config({"max_orders_per_min": 2})
            r1 = gw.submit_order(_make_req(ts_code="000001.SZ", qty=100, ref_price=10.0), "PAPER")
            r2 = gw.submit_order(_make_req(ts_code="000002.SZ", qty=100, ref_price=10.0), "PAPER")
            r3 = gw.submit_order(_make_req(ts_code="000004.SZ", qty=100, ref_price=10.0), "PAPER")
            assert r1.status == "FILLED" and r2.status == "FILLED"
            assert r3.status == "REJECTED_RISK" and "RATE_LIMIT_MINUTE" in r3.reject_reason
        finally:
            sqlite.close()


class TestAssistedAndQMTAdapters:
    def test_assisted_stage_and_manual_fill_reconciliation(self, tmp_path):
        sqlite = SQLiteDatabase(tmp_path / "assist.db", initial_cash=1_000_000.0)
        staged = []
        try:
            gw = BrokerGateway(sqlite, on_stage_order=lambda p: staged.append(p))
            gw.update_config({"active_mode": "ASSISTED"})
            receipt = gw.submit_order(_make_req(qty=2000, ref_price=12.5, sw_l1_name="银行"))
            assert receipt.status == "PENDING_CONFIRM"
            assert len(staged) == 1
            pending = gw.assisted.list_pending()
            assert len(pending) == 1 and pending[0]["order_id"] == receipt.order_id

            # User executes manually in broker app at 12.55 and reconciles fill back
            rec = gw.assisted.confirm_manual_fill(receipt.order_id, filled_qty=2000, avg_fill_price=12.55)
            assert rec["ok"]
            assert len(gw.assisted.list_pending()) == 0
            state = gw.assisted.get_account_state()
            assert len(state["positions"]) == 1
            assert state["positions"][0]["total_shares"] == 2000
            assert state["positions"][0]["avg_cost"] == pytest.approx(12.55)
            assert state["account"]["cash"] < 1_000_000.0
        finally:
            sqlite.close()

    def test_compliant_qmt_dry_run_and_health(self, tmp_path):
        sqlite = SQLiteDatabase(tmp_path / "qmt.db", initial_cash=1_000_000.0)
        try:
            gw = BrokerGateway(sqlite)
            gw.update_config({"active_mode": "QMT", "qmt_dry_run": True})
            health = gw.qmt.health_check()
            assert health["ok"] is True and health["dry_run"] is True
            assert "严禁" in health["compliance_note"]

            res = gw.submit_order(_make_req(qty=1000, ref_price=10.0))
            assert res.status == "SUBMITTED"
            assert res.extra["dry_run"] is True
            assert res.extra["xtquant_payload"]["stock_code"] == "000001.SZ"
        finally:
            sqlite.close()


class TestPhase1HardeningRegressions:
    def test_shared_gateway_persists_rate_limit_and_pending_buys_count_in_caps(self, tmp_path):
        """Phase 1A: singleton gateway retains per-minute rate limits & PENDING_CONFIRM counts toward caps."""
        from app.broker.gateway import get_broker_gateway, reset_broker_gateways

        sqlite = SQLiteDatabase(tmp_path / "shared_gw.db", initial_cash=1_000_000.0)
        try:
            gw1 = get_broker_gateway(sqlite)
            gw2 = get_broker_gateway(sqlite)
            assert gw1 is gw2
            gw1.update_config({"active_mode": "ASSISTED"})
            gw1.risk.update_config({"max_orders_per_min": 5})

            # Stage 100k BUY in 000001.SZ (10% of 1M) -> PENDING_CONFIRM
            r1 = gw1.submit_order(_make_req(ts_code="000001.SZ", qty=10_000, ref_price=10.0))
            assert r1.status == "PENDING_CONFIRM"

            # Second BUY of 50k in SAME stock via gw2 would push total to 15% > 12% cap -> MUST REJECT!
            r2 = gw2.submit_order(_make_req(ts_code="000001.SZ", qty=5_000, ref_price=10.0))
            assert r2.status == "REJECTED_RISK"
            assert "SINGLE_STOCK_CAP" in r2.reject_reason
        finally:
            reset_broker_gateways()
            sqlite.close()

    def test_fuse_manual_reset_rebases_peak_and_sticks(self, tmp_path):
        """Phase 1A: fuse reset rebases peak_equity & sets fuse_reset_date so _recompute ignores pre-reset NAV peaks."""
        from datetime import timedelta

        from app.core.calendar import today_cn
        from app.db.models import PaperNavDaily

        sqlite = SQLiteDatabase(tmp_path / "fuse_reset.db", initial_cash=500_000.0)
        try:
            today = today_cn()
            with sqlite.session_scope() as s:
                # Historical high equity BEFORE fuse reset
                s.add(
                    PaperNavDaily(
                        account_id="default_paper",
                        trade_date=today - timedelta(days=5),
                        total_equity=500_000.0,
                        cash=500_000.0,
                        market_value=0.0,
                        daily_return=0.0,
                        cum_return=0.0,
                        drawdown=0.0,
                    )
                )
                acct = s.get(PaperAccount, "default_paper")
                acct.peak_equity = 500_000.0
                acct.cash = 420_000.0
                acct.total_equity = 420_000.0
                acct.current_drawdown = -0.16
                acct.fuse_status = "HALTED"
                # Perform same rebase as POST /risk/fuse-reset
                acct.peak_equity = acct.total_equity
                acct.current_drawdown = 0.0
                acct.fuse_status = "NORMAL"
                acct.fuse_reset_date = str(today)

            gw = BrokerGateway(sqlite)
            with sqlite.session_scope() as s:
                acct = s.get(PaperAccount, "default_paper")
                gw.paper._recompute_account_equity(s, acct)
            st = gw.paper.get_account_state()["account"]
            assert st["fuse_status"] == "NORMAL"
            assert st["peak_equity"] == pytest.approx(420_000.0)
            assert st["current_drawdown"] == pytest.approx(0.0)
        finally:
            sqlite.close()

    def test_cancel_order_routes_through_risk_middleware_and_audits(self, tmp_path):
        """Re-review P0 regression: BrokerGateway.cancel_order() runs through RiskMiddleware.validate_and_cancel cleanly."""
        sqlite = SQLiteDatabase(tmp_path / "cancel_risk.db", initial_cash=1_000_000.0)
        try:
            gw = BrokerGateway(sqlite)
            gw.update_config({"active_mode": "ASSISTED"})
            receipt = gw.submit_order(_make_req(ts_code="600519.SH", qty=100, ref_price=100.0))
            assert receipt.status == "PENDING_CONFIRM"
            res = gw.cancel_order(receipt.order_id, override_mode="ASSISTED")
            assert res["ok"] is True
            assert res["status"] == "CANCELLED"
            assert len(gw.assisted.list_pending()) == 0
            logs = gw.risk.get_audit_logs()
            assert any(l["rule_name"] == "ORDER_CANCEL" and l["ts_code"] == "600519.SH" for l in logs)
        finally:
            sqlite.close()

    def test_audit_phase_a_risk_and_halted_cooldown_regressions(self, tmp_path):
        """Audit Phase A/B: QMT SUBMITTED counts in caps, unheld SELL blocked, assisted overfill blocked, HALTED cooldown recovers."""
        import json
        from datetime import timedelta

        from app.core.calendar import today_cn

        sqlite = SQLiteDatabase(tmp_path / "audit_risk.db", initial_cash=1_000_000.0)
        try:
            gw = BrokerGateway(sqlite)
            gw.risk.update_config({"max_orders_per_min": 20})

            # 1) Selling an unheld stock MUST be blocked by NO_POSITION_PRECHECK
            r_short = gw.submit_order(_make_req(ts_code="600519.SH", side="SELL", qty=100, ref_price=100.0), "PAPER")
            assert r_short.status == "REJECTED_RISK"
            assert "NO_POSITION_PRECHECK" in r_short.reject_reason

            # 2) QMT SUBMITTED BUY counts toward 12% single-stock cap
            gw.update_config({"active_mode": "QMT", "qmt_dry_run": True})
            q1 = gw.submit_order(_make_req(ts_code="000001.SZ", qty=10_000, ref_price=10.0))
            assert q1.status == "SUBMITTED"
            q2 = gw.submit_order(_make_req(ts_code="000001.SZ", qty=5_000, ref_price=10.0))
            assert q2.status == "REJECTED_RISK"
            assert "SINGLE_STOCK_CAP" in q2.reject_reason

            # 3) Assisted confirm_manual_fill rejects filled_qty > request_qty and writes RiskAuditLog on valid fill
            gw.update_config({"active_mode": "ASSISTED"})
            ast = gw.submit_order(_make_req(ts_code="000002.SZ", qty=1_000, ref_price=10.0))
            assert ast.status == "PENDING_CONFIRM"
            with pytest.raises(ValueError, match="超过"):
                gw.assisted.confirm_manual_fill(ast.order_id, filled_qty=1_500, avg_fill_price=10.0)
            ok_fill = gw.assisted.confirm_manual_fill(ast.order_id, filled_qty=1_000, avg_fill_price=10.0)
            assert ok_fill["ok"] is True
            logs = gw.risk.get_audit_logs()
            assert any(l["rule_name"] == "ASSISTED_FILL_CONFIRMED" and l["order_id"] == ast.order_id for l in logs)

            # 4) Sticky HALTED in 100% cash at -14% auto-releases to WARNING after 20+ trading-day cooldown (no permanent deadlock!)
            today = today_cn()
            with sqlite.session_scope() as s:
                from app.db.models import PaperPosition
                s.query(PaperPosition).delete()
                acct = s.get(PaperAccount, "default_paper")
                acct.peak_equity = 1_000_000.0
                acct.cash = 860_000.0
                acct.total_equity = 860_000.0
                acct.current_drawdown = -0.14
                acct.fuse_status = "HALTED"
                # Before cooldown (5 days ago): MUST stay HALTED
                acct.fuse_state_json = json.dumps({"halted_since": (today - timedelta(days=5)).isoformat()})
                gw.paper._recompute_account_equity(s, acct)
                assert acct.fuse_status == "HALTED"
                # After cooldown (35 calendar days ago) even STILL at -14% 100% cash: MUST release to WARNING & rebase!
                acct.fuse_state_json = json.dumps({"halted_since": (today - timedelta(days=35)).isoformat()})
                gw.paper._recompute_account_equity(s, acct)
                assert acct.fuse_status == "WARNING"
                assert acct.peak_equity == pytest.approx(860_000.0)
                assert acct.current_drawdown == pytest.approx(0.0)
        finally:
            sqlite.close()
