"""Tests for isolated ETF database layer, exchange trading rules (0.001 tick, 0% stamp/transfer,
T+0 safe-haven liquidity, 20% ChiNext/STAR ETF limits), RiskMiddleware safe-haven sleeve caps,
QDII >2% premium guard, and causal low-churn ETF cash-parking overlay."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.backtest.engine import BacktestResult
from app.backtest.matching import BarQuote, compute_fees, match_order
from app.broker.base import OrderRequest
from app.broker.gateway import BrokerGateway
from app.core.constants import (
    CORE_ETF_CATALOG,
    SAFE_HAVEN_ETF_CODES,
    calc_limit_prices,
    detect_board,
    get_price_limit_pct,
    is_cross_border_etf,
    is_etf_code,
    is_money_etf,
    is_safe_haven_etf,
    is_t0_etf,
    normalize_ts_code,
)
from app.db.duckdb_client import DuckDBClient
from app.db.sqlite_client import SQLiteDatabase
from app.paper.service import PaperTradingService
from app.strategy.etf_parking import (
    EtfParkingConfig,
    apply_etf_parking_overlay,
    build_live_etf_parking_snapshot,
    compute_etf_target_weights_for_row,
)


class TestEtfConstantsAndMatchingRules:
    def test_etf_code_normalization_and_classification(self):
        assert normalize_ts_code("511880") == "511880.SH"
        assert normalize_ts_code("518880") == "518880.SH"
        assert normalize_ts_code("588000") == "588000.SH"
        assert normalize_ts_code("159915") == "159915.SZ"
        assert normalize_ts_code("sz159915") == "159915.SZ"
        assert normalize_ts_code("sh513100") == "513100.SH"

        assert is_etf_code("511880.SH")
        assert is_etf_code("159915.SZ")
        assert not is_etf_code("600519.SH")
        assert not is_etf_code("300750.SZ")

        assert is_money_etf("511880.SH")
        assert not is_money_etf("511010.SH")
        assert is_cross_border_etf("513100.SH")
        assert is_cross_border_etf("513500.SH")
        assert not is_cross_border_etf("518880.SH")
        assert is_t0_etf("511880.SH")
        assert is_t0_etf("518880.SH")
        assert is_t0_etf("513100.SH")
        assert not is_t0_etf("510300.SH")
        assert is_safe_haven_etf("511010.SH")
        assert not is_safe_haven_etf("510300.SH")

        assert detect_board("518880.SH") == "ETF"
        assert detect_board("159915.SZ") == "ETF"
        assert get_price_limit_pct("518880.SH") == pytest.approx(0.10)
        assert get_price_limit_pct("588000.SH") == pytest.approx(0.20)
        assert get_price_limit_pct("159915.SZ") == pytest.approx(0.20)

        # 3-decimal ETF tick price limits
        up, dn = calc_limit_prices(5.123, "518880.SH")
        assert up == pytest.approx(5.635)
        assert dn == pytest.approx(4.611)

    def test_etf_zero_stamp_transfer_and_money_zero_commission(self):
        # Standard ETF: 0% stamp duty, 0% transfer fee, normal commission
        f_sell_gold = compute_fees("SELL", 100_000.0, ts_code="518880.SH")
        assert f_sell_gold.commission == 15.0
        assert f_sell_gold.stamp_duty == 0.0
        assert f_sell_gold.transfer_fee == 0.0

        # Money ETF (511880.SH): 0 commission, 0 stamp, 0 transfer
        f_buy_money = compute_fees("BUY", 100_000.0, ts_code="511880.SH")
        assert f_buy_money.commission == 0.0
        assert f_buy_money.stamp_duty == 0.0
        assert f_buy_money.transfer_fee == 0.0

        # 3-decimal price rounding in match_order
        q = BarQuote("518880.SH", open=5.432, high=5.460, low=5.410, close=5.450, pre_close=5.420, volume=100_000)
        res = match_order(q, "BUY", 1000, available_cash=50_000.0, slippage_bps=0.0)
        assert res.filled and res.exec_price == pytest.approx(5.432)
        assert res.fees.stamp_duty == 0.0 and res.fees.transfer_fee == 0.0


class TestEtfBrokerAndRiskRules:
    def test_t0_etf_immediate_same_day_sell_and_risk_caps(self, tmp_path):
        sqlite = SQLiteDatabase(tmp_path / "etf_broker.db", initial_cash=1_000_000.0)
        try:
            gw = BrokerGateway(sqlite)
            # Safe-haven Gold ETF can allocate up to 50% (exceeding 12% A-share single-stock cap)
            req_buy = OrderRequest(
                account_id="default_paper",
                ts_code="518880.SH",
                name="黄金ETF",
                sw_l1_name="避险ETF",
                side="BUY",
                qty=40_000,  # ~240,000 CNY = 24% of equity (>12% stock cap, <=50% ETF cap)
                ref_price=6.000,
                pre_close=5.980,
                ask1=6.000,
                bid1=5.999,
            )
            r_buy = gw.submit_order(req_buy, override_mode="PAPER")
            assert r_buy.status == "FILLED"
            assert r_buy.stamp_duty == 0.0 and r_buy.transfer_fee == 0.0

            st = gw.paper.get_account_state("default_paper")
            pos = next(p for p in st["positions"] if p["ts_code"] == "518880.SH")
            # T+0 ETF is immediately sellable on the same day and has no equity hard-stop
            assert pos["sellable_shares"] == 40_000
            assert pos["stop_loss_price"] == 0.0

            # Same-day sell succeeds immediately (unlike A-share T+1)
            req_sell = OrderRequest(
                account_id="default_paper",
                ts_code="518880.SH",
                name="黄金ETF",
                sw_l1_name="避险ETF",
                side="SELL",
                qty=40_000,
                ref_price=6.010,
                pre_close=5.980,
                bid1=6.010,
            )
            r_sell = gw.submit_order(req_sell, override_mode="PAPER")
            assert r_sell.status == "FILLED" and r_sell.filled_qty == 40_000
            assert r_sell.stamp_duty == 0.0 and r_sell.transfer_fee == 0.0

            # Regular A-share stock STILL strictly obeys 12% single-stock cap!
            req_stock_too_big = OrderRequest(
                account_id="default_paper",
                ts_code="600519.SH",
                name="贵州茅台",
                sw_l1_name="食品饮料",
                side="BUY",
                qty=400,  # 200,000 CNY = 20% > 12%
                ref_price=500.0,
                pre_close=500.0,
                ask1=500.0,
                bid1=499.9,
            )
            r_stock = gw.submit_order(req_stock_too_big, override_mode="PAPER")
            assert r_stock.status == "REJECTED_RISK"
            assert "单票仓位" in r_stock.reject_reason

            # Under HALTED fuse: A-share & cross-border QDII BUYs blocked, domestic safe-haven ETF ALLOWED
            from app.db.models import PaperAccount

            with sqlite.session_scope() as session:
                acct = session.get(PaperAccount, "default_paper")
                assert acct is not None
                acct.fuse_status = "HALTED"

            r_halted_stock = gw.submit_order(
                OrderRequest(
                    account_id="default_paper",
                    ts_code="600519.SH",
                    name="贵州茅台",
                    sw_l1_name="食品饮料",
                    side="BUY",
                    qty=100,
                    ref_price=500.0,
                    pre_close=500.0,
                    ask1=500.0,
                ),
                override_mode="PAPER",
            )
            assert r_halted_stock.status == "REJECTED_RISK"
            assert "熔断" in r_halted_stock.reject_reason

            r_halted_qdii = gw.submit_order(
                OrderRequest(
                    account_id="default_paper",
                    ts_code="513100.SH",
                    name="纳指ETF",
                    sw_l1_name="避险ETF",
                    side="BUY",
                    qty=10_000,
                    ref_price=2.000,
                    pre_close=2.000,
                    ask1=2.000,
                ),
                override_mode="PAPER",
            )
            assert r_halted_qdii.status == "REJECTED_RISK"
            assert "熔断" in r_halted_qdii.reject_reason

            r_halted_money = gw.submit_order(
                OrderRequest(
                    account_id="default_paper",
                    ts_code="511880.SH",
                    name="银华日利",
                    sw_l1_name="避险ETF",
                    side="BUY",
                    qty=1000,
                    ref_price=100.000,
                    pre_close=100.000,
                    ask1=100.000,
                ),
                override_mode="PAPER",
            )
            assert r_halted_money.status == "FILLED"
            assert r_halted_money.commission == 0.0
            # Money ETF slippage must use 1 bp spread (not 10 bps A-share stock slippage!)
            assert r_halted_money.slippage_cost == pytest.approx(10.0, abs=0.5)
        finally:
            sqlite.close()

    def test_etf_hfq_lag_ffill_and_db_seam_anchoring(self, tmp_path):
        from datetime import date
        from app.data.sync_service import DataSyncService

        duck = DuckDBClient(tmp_path / "etf_seam.duckdb")
        try:
            # Seed 2 days with Tencent-like hfq scale (~0.0133x of raw price, like 511880.SH)
            seed = pd.DataFrame([
                {
                    "ts_code": "511880.SH", "trade_date": date(2026, 11, 30),
                    "open": 101.007, "high": 101.015, "low": 101.005, "close": 101.014, "pre_close": 100.999,
                    "hfq_open": 1.343, "hfq_close": 1.343, "volume": 1e6, "amount": 1e8, "pct_chg": 0.0, "source": "tencent",
                },
                {
                    "ts_code": "511880.SH", "trade_date": date(2026, 12, 1),
                    "open": 101.017, "high": 101.023, "low": 101.016, "close": 101.022, "pre_close": 101.014,
                    "hfq_open": 1.343, "hfq_close": 1.343, "volume": 1e6, "amount": 1e8, "pct_chg": 0.0, "source": "tencent",
                },
            ])
            duck.upsert_df("etf_daily_bars", seed)

            # Simulate an incremental sync where hfq endpoint temporarily fails (returns raw prices with hfq_available=False)
            class _StubProvider:
                name = "stub"

                def get_etf_daily_bars(self, code: str, s: date, e: date) -> pd.DataFrame:
                    df = pd.DataFrame([
                        {
                            "ts_code": code, "trade_date": date(2026, 12, 1),
                            "open": 101.017, "high": 101.023, "low": 101.016, "close": 101.022, "pre_close": 101.014,
                            "hfq_open": 101.017, "hfq_close": 101.022, "volume": 1e6, "amount": 1e8, "pct_chg": 0.008, "source": "tencent",
                        },
                        {
                            "ts_code": code, "trade_date": date(2026, 12, 2),
                            "open": 101.021, "high": 101.025, "low": 101.018, "close": 101.023, "pre_close": 101.022,
                            "hfq_open": 101.021, "hfq_close": 101.023, "volume": 1e6, "amount": 1e8, "pct_chg": 0.001, "source": "tencent",
                        },
                    ])
                    df.attrs["hfq_available"] = False
                    return df

            svc = DataSyncService(db=duck, primary=_StubProvider())
            svc.sync_etf_universe(codes=["511880.SH"], end=date(2026, 12, 2))

            chk = duck.query_df(
                "SELECT trade_date, close, hfq_close, pct_chg FROM etf_daily_bars "
                "WHERE ts_code = '511880.SH' ORDER BY trade_date"
            )
            assert len(chk) == 3
            # 2026-12-02 hfq_close must stay anchored at ~1.343 (NOT jump to raw 101.023!)
            assert chk["hfq_close"].iloc[-1] == pytest.approx(1.343, abs=0.005)
            assert abs(float(chk["pct_chg"].iloc[-1])) < 0.1
        finally:
            duck.close()

    def test_etf_parking_mode_persistence_defaults_off(self, tmp_path):
        sqlite = SQLiteDatabase(tmp_path / "etf_mode.db", initial_cash=500_000.0)
        duck = DuckDBClient(tmp_path / "etf_mode.duckdb")
        try:
            svc = PaperTradingService(duckdb_client=duck, sqlite_db=sqlite)
            assert svc.get_etf_parking_mode() == "off"
            res = svc.set_etf_parking_mode("domestic_bond_gold")
            assert res["etf_parking_mode"] == "domestic_bond_gold"
            assert svc.get_etf_parking_mode() == "domestic_bond_gold"
        finally:
            duck.close()
            sqlite.close()


class TestEtfParkingEngineAndQdiiGuard:
    def test_qdii_premium_guard_blocks_high_premium_and_missing_nav(self):
        codes = list(SAFE_HAVEN_ETF_CODES)
        c_prev = pd.Series(1.10, index=codes)
        ma20_prev = pd.Series(1.00, index=codes)
        r20_prev = pd.Series(
            {
                "511880.SH": 0.001,
                "511010.SH": 0.008,
                "511260.SH": 0.012,
                "511090.SH": 0.015,
                "518880.SH": 0.025,
                "513100.SH": 0.080,  # highest momentum, but >2% premium!
                "513500.SH": 0.070,  # second highest momentum, but missing NAV!
            }
        )
        r60_prev = r20_prev * 2.0
        v20_prev = pd.Series(0.10, index=codes)
        days_listed = pd.Series(500, index=codes)
        cfg = EtfParkingConfig(mode="global_safe_haven", max_cross_border_premium_pct=0.02)

        premium_map = {
            "513100.SH": {"price": 2.176, "nav": 1.7852, "premium_pct": 0.2189, "status": "OK"},
            "513500.SH": {"price": 2.544, "nav": None, "premium_pct": None, "status": "DEGRADED_MISSING"},
        }
        w, reasons = compute_etf_target_weights_for_row(
            mode="global_safe_haven",
            c_prev=c_prev,
            ma20_prev=ma20_prev,
            r20_prev=r20_prev,
            r60_prev=r60_prev,
            v20_prev=v20_prev,
            days_listed_prev=days_listed,
            cfg=cfg,
            premium_map=premium_map,
        )
        assert w["513100.SH"] == 0.0
        assert w["513500.SH"] == 0.0
        assert "溢价" in reasons["513100.SH"]
        assert "缺失" in reasons["513500.SH"]
        # Top-2 eligible must fall back cleanly to domestic safe havens (518880 + 511090)
        assert w["518880.SH"] > 0.0
        assert w["511090.SH"] > 0.0
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)

    def test_overlay_off_identity_and_isolated_db_schema(self, tmp_path):
        duck = DuckDBClient(tmp_path / "iso_etf.duckdb")
        try:
            # Verify isolated ETF tables exist without touching stock_basic or daily_bars
            assert int(duck.query_scalar("SELECT COUNT(*) FROM stock_basic") or 0) == 0
            assert int(duck.query_scalar("SELECT COUNT(*) FROM daily_bars") or 0) == 0

            # Seed deterministic monotonic ETF bars in isolated etf_daily_bars
            dates = pd.bdate_range("2024-01-02", periods=100)
            basic_df = pd.DataFrame(
                [
                    {
                        "ts_code": item["ts_code"],
                        "symbol": item["ts_code"].split(".")[0],
                        "name": item["name"],
                        "exchange": item["ts_code"].split(".")[1],
                        "category": item["category"],
                        "is_t0": bool(item["is_t0"]),
                        "is_safe_haven": bool(item["is_safe_haven"]),
                        "list_date": dates[0].date(),
                        "updated_at": pd.Timestamp("2024-06-01"),
                    }
                    for item in CORE_ETF_CATALOG
                ]
            )
            duck.upsert_df("etf_basic", basic_df)

            rows = []
            for code in SAFE_HAVEN_ETF_CODES:
                drift = 0.0008 if code == "518880.SH" else (0.0004 if code == "511090.SH" else 0.0001)
                px = 1.0 * (1.0 + drift) ** np.arange(len(dates))
                for idx_i, (dt, p) in enumerate(zip(dates, px)):
                    prev_p = float(px[idx_i - 1]) if idx_i > 0 else float(p)
                    rows.append({
                        "ts_code": code,
                        "trade_date": dt.date(),
                        "open": round(float(p), 3),
                        "high": round(float(p * 1.001), 3),
                        "low": round(float(p * 0.999), 3),
                        "close": round(float(p), 3),
                        "pre_close": round(prev_p, 3),
                        "hfq_open": float(p),
                        "hfq_close": float(p),
                        "volume": 1_000_000.0,
                        "amount": float(p * 1_000_000.0),
                        "pct_chg": round(drift * 100.0, 3),
                        "source": "test_deterministic",
                    })
            duck.upsert_df("etf_daily_bars", pd.DataFrame(rows))

            # Verify zero pollution of stock tables
            assert int(duck.query_scalar("SELECT COUNT(*) FROM stock_basic") or 0) == 0
            assert int(duck.query_scalar("SELECT COUNT(*) FROM daily_bars") or 0) == 0

            # Build a minimal baseline BacktestResult holding 30% stocks / 70% idle cash
            eq_curve = []
            dd_curve = []
            for dt in dates[65:]:
                eq_curve.append({
                    "date": str(dt.date()),
                    "equity": 1_000_000.0,
                    "cash": 700_000.0,
                    "market_value": 300_000.0,
                    "exposure": 0.30,
                    "nav": 1.0,
                    "csi1000_nav": 1.0,
                    "csi300_nav": 1.0,
                    "excess_1000": 0.0,
                    "regime": "DEFENSIVE",
                    "holdings": 5,
                })
                dd_curve.append({"date": str(dt.date()), "drawdown": 0.0})
            base_nav = pd.Series(1_000_000.0, index=dates[65:])
            base_bt = BacktestResult(
                config={"holding_mode": "tranche"},
                metrics={"total_return": 0.0, "annualized_return": 0.0, "max_drawdown": 0.0},
                equity_curve=eq_curve,
                drawdown_curve=dd_curve,
                trades=[],
                rejected_orders=[],
                daily_nav=base_nav,
                regime_history=[],
            )
            bench = pd.Series(1000.0, index=dates[65:])

            # Mode "off" returns identical object untouched
            same = apply_etf_parking_overlay(base_bt, duck, bench, bench, EtfParkingConfig(mode="off"))
            assert same is base_bt

            # Domestic bond+gold mode deploys idle cash (~65%) and yields strictly positive return
            parked = apply_etf_parking_overlay(base_bt, duck, bench, bench, EtfParkingConfig(mode="domestic_bond_gold"))
            assert parked.metrics["etf_parking_mode"] == "domestic_bond_gold"
            assert parked.metrics["etf_parking_avg_weight"] > 0.50
            assert parked.metrics["total_return"] > 0.005
            assert parked.metrics["etf_parking_delta"]["delta_total_return"] > 0.005

            # Live snapshot explains all 7 safe-haven ETFs cleanly
            snap = build_live_etf_parking_snapshot(duck, mode="domestic_bond_gold", fetch_live_premium=False)
            assert snap["synced"] is True
            assert len(snap["items"]) == len(SAFE_HAVEN_ETF_CODES)
            assert sum(snap["target_weights"].values()) == pytest.approx(1.0, abs=1e-4)
        finally:
            duck.close()
