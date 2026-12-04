"""M3 tests: Paper trading matching & T+1 unlock, explainable recommendation attribution,
weekly review report generation, APScheduler job registration, and ModelRegistry snapshot/rollback."""

from __future__ import annotations

import pytest

from app.broker.base import OrderRequest
from app.broker.gateway import BrokerGateway
from app.db.duckdb_client import DuckDBClient
from app.db.sqlite_client import SQLiteDatabase
from app.ml.model_registry import ModelRegistry
from app.paper.recommender import RecommendationEngine
from app.paper.reviewer import WeeklyReviewEngine
from app.paper.scheduler import StudioScheduler
from app.paper.service import PaperTradingService


def test_paper_t_plus_1_and_unlock_cycle(tmp_path):
    sqlite = SQLiteDatabase(tmp_path / "m3_test.db", initial_cash=1_000_000.0)
    try:
        gw = BrokerGateway(sqlite)
        req_buy = OrderRequest(
            account_id="default_paper",
            ts_code="600519.SH",
            name="贵州茅台",
            sw_l1_name="食品饮料",
            side="BUY",
            qty=100,
            ref_price=500.0,
            pre_close=500.0,
            ask1=500.0,
            bid1=499.9,
        )
        r_buy = gw.submit_order(req_buy, override_mode="PAPER")
        assert r_buy.status == "FILLED" and r_buy.filled_qty == 100
        # Guard against autoflush=False missing newly added position in total_equity & weight
        st_after_buy = gw.paper.get_account_state("default_paper")
        assert abs(st_after_buy["account"]["total_equity"] - (st_after_buy["account"]["cash"] + st_after_buy["account"]["market_value"])) < 0.02
        assert st_after_buy["account"]["market_value"] > 49_000.0
        assert st_after_buy["positions"][0]["weight"] > 0.04

        # Immediate same-day sell MUST be rejected by T+1
        req_sell = OrderRequest(
            account_id="default_paper",
            ts_code="600519.SH",
            name="贵州茅台",
            sw_l1_name="食品饮料",
            side="SELL",
            qty=100,
            ref_price=505.0,
            pre_close=500.0,
            bid1=505.0,
        )
        r_sell_blocked = gw.submit_order(req_sell, override_mode="PAPER")
        assert r_sell_blocked.status == "REJECTED_RISK"
        assert "T_PLUS_1" in r_sell_blocked.reject_reason

        # Pre-market unlock on the SAME day MUST NOT bypass T+1; next trading day unlocks cleanly
        from datetime import timedelta

        from app.core.calendar import today_cn

        tmp_duck = DuckDBClient(tmp_path / "m3_duck.duckdb")
        try:
            paper_svc = PaperTradingService(duckdb_client=tmp_duck, sqlite_db=sqlite, gateway=gw)
            assert paper_svc.pre_market_unlock(as_of_date=today_cn()) == 0
            still_blocked = gw.submit_order(req_sell, override_mode="PAPER")
            assert still_blocked.status == "REJECTED_RISK"
            assert "T_PLUS_1" in still_blocked.reject_reason

            unlocked = paper_svc.pre_market_unlock(as_of_date=today_cn() + timedelta(days=1))
            assert unlocked == 1
            r_sell_ok = gw.submit_order(req_sell, override_mode="PAPER")
            assert r_sell_ok.status == "FILLED" and r_sell_ok.filled_qty == 100
            assert r_sell_ok.stamp_duty > 0
        finally:
            tmp_duck.close()
    finally:
        sqlite.close()


def test_scheduler_registers_five_trading_jobs(tmp_path):
    sqlite = SQLiteDatabase(tmp_path / "sched_test.db")
    tmp_duck = DuckDBClient(tmp_path / "sched_duck.duckdb")
    try:
        paper_svc = PaperTradingService(duckdb_client=tmp_duck, sqlite_db=sqlite)
        sched = StudioScheduler(paper_svc)
        sched.start()
        ids = {j["id"] for j in sched.list_jobs()}
        sched.stop()
        assert ids == {
            "pre_market_unlock",
            "intraday_top100_refresh",
            "realtime_regime_refresh",
            "rebalance_1440",
            "post_market_sync",
            "weekly_review",
        }
    finally:
        tmp_duck.close()
        sqlite.close()


def test_real_data_recommender_model_rollback_and_weekly_review(tmp_path, real_db, sample_codes, factor_run):
    import json

    from app.db.models import BacktestRun

    sqlite = SQLiteDatabase(tmp_path / "m3_real.db")
    try:
        reg = ModelRegistry(sqlite_db=sqlite, models_dir=tmp_path / "models")
        v1, _ = reg.retrain_and_register(
            codes=sample_codes,
            model_type="lambdarank",
            notes="v1",
            duckdb_client=real_db,
            ensemble_seeds=(42,),
            n_estimators=25,
            test_window=252,
            factor_run=factor_run,
        )
        v2, _ = reg.retrain_and_register(
            codes=sample_codes,
            model_type="regression",
            notes="v2",
            duckdb_client=real_db,
            ensemble_seeds=(42,),
            n_estimators=25,
            test_window=252,
            factor_run=factor_run,
        )
        assert reg.get_active()["version_id"] == v2["version_id"]
        reg.activate_version(v1["version_id"])
        assert reg.get_active()["version_id"] == v1["version_id"]

        rec_engine = RecommendationEngine(duckdb_client=real_db, sqlite_db=sqlite, registry=reg)
        bundle = rec_engine.generate(codes=sample_codes, persist=True, broadcast=False, factor_run=factor_run)
        assert len(bundle.recommendations) > 0
        first = bundle.recommendations[0]
        assert len(first["top_factors"]) >= 3
        assert first["stop_loss_price"] > 0
        assert first["suggested_weight"] <= 0.12 + 1e-5

        paper_svc = PaperTradingService(duckdb_client=real_db, sqlite_db=sqlite)
        paper_svc.recommender = rec_engine
        rebal = paper_svc.run_rebalance(codes=sample_codes, override_mode="PAPER", fetch_live_quotes=False)
        target_exp = float(bundle.regime.get("target_exposure", 0.0))
        if target_exp > 1e-6:
            assert len(rebal["orders_executed"]) > 0
            assert rebal["positions_count"] > 0
        else:
            # On real DEFENSIVE (0%) extreme-bear dates, cash-protection MUST block all new BUYs
            assert rebal["positions_count"] == 0

        # Persist a real recent CSI1000-aligned BacktestRun snapshot in temp SQLite so WeeklyReviewEngine
        # exercises its primary persisted-benchmark alignment path instead of retraining 4,111 stocks
        # (include today's date during intraday sessions before 15:30 EOD sync adds today's bar).
        from datetime import date as _date

        recent_dates = [str(d.date()) for d in factor_run.panel.dates[-6:]]
        today_str = str(_date.today())
        if recent_dates and recent_dates[-1] < today_str:
            recent_dates.append(today_str)
        with sqlite.session_scope() as session:
            session.add(
                BacktestRun(
                    id="bt_test_review_ref",
                    name="review-ref",
                    status="DONE",
                    start_date=recent_dates[0],
                    end_date=recent_dates[-1],
                    config_json="{}",
                    metrics_json="{}",
                    equity_curve_json=json.dumps([{"date": d, "nav": 1.0 + 0.002 * i} for i, d in enumerate(recent_dates)]),
                )
            )
        review = WeeklyReviewEngine(duckdb_client=real_db, sqlite_db=sqlite).generate_review()
        assert review["review_id"]
        assert len(review["optimization_advice"]) >= 1

        # Clean reset to 300,000 CNY wipes positions, orders, nav, signals & reviews
        reset_res = paper_svc.reset_account(initial_cash=300_000.0)
        assert reset_res["ok"] is True
        assert reset_res["account"]["initial_cash"] == pytest.approx(300_000.0)
        assert reset_res["account"]["cash"] == pytest.approx(300_000.0)
        assert reset_res["account"]["total_equity"] == pytest.approx(300_000.0)
        if target_exp > 1e-6:
            assert reset_res["cleared"]["positions"] >= 1
        assert reset_res["cleared"]["signals"] >= 1
        assert len(paper_svc.gateway.paper.get_account_state()["positions"]) == 0
        assert len(paper_svc.get_nav_history()) == 0
    finally:
        sqlite.close()


def test_halted_drawdown_fuse_stays_sticky_on_intraday_refresh(tmp_path):
    """Regression test for Bug #9: HALTED drawdown fuse must NOT silently reset to WARNING on bounce."""
    from app.db.models import PaperAccount

    sqlite = SQLiteDatabase(tmp_path / "fuse_sticky.db", initial_cash=300_000.0)
    tmp_duck = DuckDBClient(tmp_path / "fuse_duck.duckdb")
    try:
        with sqlite.session_scope() as session:
            acct = session.get(PaperAccount, "default_paper")
            acct.peak_equity = 300_000.0
            acct.cash = 270_000.0  # -10% drawdown (between -8% warn and -12% halt)
            acct.total_equity = 270_000.0
            acct.current_drawdown = -0.10
            acct.fuse_status = "HALTED"  # Previously halted -> requires manual reset!

        paper_svc = PaperTradingService(duckdb_client=tmp_duck, sqlite_db=sqlite)
        res = paper_svc.intraday_refresh(candidate_codes=[])
        assert res["account"]["fuse_status"] == "HALTED"
    finally:
        tmp_duck.close()
        sqlite.close()


def test_recommender_single_pass_live_quotes_and_progress(tmp_path, real_db, sample_codes, factor_run):
    """Regression test for Bug #2/#3/#4: single-pass fetch_live_quotes_fn + progress callback + signal date."""
    sqlite = SQLiteDatabase(tmp_path / "rec_single_pass.db")
    try:
        reg = ModelRegistry(sqlite_db=sqlite, models_dir=tmp_path / "models")
        reg.retrain_and_register(
            codes=sample_codes,
            model_type="regression",
            notes="sp",
            duckdb_client=real_db,
            ensemble_seeds=(42,),
            n_estimators=25,
            test_window=252,
            factor_run=factor_run,
        )
        rec_engine = RecommendationEngine(duckdb_client=real_db, sqlite_db=sqlite, registry=reg)

        quote_calls: list[list[str]] = []
        progress_events: list[tuple[str, float]] = []

        def _fake_fetch(watch_codes: list[str]):
            quote_calls.append(list(watch_codes))
            return None  # falls back cleanly to EOD bars without network

        bundle = rec_engine.generate(
            codes=sample_codes,
            fetch_live_quotes_fn=_fake_fetch,
            persist=True,
            broadcast=False,
            refresh_realtime_regime=False,
            factor_run=factor_run,
            progress_cb=lambda msg, pct: progress_events.append((msg, pct)),
        )
        assert len(quote_calls) == 1  # single-pass guaranteed
        assert len(progress_events) >= 4
        assert progress_events[-1][1] >= 0.90
        assert len(bundle.recommendations) > 0
        # Signal trade_date matches regime trade_date (Bug #4)
        assert bundle.trade_date == bundle.regime["trade_date"]
        assert all(r["trade_date"] == bundle.trade_date for r in bundle.recommendations)
    finally:
        sqlite.close()


def test_daily_workflow_tracker_lifecycle_and_persistence(tmp_path):
    """Verify the 5-step daily trading workflow tracker persists status transitions cleanly."""
    from app.paper.workflow import DailyWorkflowTracker

    sqlite = SQLiteDatabase(tmp_path / "wf_test.db")
    tmp_duck = DuckDBClient(tmp_path / "wf_duck.duckdb")
    try:
        tracker = DailyWorkflowTracker(sqlite_db=sqlite)
        st0 = tracker.get_workflow_status(db=tmp_duck, sqlite_db=sqlite)
        assert len(st0["steps"]) == 5
        assert [s["step_key"] for s in st0["steps"]] == [
            "pre_market_unlock",
            "intraday_monitor",
            "rebalance_1440",
            "post_market_sync",
            "weekly_review",
        ]

        tracker.mark_running("pre_market_unlock", "解锁中...", trigger_source="AUTO")
        st1 = tracker.get_workflow_status(db=tmp_duck, sqlite_db=sqlite)
        s1 = {s["step_key"]: s for s in st1["steps"]}
        assert s1["pre_market_unlock"]["status"] == "RUNNING"

        tracker.mark_done("pre_market_unlock", "已解锁 2 只持仓", trigger_source="AUTO")
        tracker.mark_failed("rebalance_1440", "模拟网络超时", trigger_source="MANUAL")
        st2 = tracker.get_workflow_status(db=tmp_duck, sqlite_db=sqlite)
        s2 = {s["step_key"]: s for s in st2["steps"]}
        assert s2["pre_market_unlock"]["status"] == "DONE"
        assert s2["pre_market_unlock"]["trigger_source"] == "AUTO"
        assert "2 只持仓" in s2["pre_market_unlock"]["summary"]
        assert s2["rebalance_1440"]["status"] == "FAILED"
        assert s2["rebalance_1440"]["trigger_source"] == "MANUAL"
        assert "模拟网络超时" in s2["rebalance_1440"]["summary"]
    finally:
        tmp_duck.close()
        sqlite.close()


def test_paper_corporate_actions_split_and_dividend_idempotent(tmp_path):
    """Phase 1B regression: live PaperTradingService applies CSDC splits & cash dividends idempotently."""
    from datetime import date

    import pandas as pd

    sqlite = SQLiteDatabase(tmp_path / "ca_test.db", initial_cash=500_000.0)
    tmp_duck = DuckDBClient(tmp_path / "ca_duck.duckdb")
    try:
        gw = BrokerGateway(sqlite)
        req = OrderRequest(
            account_id="default_paper",
            ts_code="600519.SH",
            name="贵州茅台",
            sw_l1_name="食品饮料",
            side="BUY",
            qty=100,
            ref_price=100.0,
            pre_close=100.0,
            ask1=100.0,
            bid1=99.9,
            volume=50_000.0,
        )
        r = gw.submit_order(req, override_mode="PAPER")
        assert r.status == "FILLED"
        # Unlock position on next day before corporate action
        paper_svc = PaperTradingService(duckdb_client=tmp_duck, sqlite_db=sqlite, gateway=gw)
        from datetime import timedelta

        from app.core.calendar import today_cn

        ex_day = today_cn() + timedelta(days=2)
        paper_svc.pre_market_unlock(as_of_date=today_cn() + timedelta(days=1))

        # Insert 10-for-10 stock split (split_mult=2.0) + ¥2.0/share cash dividend
        tmp_duck.upsert_df(
            "corporate_actions",
            pd.DataFrame(
                [
                    {
                        "ts_code": "600519.SH",
                        "ex_date": ex_day,
                        "bonus_ratio": 1.0,
                        "transfer_ratio": 0.0,
                        "cash_div": 2.0,
                        "rights_ratio": 0.0,
                        "rights_price": 0.0,
                        "split_mult": 2.0,
                        "raw_content": "10送10派20元",
                        "source": "unit_test",
                    }
                ]
            ),
        )
        cash_before = gw.paper.get_account_state()["account"]["cash"]
        applied1 = paper_svc.apply_corporate_actions(as_of_date=ex_day)
        assert applied1 == 1
        st = gw.paper.get_account_state()
        pos = st["positions"][0]
        assert pos["total_shares"] == 200
        assert pos["sellable_shares"] == 200
        assert pos["avg_cost"] < 51.0  # halved post-split & dividend
        assert st["account"]["cash"] == pytest.approx(cash_before + 200.0, abs=0.05)

        # Second call on same date MUST be a strict no-op (idempotent)
        applied2 = paper_svc.apply_corporate_actions(as_of_date=ex_day)
        assert applied2 == 0
        assert gw.paper.get_account_state()["positions"][0]["total_shares"] == 200

        # Live intraday ex-right detection BEFORE 15:30 EOD sync populates corporate_actions!
        ex_day_live = ex_day + timedelta(days=5)
        tmp_duck.upsert_df(
            "daily_bars",
            pd.DataFrame(
                [
                    {
                        "ts_code": "600519.SH",
                        "trade_date": ex_day_live - timedelta(days=1),
                        "open": 50.0,
                        "high": 51.0,
                        "low": 49.0,
                        "close": 50.0,
                        "pre_close": 50.0,
                        "volume": 10000.0,
                        "amount": 500000.0,
                    }
                ]
            ),
        )
        applied_live = paper_svc.apply_corporate_actions(
            as_of_date=ex_day_live,
            live_quote_map={"600519.SH": {"last_price": 25.2, "pre_close": 25.0}},
        )
        assert applied_live == 1
        assert gw.paper.get_account_state()["positions"][0]["total_shares"] == 400
    finally:
        tmp_duck.close()
        sqlite.close()


def test_national_holiday_calendar_detection(tmp_path):
    """Phase 1B regression: absent weekday inside synced trade_calendar range is a national holiday."""
    from datetime import date

    import pandas as pd

    from app.core.calendar import is_market_open_on

    tmp_duck = DuckDBClient(tmp_path / "cal_duck.duckdb")
    try:
        tmp_duck.upsert_df(
            "trade_calendar",
            pd.DataFrame(
                [
                    {"trade_date": date(2025, 9, 30), "is_open": True, "prev_trade_date": date(2025, 9, 29), "next_trade_date": date(2025, 10, 9)},
                    {"trade_date": date(2025, 10, 9), "is_open": True, "prev_trade_date": date(2025, 9, 30), "next_trade_date": date(2025, 10, 10)},
                ]
            ),
        )
        assert is_market_open_on(tmp_duck, date(2025, 9, 30)) is True
        assert is_market_open_on(tmp_duck, date(2025, 10, 1)) is False  # National Day Wednesday!
        assert is_market_open_on(tmp_duck, date(2025, 10, 9)) is True
        assert is_market_open_on(tmp_duck, date(2025, 10, 11)) is False  # Saturday
    finally:
        tmp_duck.close()


def test_suspended_stock_rejected_and_st_5pct_limit(tmp_path):
    """Phase 1A/1B regression: suspended stocks (volume=0) and ST 5% limit-up must be blocked."""
    sqlite = SQLiteDatabase(tmp_path / "susp_st.db", initial_cash=500_000.0)
    try:
        gw = BrokerGateway(sqlite)
        r_susp = gw.submit_order(
            OrderRequest(
                account_id="default_paper",
                ts_code="000001.SZ",
                name="平安银行",
                sw_l1_name="银行",
                side="BUY",
                qty=100,
                ref_price=10.0,
                pre_close=10.0,
                volume=0.0,
                is_suspended=True,
            ),
            override_mode="PAPER",
        )
        assert r_susp.status in ("REJECTED_RISK", "REJECTED_LIMIT")
        assert "SUSPENDED" in r_susp.reject_reason or "停牌" in r_susp.reject_reason

        r_st = gw.submit_order(
            OrderRequest(
                account_id="default_paper",
                ts_code="600001.SH",
                name="*ST测试",
                sw_l1_name="综合",
                side="BUY",
                qty=100,
                ref_price=10.50,
                pre_close=10.00,
                ask1=10.50,
                volume=10_000.0,
                is_st=True,
            ),
            override_mode="PAPER",
        )
        assert r_st.status == "REJECTED_LIMIT"
        assert "涨停" in r_st.reject_reason or "LIMIT_UP" in r_st.reject_reason
    finally:
        sqlite.close()


def test_record_daily_nav_reconciles_benchmark_lag(tmp_path, monkeypatch):
    """Regression: once finalized EOD index_daily bars arrive, record_daily_nav must reconcile prior
    lagged benchmark returns AND record the exact current-day index close without 1-day shift."""
    from datetime import date

    import pandas as pd

    from app.core.constants import BENCHMARK_CSI1000, BENCHMARK_CSI300
    from app.db.models import PaperNavDaily
    from app.paper import service as paper_service_mod

    sqlite = SQLiteDatabase(tmp_path / "nav_reconcile.db", initial_cash=500_000.0)
    tmp_duck = DuckDBClient(tmp_path / "nav_reconcile.duckdb")
    try:
        # Pin clock to d2 so test stays 100% deterministic across future calendar dates
        d0, d1, d2 = date(2026, 11, 26), date(2026, 11, 30), date(2026, 12, 1)
        monkeypatch.setattr(paper_service_mod, "today_cn", lambda: d2)
        tmp_duck.upsert_df(
            "trade_calendar",
            pd.DataFrame(
                [
                    {"trade_date": d0, "is_open": True, "prev_trade_date": None, "next_trade_date": d1},
                    {"trade_date": d1, "is_open": True, "prev_trade_date": d0, "next_trade_date": d2},
                    {"trade_date": d2, "is_open": True, "prev_trade_date": d1, "next_trade_date": None},
                ]
            ),
        )
        tmp_duck.upsert_df(
            "daily_bars",
            pd.DataFrame(
                [
                    {
                        "ts_code": "600028.SH",
                        "trade_date": d2,
                        "open": 5.62,
                        "high": 5.80,
                        "low": 5.60,
                        "close": 5.76,
                        "pre_close": 5.62,
                        "volume": 100_000.0,
                        "amount": 576_000.0,
                    }
                ]
            ),
        )
        tmp_duck.upsert_df(
            "index_daily",
            pd.DataFrame(
                [
                    {"index_code": BENCHMARK_CSI1000, "trade_date": d0, "open": 5600.0, "high": 5640.0, "low": 5455.0, "close": 5531.84, "pre_close": 5541.55, "volume": 1e10, "amount": None, "pct_chg": -0.18, "source": "test"},
                    {"index_code": BENCHMARK_CSI1000, "trade_date": d1, "open": 6035.0, "high": 6279.0, "low": 5982.0, "close": 6265.01, "pre_close": 5982.91, "volume": 1e10, "amount": None, "pct_chg": 4.72, "source": "test"},
                    {"index_code": BENCHMARK_CSI1000, "trade_date": d2, "open": 6218.0, "high": 6272.0, "low": 6145.0, "close": 6195.44, "pre_close": 6265.01, "volume": 1e10, "amount": None, "pct_chg": -1.11, "source": "test"},
                    {"index_code": BENCHMARK_CSI300, "trade_date": d0, "open": 3918.0, "high": 3922.0, "low": 3877.0, "close": 3900.55, "pre_close": 3898.24, "volume": 1e10, "amount": None, "pct_chg": 0.06, "source": "test"},
                    {"index_code": BENCHMARK_CSI300, "trade_date": d1, "open": 4051.0, "high": 4119.0, "low": 4026.0, "close": 4114.32, "pre_close": 4063.06, "volume": 1e10, "amount": None, "pct_chg": 1.26, "source": "test"},
                    {"index_code": BENCHMARK_CSI300, "trade_date": d2, "open": 4075.0, "high": 4096.0, "low": 4066.0, "close": 4082.27, "pre_close": 4114.32, "volume": 1e10, "amount": None, "pct_chg": -0.78, "source": "test"},
                ]
            ),
        )
        # Seed stale/lagged prior PaperNavDaily rows (mimicking the 1-day Sina lag bug)
        with sqlite.session_scope() as session:
            session.add(PaperNavDaily(account_id="default_paper", trade_date=d0, total_equity=500_000.0, cash=500_000.0, market_value=0.0, daily_return=0.0, cum_return=0.0, csi1000_cum_return=0.0, csi300_cum_return=0.0, excess_return_1000=0.0, drawdown=0.0, regime="DEFENSIVE"))
            session.add(PaperNavDaily(account_id="default_paper", trade_date=d1, total_equity=499_087.33, cash=18_216.33, market_value=480_871.0, daily_return=-0.001825, cum_return=-0.001825, csi1000_cum_return=0.08154, csi300_cum_return=0.041665, excess_return_1000=-0.083365, drawdown=-0.001825, regime="OFFENSIVE"))

        paper_svc = PaperTradingService(duckdb_client=tmp_duck, sqlite_db=sqlite)
        snap = paper_svc.record_daily_nav("default_paper", regime="OFFENSIVE")
        hist = {r["trade_date"]: r for r in paper_svc.get_nav_history("default_paper")}

        # d1 must be reconciled from stale +8.154% -> true +13.2536%
        assert hist["2026-11-30"]["csi1000_nav"] == pytest.approx(6265.01 / 5531.84, abs=1e-4)
        assert hist["2026-11-30"]["csi300_nav"] == pytest.approx(4114.32 / 3900.55, abs=1e-4)
        # d2 must reflect true -1.11% drop from d1 (+11.9960% cum vs d0), NOT +4.72% shift!
        assert snap["csi1000_cum_return"] == pytest.approx(6195.44 / 5531.84 - 1.0, abs=1e-5)
        assert snap["csi300_cum_return"] == pytest.approx(4082.27 / 3900.55 - 1.0, abs=1e-5)
        assert hist["2026-12-01"]["csi1000_nav"] < hist["2026-11-30"]["csi1000_nav"]
    finally:
        tmp_duck.close()
        sqlite.close()
