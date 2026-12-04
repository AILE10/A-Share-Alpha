"""M2 tests: A-share matching rules (T+1, lots, price limits, fees), Purged Walk-Forward embargo,
zero look-ahead verification, hard portfolio constraints, technical resonance & real-data backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.backtest.engine import AShareBacktestEngine, BacktestConfig
from app.backtest.matching import BarQuote, compute_fees, match_order
from app.core.exceptions import LookAheadBiasError
from app.factors.definitions import forward_excess_returns
from app.ml.lgbm_scorer import LGBMConfig, LGBMScorer
from app.ml.splitter import PurgedWalkForwardSplitter
from app.strategy.optimizer import PortfolioConfig, select_portfolio_names, solve_portfolio_weights
from app.strategy.regime import compute_market_regime
from app.strategy.technical import compute_technical_signals


# --------------------------------------------------------------------------- matching rules
class TestAShareMatchingRules:
    def test_t_plus_1_blocks_same_day_sell(self):
        q = BarQuote("600519.SH", open=100.0, high=102.0, low=99.0, close=101.0, pre_close=100.0, volume=100000)
        buy = match_order(q, "BUY", 200, available_cash=50_000.0, slippage_bps=0.0)
        assert buy.filled and buy.filled_qty == 200
        # Bought today -> sellable_shares == 0 -> MUST reject sell!
        sell_same_day = match_order(q, "SELL", 200, sellable_shares=0, total_shares=200, slippage_bps=0.0)
        assert not sell_same_day.filled
        assert sell_same_day.reject_code == "T_PLUS_1_LOCKED"
        # Next trading day unlock -> sellable_shares == 200 -> fills cleanly
        sell_next_day = match_order(q, "SELL", 200, sellable_shares=200, total_shares=200, slippage_bps=0.0)
        assert sell_next_day.filled and sell_next_day.filled_qty == 200

    def test_100_share_lot_size_enforcement(self):
        q = BarQuote("000001.SZ", open=10.0, high=10.5, low=9.8, close=10.2, pre_close=10.0, volume=100000)
        r_small = match_order(q, "BUY", 99, available_cash=100_000.0, slippage_bps=0.0)
        assert not r_small.filled and r_small.reject_code == "BELOW_LOT_SIZE"
        r_round = match_order(q, "BUY", 275, available_cash=100_000.0, slippage_bps=0.0)
        assert r_round.filled and r_round.filled_qty == 200
        # Cash only allows 230 shares -> scales down to 200 shares
        r_cash = match_order(q, "BUY", 500, available_cash=2350.0, slippage_bps=0.0)
        assert r_cash.filled and r_cash.filled_qty == 200

    def test_price_limit_up_and_down_locks(self):
        # Main board 10%: pre_close=10.00 -> limit_up=11.00, limit_down=9.00
        q_up = BarQuote("600000.SH", open=11.00, high=11.00, low=11.00, close=11.00, pre_close=10.00, volume=50000)
        buy_up = match_order(q_up, "BUY", 100, available_cash=50_000.0)
        assert not buy_up.filled and buy_up.reject_code == "LIMIT_UP_LOCKED"

        q_down = BarQuote("600000.SH", open=9.00, high=9.00, low=9.00, close=9.00, pre_close=10.00, volume=50000)
        sell_down = match_order(q_down, "SELL", 100, sellable_shares=100, total_shares=100)
        assert not sell_down.filled and sell_down.reject_code == "LIMIT_DOWN_LOCKED"

        # ChiNext 20%: pre_close=10.00 -> 11.50 is NOT limit up (limit_up = 12.00)
        q_gem_ok = BarQuote("300750.SZ", open=11.50, high=11.80, low=11.20, close=11.60, pre_close=10.00, volume=50000)
        assert match_order(q_gem_ok, "BUY", 100, available_cash=50_000.0).filled
        q_gem_up = BarQuote("300750.SZ", open=12.00, high=12.00, low=12.00, close=12.00, pre_close=10.00, volume=50000)
        assert match_order(q_gem_up, "BUY", 100, available_cash=50_000.0).reject_code == "LIMIT_UP_LOCKED"

        # BSE 30%: pre_close=10.00 -> limit_up=13.00
        q_bse_ok = BarQuote("830799.BJ", open=12.50, high=12.80, low=12.00, close=12.50, pre_close=10.00, volume=50000)
        assert match_order(q_bse_ok, "BUY", 100, available_cash=50_000.0).filled
        q_bse_up = BarQuote("830799.BJ", open=13.00, high=13.00, low=13.00, close=13.00, pre_close=10.00, volume=50000)
        assert match_order(q_bse_up, "BUY", 100, available_cash=50_000.0).reject_code == "LIMIT_UP_LOCKED"

        # Suspended blocks both
        q_susp = BarQuote("600000.SH", open=10.0, high=10.0, low=10.0, close=10.0, pre_close=10.0, volume=0, is_suspended=True)
        assert match_order(q_susp, "BUY", 100, available_cash=50_000.0).reject_code == "SUSPENDED"
        assert match_order(q_susp, "SELL", 100, sellable_shares=100, total_shares=100).reject_code == "SUSPENDED"

    def test_exact_a_share_fees(self):
        # Small trade 10,000 CNY: min 5 CNY commission floor, 0.001% transfer, 0.05% sell stamp duty
        f_buy_small = compute_fees("BUY", 10_000.0)
        assert f_buy_small.commission == 5.0
        assert f_buy_small.stamp_duty == 0.0
        assert f_buy_small.transfer_fee == 0.10

        f_sell_small = compute_fees("SELL", 10_000.0)
        assert f_sell_small.commission == 5.0
        assert f_sell_small.stamp_duty == 5.0
        assert f_sell_small.transfer_fee == 0.10

        # Large trade 100,000 CNY: 0.015% = 15.0 CNY (> 5 floor), sell stamp = 50.0 CNY, transfer = 1.0 CNY
        f_sell_big = compute_fees("SELL", 100_000.0)
        assert f_sell_big.commission == 15.0
        assert f_sell_big.stamp_duty == 50.0
        assert f_sell_big.transfer_fee == 1.0


# --------------------------------------------------------------------------- purged walk-forward & no look-ahead
class TestPurgedWalkForwardAndNoLookAhead:
    def test_embargo_less_than_5_raises(self):
        with pytest.raises(LookAheadBiasError):
            PurgedWalkForwardSplitter(train_window=252, embargo_days=4, test_window=63)

    def test_strict_purging_and_embargo_gap(self):
        dates = pd.bdate_range("2023-01-01", periods=450)
        splitter = PurgedWalkForwardSplitter(train_window=252, embargo_days=5, test_window=63, label_horizon=5)
        folds = splitter.split(dates)
        assert len(folds) >= 2
        for fold in folds:
            assert len(fold.embargo_dates) == 5
            assert len(fold.purged_dates) == 5
            train_end_pos = dates.get_loc(fold.train_end)
            test_start_pos = dates.get_loc(fold.test_start)
            # Even the label end date (train_end_pos + 5) is strictly >= 5 trading days before test_start
            assert test_start_pos - (train_end_pos + 5) >= 5
            assert set(fold.train_dates).isdisjoint(set(fold.test_dates))

    def test_technical_and_regime_zero_lookahead_on_real_data(self, real_panel):
        cut = real_panel.dates[-30]
        full_tech = compute_technical_signals(real_panel)
        trunc_tech = compute_technical_signals(real_panel.slice_until(cut))
        pd.testing.assert_series_equal(full_tech.passed.loc[cut], trunc_tech.passed.loc[cut], check_names=False)
        pd.testing.assert_series_equal(full_tech.macd_top_div.loc[cut], trunc_tech.macd_top_div.loc[cut], check_names=False)
        pd.testing.assert_series_equal(full_tech.atr_14_raw.loc[cut], trunc_tech.atr_14_raw.loc[cut], check_names=False)

        full_reg = compute_market_regime(real_panel)
        trunc_reg = compute_market_regime(real_panel.slice_until(cut))
        assert full_reg.loc[cut, "regime"] == trunc_reg.loc[cut, "regime"]
        assert full_reg.loc[cut, "target_exposure"] == pytest.approx(trunc_reg.loc[cut, "target_exposure"])


# --------------------------------------------------------------------------- portfolio optimizer & buffer zone
class TestPortfolioConstraints:
    def test_single_stock_and_industry_caps_and_buffer_zone(self):
        codes = [f"0000{i:02d}.SZ" for i in range(1, 35)]
        scores = pd.Series(np.linspace(34, 1, len(codes)), index=codes)
        tech = pd.Series(True, index=codes)
        elig = pd.Series(True, index=codes)
        # Put first 6 stocks in same industry to stress-test 25% industry cap
        inds = pd.Series(["电子"] * 6 + [f"行业{i // 2}" for i in range(len(codes) - 6)], index=codes)
        cfg = PortfolioConfig(target_holdings=10, buffer_rank=25, max_single_weight=0.12, max_industry_weight=0.25)

        # Hold stock ranked #20 -> buffer zone must retain it!
        held = {codes[19]}
        selected, rank_map = select_portfolio_names(scores, tech, elig, held, set(), cfg, inds)
        assert codes[19] in selected
        assert len(selected) == 10

        # Solve both equal weight and risk parity against real-like cov
        rng = np.random.default_rng(7)
        ret_df = pd.DataFrame(rng.normal(0, 0.02, size=(60, len(codes))), columns=codes)
        for method in ("risk_parity", "equal_weight"):
            cfg_m = PortfolioConfig(
                target_holdings=10, max_single_weight=0.12, max_industry_weight=0.25, weight_method=method
            )
            w = solve_portfolio_weights(selected, ret_df, inds, target_exposure=0.90, config=cfg_m)
            assert sum(w.values()) <= 0.90 + 1e-5
            assert all(wt <= 0.12 + 1e-5 for wt in w.values())
            ind_totals: dict[str, float] = {}
            for c, wt in w.items():
                ind_totals[inds[c]] = ind_totals.get(inds[c], 0.0) + wt
            assert all(v <= 0.25 + 1e-5 for v in ind_totals.values())


# --------------------------------------------------------------------------- real-data M2 integration
class TestRealDataBacktestIntegration:
    def test_lgbm_walk_forward_and_backtest_on_real_data(self, factor_run):
        fwd_ex = forward_excess_returns(factor_run.panel, horizon=5)
        scorer = LGBMScorer(
            LGBMConfig(
                mode="lambdarank",
                train_window=252,
                embargo_days=5,
                test_window=252,
                n_estimators=30,
                ensemble_seeds=(42,),
            )
        )
        ml = scorer.run_walk_forward(factor_run.std, fwd_ex, factor_run.universe.eligible, adaptive=True)
        assert len(ml.folds) >= 1
        assert all(f["embargo_days"] >= 5 for f in ml.folds)
        assert ml.oos_scores.notna().sum().sum() > 0
        # Guardrail #3: ZERO scores allowed before first fold's out-of-sample test_start (no training backfill leakage!)
        first_oos = pd.Timestamp(ml.folds[0]["test_start"])
        pre_oos = ml.oos_scores.loc[ml.oos_scores.index < first_oos]
        assert pre_oos.isna().all().all(), "Look-ahead leakage: pre-OOS training dates must remain NaN!"
        assert len(ml.oos_shap) > 0
        assert ml.latest_booster is not None

        tech = compute_technical_signals(factor_run.panel)
        reg = compute_market_regime(factor_run.panel)
        bt = AShareBacktestEngine(
            BacktestConfig(holding_mode="fixed", rebalance_days=10, weight_method="risk_parity")
        ).run(factor_run.panel, ml.oos_scores, factor_run.universe.eligible, tech, reg)
        assert len(bt.equity_curve) > 10
        assert len(bt.trades) > 0
        assert bt.metrics["total_commission"] > 0
        assert "sharpe_ratio" in bt.metrics and "max_drawdown" in bt.metrics
        # All executed buy lots must be multiples of 100
        for tr in bt.trades:
            if tr["side"] == "BUY":
                assert tr["qty"] % 100 == 0 and tr["qty"] >= 100

    def test_two_level_research_cache_accelerates_parameter_sweeps(self, real_db, sample_codes):
        from app.strategy.alpha_strategy import (
            AlphaStrategyService,
            clear_research_cache,
            get_research_cache_status,
        )

        clear_research_cache()
        svc = AlphaStrategyService(real_db)
        sub_codes = sample_codes[:35]

        b1 = svc.run_full_pipeline(
            codes=sub_codes,
            lgbm_config=LGBMConfig(mode="lambdarank", n_estimators=25, test_window=252, ensemble_seeds=(42,)),
            bt_config=BacktestConfig(weight_method="equal_weight", enable_regime_timing=True),
            include_ew_compare=False,
            include_heatmap=False,
            use_cache=True,
        )
        assert b1.cache_info["factor_cache_hit"] is False
        assert b1.cache_info["ml_cache_hit"] is False

        # Second experiment changes portfolio/timing params -> MUST hit BOTH Level-1 & Level-2 cache!
        b2 = svc.run_full_pipeline(
            codes=sub_codes,
            lgbm_config=LGBMConfig(mode="lambdarank", n_estimators=25, test_window=252, ensemble_seeds=(42,)),
            bt_config=BacktestConfig(weight_method="equal_weight", enable_regime_timing=False),
            include_ew_compare=False,
            include_heatmap=False,
            use_cache=True,
        )
        assert b2.cache_info["factor_cache_hit"] is True
        assert b2.cache_info["ml_cache_hit"] is True
        pd.testing.assert_frame_equal(b1.ml_result.oos_scores, b2.ml_result.oos_scores)

        st = get_research_cache_status(real_db)
        assert st["factor_panel_cached"] is True
        assert "lambdarank" in st["cached_ml_modes"]
        clear_research_cache()

    def test_dynamic_holding_policy_rules(self):
        from app.strategy.dynamic_holding import (
            DynamicHoldingConfig,
            HeldPositionState,
            compute_dynamic_stop_price,
            select_dynamic_portfolio,
        )

        codes = [f"0000{i:02d}.SZ" for i in range(1, 201)]
        scores = pd.Series(np.linspace(5.0, -5.0, len(codes)), index=codes)
        tech = pd.Series(True, index=codes)
        elig = pd.Series(True, index=codes)
        inds = pd.Series([f"行业{i % 10}" for i in range(len(codes))], index=codes)
        pcfg = PortfolioConfig(target_holdings=5, top_candidates=30, buffer_rank=35)
        dcfg = DynamicHoldingConfig(min_hold_days=10, buffer_rank=35, deep_exit_rank=150, exit_confirm_days=3, swap_score_gap=0.7)

        # Case 1: Position ranked #180 but hold_days=3 (<10) -> protected by min_hold_days
        # Case 2: Position ranked #190, hold_days=15, pnl=+12% & above_ma20 -> kept by profit riding!
        # Case 3: Position ranked #185, hold_days=15, pnl=-2%, weak_rank_streak=3 -> dynamically exited!
        # Case 4: Position ranked #186, hold_days=15, pnl=-2%, weak_rank_streak=1 -> observed, NOT exited yet!
        held = {
            codes[179]: HeldPositionState(codes[179], hold_days=3, avg_cost=10.0, current_price=9.8, highest_price=10.2),
            codes[189]: HeldPositionState(codes[189], hold_days=15, avg_cost=10.0, current_price=11.2, highest_price=11.5, above_ma20=True, weak_rank_streak=5),
            codes[184]: HeldPositionState(codes[184], hold_days=15, avg_cost=10.0, current_price=9.8, highest_price=10.1, weak_rank_streak=3),
            codes[185]: HeldPositionState(codes[185], hold_days=15, avg_cost=10.0, current_price=9.8, highest_price=10.1, weak_rank_streak=1),
        }
        res = select_dynamic_portfolio(scores, tech, elig, held, set(), pcfg, dcfg, inds, regime="NEUTRAL", target_exposure=0.55, allow_new_entries=True)
        assert codes[179] in res.selected and "最小持有期保护" in res.hold_reasons[codes[179]]
        assert codes[189] in res.selected and "浮盈趋势保护" in res.hold_reasons[codes[189]]
        assert codes[185] in res.selected and "排名波动观察" in res.hold_reasons[codes[185]]
        assert codes[184] not in res.selected and codes[184] in res.sell_reasons
        assert len(res.selected) == 5  # remaining slots dynamically refilled

        # Post-stop cooldown blocks new entries while still allowing exits
        res_cd = select_dynamic_portfolio(scores, tech, elig, held, set(), pcfg, dcfg, inds, regime="DEFENSIVE", target_exposure=0.15, allow_new_entries=False)
        assert codes[184] not in res_cd.selected
        assert len(res_cd.buy_reasons) == 0

        # Profit-protected trailing stop locks above breakeven (+2%) once peak gain >= +15%
        hard, trail, label = compute_dynamic_stop_price(avg_cost=10.0, highest_price=11.6, atr_raw=0.4, dyn_cfg=dcfg)
        assert hard == pytest.approx(9.2)
        assert trail >= 10.2 and "浮盈保护" in label

    def test_start_date_slices_simulation_without_starving_walk_forward(self, real_db, sample_codes):
        from app.strategy.alpha_strategy import AlphaStrategyService, clear_research_cache

        clear_research_cache()
        svc = AlphaStrategyService(real_db)
        sub_codes = sample_codes[:35]

        b_full = svc.run_full_pipeline(
            codes=sub_codes,
            lgbm_config=LGBMConfig(mode="regression", n_estimators=20, test_window=252, ensemble_seeds=(42,)),
            bt_config=BacktestConfig(weight_method="equal_weight", holding_mode="dynamic"),
            include_ew_compare=False,
            include_heatmap=False,
            use_cache=True,
        )
        assert len(b_full.backtest.equity_curve) >= 20
        mid_idx = len(b_full.backtest.equity_curve) // 2
        mid_date = pd.Timestamp(b_full.backtest.equity_curve[mid_idx]["date"]).date()

        # Passing start=mid_date must slice ONLY the simulation window, reusing full-history
        # Walk-Forward training folds and hitting both Level-1 & Level-2 caches!
        b_slice = svc.run_full_pipeline(
            codes=sub_codes,
            start=mid_date,
            lgbm_config=LGBMConfig(mode="regression", n_estimators=20, test_window=252, ensemble_seeds=(42,)),
            bt_config=BacktestConfig(weight_method="equal_weight", holding_mode="dynamic"),
            include_ew_compare=False,
            include_heatmap=False,
            use_cache=True,
        )
        assert b_slice.cache_info["factor_cache_hit"] is True
        assert b_slice.cache_info["ml_cache_hit"] is True
        assert b_slice.ml_result.folds == b_full.ml_result.folds
        assert b_slice.backtest.metrics["start_date"] >= str(mid_date)
        assert len(b_slice.backtest.equity_curve) < len(b_full.backtest.equity_curve)
        first_fold_start = b_slice.ml_result.folds[0]["test_start"]
        assert b_slice.backtest.metrics["start_date"] >= first_fold_start
        clear_research_cache()

    def test_drawdown_fuse_rolling_peak_prevents_cash_trap_while_preserving_redlines(self):
        from app.broker.drawdown_fuse import (
            DrawdownFuseConfig,
            DrawdownFuseState,
            compute_rolling_peak,
            step_drawdown_fuse,
        )

        cfg = DrawdownFuseConfig(warn_pct=0.08, halt_pct=0.12, warn_exposure_mult=0.50, rolling_peak_days=120)
        st = DrawdownFuseState(status="NORMAL", peak_equity=100.0)

        # 1) Isolated spike to 123.0 followed by -11.2% pullback to 109.2 -> MUST trigger WARNING (0.5x) immediately
        step_drawdown_fuse(st, 123.0, "OFFENSIVE", cfg)
        res_warn = step_drawdown_fuse(st, 109.2, "OFFENSIVE", cfg)
        assert res_warn.status == "WARNING"
        assert res_warn.exposure_mult == pytest.approx(0.50)
        assert res_warn.liquidate_all is False

        # 2) While the 123.0 spike ages inside the 120d window, WARNING remains active
        for _ in range(118):
            r = step_drawdown_fuse(st, 111.0, "OFFENSIVE", cfg)
        assert r.status == "WARNING"

        # 3) Once the ancient 123.0 spike rolls out past 120 trading days, control peak rolls to 111.0 -> exits WARNING!
        res_rel = step_drawdown_fuse(st, 111.0, "OFFENSIVE", cfg)
        assert res_rel.status == "NORMAL"
        assert res_rel.exposure_mult == pytest.approx(1.0)

        # 4) Hard -12% redline MUST still immediately trigger HALTED + liquidate_all=True
        res_halt = step_drawdown_fuse(st, 96.0, "DEFENSIVE", cfg)
        assert res_halt.status == "HALTED"
        assert res_halt.exposure_mult == 0.0
        assert res_halt.liquidate_all is True

        # 5) Live paper helper parity: <120 rows keeps stored_peak; >=120 rows ages out ancient spike
        assert compute_rolling_peak([123.0] + [110.0] * 50, 111.0, 123.0, window_days=120) == pytest.approx(123.0)
        assert compute_rolling_peak([123.0] + [110.0] * 120, 111.0, 123.0, window_days=120) == pytest.approx(111.0)

    def test_huber_10d_bag3_ensemble_and_antichase_guard(self, factor_run, tmp_path):
        from app.db.sqlite_client import SQLiteDatabase
        from app.ml.lgbm_scorer import EnsembleBooster
        from app.ml.model_registry import ModelRegistry

        # 1) Anti-Chase guard: default require_trend=False blocks overheated & macd_top_div
        #    while NOT discarding healthy below-MA20 pullback stocks
        tech_ac = compute_technical_signals(factor_run.panel)
        tech_tr = compute_technical_signals(factor_run.panel, require_trend=True)
        assert not (tech_ac.passed & tech_ac.overheated).any().any()
        assert not (tech_ac.passed & tech_ac.macd_top_div).any().any()
        assert tech_ac.passed.sum().sum() >= tech_tr.passed.sum().sum()

        # 2) Default Huber 10d + 6-Seed Bagging + strict embargo >= 10 zero look-ahead
        fwd_ex10 = forward_excess_returns(factor_run.panel, horizon=10)
        cfg = LGBMConfig(n_estimators=25, test_window=252)
        assert cfg.mode == "regression"
        assert cfg.label_horizon == 10
        assert cfg.embargo_days >= 10
        assert len(cfg.effective_seeds()) == 6

        scorer = LGBMScorer(cfg)
        ml = scorer.run_walk_forward(factor_run.std, fwd_ex10, factor_run.universe.eligible, adaptive=True)
        assert isinstance(ml.latest_booster, EnsembleBooster)
        assert len(ml.latest_booster.boosters) == 6
        assert all(f["embargo_days"] >= 10 for f in ml.folds)
        first_oos = pd.Timestamp(ml.folds[0]["test_start"])
        assert ml.oos_scores.loc[ml.oos_scores.index < first_oos].isna().all().all()

        # 3) ModelRegistry save & reload preserves full 6-seed EnsembleBooster & identical predictions/SHAP
        sqlite = SQLiteDatabase(tmp_path / "reg_test.db")
        sqlite.init_schema()
        reg = ModelRegistry(sqlite_db=sqlite, models_dir=tmp_path / "models")
        saved = reg.save_version(ml, model_type="regression", embargo_days=10, activate=True, notes="bag6 test")
        loaded_booster, meta = reg.load_active_booster()
        assert meta["version_id"] == saved["version_id"]
        assert isinstance(loaded_booster, EnsembleBooster)
        assert len(loaded_booster.boosters) == 6

        from app.ml.lgbm_scorer import build_ml_dataset

        last_dt = factor_run.panel.dates[-1]
        latest_df = build_ml_dataset(
            factor_run.std,
            factor_run.universe.eligible,
            fwd_excess=None,
            feature_names=cfg.feature_names,
            dates_filter=pd.DatetimeIndex([last_dt]),
        )
        s1, sh1 = scorer.predict_with_shap(latest_df, ml.latest_booster)
        s2, sh2 = scorer.predict_with_shap(latest_df, loaded_booster)
        np.testing.assert_allclose(s1, s2, atol=1e-6)
        np.testing.assert_allclose(sh1.to_numpy(), sh2.to_numpy(), atol=1e-6)

    def test_realtime_regime_parity_and_baseline_isolation(self, real_db, real_panel):
        from datetime import timedelta

        from app.strategy.realtime_regime import RealtimeRegimeService
        from app.strategy.regime import RegimeConfig, classify_regime_detail, classify_regime_point

        cfg = RegimeConfig()
        reg_df = compute_market_regime(real_panel, cfg)
        last = reg_df.iloc[-1]
        # Shared classifier must match compute_market_regime identically (including dual-index CSI300 inputs)
        idx = real_panel.index_close["000852.SH"].reindex(real_panel.dates).ffill()
        r5 = float(idx.iloc[-1] / idx.iloc[-6] - 1.0)
        idx300 = real_panel.index_close.get("000300.SH")
        r5_300 = float(idx300.reindex(real_panel.dates).ffill().iloc[-1] / idx300.reindex(real_panel.dates).ffill().iloc[-6] - 1.0) if idx300 is not None else 0.0
        cls_reg, cls_exp, cls_style, cls_mcap_q = classify_regime_detail(
            float(last["csi1000_close"]),
            float(last["csi1000_ma20"]),
            float(last["csi1000_ma60"]),
            float(last["breadth_above_ma20"]),
            r5,
            cfg,
            csi300_close=float(last["csi300_close"]) if pd.notna(last.get("csi300_close")) else None,
            csi300_ma20=float(last["csi300_ma20"]) if pd.notna(last.get("csi300_ma20")) else None,
            csi300_ma60=float(last["csi300_ma60"]) if pd.notna(last.get("csi300_ma60")) else None,
            csi300_ret_5d=r5_300,
        )
        assert cls_reg == last["regime"]
        assert cls_exp == pytest.approx(float(last["target_exposure"]))
        assert cls_style == last["style_mode"]
        assert cls_mcap_q == pytest.approx(float(last["min_mcap_quantile"]))

        # Baseline strictly loads finalized EOD bars < live_quote_date (never double-counts today)
        svc = RealtimeRegimeService(cfg)
        last_d = pd.to_datetime(last["trade_date"]).date()
        base = svc._ensure_baseline(real_db, last_d + timedelta(days=1))
        assert base.last_eod_date <= last_d
        assert len(base.codes) > 100
        assert base.idx_cnt_19 == 19
        assert base.idx_cnt_59 == 59
        assert base.idx_close_5d_ago is not None and base.idx_close_5d_ago > 0
        assert base.csi300_cnt_19 == 19 and base.csi300_cnt_59 == 59

        # 1) Default V5-P10 Aggressive regime profile (v5_floor30: G5_BearOnly_Floor30) verification
        assert cfg.regime_profile == "v5_floor30"
        assert classify_regime_detail(
            7200, 7000, 6800, 0.52, 0.02, cfg,
            csi300_close=4100, csi300_ma20=4000, csi300_ma60=3900, csi300_ret_5d=0.01,
        ) == ("OFFENSIVE", 0.98, "ALL_CAP", 0.0)
        # V5 Bear-only gating: CSI1000 bear + CSI300 bull -> 80% LARGE_CAP_RESCUE (Top-25% core)
        assert classify_regime_detail(
            6200, 6500, 6800, 0.30, -0.02, cfg,
            csi300_close=4100, csi300_ma20=4000, csi300_ma60=3900, csi300_ret_5d=0.01,
        ) == ("NEUTRAL", 0.80, "LARGE_CAP_RESCUE", 0.75)
        # V5 Bear with CSI300 weak (no rescue) -> 30% DEFENSIVE floor (eliminates 0% cash trap)
        assert classify_regime_detail(
            6200, 6500, 6800, 0.22, -0.03, cfg,
            csi300_close=3700, csi300_ma20=3900, csi300_ma60=4000, csi300_ret_5d=-0.03,
        ) == ("DEFENSIVE", 0.30, "ALL_CAP", 0.0)
        # V5 Structural bear-only gating (G5_BearOnly_Floor30): NO panic-bottom whipsaw dump when CSI300 > MA60!
        assert classify_regime_detail(
            6200, 6500, 6800, 0.15, -0.02, cfg,
            csi300_close=4100, csi300_ma20=4000, csi300_ma60=3900, csi300_ret_5d=0.01,
        ) == ("NEUTRAL", 0.80, "LARGE_CAP_RESCUE", 0.75)
        # V5 Healthy bull / golden-cross / non-bear -> stays 98% OFFENSIVE ALL_CAP
        assert classify_regime_detail(
            6900, 7050, 6800, 0.44, -0.01, cfg,
            csi300_close=4100, csi300_ma20=4000, csi300_ma60=3900, csi300_ret_5d=0.00,
        ) == ("OFFENSIVE", 0.98, "ALL_CAP", 0.0)

        # 2) Legacy V3 Golden-Cross TopSafe + D2_Dual_Rescue60_Cap70 backward-compatibility verification
        cfg_v3 = RegimeConfig(regime_profile="v3_legacy", dual_rescue_min_mcap_quantile=0.70)
        assert classify_regime_point(7200, 7000, 6800, 0.52, 0.02, cfg_v3) == ("OFFENSIVE", 0.98)
        assert classify_regime_point(7000, 7050, 6800, 0.44, 0.00, cfg_v3) == ("NEUTRAL", 0.75)  # >= MA20*0.985
        assert classify_regime_point(6880, 7050, 6800, 0.44, -0.02, cfg_v3) == ("NEUTRAL", 0.45)  # top break < MA20*0.985
        assert classify_regime_point(6600, 6500, 6800, 0.45, 0.02, cfg_v3) == ("NEUTRAL", 0.30)  # death-cross bounce
        assert classify_regime_point(6200, 6500, 6800, 0.22, -0.03, cfg_v3) == ("DEFENSIVE", 0.0)  # deep bear 0% cash
        assert classify_regime_point(6200, 6500, 6800, 0.30, -0.02, cfg_v3) == ("DEFENSIVE", 0.10)  # regular bear 10%

        assert classify_regime_detail(
            6200, 6500, 6800, 0.30, -0.02, cfg_v3,
            csi300_close=4100, csi300_ma20=4000, csi300_ma60=3900, csi300_ret_5d=0.01,
        ) == ("NEUTRAL", 0.60, "LARGE_CAP_RESCUE", 0.70)
        assert classify_regime_detail(
            6200, 6500, 6800, 0.30, -0.02, cfg_v3,
            csi300_close=4100, csi300_ma20=4000, csi300_ma60=3900, csi300_ret_5d=-0.06,
        ) == ("DEFENSIVE", 0.10, "ALL_CAP", 0.0)
        assert classify_regime_detail(
            6200, 6500, 6800, 0.15, -0.02, cfg_v3,
            csi300_close=4100, csi300_ma20=4000, csi300_ma60=3900, csi300_ret_5d=0.01,
        ) == ("DEFENSIVE", 0.0, "ALL_CAP", 0.0)
        assert classify_regime_detail(
            7200, 7000, 6800, 0.52, 0.02, cfg_v3,
            csi300_close=4100, csi300_ma20=4000, csi300_ma60=3900, csi300_ret_5d=0.01,
        ) == ("OFFENSIVE", 0.98, "ALL_CAP", 0.0)

    def test_optional_idle_cash_yield_accrual(self, factor_run):
        # Pure cash test (all scores NaN / zero exposure) verifies exact daily overnight money-market yield
        panel = factor_run.panel
        elig = factor_run.universe.eligible
        tech = compute_technical_signals(panel)
        reg = compute_market_regime(panel)
        reg["regime"] = "DEFENSIVE"
        reg["target_exposure"] = 0.0
        reg["style_mode"] = "ALL_CAP"
        reg["min_mcap_quantile"] = 0.0
        scores = pd.DataFrame(0.0, index=panel.dates, columns=panel.codes)

        res0 = AShareBacktestEngine(BacktestConfig(cash_yield_rate=0.0)).run(
            panel, scores, elig, tech, reg, start_date=panel.dates[-60]
        )
        res15 = AShareBacktestEngine(BacktestConfig(cash_yield_rate=0.015)).run(
            panel, scores, elig, tech, reg, start_date=panel.dates[-60]
        )
        assert res0.metrics["total_cash_interest"] == 0.0
        assert res0.metrics["total_return"] == pytest.approx(0.0, abs=1e-6)
        assert res15.metrics["total_cash_interest"] > 0.0
        assert res15.metrics["total_return"] > res0.metrics["total_return"]
        # 59 overnight accruals at 1.5%/252 on 1,000,000 CNY ~ 3,518 CNY
        expected_mult = (1.0 + 0.015 / 252.0) ** (len(res15.daily_nav) - 1) - 1.0
        assert res15.metrics["total_return"] == pytest.approx(expected_mult, rel=1e-3)

    def test_bull_momentum_overlay_zero_lookahead_and_regime_gating(self, factor_run):
        from app.strategy.regime import apply_bull_momentum_overlay, compute_bull_momentum_zscores

        panel = factor_run.panel
        elig = factor_run.universe.eligible
        cut = panel.dates[-20]

        # 1) Strictly causal zero look-ahead check on truncated panel
        zh_full, zr_full = compute_bull_momentum_zscores(panel, elig)
        trunc_panel = panel.slice_until(cut)
        zh_trunc, zr_trunc = compute_bull_momentum_zscores(trunc_panel, elig.loc[:cut])
        pd.testing.assert_series_equal(zh_full.loc[cut], zh_trunc.loc[cut], check_names=False)
        pd.testing.assert_series_equal(zr_full.loc[cut], zr_trunc.loc[cut], check_names=False)

        # 2) Regime gating: ZERO modification in NEUTRAL or DEFENSIVE; monotonic tilt in OFFENSIVE
        base_scores = pd.Series(np.linspace(1.0, -1.0, len(panel.codes)), index=panel.codes)
        for non_bull in ("NEUTRAL", "DEFENSIVE"):
            unchanged = apply_bull_momentum_overlay(
                base_scores, non_bull, zh_full.loc[cut], zr_full.loc[cut], w_h120=0.10, w_r20=0.08
            )
            pd.testing.assert_series_equal(unchanged, base_scores)

        tilted = apply_bull_momentum_overlay(
            base_scores, "OFFENSIVE", zh_full.loc[cut], zr_full.loc[cut], w_h120=0.10, w_r20=0.08
        )
        assert not np.allclose(tilted.to_numpy(), base_scores.to_numpy(), equal_nan=True)
        # Stocks with high momentum z-scores must gain relative rank/score vs low momentum stocks
        zh_row = zh_full.loc[cut].fillna(0.0)
        zr_row = zr_full.loc[cut].fillna(0.0)
        mom_comb = 0.10 * zh_row + 0.08 * zr_row
        base_z = (base_scores - base_scores.mean()) / base_scores.std()
        assert np.corrcoef((tilted - base_z).to_numpy(), mom_comb.to_numpy())[0, 1] > 0.99

        # 3) BacktestConfig defaults expose verified Champion V5-P10 Aggressive parameters
        cfg = BacktestConfig()
        assert cfg.holding_mode == "tranche"
        assert cfg.n_tranches == 4
        assert cfg.tranche_step_days == 5
        assert cfg.target_holdings == 15
        assert cfg.buffer_rank == 35
        assert cfg.weight_method == "score_inv_vol"
        assert cfg.max_vol_pct == pytest.approx(0.75)
        assert cfg.score_alpha == pytest.approx(0.5)
        assert cfg.inv_vol_beta == pytest.approx(1.0)
        assert cfg.equity_budget_scale == pytest.approx(1.0)
        assert cfg.bull_mom_h120_weight == pytest.approx(0.25)
        assert cfg.bull_mom_ret20_weight == pytest.approx(0.0)
        assert cfg.non_bull_dl250_weight == pytest.approx(0.10)
        assert cfg.non_bull_bp250_weight == pytest.approx(0.10)
        assert cfg.drawdown_warn_pct == pytest.approx(0.11)
        assert cfg.drawdown_halt_pct == pytest.approx(0.12)
        assert cfg.warn_exposure_mult == pytest.approx(0.70)

        # 4) Non-bull 250d low-position safety anchor: strictly causal zero look-ahead + regime gating!
        from app.strategy.regime import apply_non_bull_lowpos_overlay, compute_non_bull_lowpos_zscores

        zdl_full, zbp_full = compute_non_bull_lowpos_zscores(panel, elig)
        zdl_trunc, zbp_trunc = compute_non_bull_lowpos_zscores(trunc_panel, elig.loc[:cut])
        pd.testing.assert_series_equal(zdl_full.loc[cut], zdl_trunc.loc[cut], check_names=False)
        pd.testing.assert_series_equal(zbp_full.loc[cut], zbp_trunc.loc[cut], check_names=False)

        # OFFENSIVE bull regime MUST leave scores completely untouched; NEUTRAL/DEFENSIVE applies anchor
        pd.testing.assert_series_equal(
            apply_non_bull_lowpos_overlay(base_scores, "OFFENSIVE", zdl_full.loc[cut], zbp_full.loc[cut]),
            base_scores,
        )
        for non_bull in ("NEUTRAL", "DEFENSIVE"):
            anchored = apply_non_bull_lowpos_overlay(
                base_scores, non_bull, zdl_full.loc[cut], zbp_full.loc[cut], w_dl250=0.10, w_bp250=0.10
            )
            assert not np.allclose(anchored.to_numpy(), base_scores.to_numpy(), equal_nan=True)

    def test_ex_dividend_and_stock_split_accounting_zero_phantom_loss(self):
        """Regression test for real BYD 2025-07-29 (10送8转12派39.74元, k=3.0) & cash dividend:
        verifies zero phantom crash, zero false -8% stop-loss, zero false limit-down lock,
        and exact CSDC share-split + cash dividend accounting."""
        from app.core.constants import calc_limit_prices
        from app.data.akshare_provider import parse_tencent_fh_dict
        from app.factors.panel import MarketPanel

        # 1) Parser unit checks on real Tencent r[6] payloads
        byd_act = parse_tencent_fh_dict({"FHcontent": "10送8股, 10转12股, 10派39.74元", "fh_sh": "39.74"})
        assert byd_act is not None
        assert byd_act["split_mult"] == pytest.approx(3.0)
        assert byd_act["cash_div"] == pytest.approx(3.974)
        assert byd_act["is_unparsed_event"] is False

        mt_act = parse_tencent_fh_dict({"FHcontent": "增加特别派息10派219.1元", "fh_sh": "219.1"})
        assert mt_act is not None
        assert mt_act["split_mult"] == pytest.approx(1.0)
        assert mt_act["cash_div"] == pytest.approx(21.91)

        # 2) Build exact 12-day deterministic panel modeled on BYD 2025-07-29 split (day 5) + cash div (day 8)
        dates = pd.bdate_range("2025-07-22", periods=12)
        code = "002594.SZ"
        # Days 0..4: raw 337.00; Day 5: 3-for-1 split + 3.974 div -> ex_ref = (337.00 - 3.974)/3 = 111.01, close = 111.42 (+0.37%)
        # Days 6..7: raw 111.42; Day 8: pure cash div 1.42 -> ex_ref = 110.00, close = 110.00 (0.00%); Days 9..11: 110.00
        raw_c = [337.00] * 5 + [111.42, 111.42, 111.42, 110.00, 110.00, 110.00, 110.00]
        raw_o = [337.00] * 5 + [112.01, 111.42, 111.42, 110.00, 110.00, 110.00, 110.00]
        pre_c = [337.00] * 5 + [111.01, 111.42, 111.42, 110.00, 110.00, 110.00, 110.00]
        split_v = [1.0] * 5 + [3.0] + [1.0] * 6
        div_v = [0.0] * 5 + [3.974] + [0.0, 0.0, 1.42, 0.0, 0.0, 0.0]
        adj_v = [1.0]
        for i in range(1, len(dates)):
            adj_v.append(adj_v[-1] * (raw_c[i - 1] / pre_c[i]) if abs(pre_c[i] - raw_c[i - 1]) > 1e-6 else adj_v[-1])
        lu = [calc_limit_prices(p, code, False)[0] for p in pre_c]
        ld = [calc_limit_prices(p, code, False)[1] for p in pre_c]

        def _df(vals):
            return pd.DataFrame({code: vals}, index=dates, dtype=float)

        panel = MarketPanel(
            dates=dates,
            codes=[code],
            open=_df(raw_o),
            high=_df(raw_o),
            low=_df(raw_c),
            close=_df(raw_c),
            pre_close=_df(pre_c),
            volume=_df([1_000_000.0] * len(dates)),
            amount=_df([1e8] * len(dates)),
            turnover=_df([1.0] * len(dates)),
            adj=_df(adj_v),
            is_st=pd.DataFrame({code: [False] * len(dates)}, index=dates),
            is_suspended=pd.DataFrame({code: [False] * len(dates)}, index=dates),
            pe_ttm=_df([20.0] * len(dates)),
            pb=_df([3.0] * len(dates)),
            total_mv=_df([1e11] * len(dates)),
            limit_up=_df(lu),
            limit_down=_df(ld),
            index_close={"000852.SH": pd.Series(5000.0, index=dates), "000300.SH": pd.Series(4000.0, index=dates)},
            basic=pd.DataFrame([{"ts_code": code, "name": "比亚迪", "sw_l1_name": "汽车"}]),
            split_mult=_df(split_v),
            cash_div=_df(div_v),
        )
        # Verify multiplicative total-return identity on split day (day 5): +0.369% NOT -66.94%!
        assert panel.returns.loc[dates[5], code] == pytest.approx(111.42 / 111.01 - 1.0, abs=1e-5)
        assert panel.returns.loc[dates[8], code] == pytest.approx(0.0, abs=1e-5)

        scores = pd.DataFrame({code: [1.0] * len(dates)}, index=dates)
        elig = pd.DataFrame({code: [True] * len(dates)}, index=dates)
        tech = compute_technical_signals(panel)
        reg = pd.DataFrame(
            {"regime": "OFFENSIVE", "target_exposure": 0.90, "style_mode": "ALL_CAP", "min_mcap_quantile": 0.0},
            index=dates,
        )
        res = AShareBacktestEngine(
            BacktestConfig(
                initial_cash=1_000_000.0,
                holding_mode="fixed",
                rebalance_days=20,
                target_holdings=1,
                max_single_weight=0.50,
                max_industry_weight=1.0,
                weight_method="equal_weight",
                slippage_bps=0.0,
                hard_stop_pct=0.08,
                enable_regime_timing=False,
                enable_technical_filter=False,
                bull_mom_h120_weight=0.0,
            )
        ).run(panel, scores, elig, tech, reg)

        # Must buy on day 1, NEVER trigger false -8% stop on split day 5, ZERO rejected orders, positive total return!
        assert len(res.rejected_orders) == 0
        sells = [t for t in res.trades if t["side"] == "SELL"]
        assert len(sells) == 0, f"Unexpected false stop/sell on split day: {sells}"
        # Equity on split day 5 MUST rise vs day 4 (+0.37% on position), NEVER drop -30%!
        nav_d4 = float(res.daily_nav.iloc[4])
        nav_d5 = float(res.daily_nav.iloc[5])
        nav_d8 = float(res.daily_nav.iloc[8])
        assert nav_d5 > nav_d4, f"Phantom loss on 3-for-1 split day: d4={nav_d4}, d5={nav_d5}"
        assert nav_d8 == pytest.approx(nav_d5, abs=5.0), f"Phantom loss on cash dividend day: d5={nav_d5}, d8={nav_d8}"

    def test_champion_v3_rescue60_new_entry_neutral75_hold_only_and_deterministic_sort(self, factor_run):
        """Verify Champion V3 upgrades:
        1) E6: 60% LARGE_CAP_RESCUE (N=15 -> tw=4.0% == add_tol) executes brand-new entries cleanly.
        2) E9: NEUTRAL 75% bull-hold rollover blocks chasing brand-new entries while keeping existing holds.
        3) Deterministic ts_code tie-breaker in select_dynamic_portfolio when truncating tied rank=9999 holdings.
        """
        from app.strategy.dynamic_holding import DynamicHoldingConfig, HeldPositionState, select_dynamic_portfolio

        # 1) Deterministic truncation test across reversed dict insertion orders
        codes = [f"0000{i:02d}.SZ" for i in range(1, 20)]
        scores = pd.Series(np.linspace(1.0, 0.1, 5), index=codes[:5])
        tech = pd.Series(True, index=codes)
        elig = pd.Series([True] * 5 + [False] * 14, index=codes)
        inds = pd.Series([f"行业{i % 8}" for i in range(len(codes))], index=codes)
        pcfg = PortfolioConfig(target_holdings=5, top_candidates=10, buffer_rank=15)
        dcfg = DynamicHoldingConfig(min_hold_days=10)
        held_fwd = {c: HeldPositionState(c, hold_days=2, avg_cost=10.0, current_price=10.0, highest_price=10.0) for c in codes[5:13]}
        held_rev = {c: held_fwd[c] for c in reversed(list(held_fwd.keys()))}
        r_fwd = select_dynamic_portfolio(scores, tech, elig, held_fwd, set(), pcfg, dcfg, inds, regime="NEUTRAL", target_exposure=0.60, allow_new_entries=True)
        r_rev = select_dynamic_portfolio(scores, tech, elig, held_rev, set(), pcfg, dcfg, inds, regime="NEUTRAL", target_exposure=0.60, allow_new_entries=True)
        assert r_fwd.selected == r_rev.selected == sorted(held_fwd.keys())[:5]

        # 2) E6 & E9 on real DuckDB slice
        panel = factor_run.panel
        elig_df = factor_run.universe.eligible
        tech_r = compute_technical_signals(panel)
        scores_df = pd.DataFrame(
            np.tile(np.linspace(2.0, -2.0, len(panel.codes)), (len(panel.dates), 1)),
            index=panel.dates,
            columns=panel.codes,
        )
        start_d = panel.dates[-25]

        # E6: Pure 60% LARGE_CAP_RESCUE with N=15 (tw=4.0% <= add_tol=4.0%) MUST buy brand-new stocks in dynamic mode!
        reg_rescue = pd.DataFrame(
            {"regime": "NEUTRAL", "target_exposure": 0.60, "style_mode": "LARGE_CAP_RESCUE", "min_mcap_quantile": 0.70},
            index=panel.dates,
        )
        bt_rescue = AShareBacktestEngine(
            BacktestConfig(
                holding_mode="dynamic",
                target_holdings=15,
                weight_method="equal_weight",
                enable_technical_filter=False,
                bull_mom_h120_weight=0.0,
                non_bull_dl250_weight=0.0,
                non_bull_bp250_weight=0.0,
            )
        ).run(panel, scores_df, elig_df, tech_r, reg_rescue, start_date=start_d)
        assert any(t["side"] == "BUY" for t in bt_rescue.trades), "Champion V3 E6 failed: 60% LARGE_CAP_RESCUE blocked new entries!"

        # E9: Pure NEUTRAL 75% (from empty cash) MUST NOT chase brand-new entries when block_new_entry_bull_hold=True
        reg_n75 = pd.DataFrame(
            {"regime": "NEUTRAL", "target_exposure": 0.75, "style_mode": "ALL_CAP", "min_mcap_quantile": 0.0},
            index=panel.dates,
        )
        bt_n75_block = AShareBacktestEngine(
            BacktestConfig(
                holding_mode="dynamic",
                target_holdings=15,
                weight_method="equal_weight",
                block_new_entry_bull_hold=True,
                enable_technical_filter=False,
            )
        ).run(panel, scores_df, elig_df, tech_r, reg_n75, start_date=start_d)
        assert len([t for t in bt_n75_block.trades if t["side"] == "BUY"]) == 0
        bt_n75_allow = AShareBacktestEngine(
            BacktestConfig(
                holding_mode="dynamic",
                target_holdings=15,
                weight_method="equal_weight",
                block_new_entry_bull_hold=False,
                enable_technical_filter=False,
            )
        ).run(panel, scores_df, elig_df, tech_r, reg_n75, start_date=start_d)
        assert len([t for t in bt_n75_allow.trades if t["side"] == "BUY"]) > 0


# --------------------------------------------------------------------------- V5-P10 Aggressive production tests
class TestV5P10ProductionPipeline:
    def test_v5_42_features_zero_lookahead_and_shape(self, factor_run):
        from app.core.constants import V5_FEATURE_NAMES, V5_STYLE_FEATURE_NAMES
        from app.factors.v5_features import build_v5_features

        panel = factor_run.panel
        elig = factor_run.universe.eligible
        cut = panel.dates[-20]

        full_v5 = build_v5_features(panel, elig, std_base=factor_run.std)
        assert len(full_v5.features_42) == 42
        assert list(full_v5.features_42.keys()) == list(V5_FEATURE_NAMES)
        assert set(V5_STYLE_FEATURE_NAMES).issubset(set(full_v5.raw_style_z.keys()))
        assert {"raw_z_div_yield", "raw_z_qv", "raw_z_sharpe60", "raw_z_high250"}.issubset(set(full_v5.raw_style_z.keys()))
        assert full_v5.vol20_ann.shape == panel.close.shape
        assert full_v5.vol20_pct.shape == panel.close.shape

        # Strict causal zero look-ahead check on truncated panel at date `cut`
        trunc_panel = panel.slice_until(cut)
        trunc_std = {k: v.loc[:cut] for k, v in factor_run.std.items()}
        trunc_v5 = build_v5_features(trunc_panel, elig.loc[:cut], std_base=trunc_std)
        for fname in V5_FEATURE_NAMES:
            s_full = full_v5.features_42[fname].loc[cut]
            s_trunc = trunc_v5.features_42[fname].loc[cut]
            diff = (s_full - s_trunc).abs().max()
            if pd.notna(diff):
                assert float(diff) < 1e-10, f"V5 look-ahead detected in {fname}: max_diff={diff}"
        pd.testing.assert_series_equal(full_v5.vol20_ann.loc[cut], trunc_v5.vol20_ann.loc[cut], check_names=False)
        pd.testing.assert_series_equal(full_v5.vol20_pct.loc[cut], trunc_v5.vol20_pct.loc[cut], check_names=False)

    def test_v5_tranche_engine_casino_filter_score_inv_vol_and_l3_rescue(self, factor_run):
        from app.factors.v5_features import build_v5_features
        from app.strategy.regime import apply_l3_rescue_routing, compute_l3_rescue_scores

        panel = factor_run.panel
        elig = factor_run.universe.eligible
        v5_b = build_v5_features(panel, elig, std_base=factor_run.std)
        tech = compute_technical_signals(panel)
        reg = compute_market_regime(panel)
        # Synthesize clean deterministic cross-sectional scores from causal factor
        scores = v5_b.features_42["amihud_20d"].fillna(0.0)

        # 1) Verify L3_DivQualTrend routing replaces scores ONLY on LARGE_CAP_RESCUE days
        cut = panel.dates[-5]
        l3_df = compute_l3_rescue_scores(v5_b.raw_style_z, panel.dates, panel.codes)
        assert l3_df.shape == scores.shape
        reg_all_cap = reg.copy()
        reg_all_cap["style_mode"] = "ALL_CAP"
        pd.testing.assert_frame_equal(apply_l3_rescue_routing(scores, reg_all_cap, v5_b.raw_style_z), scores)
        reg_mixed = reg_all_cap.copy()
        reg_mixed.loc[cut, "style_mode"] = "LARGE_CAP_RESCUE"
        routed_df = apply_l3_rescue_routing(scores, reg_mixed, v5_b.raw_style_z)
        pd.testing.assert_series_equal(routed_df.loc[panel.dates[-6]], scores.loc[panel.dates[-6]], check_dtype=False)
        assert not np.allclose(routed_df.loc[cut].fillna(0.0).to_numpy(), scores.loc[cut].fillna(0.0).to_numpy())
        base_row = scores.loc[cut]

        # 2) Verify Score x InvVol weighting respects hard 12% single & 25% industry caps
        inds = panel.industry_of()
        ret_hist = panel.returns.iloc[-60:]
        sel = [c for c in panel.codes if bool(elig.loc[cut, c])][:15]
        w = solve_portfolio_weights(
            sel,
            ret_hist,
            inds,
            target_exposure=0.98,
            config=PortfolioConfig(
                target_holdings=15,
                max_single_weight=0.12,
                max_industry_weight=0.25,
                weight_method="score_inv_vol",
                score_alpha=0.5,
                inv_vol_beta=1.0,
            ),
            scores_map=base_row.dropna().to_dict(),
            vol20_map=v5_b.vol20_ann.loc[cut].dropna().to_dict(),
        )
        assert len(w) > 0
        assert sum(w.values()) <= 0.98 + 1e-5
        assert all(wt <= 0.12 + 1e-5 for wt in w.values())
        ind_sums: dict[str, float] = {}
        for c, wt in w.items():
            ind_sums[str(inds.get(c, "未知"))] = ind_sums.get(str(inds.get(c, "未知")), 0.0) + wt
        assert all(v <= 0.25 + 1e-5 for v in ind_sums.values())

        # 3) Run full V5 4x5d tranche engine on real DuckDB slice with CasinoFilter & 100-share lots
        bt_100 = AShareBacktestEngine(
            BacktestConfig(
                holding_mode="tranche",
                n_tranches=4,
                tranche_step_days=5,
                target_holdings=12,
                buffer_rank=30,
                weight_method="score_inv_vol",
                max_vol_pct=0.75,
                equity_budget_scale=1.0,
            )
        ).run(
            panel,
            scores,
            elig,
            tech,
            reg,
            start_date=panel.dates[-80],
            raw_style_z=v5_b.raw_style_z,
            vol20_ann=v5_b.vol20_ann,
            vol20_pct=v5_b.vol20_pct,
        )
        assert len(bt_100.equity_curve) >= 40
        assert len(bt_100.trades) > 0
        assert bt_100.metrics["holding_mode"] == "tranche"
        assert bt_100.metrics["weight_method"] == "score_inv_vol"
        assert bt_100.metrics["enable_soft_dd_brake"] is True
        for tr in bt_100.trades:
            if tr["side"] == "BUY":
                assert tr["qty"] % 100 == 0 and tr["qty"] >= 100

        # 4) Strict CasinoFilter entry check under constant 98% exposure & ample cash (no lot-size deferral):
        # every brand-new entry MUST satisfy vol20_pct <= 0.75 on its signal date!
        reg_const = reg.copy()
        reg_const["regime"] = "OFFENSIVE"
        reg_const["target_exposure"] = 0.98
        reg_const["style_mode"] = "ALL_CAP"
        reg_const["min_mcap_quantile"] = 0.0
        bt_cf = AShareBacktestEngine(
            BacktestConfig(
                initial_cash=10_000_000.0,
                holding_mode="tranche",
                n_tranches=4,
                tranche_step_days=5,
                target_holdings=12,
                buffer_rank=30,
                weight_method="score_inv_vol",
                max_vol_pct=0.75,
                equity_budget_scale=1.0,
            )
        ).run(
            panel,
            scores,
            elig,
            tech,
            reg_const,
            start_date=panel.dates[-80],
            raw_style_z=v5_b.raw_style_z,
            vol20_ann=v5_b.vol20_ann,
            vol20_pct=v5_b.vol20_pct,
        )
        live_qty: dict[str, int] = {}
        n_new_entries = 0
        for tr in bt_cf.trades:
            code = tr["ts_code"]
            if tr["side"] == "BUY":
                assert tr["qty"] % 100 == 0 and tr["qty"] >= 100
                if live_qty.get(code, 0) == 0:
                    n_new_entries += 1
                    sig_d = pd.Timestamp(tr["trade_date"])
                    idx_pos = panel.dates.get_loc(sig_d)
                    if idx_pos > 0:
                        prev_d = panel.dates[idx_pos - 1]
                        vp = v5_b.vol20_pct.loc[prev_d, code]
                        if pd.notna(vp):
                            assert float(vp) <= 0.75 + 1e-9
                live_qty[code] = live_qty.get(code, 0) + int(tr["qty"])
            else:
                live_qty[code] = max(0, live_qty.get(code, 0) - int(tr["qty"]))
        assert n_new_entries > 0

    def test_v5_hetero_staggered_embargo_shap_and_paper_tranche_roundtrip(
        self, tmp_path, real_db, sample_codes, factor_run
    ):
        from app.db.models import TrancheState
        from app.db.sqlite_client import SQLiteDatabase
        from app.factors.v5_features import build_v5_features
        from app.ml.model_registry import ModelRegistry
        from app.ml.v5_ensemble import V5HeteroConfig, V5HeteroEnsembleModel, V5HeteroScorer
        from app.paper.recommender import RecommendationEngine
        from app.paper.service import PaperTradingService

        # 1) Embargo guard (< 5 days MUST raise LookAheadBiasError)
        with pytest.raises(LookAheadBiasError):
            V5HeteroConfig(embargo_days=4)

        # 2) Fast V5HeteroScorer walk-forward check on real DuckDB sample (embargo >= 10, zero pre-OOS leakage)
        v5_b = build_v5_features(factor_run.panel, factor_run.universe.eligible, std_base=factor_run.std)
        cfg = V5HeteroConfig(
            embargo_days=10,
            fast_train_window=252,
            ridge20_train_window=252,
            slow_train_window=252,
            test_window=252,
            n_estimators=20,
            calendars=((0, (7,)),),
            prod_seeds=(7,),
        )
        ml = V5HeteroScorer(cfg).run_walk_forward(
            panel=factor_run.panel,
            features_42=v5_b.features_42,
            eligible=factor_run.universe.eligible,
            adaptive=True,
        )
        assert isinstance(ml.latest_booster, V5HeteroEnsembleModel)
        assert len(ml.folds) >= 1
        assert all(f["embargo_days"] >= 10 for f in ml.folds)
        first_oos = pd.Timestamp(ml.folds[0]["test_start"])
        assert ml.oos_scores.loc[ml.oos_scores.index < first_oos].isna().all().all()
        assert ml.oos_scores.notna().sum().sum() > 0

        # 3) ModelRegistry save/reload roundtrip preserves identical V5 predictions & exact additive SHAP
        sqlite = SQLiteDatabase(tmp_path / "v5_reg.db")
        try:
            reg = ModelRegistry(sqlite_db=sqlite, models_dir=tmp_path / "models")
            saved = reg.save_version(ml, model_type="v5_hetero", embargo_days=10, activate=True, notes="v5 test")
            loaded, meta = reg.load_active_booster()
            assert meta["version_id"] == saved["version_id"]
            assert isinstance(loaded, V5HeteroEnsembleModel)

            last_dt = factor_run.panel.dates[-1]
            from app.ml.lgbm_scorer import build_ml_dataset

            latest_df = build_ml_dataset(
                v5_b.features_42,
                factor_run.universe.eligible,
                fwd_excess=None,
                feature_names=cfg.feature_names,
                dates_filter=pd.DatetimeIndex([last_dt]),
            )
            s1, sh1 = ml.latest_booster.predict_df_with_shap(latest_df)
            s2, sh2 = loaded.predict_df_with_shap(latest_df)
            np.testing.assert_allclose(s1, s2, atol=1e-6)
            np.testing.assert_allclose(sh1.to_numpy(), sh2.to_numpy(), atol=1e-6)
            assert sh1.shape[1] == 42

            # 4) RecommendationEngine with V5 model: idempotent read-only signal refresh vs committed rebalance
            rec_engine = RecommendationEngine(duckdb_client=real_db, sqlite_db=sqlite, registry=reg)
            b_ro = rec_engine.generate(
                codes=sample_codes,
                persist=True,
                broadcast=False,
                refresh_realtime_regime=False,
                factor_run=factor_run,
                commit_tranche=False,
            )
            assert len(b_ro.recommendations) > 0
            assert len(b_ro.recommendations[0]["top_factors"]) >= 3
            assert all(r["suggested_weight"] <= 0.12 + 1e-5 for r in b_ro.recommendations)
            with sqlite.session_scope() as session:
                assert session.query(TrancheState).count() == 0  # read-only refresh never mutates tranche state!

            b_commit = rec_engine.generate(
                codes=sample_codes,
                persist=True,
                broadcast=False,
                refresh_realtime_regime=False,
                factor_run=factor_run,
                commit_tranche=True,
            )
            assert len(b_commit.recommendations) > 0
            with sqlite.session_scope() as session:
                assert session.query(TrancheState).count() == 1

            # 5) Paper account reset clears TrancheState cleanly
            paper_svc = PaperTradingService(duckdb_client=real_db, sqlite_db=sqlite)
            reset_res = paper_svc.reset_account(initial_cash=500_000.0)
            assert reset_res["ok"] is True
            with sqlite.session_scope() as session:
                assert session.query(TrancheState).count() == 0
        finally:
            sqlite.close()

    def test_soft_drawdown_brake_causal_ramp_and_ma10_recovery(self):
        from app.broker.drawdown_fuse import SoftDrawdownBrakeConfig, compute_soft_dd_brake

        cfg = SoftDrawdownBrakeConfig(
            enabled=True,
            warn_pct=0.065,
            hard_pct=0.125,
            floor_mult=0.15,
            peak_window=90,
            rec_ma=10,
            rec_floor=0.80,
        )

        # 1) Short history (< 10 bars) or mild drawdown (> -6.5%) stays NORMAL with mult=1.0
        s_short = compute_soft_dd_brake([100.0] * 5 + [80.0], cfg)
        assert s_short.status == "NORMAL"
        assert s_short.exposure_mult == 1.0

        hist_mild = [100.0] * 10 + [94.0]  # -6.0% > -6.5%
        s_mild = compute_soft_dd_brake(hist_mild, cfg)
        assert s_mild.status == "NORMAL"
        assert s_mild.exposure_mult == 1.0

        # 2) Mid-ramp (-9.5% = halfway between 6.5% and 12.5%) -> mult = 1.0 - 0.5*(1 - 0.15) = 0.575
        hist_soft = [100.0] * 12 + [90.5]
        s_soft = compute_soft_dd_brake(hist_soft, cfg)
        assert s_soft.status == "BRAKE_SOFT"
        assert abs(s_soft.exposure_mult - 0.575) < 1e-4
        assert s_soft.recovered_by_ma is False

        # 3) Deep drawdown (-13.0% <= -12.5%) -> floor cap 0.15 (BRAKE_HARD)
        hist_hard = [100.0] * 12 + [92.0, 90.0, 87.0]
        s_hard = compute_soft_dd_brake(hist_hard, cfg)
        assert s_hard.status == "BRAKE_HARD"
        assert abs(s_hard.exposure_mult - 0.15) < 1e-6

        # 4) Fast MA10 trend recovery: still -10% off 90d peak, but rebounding > MA10 * 1.003
        #    -> BRAKE_RECOVERING with exposure_mult >= 0.80
        hist_rec = [100.0] * 10 + [85.0] * 9 + [90.0]  # MA10 = (85*9+90)/10 = 85.5; 90 > 85.5*1.003
        s_rec = compute_soft_dd_brake(hist_rec, cfg)
        assert s_rec.status == "BRAKE_RECOVERING"
        assert abs(s_rec.exposure_mult - 0.80) < 1e-6
        assert s_rec.recovered_by_ma is True

        # 5) Rolling peak_window=90 ages out an ancient spike vs peak_window=0 (all-time)
        hist_aged = [130.0] * 5 + [100.0] * 90 + [96.0]  # -4% off 90d peak (100), -26.2% off all-time peak (130)
        s_roll = compute_soft_dd_brake(hist_aged, cfg)
        assert s_roll.status == "NORMAL"
        assert s_roll.exposure_mult == 1.0

        cfg_alltime = SoftDrawdownBrakeConfig(
            enabled=True, warn_pct=0.065, hard_pct=0.125, floor_mult=0.15, peak_window=0, rec_ma=10, rec_floor=0.80
        )
        s_all = compute_soft_dd_brake(hist_aged, cfg_alltime)
        assert s_all.status == "BRAKE_HARD"
        assert abs(s_all.exposure_mult - 0.15) < 1e-6

        # 6) Strictly causal / zero look-ahead prefix invariance
        base_seq = [100.0] * 10 + [96.0, 94.0, 91.0, 90.0]
        future_crash = base_seq + [50.0, 40.0, 30.0]
        assert compute_soft_dd_brake(base_seq, cfg) == compute_soft_dd_brake(future_crash[: len(base_seq)], cfg)

        # 7) Disabled switch always returns NORMAL / 1.0
        s_off = compute_soft_dd_brake(hist_hard, SoftDrawdownBrakeConfig(enabled=False))
        assert s_off.status == "NORMAL"
        assert s_off.exposure_mult == 1.0

    def test_audit_phase_a_b_sync_fees_odd_lot_and_sortino(self, tmp_path):
        from datetime import date as _date

        from app.backtest.matching import BarQuote, compute_fees, match_order
        from app.backtest.metrics import compute_backtest_metrics
        from app.data.sync_service import DataSyncService
        from app.db.duckdb_client import DuckDBClient

        # 1) Date-aware statutory stamp duty: 0.10% pre-2023-08-28, 0.05% on/after
        f_pre = compute_fees("SELL", 100_000.0, trade_date=_date(2023, 8, 25))
        f_post = compute_fees("SELL", 100_000.0, trade_date=_date(2023, 8, 28))
        assert f_pre.stamp_duty == pytest.approx(100.0)
        assert f_post.stamp_duty == pytest.approx(50.0)

        # 2) Partial odd-lot SELL (<100 shares when < sellable_shares) MUST be rejected, full odd-lot clearance allowed
        q = BarQuote(ts_code="000001.SZ", open=10.0, high=10.2, low=9.9, close=10.0, pre_close=10.0, volume=100_000.0)
        r_bad = match_order(q, "SELL", requested_qty=50, sellable_shares=500, total_shares=500)
        assert r_bad.filled is False and r_bad.reject_code == "ODD_LOT_PARTIAL_SELL"
        r_full_odd = match_order(q, "SELL", requested_qty=50, sellable_shares=50, total_shares=50)
        assert r_full_odd.filled is True and r_full_odd.filled_qty == 50

        # 3) Volume participation cap restricts buys to <= 5% of daily bar volume
        q_thin = BarQuote(ts_code="000001.SZ", open=10.0, high=10.2, low=9.9, close=10.0, pre_close=10.0, volume=10_000.0)
        r_cap = match_order(q_thin, "BUY", requested_qty=2_000, available_cash=1_000_000.0, max_volume_participation=0.05)
        assert r_cap.filled is True and r_cap.filled_qty == 500  # 5% of 10,000 = 500 shares

        # 4) sync_stock_basic(with_industry=False) preserves existing Shenwan L1 industries & _anchor_adj_factor accepts 4-tuple
        tmp_db = DuckDBClient(tmp_path / "sync_audit.duckdb")
        try:
            tmp_db.upsert_df(
                "stock_basic",
                pd.DataFrame([{
                    "ts_code": "000001.SZ", "symbol": "000001", "name": "平安银行",
                    "exchange": "SZSE", "board": "MAIN", "sw_l1_code": "801780", "sw_l1_name": "银行",
                    "list_date": _date(1991, 4, 3), "delist_date": None, "is_st_latest": False,
                    "updated_at": pd.Timestamp("2026-11-28"),
                }]),
            )

            class _StubProv:
                def get_stock_list(self):
                    return pd.DataFrame([{
                        "ts_code": "000001.SZ", "symbol": "000001", "name": "平安银行",
                        "exchange": "SZSE", "board": "MAIN", "list_date": _date(1991, 4, 3), "delist_date": None,
                    }])

                def close(self):
                    pass

            svc = DataSyncService(db=tmp_db, primary=_StubProv(), backup=_StubProv())
            svc.sync_stock_basic(with_industry=False)
            ind_after = tmp_db.query_scalar("SELECT sw_l1_name FROM stock_basic WHERE ts_code='000001.SZ'")
            assert ind_after == "银行"  # MUST NOT be wiped to "未分类"!

            bars_df = pd.DataFrame([{
                "trade_date": _date(2026, 11, 28), "open": 10.0, "high": 10.2, "low": 9.9,
                "close": 10.1, "pre_close": 10.0, "adj_factor": 1.0,
            }])
            anchored = svc._anchor_adj_factor(
                "000001.SZ",
                bars_df,
                anchor_map={"000001.SZ": (_date(2026, 11, 27), 2.5, 10.0, 9.95)},  # 4-tuple!
            )
            assert float(anchored["adj_factor"].iloc[0]) == pytest.approx(2.5)
        finally:
            tmp_db.close()

        # 5) Sortino uses all-N-day downside deviation & monthly_returns includes the first month
        idx = pd.bdate_range("2025-01-02", periods=65)
        vals = np.linspace(1_000_000.0, 1_120_000.0, len(idx))
        vals[10] *= 0.99
        nav = pd.Series(vals, index=idx)
        m, _ = compute_backtest_metrics(nav, None, None, [], 0.0, 0.0, 0.0, 0.0, 0.0)
        assert len(m["monthly_returns"]) == 4  # Jan, Feb, Mar, Apr (first month preserved!)
        assert m["monthly_returns"][0]["month"] == "2025-01"
        assert m["sortino_ratio"] > m["sharpe_ratio"]  # Rare mild dip -> true all-N Sortino exceeds Sharpe!

    def test_v5_p11_m2_deadband_sticky_hysteresis_and_replay_parity(self):
        from app.broker.drawdown_fuse import SoftDrawdownBrakeConfig, compute_soft_dd_brake

        cfg = SoftDrawdownBrakeConfig()
        assert cfg.deadband == pytest.approx(0.15)

        # 1) Small wobble (dd=-7.0% -> raw_mult ~ 0.929, |0.929 - 1.0| = 0.071 < 0.15) MUST stay sticky at 1.0
        hist_small = [100.0] * 12 + [93.0]
        s_small = compute_soft_dd_brake(hist_small, cfg)
        assert s_small.status == "BRAKE_SOFT"
        assert s_small.exposure_mult == pytest.approx(1.0)

        # 2) Larger drop (dd=-9.5% -> raw_mult=0.575, |0.575-1.0|=0.425 >= 0.15) updates immediately,
        #    followed by minor bounce (dd=-9.0% -> raw_mult ~ 0.646, |Δ|=0.071 < 0.15) stays sticky at 0.575
        hist_step = [100.0] * 12 + [90.5, 91.0]
        s_mid = compute_soft_dd_brake(hist_step[:-1], cfg)
        assert s_mid.exposure_mult == pytest.approx(0.575, abs=1e-4)
        s_sticky = compute_soft_dd_brake(hist_step, cfg)
        assert s_sticky.exposure_mult == pytest.approx(0.575, abs=1e-4)

        # 3) Floor hit (-12.5% -> 0.15) & full NORMAL recovery (-> 1.0) bypass deadband immediately
        hist_floor = [100.0] * 12 + [88.2, 87.5]  # 88.2 -> raw ~0.249; 87.5 -> 0.15 (|Δ|=0.099 < 0.15 but floor!)
        assert compute_soft_dd_brake(hist_floor, cfg).exposure_mult == pytest.approx(0.15, abs=1e-6)
        hist_norm = [100.0] * 12 + [93.0, 94.0]  # back above -6.5% -> 1.0
        assert compute_soft_dd_brake(hist_norm, cfg).exposure_mult == pytest.approx(1.0, abs=1e-6)

        # 4) Stateless replay (live recommender) == incremental O(1) stepping (backtest engine) bit-for-bit!
        seq = (
            [100.0] * 12
            + [93.2, 92.8, 91.5, 90.5, 91.1, 90.8, 89.2, 88.4, 87.2, 86.9, 88.0, 89.8, 91.5, 90.2, 89.0, 92.5, 94.2, 96.0]
            + [93.0, 89.5, 89.9, 90.1, 88.0, 87.0, 87.5, 89.5, 91.0, 95.0]
        )
        eff = 1.0
        for end_i in range(1, len(seq) + 1):
            prefix = seq[:end_i]
            inc_step = compute_soft_dd_brake(prefix, cfg, prev_exposure_mult=eff)
            eff = inc_step.exposure_mult
            rep_step = compute_soft_dd_brake(prefix, cfg)
            assert inc_step == rep_step, f"Mismatch at index {end_i}: {inc_step} vs {rep_step}"

    def test_v5_p11_m2_h2040_defaults_and_toptail_weights(self, factor_run):
        from app.factors.v5_features import build_v5_features
        from app.ml.v5_ensemble import V5HeteroConfig, V5HeteroScorer, _compute_sample_weights

        cfg = V5HeteroConfig()
        assert cfg.w_lgb10 == pytest.approx(0.0)
        assert cfg.w_lgb20 == pytest.approx(0.40)
        assert cfg.w_lgb40 == pytest.approx(0.40)
        assert cfg.w_ridge20 == pytest.approx(0.10)
        assert cfg.w_ridge40 == pytest.approx(0.10)
        assert cfg.tail_weight_mult == pytest.approx(2.5)
        assert cfg.tail_abs_y == pytest.approx(0.35)

        r_tr = np.array([10, 10, 10, 10], dtype=np.int64)
        y_tr = np.array([-0.80, -0.10, 0.20, 0.50], dtype=np.float32)
        # LGB h=20 & h=40 weight |y| >= 0.35 by 2.5x
        w_l20 = _compute_sample_weights(r_tr, y_tr, 378.0, "lgbm", 20, cfg)
        assert np.allclose(w_l20, [2.5, 1.0, 1.0, 2.5])
        w_l40 = _compute_sample_weights(r_tr, y_tr, 504.0, "lgbm", 40, cfg)
        assert np.allclose(w_l40, [2.5, 1.0, 1.0, 2.5])
        # LGB h=10 and Ridge strictly stay unweighted (1.0x)
        w_l10 = _compute_sample_weights(r_tr, y_tr, 378.0, "lgbm", 10, cfg)
        assert np.allclose(w_l10, [1.0, 1.0, 1.0, 1.0])
        w_r20 = _compute_sample_weights(r_tr, y_tr, 378.0, "ridge", 20, cfg)
        assert np.allclose(w_r20, [1.0, 1.0, 1.0, 1.0])

        # Default H2040 walk-forward skips LGB42_10d entirely and retains LGB20 + LGB40 + Ridge20/40
        v5_b = build_v5_features(factor_run.panel, factor_run.universe.eligible, std_base=factor_run.std)
        fast_cfg = V5HeteroConfig(
            embargo_days=10,
            fast_train_window=252,
            ridge20_train_window=252,
            slow_train_window=252,
            test_window=252,
            n_estimators=10,
            calendars=((0, (7,)),),
            prod_seeds=(7,),
        )
        ml = V5HeteroScorer(fast_cfg).run_walk_forward(
            panel=factor_run.panel,
            features_42=v5_b.features_42,
            eligible=factor_run.universe.eligible,
            adaptive=True,
        )
        assert "LGB42_10d" not in ml.latest_booster.lgb_components
        assert set(ml.latest_booster.lgb_components.keys()) == {"LGB42_20d", "LGB42_40d"}
        assert set(ml.latest_booster.ridge_components.keys()) == {"Ridge42_20d", "Ridge42_40d"}
