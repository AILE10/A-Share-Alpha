"""V5-P11 (M2) Heterogeneous Multi-Horizon Staggered Zero-Luck Alpha Engine (`V5_ENS42_H2040_TT25`).

Architecture (strictly causal, Guardrail #3 hard-enforced on every single fold):
  * 42-Factor Style-Aware Institutional Library (37 industry+size neutralized + 5 style coordinates)
  * Tradeable `Open[t+1] -> Open[t+1+h]` excess return labels (zero uncatchable overnight gap)
  * Strict 10-day post-label embargo: `tr_last + h + 1 <= te_first - embargo` (total gap = 31d/51d)
  * 3 Staggered Fold Calendars (shift = 0d / +21d / +42d) with independent seeds -> zero fold-date luck
  * Horizon-Aligned 4-Component Blend (`H2040`, matching ~31d realized holding period, ~25% faster):
      -  0% LGB42_10d   (dropped by default; configurable via `w_lgb10`)
      - 40% LGB42_20d   (h=20, W252, halflife=378, Huber + TopTail 2.5x |y|>=0.35, 3 cal x 2 seeds)
      - 40% LGB42_40d   (h=40, W756, halflife=504, Huber + TopTail 2.5x |y|>=0.35, 3 cal x 2 seeds)
      - 10% Ridge42_20d (h=20, W504, halflife=378, Gaussian-rank L2 Ridge alpha=5000)
      - 10% Ridge42_40d (h=40, W756, halflife=378, Gaussian-rank L2 Ridge alpha=5000)
  * TopTail mid35 sample weighting (`|y| >= 0.35` on `[-1, +1]` rank target -> outer 65% weighted 2.5x,
    downweighting noisy middle 35%; strictly skipped for `h < 20` & linear Ridge).
  * Exact additive feature attribution (`predict_with_shap`):
      - LightGBM components: exact per-seed TreeSHAP scaled by cross-sectional prediction std
      - Ridge components: exact linear attribution `(X - X_mean) * coef / pred_std`
"""

from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge

from app.core.constants import (
    DEFAULT_V5_TAIL_ABS_Y,
    DEFAULT_V5_TAIL_WEIGHT_MULT,
    DEFAULT_V5_W_LGB10,
    DEFAULT_V5_W_LGB20,
    DEFAULT_V5_W_LGB40,
    DEFAULT_V5_W_RIDGE20,
    DEFAULT_V5_W_RIDGE40,
    MIN_EMBARGO_DAYS,
    V5_FEATURE_NAMES,
)
from app.core.exceptions import LookAheadBiasError
from app.core.logging import get_logger
from app.factors.analyzer import cross_ic
from app.factors.panel import MarketPanel
from app.factors.v5_features import forward_tradeable_open_excess
from app.ml.lgbm_scorer import WalkForwardMLResult, _atomic_pickle_dump, _zscore_by_group_idx

logger = get_logger(__name__)

V5_STAGGERED_CALENDARS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (0, (7, 99)),
    (21, (42, 2026)),
    (42, (1024, 777)),
)
V5_PROD_SEEDS: tuple[int, ...] = (7, 99, 42, 2026, 1024, 777)


def _zscore_wide(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def _make_target_matrix(
    fwd_label: pd.DataFrame,
    dates: pd.DatetimeIndex,
    codes: list[str],
    valid_feat: np.ndarray,
    gaussian: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    fwd_np = fwd_label.reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
    train_valid = valid_feat & np.isfinite(fwd_np)
    y_all = np.full(fwd_np.shape, np.nan, dtype=np.float32)
    for i in range(len(dates)):
        sel = train_valid[i]
        cnt = int(sel.sum())
        if cnt < 10:
            continue
        pct = pd.Series(fwd_np[i, sel]).rank(pct=True).to_numpy(dtype=np.float64)
        if gaussian:
            y_all[i, sel] = norm.ppf(np.clip(pct, 0.002, 0.998)).astype(np.float32)
        else:
            y_all[i, sel] = (pct * 2.0 - 1.0).astype(np.float32)
    return train_valid, y_all


class V5HeteroEnsembleModel:
    """Production-ready V5 heterogeneous ensemble (LGBM 10d/20d/40d + Ridge 20d/40d) with exact SHAP."""

    def __init__(
        self,
        feature_names: list[str],
        lgb_components: dict[str, tuple[float, list[lgb.Booster]]],
        ridge_components: dict[str, tuple[float, Ridge]],
        gain_importance: np.ndarray | None = None,
    ) -> None:
        self.feature_names = list(feature_names)
        self.lgb_components = lgb_components
        self.ridge_components = ridge_components
        self._gain_importance = gain_importance

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        if self._gain_importance is not None and len(self._gain_importance) == len(self.feature_names):
            return np.asarray(self._gain_importance, dtype=float)
        n = len(self.feature_names)
        acc = np.zeros(n, dtype=float)
        w_sum = 0.0
        for _, (w, boosters) in self.lgb_components.items():
            if not boosters:
                continue
            comp_g = np.mean([np.asarray(b.feature_importance(importance_type=importance_type), dtype=float) for b in boosters], axis=0)
            s = float(comp_g.sum())
            if s > 1e-12:
                acc += w * (comp_g / s)
                w_sum += w
        for _, (w, reg) in self.ridge_components.items():
            c_abs = np.abs(np.asarray(reg.coef_, dtype=float).ravel())
            s = float(c_abs.sum())
            if s > 1e-12 and len(c_abs) == n:
                acc += w * (c_abs / s)
                w_sum += w
        return acc / max(w_sum, 1e-12)

    def predict_arrays_with_shap(
        self,
        X: np.ndarray,
        group_ids: np.ndarray | None = None,
        need_shap: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_rows, n_feats = X.shape
        if n_rows == 0:
            return np.array([], dtype=float), np.empty((0, n_feats), dtype=float)
        gids = group_ids if group_ids is not None else np.zeros(n_rows, dtype=np.int64)
        uniq, inv, counts = np.unique(gids, return_inverse=True, return_counts=True)

        def _norm_with_contrib(raw_p: np.ndarray, contrib: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
            sums = np.bincount(inv, weights=raw_p, minlength=len(uniq))
            means = sums / np.maximum(counts, 1)
            diff = raw_p - means[inv]
            sq_sums = np.bincount(inv, weights=diff * diff, minlength=len(uniq))
            stds = np.sqrt(np.where(counts > 1, sq_sums / np.maximum(counts - 1, 1), 0.0))
            sd_row = stds[inv]
            valid = sd_row > 1e-12
            scale = np.where(valid, sd_row, 1.0)
            z_p = np.where(valid, diff / scale, raw_p)
            c_scaled = (contrib / scale[:, None]) if contrib is not None else None
            return z_p, c_scaled

        # Compute standardized prediction & additive SHAP per sub-component
        comp_outputs: dict[str, tuple[float, np.ndarray, np.ndarray | None]] = {}

        # LightGBM multi-horizon components
        for cname, (weight, boosters) in self.lgb_components.items():
            if not boosters or weight <= 0:
                continue
            comp_z = np.zeros(n_rows, dtype=float)
            comp_sh = np.zeros((n_rows, n_feats), dtype=float) if need_shap else None
            for b in boosters:
                raw_p = np.asarray(b.predict(X), dtype=float)
                raw_c = np.asarray(b.predict(X, pred_contrib=True), dtype=float)[:, :n_feats] if need_shap else None
                zp, cs = _norm_with_contrib(raw_p, raw_c)
                comp_z += zp / len(boosters)
                if need_shap and comp_sh is not None and cs is not None:
                    comp_sh += cs / len(boosters)
            cz, csh = _norm_with_contrib(comp_z, comp_sh if need_shap else None)
            comp_outputs[cname] = (float(weight), cz, csh)

        # Linear Ridge components (exact additive linear SHAP: (X - X_mean_by_group) * coef / sd)
        for cname, (weight, reg) in self.ridge_components.items():
            if weight <= 0:
                continue
            raw_p = np.asarray(reg.predict(X), dtype=float)
            raw_c = None
            if need_shap:
                coef = np.asarray(reg.coef_, dtype=float).ravel()
                x_centered = X.astype(np.float64, copy=True)
                for u_i in range(len(uniq)):
                    m_u = inv == u_i
                    if m_u.any():
                        x_centered[m_u] -= x_centered[m_u].mean(axis=0, keepdims=True)
                raw_c = x_centered * coef[None, :]
            rz, rsh = _norm_with_contrib(raw_p, raw_c)
            comp_outputs[cname] = (float(weight), rz, rsh)

        # Hierarchical 3-pillar blend matching OOS V5HeteroScorer 100% identically:
        #   Pillar 1 (LGB Fast):  z(w10*z(LGB10) + w20*z(LGB20)) with pillar weight (w10 + w20)
        #   Pillar 2 (LGB Slow):  z(LGB40)                       with pillar weight w40
        #   Pillar 3 (Ridge):     z(wr20*z(R20) + wr40*z(R40))   with pillar weight (wr20 + wr40)
        # Any custom/non-standard component names fall back cleanly as standalone pillars.
        pillar_groups = (
            ("LGB42_10d", "LGB42_20d"),
            ("LGB42_40d",),
            ("Ridge42_20d", "Ridge42_40d"),
        )
        used_names: set[str] = set()
        total_score = np.zeros(n_rows, dtype=float)
        total_shap = np.zeros((n_rows, n_feats), dtype=float)
        total_w = 0.0

        def _add_pillar(member_names: tuple[str, ...]) -> None:
            nonlocal total_w
            present = [m for m in member_names if m in comp_outputs]
            if not present:
                return
            for m in present:
                used_names.add(m)
            if len(present) == 1:
                pw, pz, psh = comp_outputs[present[0]]
                total_score[:] += pw * pz
                if need_shap and psh is not None:
                    total_shap[:] += pw * psh
                total_w += pw
                return
            pw_sum = sum(comp_outputs[m][0] for m in present)
            if pw_sum <= 1e-12:
                return
            mix_p = np.zeros(n_rows, dtype=float)
            mix_sh = np.zeros((n_rows, n_feats), dtype=float) if need_shap else None
            for m in present:
                mw, mz, msh = comp_outputs[m]
                frac = mw / pw_sum
                mix_p += frac * mz
                if need_shap and mix_sh is not None and msh is not None:
                    mix_sh += frac * msh
            pz, psh = _norm_with_contrib(mix_p, mix_sh if need_shap else None)
            total_score[:] += pw_sum * pz
            if need_shap and psh is not None:
                total_shap[:] += pw_sum * psh
            total_w += pw_sum

        for grp in pillar_groups:
            _add_pillar(grp)
        for cname in list(comp_outputs.keys()):
            if cname not in used_names:
                _add_pillar((cname,))

        if total_w > 1e-12:
            total_score /= total_w
            if need_shap:
                total_shap /= total_w
        return total_score, total_shap

    def predict(self, X: np.ndarray, pred_contrib: bool = False) -> np.ndarray:
        scores, shap_arr = self.predict_arrays_with_shap(np.asarray(X, dtype=np.float64), need_shap=pred_contrib)
        return shap_arr if pred_contrib else scores

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty:
            return np.array([], dtype=float)
        X = df[self.feature_names].to_numpy(dtype=np.float64)
        gids = pd.Categorical(df["trade_date"]).codes if "trade_date" in df.columns else np.zeros(len(df), dtype=np.int64)
        scores, _ = self.predict_arrays_with_shap(X, group_ids=gids, need_shap=False)
        return scores

    def predict_df_with_shap(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        if df.empty:
            return np.array([], dtype=float), pd.DataFrame(columns=self.feature_names)
        X = df[self.feature_names].to_numpy(dtype=np.float64)
        gids = pd.Categorical(df["trade_date"]).codes if "trade_date" in df.columns else np.zeros(len(df), dtype=np.int64)
        scores, shap_arr = self.predict_arrays_with_shap(X, group_ids=gids, need_shap=True)
        return scores, pd.DataFrame(shap_arr, index=df.index, columns=self.feature_names)

    def save_model(self, path: str) -> None:
        """Persist primary LightGBM booster text for backward-compatible artifact inspection."""
        for _, (_, boosters) in self.lgb_components.items():
            if boosters:
                boosters[0].save_model(path)
                return
        Path(path).write_text("v5_hetero_ridge_only", encoding="utf-8")

    def save_bundle(self, version_dir: Path) -> Path:
        bundle_path = Path(version_dir) / "v5_ensemble.pkl"
        _atomic_pickle_dump(self, bundle_path)
        return bundle_path

    @staticmethod
    def load_bundle(version_dir: Path) -> "V5HeteroEnsembleModel":
        bundle_path = Path(version_dir) / "v5_ensemble.pkl"
        with open(bundle_path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, V5HeteroEnsembleModel):
            raise TypeError(f"Invalid V5 ensemble bundle in {bundle_path}")
        return obj

    def __getstate__(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "lgb_strs": {
                k: (w, [b.model_to_string() for b in bs]) for k, (w, bs) in self.lgb_components.items()
            },
            "ridge_components": self.ridge_components,
            "gain_importance": self._gain_importance,
        }

    def __setstate__(self, state: dict) -> None:
        self.feature_names = list(state["feature_names"])
        self.lgb_components = {
            k: (float(w), [lgb.Booster(model_str=s) for s in strs]) for k, (w, strs) in state["lgb_strs"].items()
        }
        self.ridge_components = state["ridge_components"]
        self._gain_importance = state.get("gain_importance")


@dataclass
class V5HeteroConfig:
    feature_names: list[str] = field(default_factory=lambda: list(V5_FEATURE_NAMES))
    embargo_days: int = 10            # Strict post-label embargo (total gap = h + 1 + embargo_days!)
    test_window: int = 63
    fast_train_window: int = 252
    ridge20_train_window: int = 504
    slow_train_window: int = 756
    fast_halflife: float = 378.0
    slow_halflife: float = 504.0
    ridge_alpha: float = 5000.0
    num_leaves: int = 15
    max_depth: int = 4
    learning_rate: float = 0.05
    n_estimators: int = 100
    min_child_samples: int = 40
    subsample: float = 0.65
    colsample_bytree: float = 0.70
    reg_alpha: float = 2.0
    reg_lambda: float = 10.0
    max_bin: int = 63
    calendars: tuple[tuple[int, tuple[int, ...]], ...] = V5_STAGGERED_CALENDARS
    prod_seeds: tuple[int, ...] = V5_PROD_SEEDS
    # Champion V5-P11 (M2) horizon-aligned weights (0% LGB10 + 40% LGB20 + 40% LGB40 + 20% Ridge)
    w_lgb10: float = DEFAULT_V5_W_LGB10
    w_lgb20: float = DEFAULT_V5_W_LGB20
    w_lgb40: float = DEFAULT_V5_W_LGB40
    w_ridge20: float = DEFAULT_V5_W_RIDGE20
    w_ridge40: float = DEFAULT_V5_W_RIDGE40
    # Champion V5-P11 (M2) TopTail mid35 sample weighting (strictly for LightGBM horizon >= 20d)
    tail_weight_mult: float = DEFAULT_V5_TAIL_WEIGHT_MULT
    tail_abs_y: float = DEFAULT_V5_TAIL_ABS_Y

    def __post_init__(self) -> None:
        if int(self.embargo_days) < MIN_EMBARGO_DAYS:
            raise LookAheadBiasError(f"V5 embargo_days ({self.embargo_days}) violates Guardrail #3 (min {MIN_EMBARGO_DAYS})")


def _compute_sample_weights(
    r_tr: np.ndarray,
    y_tr: np.ndarray,
    halflife: float,
    model_type: str,
    label_horizon: int,
    cfg: V5HeteroConfig,
) -> np.ndarray:
    """Exponential time-decay weights + causal TopTail mid35 weighting for LGB horizon >= 20d."""
    age = (r_tr.max() - r_tr).astype(np.float32)
    w_time = np.exp(-np.log(2.0) * age / max(halflife, 60.0))
    if model_type == "lgbm" and label_horizon >= 20 and float(cfg.tail_weight_mult) > 1.0:
        tail_mask = np.abs(y_tr) >= float(cfg.tail_abs_y)
        return np.where(tail_mask, w_time * float(cfg.tail_weight_mult), w_time).astype(np.float32, copy=False)
    return w_time


class V5HeteroScorer:
    """Strict 10d post-label embargo, 3-staggered-calendar V5 heterogeneous Walk-Forward engine."""

    def __init__(self, config: V5HeteroConfig | None = None) -> None:
        self.config = config or V5HeteroConfig()
        self.model: V5HeteroEnsembleModel | None = None

    def _lgb_params(self, n_rows: int, seed: int) -> dict:
        cfg = self.config
        return {
            "objective": "huber",
            "metric": "l2",
            "num_leaves": cfg.num_leaves,
            "max_depth": cfg.max_depth,
            "learning_rate": cfg.learning_rate,
            "min_child_samples": min(cfg.min_child_samples, max(5, n_rows // 20)),
            "subsample": cfg.subsample,
            "subsample_freq": 1,
            "colsample_bytree": cfg.colsample_bytree,
            "reg_alpha": cfg.reg_alpha,
            "reg_lambda": cfg.reg_lambda,
            "max_bin": cfg.max_bin,
            "random_state": int(seed),
            "n_jobs": -1,
            "verbose": -1,
            "deterministic": True,
            "force_col_wise": True,
        }

    def _fit_lgb_component(self, X_tr: np.ndarray, y_tr: np.ndarray, w_time: np.ndarray, seeds: tuple[int, ...]) -> list[lgb.Booster]:
        dtrain = lgb.Dataset(
            X_tr, label=y_tr, weight=w_time,
            feature_name=self.config.feature_names,
            params={"max_bin": self.config.max_bin, "verbose": -1},
            free_raw_data=False,
        )
        dtrain.construct()
        n_rows = len(X_tr)
        return [
            lgb.train(self._lgb_params(n_rows, int(s)), dtrain, num_boost_round=self.config.n_estimators)
            for s in seeds
        ]

    def _fit_ridge_component(self, X_tr: np.ndarray, y_tr: np.ndarray, w_time: np.ndarray) -> Ridge:
        reg = Ridge(alpha=float(self.config.ridge_alpha), fit_intercept=True)
        reg.fit(X_tr, y_tr, sample_weight=w_time)
        return reg

    def _run_staggered_component(
        self,
        comp_name: str,
        model_type: str,
        dates: pd.DatetimeIndex,
        codes: list[str],
        X_all: np.ndarray,
        valid_feat: np.ndarray,
        warm_dates: pd.DatetimeIndex,
        train_valid: np.ndarray,
        y_all: np.ndarray,
        label_horizon: int,
        train_window: int,
        halflife: float,
        base_pos: int,
        calendars: tuple[tuple[int, tuple[int, ...]], ...],
        test_window: int,
        fold_cache_dir: Path | None,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray, list[dict]]:
        cfg = self.config
        n_dates, n_codes, n_feats = X_all.shape
        total_gap = int(label_horizon) + 1 + int(cfg.embargo_days)

        use_tail_w = (model_type == "lgbm") and (label_horizon >= 20) and (float(cfg.tail_weight_mult) > 1.0)
        if use_tail_w:
            cfg_sig = repr((
                "v5_comp_v2", comp_name, model_type, label_horizon, train_window, halflife,
                cfg.embargo_days, test_window, cfg.num_leaves, cfg.max_depth, cfg.learning_rate,
                cfg.n_estimators, cfg.min_child_samples, cfg.subsample, cfg.colsample_bytree,
                cfg.reg_alpha, cfg.reg_lambda, cfg.max_bin, cfg.ridge_alpha,
                round(float(cfg.tail_weight_mult), 6), round(float(cfg.tail_abs_y), 6),
                tuple(cfg.feature_names),
            )).encode("utf-8")
        else:
            # Keep v1 signature for unaffected components (e.g. Ridge42_20d/40d) so cached folds hit immediately
            cfg_sig = repr((
                "v5_comp_v1", comp_name, model_type, label_horizon, train_window, halflife,
                cfg.embargo_days, test_window, cfg.num_leaves, cfg.max_depth, cfg.learning_rate,
                cfg.n_estimators, cfg.min_child_samples, cfg.subsample, cfg.colsample_bytree,
                cfg.reg_alpha, cfg.reg_lambda, cfg.max_bin, cfg.ridge_alpha, tuple(cfg.feature_names),
            )).encode("utf-8")

        cal_preds: list[np.ndarray] = []
        gain_acc = np.zeros(n_feats, dtype=float)
        n_gain = 0
        primary_folds: list[dict] = []
        min_tr_days = min(100, max(40, train_window // 2))

        for cal_i, (sh_d, sds) in enumerate(calendars):
            oos_np = np.full((n_dates, n_codes), np.nan, dtype=np.float64)
            pos = int(base_pos) + int(sh_d)
            if pos >= len(warm_dates):
                continue
            f_idx = 0
            while pos < len(warm_dates):
                te_end = min(len(warm_dates), pos + test_window)
                te_dates = warm_dates[pos:te_end]
                tr_end_excl = pos - total_gap
                if tr_end_excl <= 0:
                    pos += test_window
                    continue
                tr_start = max(0, tr_end_excl - train_window)
                tr_dates = warm_dates[tr_start:tr_end_excl]
                if len(tr_dates) < min_tr_days or len(te_dates) == 0:
                    pos += test_window
                    continue

                # Hard Guardrail #3 Zero-Leakage Assertion!
                tr_last_pos = int(warm_dates.get_loc(tr_dates[-1]))
                te_first_pos = int(warm_dates.get_loc(te_dates[0]))
                if (tr_last_pos + label_horizon + 1) > (te_first_pos - cfg.embargo_days):
                    raise LookAheadBiasError(
                        f"V5 embargo violation in {comp_name}: tr_last={tr_last_pos}, h={label_horizon}, te_first={te_first_pos}"
                    )

                if model_type == "lgbm" and len(tr_dates) >= 500:
                    tr_fit = tr_dates[::3]
                elif model_type == "lgbm" and len(tr_dates) >= 350:
                    tr_fit = tr_dates[::2]
                else:
                    tr_fit = tr_dates

                tr_d_idx = dates.get_indexer(tr_fit)
                tr_d_idx = tr_d_idx[tr_d_idx >= 0]
                te_d_idx = dates.get_indexer(te_dates)
                te_d_idx = te_d_idx[te_d_idx >= 0]

                r_tr_loc, c_tr = np.where(train_valid[tr_d_idx])
                r_te_loc, c_te = np.where(valid_feat[te_d_idx])
                if len(r_tr_loc) < 100 or len(r_te_loc) == 0:
                    pos += test_window
                    continue

                r_tr = tr_d_idx[r_tr_loc]
                r_te = te_d_idx[r_te_loc]
                X_tr = np.ascontiguousarray(X_all[r_tr, c_tr])
                y_tr = np.ascontiguousarray(y_all[r_tr, c_tr])
                X_te = np.ascontiguousarray(X_all[r_te, c_te])

                cache_path: Path | None = None
                cached = None
                if fold_cache_dir is not None:
                    h = hashlib.blake2b(digest_size=16)
                    h.update(cfg_sig)
                    h.update(f"|sh={sh_d}|sds={sds}|{tr_dates[0].date()}|{tr_dates[-1].date()}|{te_dates[0].date()}|{te_dates[-1].date()}|".encode("utf-8"))
                    h.update(X_tr.tobytes())
                    h.update(y_tr.tobytes())
                    h.update(X_te.tobytes())
                    cache_path = fold_cache_dir / f"v5fold_{comp_name}_{h.hexdigest()}.pkl"
                    if cache_path.exists():
                        try:
                            with open(cache_path, "rb") as fh:
                                cached = pickle.load(fh)
                        except Exception:  # noqa: BLE001
                            cached = None

                if cached is not None:
                    pred_vec = cached["pred"]
                    g_norm = cached["gain_norm"]
                else:
                    w_time = _compute_sample_weights(r_tr, y_tr, halflife, model_type, label_horizon, cfg)
                    if model_type == "ridge":
                        reg = self._fit_ridge_component(X_tr, y_tr, w_time)
                        p_raw = np.asarray(reg.predict(X_te), dtype=np.float64)
                        pred_vec = _zscore_by_group_idx(r_te, p_raw)
                        c_abs = np.abs(np.asarray(reg.coef_, dtype=float).ravel())
                        g_norm = c_abs / max(float(c_abs.sum()), 1e-12)
                    else:
                        boosters = self._fit_lgb_component(X_tr, y_tr, w_time, sds)
                        z_preds = [_zscore_by_group_idx(r_te, np.asarray(b.predict(X_te), dtype=np.float64)) for b in boosters]
                        pred_vec = np.mean(z_preds, axis=0)
                        g_raw = np.mean([np.asarray(b.feature_importance(importance_type="gain"), dtype=float) for b in boosters], axis=0)
                        g_norm = g_raw / max(float(g_raw.sum()), 1e-12)
                    if cache_path is not None:
                        _atomic_pickle_dump({"pred": pred_vec, "gain_norm": g_norm}, cache_path)

                oos_np[r_te, c_te] = pred_vec
                gain_acc += g_norm
                n_gain += 1
                if cal_i == 0:
                    primary_folds.append({
                        "fold_id": f_idx,
                        "train_start": str(tr_dates[0].date()),
                        "train_end": str(tr_dates[-1].date()),
                        "test_start": str(te_dates[0].date()),
                        "test_end": str(te_dates[-1].date()),
                        "embargo_days": int(cfg.embargo_days),
                        "purged_days": int(label_horizon + 1),
                        "train_days": int(len(tr_dates)),
                        "test_days": int(len(te_dates)),
                    })
                f_idx += 1
                pos += test_window
            cal_preds.append(oos_np)
            if progress_cb:
                progress_cb(
                    f"V5 异构引擎 [{comp_name}] 错峰日历 {cal_i + 1}/{len(calendars)} 完成",
                    (cal_i + 1) / max(len(calendars), 1),
                )

        if cal_preds:
            stacked = np.stack(cal_preds, axis=0)
            finite_cnt = np.sum(np.isfinite(stacked), axis=0)
            ens_np = np.where(
                finite_cnt > 0,
                np.nansum(stacked, axis=0) / np.maximum(finite_cnt, 1),
                np.nan,
            )
        else:
            ens_np = np.full((n_dates, n_codes), np.nan, dtype=np.float64)
        avg_gain = gain_acc / max(n_gain, 1)
        return pd.DataFrame(ens_np, index=dates, columns=codes), avg_gain, primary_folds

    def run_walk_forward(
        self,
        panel: MarketPanel,
        features_42: dict[str, pd.DataFrame],
        eligible: pd.DataFrame,
        adaptive: bool = True,
        progress_cb: Callable[[str, float], None] | None = None,
        fold_cache_dir: Path | None = None,
    ) -> WalkForwardMLResult:
        """Train full 5-component V5_ENS42_Fast Walk-Forward OOS scores + live production ensemble snapshot."""
        cfg = self.config
        feats = list(cfg.feature_names)
        dates = eligible.index
        codes = list(eligible.columns)
        n_dates, n_codes, n_feats = len(dates), len(codes), len(feats)

        elig_all = eligible.fillna(False).to_numpy(dtype=bool)
        X_all = np.empty((n_dates, n_codes, n_feats), dtype=np.float32)
        for k, fn in enumerate(feats):
            X_all[:, :, k] = features_42[fn].reindex(index=dates, columns=codes).to_numpy(dtype=np.float32)
        valid_feat = elig_all & (np.isfinite(X_all).mean(axis=2) >= 0.5)
        X_all = np.where(np.isfinite(X_all), X_all, 0.0)
        warm_dates = dates[valid_feat.sum(axis=1) >= 10]
        if len(warm_dates) < 80:
            raise ValueError(f"Too few warmed-up dates ({len(warm_dates)}) for V5 Walk-Forward training")

        # Strictly tradeable Open[t+1] -> Open[t+1+h] labels (skip fwd10 when w_lgb10 <= 0 for speed)
        need_10d = float(cfg.w_lgb10) > 1e-12
        fwd10 = forward_tradeable_open_excess(panel, eligible, 10) if need_10d else None
        fwd20 = forward_tradeable_open_excess(panel, eligible, 20)
        fwd40 = forward_tradeable_open_excess(panel, eligible, 40)

        tv10_u, y10_u = _make_target_matrix(fwd10, dates, codes, valid_feat, gaussian=False) if fwd10 is not None else (None, None)
        tv20_u, y20_u = _make_target_matrix(fwd20, dates, codes, valid_feat, gaussian=False)
        tv40_u, y40_u = _make_target_matrix(fwd40, dates, codes, valid_feat, gaussian=False)
        tv20_g, y20_g = _make_target_matrix(fwd20, dates, codes, valid_feat, gaussian=True)
        tv40_g, y40_g = _make_target_matrix(fwd40, dates, codes, valid_feat, gaussian=True)

        # Adaptive schedule when dataset is short (e.g. unit-test slice) while strictly keeping embargo >= 10!
        n_warm = len(warm_dates)
        if adaptive and n_warm < 380:
            w_fast = max(80, min(cfg.fast_train_window, n_warm // 2))
            w_r20 = w_fast
            w_slow = w_fast
            t_win = max(40, min(cfg.test_window, (n_warm - w_fast) // 2))
            base_pos = w_fast + 20 + 1 + cfg.embargo_days
            if base_pos >= n_warm - 10:
                base_pos = max(60, n_warm - max(30, t_win))
            cals: tuple[tuple[int, tuple[int, ...]], ...] = ((0, (7, 99)),)
        else:
            w_fast = cfg.fast_train_window
            w_r20 = cfg.ridge20_train_window
            w_slow = cfg.slow_train_window
            t_win = cfg.test_window
            # Start OOS cleanly once 1-year warm-up + 20d gap is ready (exact 252 + 31 = 283rd warm date)
            base_pos = min(n_warm - 20, w_fast + 20 + 1 + cfg.embargo_days)
            cals = cfg.calendars

        if fold_cache_dir is not None:
            fold_cache_dir.mkdir(parents=True, exist_ok=True)

        all_specs = [
            ("Ridge42_20d", "ridge", tv20_g, y20_g, 20, w_r20, cfg.fast_halflife, float(cfg.w_ridge20)),
            ("Ridge42_40d", "ridge", tv40_g, y40_g, 40, w_slow, cfg.fast_halflife, float(cfg.w_ridge40)),
            ("LGB42_10d", "lgbm", tv10_u, y10_u, 10, w_fast, cfg.fast_halflife, float(cfg.w_lgb10)),
            ("LGB42_20d", "lgbm", tv20_u, y20_u, 20, w_fast, cfg.fast_halflife, float(cfg.w_lgb20)),
            ("LGB42_40d", "lgbm", tv40_u, y40_u, 40, w_slow, cfg.slow_halflife, float(cfg.w_lgb40)),
        ]
        # Skip zero-weight components (e.g. w_lgb10=0.0 in V5-P11 H2040 -> ~25% faster training!)
        specs = [s for s in all_specs if s[7] > 1e-12 and s[2] is not None and s[3] is not None]

        comp_scores: dict[str, pd.DataFrame] = {}
        gain_total = np.zeros(n_feats, dtype=float)
        gain_w = 0.0
        primary_folds: list[dict] = []

        for s_idx, (cname, mtype, tv, ymat, h, tw, hl, wt) in enumerate(specs):
            p_base = s_idx / (len(specs) + 1)
            p_span = 1.0 / (len(specs) + 1)
            sc_df, g_vec, f_list = self._run_staggered_component(
                comp_name=cname,
                model_type=mtype,
                dates=dates,
                codes=codes,
                X_all=X_all,
                valid_feat=valid_feat,
                warm_dates=warm_dates,
                train_valid=tv,
                y_all=ymat,
                label_horizon=h,
                train_window=tw,
                halflife=hl,
                base_pos=base_pos,
                calendars=cals,
                test_window=t_win,
                fold_cache_dir=fold_cache_dir,
                progress_cb=(lambda msg, p, b=p_base, sp=p_span: progress_cb(msg, b + sp * p)) if progress_cb else None,
            )
            comp_scores[cname] = sc_df
            if np.isfinite(g_vec).all():
                gain_total += wt * g_vec
                gain_w += wt
            if cname == "LGB42_20d" and f_list:
                primary_folds = f_list
            elif not primary_folds and f_list:
                primary_folds = f_list

        # Strictly causal 3-pillar heterogeneous blend honoring cfg.w_* (100% identical to V5HeteroEnsembleModel live!)
        # NOTE: Never shadow integer window `w_fast` (used below for cached_prod train_range slicing)!
        def _blend_sub_pillar(members: list[tuple[float, str]]) -> tuple[float, pd.DataFrame]:
            active = [(float(mw), comp_scores[mn]) for mw, mn in members if mw > 1e-12 and mn in comp_scores]
            if not active:
                return 0.0, pd.DataFrame(np.nan, index=dates, columns=codes)
            w_tot = sum(mw for mw, _ in active)
            if len(active) == 1:
                return w_tot, _zscore_wide(active[0][1])
            s_num = np.zeros((n_dates, n_codes), dtype=np.float64)
            s_den = np.zeros((n_dates, n_codes), dtype=np.float64)
            for mw, df_m in active:
                arr_m = _zscore_wide(df_m).to_numpy(dtype=np.float64)
                ok_m = np.isfinite(arr_m)
                s_num[ok_m] += (mw / w_tot) * arr_m[ok_m]
                s_den[ok_m] += (mw / w_tot)
            mix = np.where(s_den > 1e-9, s_num / np.where(s_den > 1e-9, s_den, 1.0), np.nan)
            return w_tot, _zscore_wide(pd.DataFrame(mix, index=dates, columns=codes))

        wt_fast, lgb_fast = _blend_sub_pillar([(float(cfg.w_lgb10), "LGB42_10d"), (float(cfg.w_lgb20), "LGB42_20d")])
        wt_slow, lgb_slow = _blend_sub_pillar([(float(cfg.w_lgb40), "LGB42_40d")])
        wt_ridge, ridge_blend = _blend_sub_pillar([(float(cfg.w_ridge20), "Ridge42_20d"), (float(cfg.w_ridge40), "Ridge42_40d")])

        # Combine causally across available components per row (early OOS rows before 40d W756 warms up smoothly use available pillars!)
        parts = [
            (wt_fast, lgb_fast.to_numpy(dtype=np.float64)),
            (wt_slow, lgb_slow.to_numpy(dtype=np.float64)),
            (wt_ridge, ridge_blend.to_numpy(dtype=np.float64)),
        ]
        num = np.zeros((n_dates, n_codes), dtype=np.float64)
        den = np.zeros((n_dates, n_codes), dtype=np.float64)
        for wt, arr in parts:
            ok = np.isfinite(arr)
            num[ok] += wt * arr[ok]
            den[ok] += wt
        oos_scores_np = np.where(den > 1e-9, num / np.where(den > 1e-9, den, 1.0), np.nan)

        # Fit production-ready 5-component V5HeteroEnsembleModel on latest strictly realized labeled windows
        if progress_cb:
            progress_cb("V5 异构引擎正在拟合最新全量生产快照与样本外 IC/SHAP 评估...", len(specs) / (len(specs) + 1))

        def _fit_latest_slice(tv: np.ndarray, ymat: np.ndarray, h: int, tw: int, stride: int = 1):
            cut_end = max(1, len(warm_dates) - (h + 1))
            tr_w = warm_dates[max(0, cut_end - tw):cut_end]
            if stride > 1 and len(tr_w) >= 350:
                tr_fit = tr_w[::stride]
            else:
                tr_fit = tr_w
            d_idx = dates.get_indexer(tr_fit)
            d_idx = d_idx[d_idx >= 0]
            rl, cl = np.where(tv[d_idx])
            r_abs = d_idx[rl]
            return np.ascontiguousarray(X_all[r_abs, cl]), np.ascontiguousarray(ymat[r_abs, cl]), r_abs, tr_w

        prod_lgb: dict[str, tuple[float, list[lgb.Booster]]] = {}
        prod_ridge: dict[str, tuple[float, Ridge]] = {}
        latest_train_range = ("", "")

        prod_cache_path: Path | None = None
        cached_prod: V5HeteroEnsembleModel | None = None
        if fold_cache_dir is not None:
            hp = hashlib.blake2b(digest_size=16)
            hp.update(b"v5_prod_v3|")
            hp.update(
                (
                    f"{dates[0].date()}|{dates[-1].date()}|{n_dates}|{n_codes}|{cfg.prod_seeds}|{cfg.n_estimators}|"
                    f"{cfg.embargo_days}|{cfg.fast_train_window}|{cfg.ridge20_train_window}|{cfg.slow_train_window}|"
                    f"{cfg.fast_halflife}|{cfg.slow_halflife}|{cfg.ridge_alpha}|{cfg.num_leaves}|{cfg.learning_rate}|"
                    f"{cfg.w_lgb10}|{cfg.w_lgb20}|{cfg.w_lgb40}|{cfg.w_ridge20}|{cfg.w_ridge40}|"
                    f"{round(float(cfg.tail_weight_mult), 6)}|{round(float(cfg.tail_abs_y), 6)}|{cfg.feature_names}"
                ).encode("utf-8")
            )
            hp.update(X_all[-min(60, n_dates):].tobytes())
            prod_cache_path = fold_cache_dir / f"v5_prod_{hp.hexdigest()}.pkl"
            if prod_cache_path.exists():
                try:
                    with open(prod_cache_path, "rb") as fh:
                        obj = pickle.load(fh)
                    if isinstance(obj, V5HeteroEnsembleModel):
                        cached_prod = obj
                except Exception:  # noqa: BLE001
                    cached_prod = None

        if cached_prod is not None:
            latest_model = cached_prod
            cut20 = max(1, len(warm_dates) - 21)
            tr20 = warm_dates[max(0, cut20 - w_fast):cut20]
            if len(tr20):
                latest_train_range = (str(tr20[0].date()), str(tr20[-1].date()))
        else:
            for cname, mtype, tv, ymat, h, tw, hl, wt in specs:
                stride = 3 if (mtype == "lgbm" and tw >= 500) else 1
                Xp, yp, rp, tr_w = _fit_latest_slice(tv, ymat, h, tw, stride=stride)
                if len(Xp) < 50:
                    continue
                if cname == "LGB42_20d" and len(tr_w):
                    latest_train_range = (str(tr_w[0].date()), str(tr_w[-1].date()))
                w_time = _compute_sample_weights(rp, yp, hl, mtype, h, cfg)
                if mtype == "ridge":
                    prod_ridge[cname] = (wt, self._fit_ridge_component(Xp, yp, w_time))
                else:
                    prod_lgb[cname] = (wt, self._fit_lgb_component(Xp, yp, w_time, cfg.prod_seeds))

            norm_gain = gain_total / max(gain_w, 1e-12)
            latest_model = V5HeteroEnsembleModel(
                feature_names=feats,
                lgb_components=prod_lgb,
                ridge_components=prod_ridge,
                gain_importance=norm_gain,
            )
            if prod_cache_path is not None:
                _atomic_pickle_dump(latest_model, prod_cache_path)

        # Compute exact additive SHAP on latest available cross-section for feature_importance summary
        oos_shap: dict[pd.Timestamp, pd.DataFrame] = {}
        shap_abs = np.zeros(n_feats, dtype=float)
        last_r = int(dates.get_loc(warm_dates[-1]))
        last_c = np.flatnonzero(valid_feat[last_r])
        if len(last_c) > 0:
            X_last = np.ascontiguousarray(X_all[last_r, last_c], dtype=np.float64)
            _, sh_last = latest_model.predict_arrays_with_shap(X_last, need_shap=True)
            codes_arr = np.asarray(codes, dtype=object)
            oos_shap[dates[last_r]] = pd.DataFrame(sh_last, index=codes_arr[last_c], columns=feats)
            shap_abs = np.abs(sh_last).mean(axis=0)

        oos_scores = pd.DataFrame(oos_scores_np, index=dates, columns=codes)

        # Evaluate strictly tradeable O->O 20d OOS IC / RankIC / ICIR
        fwd20_np = fwd20.reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
        ic_list, ric_list, ic_dates = [], [], []
        for r_i in range(n_dates):
            s_row = oos_scores_np[r_i]
            if not np.isfinite(s_row).any():
                continue
            ic, ric, _ = cross_ic(s_row, fwd20_np[r_i], min_n=10)
            if not np.isnan(ic):
                ic_dates.append(dates[r_i])
                ic_list.append(ic)
                ric_list.append(ric)

        ic_s = pd.Series(ic_list, index=pd.DatetimeIndex(ic_dates), dtype=float)
        ric_s = pd.Series(ric_list, index=pd.DatetimeIndex(ic_dates), dtype=float)
        nov = ric_s.iloc[::20] if len(ric_s) else ric_s
        oos_ic_mean = float(ic_s.iloc[::20].mean()) if len(ic_s) else 0.0
        oos_ric_mean = float(nov.mean()) if len(nov) else 0.0
        oos_ric_std = float(nov.std(ddof=1)) if len(nov) > 1 else 0.0
        oos_icir = float(oos_ric_mean / oos_ric_std) if oos_ric_std > 1e-12 else 0.0

        # Populate per-fold OOS IC/RankIC cleanly
        for f_rec in primary_folds:
            sub_ic = ic_s.loc[(ic_s.index >= f_rec["test_start"]) & (ic_s.index <= f_rec["test_end"])]
            sub_ric = ric_s.loc[(ric_s.index >= f_rec["test_start"]) & (ric_s.index <= f_rec["test_end"])]
            f_rec["oos_ic"] = float(sub_ic.mean()) if len(sub_ic) else None
            f_rec["oos_rank_ic"] = float(sub_ric.mean()) if len(sub_ric) else None

        g_norm = latest_model.feature_importance("gain")
        g_norm = g_norm / max(float(g_norm.sum()), 1e-12)
        sh_norm = shap_abs / max(float(shap_abs.sum()), 1e-12) if shap_abs.sum() > 1e-12 else g_norm
        fi = {
            fn: {"gain": round(float(g_norm[i]), 6), "shap": round(float(sh_norm[i]), 6)}
            for i, fn in enumerate(feats)
        }

        self.model = latest_model
        return WalkForwardMLResult(
            oos_scores=oos_scores,
            oos_shap=oos_shap,
            folds=primary_folds,
            oos_ic_series=ic_s,
            oos_rank_ic_series=ric_s,
            oos_ic_mean=oos_ic_mean,
            oos_rank_ic_mean=oos_ric_mean,
            oos_icir=oos_icir,
            feature_importance=fi,
            latest_booster=latest_model,  # type: ignore[arg-type]
            latest_train_range=latest_train_range,
            feature_names=feats,
            label_horizon=20,
            ensemble_seeds=cfg.prod_seeds,
        )
