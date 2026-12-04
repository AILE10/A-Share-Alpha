"""Unified portfolio drawdown circuit breaker with anti-cash-trap recovery.

Shared by BOTH AShareBacktestEngine (historical simulation) and PaperTradingService /
RiskMiddleware (live paper & broker execution) so backtest and live risk controls remain
100% aligned.

Guardrail guarantees:
  - Hard -12% drawdown redline (HALTED -> liquidate / block BUY + cooldown) is NEVER relaxed.
  - -11% drawdown warning (WARNING -> scale down target exposure & single-stock cap to 70%) triggers immediately
    without trapping bull-market exposure at half-speed during routine -8%~-10% pullbacks.
  - Anti-trap recovery prevents an isolated extreme spike followed by a pullback
    from permanently locking exposure during a subsequent bull market:
      1) Rolling control-loop high-watermark (default 90 trading days, ~4.5 months) ages out ancient spikes.
      2) Optional stabilization release when `warn_stable_days > 0`.
  - NOTE: Reported backtest `max_drawdown` is ALWAYS computed on the true all-time equity curve,
    completely independent of the control-loop re-anchoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from app.core.constants import (
    DEFAULT_DRAWDOWN_HALT_PCT,
    DEFAULT_DRAWDOWN_WARN_PCT,
    DEFAULT_ENABLE_SOFT_DD_BRAKE,
    DEFAULT_SOFT_DD_DEADBAND,
    DEFAULT_SOFT_DD_FLOOR_MULT,
    DEFAULT_SOFT_DD_HARD_PCT,
    DEFAULT_SOFT_DD_PEAK_WINDOW,
    DEFAULT_SOFT_DD_REC_FLOOR,
    DEFAULT_SOFT_DD_REC_MA,
    DEFAULT_SOFT_DD_WARN_PCT,
    DEFAULT_WARN_EXPOSURE_MULT,
)


@dataclass
class SoftDrawdownBrakeConfig:
    """Strictly causal progressive drawdown throttle with fast equity-MA recovery & sticky deadband.

    Shared identically by AShareBacktestEngine._run_tranche() and live RecommendationEngine
    so backtest and 14:40 paper trading stay 100% aligned with zero look-ahead.
    """

    enabled: bool = DEFAULT_ENABLE_SOFT_DD_BRAKE
    warn_pct: float = DEFAULT_SOFT_DD_WARN_PCT        # 6.5%: begin linear de-risking
    hard_pct: float = DEFAULT_SOFT_DD_HARD_PCT        # 12.5%: reach defensive floor_mult
    floor_mult: float = DEFAULT_SOFT_DD_FLOOR_MULT    # 15% residual exposure floor (avoids total whipsaw)
    peak_window: int = DEFAULT_SOFT_DD_PEAK_WINDOW    # 90 trading days (0 = all-time peak)
    rec_ma: int = DEFAULT_SOFT_DD_REC_MA              # Reclaim equity MA10*1.003 -> fast trend recovery
    rec_floor: float = DEFAULT_SOFT_DD_REC_FLOOR      # Minimum exposure multiplier once above MA10
    deadband: float = DEFAULT_SOFT_DD_DEADBAND        # 0.15: suppress small multiplier noise wobbles


@dataclass
class SoftDrawdownBrakeStep:
    status: str                          # NORMAL / BRAKE_SOFT / BRAKE_HARD / BRAKE_RECOVERING
    control_peak: float
    control_drawdown: float
    exposure_mult: float                 # [floor_mult, 1.0]
    recovered_by_ma: bool = False


def _compute_soft_dd_brake_raw(
    equity_history: Sequence[float],
    c: SoftDrawdownBrakeConfig,
    end_len: int | None = None,
) -> SoftDrawdownBrakeStep:
    """Single-point raw soft drawdown brake before deadband hysteresis (uses strictly equity_history[:end_len])."""
    n = len(equity_history) if end_len is None else end_len
    if n <= 0:
        return SoftDrawdownBrakeStep("NORMAL", 0.0, 0.0, 1.0, False)
    cur = max(float(equity_history[n - 1]), 1.0)
    if (not c.enabled) or n < 10:
        pk = max(float(equity_history[i]) for i in range(n))
        dd = cur / max(pk, 1.0) - 1.0
        return SoftDrawdownBrakeStep("NORMAL", pk, dd, 1.0, False)

    pk_start = max(0, n - c.peak_window) if c.peak_window > 0 else 0
    ctrl_peak = max(max(float(equity_history[i]) for i in range(pk_start, n)), cur)
    ctrl_dd = cur / max(ctrl_peak, 1.0) - 1.0

    if ctrl_dd > -c.warn_pct:
        return SoftDrawdownBrakeStep("NORMAL", ctrl_peak, ctrl_dd, 1.0, False)

    span = max(float(c.hard_pct) - float(c.warn_pct), 1e-6)
    frac = min(1.0, max(0.0, (-ctrl_dd - float(c.warn_pct)) / span))
    mult = 1.0 - frac * (1.0 - float(c.floor_mult))

    recovered_by_ma = False
    if c.rec_ma > 0 and n >= c.rec_ma:
        eq_ma = sum(float(equity_history[i]) for i in range(n - c.rec_ma, n)) / float(c.rec_ma)
        if cur > eq_ma * 1.003:
            mult = max(mult, float(c.rec_floor))
            recovered_by_ma = True

    if recovered_by_ma:
        status = "BRAKE_RECOVERING"
    elif ctrl_dd <= -c.hard_pct:
        status = "BRAKE_HARD"
    else:
        status = "BRAKE_SOFT"

    return SoftDrawdownBrakeStep(
        status=status,
        control_peak=round(ctrl_peak, 2),
        control_drawdown=round(ctrl_dd, 6),
        exposure_mult=round(float(min(1.0, max(0.0, mult))), 6),
        recovered_by_ma=recovered_by_ma,
    )


def _apply_soft_dd_deadband(
    raw_step: SoftDrawdownBrakeStep,
    prev_mult: float,
    c: SoftDrawdownBrakeConfig,
) -> SoftDrawdownBrakeStep:
    """Apply Champion V5-P11 (S1) causal multiplier deadband without delaying floor hits or MA10/full recovery."""
    db = float(c.deadband)
    if db <= 0.0:
        return raw_step
    raw_m = float(raw_step.exposure_mult)
    if (
        abs(raw_m - prev_mult) >= db
        or raw_m >= 0.999
        or raw_m <= float(c.floor_mult) + 1e-4
        or (raw_step.recovered_by_ma and prev_mult < float(c.rec_floor) - 0.05)
    ):
        eff = raw_m
    else:
        eff = float(min(1.0, max(0.0, prev_mult)))
    return SoftDrawdownBrakeStep(
        status=raw_step.status,
        control_peak=raw_step.control_peak,
        control_drawdown=raw_step.control_drawdown,
        exposure_mult=round(eff, 6),
        recovered_by_ma=raw_step.recovered_by_ma,
    )


def compute_soft_dd_brake(
    equity_history: Sequence[float],
    cfg: SoftDrawdownBrakeConfig | None = None,
    *,
    prev_exposure_mult: float | None = None,
) -> SoftDrawdownBrakeStep:
    """Evaluate strictly causal soft drawdown brake using ONLY equity_history up to day t close.

    - Pass `prev_exposure_mult` inside incremental daily backtest loops for O(1) stepping.
    - Omit `prev_exposure_mult` (`None`, e.g. live 14:40 recommender) to replay the causal deadband
      deterministically across `equity_history`, guaranteeing 100% bit-for-bit backtest/live parity
      with zero extra persisted state.
    """
    c = cfg or SoftDrawdownBrakeConfig()
    n = len(equity_history)
    if n == 0 or (not c.enabled) or n < 10 or float(c.deadband) <= 0.0:
        return _compute_soft_dd_brake_raw(equity_history, c)

    if prev_exposure_mult is not None:
        raw_last = _compute_soft_dd_brake_raw(equity_history, c)
        return _apply_soft_dd_deadband(raw_last, float(prev_exposure_mult), c)

    # Stateless causal replay from prefix length 10..n (all prefixes <10 have eff_mult = 1.0)
    eff = 1.0
    step = SoftDrawdownBrakeStep("NORMAL", 0.0, 0.0, 1.0, False)
    for k in range(10, n + 1):
        raw_k = _compute_soft_dd_brake_raw(equity_history, c, end_len=k)
        step = _apply_soft_dd_deadband(raw_k, eff, c)
        eff = step.exposure_mult
    return step


@dataclass
class DrawdownFuseConfig:
    warn_pct: float = DEFAULT_DRAWDOWN_WARN_PCT        # -11% triggers WARNING (anti-bull-choke)
    halt_pct: float = DEFAULT_DRAWDOWN_HALT_PCT        # -12% triggers HALTED (liquidate & block BUY)
    warn_exposure_mult: float = DEFAULT_WARN_EXPOSURE_MULT  # Scale exposure & single cap to 70% during WARNING
    warn_release_ratio: float = 0.60     # Exit WARNING when rolling control_dd > -warn_pct * 0.60 (-6.6%)
    halt_cooldown_days: int = 20         # Minimum trading days in HALTED before resuming
    rolling_peak_days: int = 90          # Trailing 90-day (~4.5m) high-watermark window (0 = legacy all-time peak)
    warn_stable_days: int = 0            # Optional stabilization release (0 = rely cleanly on rolling_peak_days)
    warn_ma_days: int = 20               # Trailing MA window when warn_stable_days > 0


def compute_rolling_peak(
    daily_equities: list[float],
    current_equity: float,
    stored_peak: float,
    window_days: int = 90,
) -> float:
    """Compute control-loop rolling peak equity shared with PaperBrokerAdapter.

    When fewer than `window_days` daily NAV snapshots exist, the rolling peak equals
    the all-time peak (`max(stored_peak, current_equity)`). Once >= `window_days` snapshots
    exist, peaks older than `window_days` trading days age out cleanly so a single past spike
    cannot trap portfolio exposure permanently.
    """
    cur = max(float(current_equity), 1.0)
    if window_days <= 0 or len(daily_equities) < window_days:
        return max(float(stored_peak or 0.0), cur)
    recent = daily_equities[-window_days:]
    return max(max(float(x) for x in recent), cur)


@dataclass
class DrawdownFuseState:
    status: str = "NORMAL"               # NORMAL / WARNING / HALTED
    peak_equity: float = 0.0             # Control-loop peak equity
    halt_days_elapsed: int = 0
    warn_trough: float = float("inf")
    warn_stable_count: int = 0
    days_since_reanchor: int = 0
    equity_history: list[float] = field(default_factory=list)


@dataclass
class DrawdownFuseStep:
    status: str                          # NORMAL / WARNING / HALTED
    control_peak: float
    control_drawdown: float
    exposure_mult: float                 # 1.0 / warn_exposure_mult / 0.0
    liquidate_all: bool = False
    event: str = ""                      # Optional human-readable transition note


def step_drawdown_fuse(
    state: DrawdownFuseState,
    equity: float,
    regime: str,
    cfg: DrawdownFuseConfig | None = None,
) -> DrawdownFuseStep:
    """Advance the drawdown fuse state machine by one trading day (zero look-ahead)."""
    c = cfg or DrawdownFuseConfig()
    eq = max(float(equity), 1.0)
    state.equity_history.append(eq)
    max_keep = max(c.rolling_peak_days, c.warn_ma_days, 120) + 5
    if len(state.equity_history) > max_keep:
        state.equity_history = state.equity_history[-max_keep:]

    state.days_since_reanchor += 1

    # Compute control-loop high watermark (either rolling window capped by last re-anchor, or legacy all-time)
    if c.rolling_peak_days > 0:
        win_len = min(c.rolling_peak_days, state.days_since_reanchor, len(state.equity_history))
        control_peak = max(state.equity_history[-win_len:])
        state.peak_equity = control_peak
    else:
        if eq > state.peak_equity:
            state.peak_equity = eq
        control_peak = max(state.peak_equity, eq)

    cur_dd = eq / control_peak - 1.0 if control_peak > 0 else 0.0
    liquidate = False
    event = ""

    if state.status == "HALTED":
        state.halt_days_elapsed += 1
        if state.halt_days_elapsed >= c.halt_cooldown_days and regime != "DEFENSIVE":
            state.status = "WARNING"
            state.peak_equity = eq
            state.days_since_reanchor = 1
            state.halt_days_elapsed = 0
            state.warn_trough = eq
            state.warn_stable_count = 0
            control_peak = eq
            cur_dd = 0.0
            event = "HALT_COOLDOWN_RESUME_WARNING"
    elif cur_dd <= -c.halt_pct:
        state.status = "HALTED"
        state.halt_days_elapsed = 0
        state.warn_stable_count = 0
        liquidate = True
        event = f"HALT_TRIGGERED({cur_dd:.1%})"
    elif state.status == "WARNING":
        if eq < state.warn_trough:
            state.warn_trough = eq
            state.warn_stable_count = 0
        elif regime != "DEFENSIVE":
            state.warn_stable_count += 1
        else:
            # Bear market DEFENSIVE regime: do not accumulate stabilization credit
            state.warn_stable_count = 0

        ma_len = min(max(c.warn_ma_days, 1), len(state.equity_history))
        eq_ma = sum(state.equity_history[-ma_len:]) / ma_len

        classic_recovered = cur_dd > -c.warn_pct * c.warn_release_ratio
        stable_released = (
            c.warn_stable_days > 0
            and state.warn_stable_count >= c.warn_stable_days
            and regime != "DEFENSIVE"
            and eq >= eq_ma
        )
        if classic_recovered:
            state.status = "NORMAL"
            state.warn_stable_count = 0
            event = "WARNING_RECOVERED_CLASSIC"
        elif stable_released:
            state.status = "NORMAL"
            state.peak_equity = eq
            state.days_since_reanchor = 1
            state.warn_stable_count = 0
            control_peak = eq
            cur_dd = 0.0
            event = "WARNING_RELEASED_STABILIZED"
    else:
        # NORMAL
        if cur_dd <= -c.warn_pct:
            state.status = "WARNING"
            state.warn_trough = eq
            state.warn_stable_count = 0
            event = f"WARNING_TRIGGERED({cur_dd:.1%})"

    if state.status == "HALTED":
        mult = 0.0
    elif state.status == "WARNING":
        mult = float(c.warn_exposure_mult)
    else:
        mult = 1.0

    return DrawdownFuseStep(
        status=state.status,
        control_peak=control_peak,
        control_drawdown=cur_dd,
        exposure_mult=mult,
        liquidate_all=liquidate,
        event=event,
    )
