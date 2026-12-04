"""A-Share market rules, trading fees, board classification and factor metadata."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Literal

BoardType = Literal["MAIN", "CHINEXT", "STAR", "BSE", "ETF"]

# Isolated Core & Safe-Haven ETF Universe (strictly separated from A-share stock_basic / daily_bars!)
CORE_ETF_CATALOG: list[dict[str, object]] = [
    # --- 7 Safe-Haven T+0 Cash-Parking ETFs ---
    {"ts_code": "511880.SH", "name": "银华日利", "category": "MONEY", "is_t0": True, "is_safe_haven": True},
    {"ts_code": "511010.SH", "name": "国债ETF", "category": "BOND", "is_t0": True, "is_safe_haven": True},
    {"ts_code": "511260.SH", "name": "十年国债ETF", "category": "BOND", "is_t0": True, "is_safe_haven": True},
    {"ts_code": "511090.SH", "name": "30年国债ETF", "category": "BOND", "is_t0": True, "is_safe_haven": True},
    {"ts_code": "518880.SH", "name": "黄金ETF", "category": "GOLD", "is_t0": True, "is_safe_haven": True},
    {"ts_code": "513100.SH", "name": "纳指ETF", "category": "US_EQ", "is_t0": True, "is_safe_haven": True},
    {"ts_code": "513500.SH", "name": "标普500ETF", "category": "US_EQ", "is_t0": True, "is_safe_haven": True},
    # --- 8 Flagship Broad / Dividend / Cross-Market Research ETFs ---
    {"ts_code": "510300.SH", "name": "沪深300ETF", "category": "BROAD_EQ", "is_t0": False, "is_safe_haven": False},
    {"ts_code": "510500.SH", "name": "中证500ETF", "category": "BROAD_EQ", "is_t0": False, "is_safe_haven": False},
    {"ts_code": "512100.SH", "name": "中证1000ETF", "category": "BROAD_EQ", "is_t0": False, "is_safe_haven": False},
    {"ts_code": "159915.SZ", "name": "创业板ETF", "category": "BROAD_EQ", "is_t0": False, "is_safe_haven": False},
    {"ts_code": "588000.SH", "name": "科创50ETF", "category": "BROAD_EQ", "is_t0": False, "is_safe_haven": False},
    {"ts_code": "510880.SH", "name": "红利ETF", "category": "DIV_EQ", "is_t0": False, "is_safe_haven": False},
    {"ts_code": "512890.SH", "name": "红利低波ETF", "category": "DIV_EQ", "is_t0": False, "is_safe_haven": False},
    {"ts_code": "513180.SH", "name": "恒生科技ETF", "category": "HK_EQ", "is_t0": True, "is_safe_haven": False},
]
CORE_ETF_META_MAP: dict[str, dict[str, object]] = {str(x["ts_code"]): x for x in CORE_ETF_CATALOG}
SAFE_HAVEN_ETF_CODES: tuple[str, ...] = tuple(str(x["ts_code"]) for x in CORE_ETF_CATALOG if x["is_safe_haven"])
MONEY_MARKET_ETF_CODES: frozenset[str] = frozenset({"511880.SH", "511990.SH", "511660.SH"})
CROSS_BORDER_ETF_CODES: frozenset[str] = frozenset({"513100.SH", "513500.SH", "513180.SH", "159941.SZ", "159509.SZ"})
ETF_20PCT_CODES: frozenset[str] = frozenset({"159915.SZ", "159949.SZ", "159952.SZ"})

# A-Share real trading constraints & fees (post Aug-2023 stamp duty reform)
LOT_SIZE: int = 100
COMMISSION_RATE: float = 0.00015  # 万1.5
MIN_COMMISSION: float = 5.0       # 最低 5 元
STAMP_DUTY_RATE: float = 0.0005   # 卖出 0.05%
TRANSFER_FEE_RATE: float = 0.00001  # 过户费 0.001%（双向）
DEFAULT_SLIPPAGE_BPS: float = 10.0  # 默认滑点 10 bps (0.1%)

# Benchmark indices
BENCHMARK_CSI1000 = "000852.SH"
BENCHMARK_CSI300 = "000300.SH"
BENCHMARK_SHCOMP = "000001.SH"

BENCHMARK_INDEX_META = {
    BENCHMARK_CSI1000: {"name": "中证1000", "ak_symbol": "sh000852", "bs_code": "sh.000852"},
    BENCHMARK_CSI300: {"name": "沪深300", "ak_symbol": "sh000300", "bs_code": "sh.000300"},
    BENCHMARK_SHCOMP: {"name": "上证指数", "ak_symbol": "sh000001", "bs_code": "sh.000001"},
}

# Strategy defaults
DEFAULT_REBALANCE_DAYS = 5
MIN_EMBARGO_DAYS = 5
DEFAULT_MIN_LIST_DAYS = 120
DEFAULT_MIN_AVG_AMOUNT_20D = 50_000_000.0  # 5000 万元
DEFAULT_MICRO_CAP_QUANTILE = 0.10          # 剔除总市值后 10%
DEFAULT_MIN_PRICE = 2.5                    # 防 1 元面值退市硬底线（剔除 < 2.5 元低价仙股）
DEFAULT_TARGET_HOLDINGS = 15               # Champion V5-P10：每批 15 只（4 批错峰净额约 25-30 只，单票远低于 12% 红线）
DEFAULT_BUFFER_RANK = 35                   # Champion V5-P10：单批内前 35 名缓冲带（降低无效换手）
DEFAULT_WEIGHT_METHOD = "score_inv_vol"    # Champion V5-P10：Score 确信度 × 逆波动率加权 (exp(0.5*z)/vol20)
DEFAULT_HOLDING_MODE = "tranche"           # Champion V5-P10：4 批×5日=20日单账户净额错峰轮动（彻底消除日历抽奖）
DEFAULT_MODEL_MODE = "v5_hetero"           # Champion V5-P11 (M2)：42 因子异构多周期模型 (H2040: LGB 20/40d TopTail 2.5x + Ridge 20/40d)
DEFAULT_REGIME_PROFILE = "v5_floor30"      # Champion V5：G5 熊市 30% 底仓保护 + L3 大盘核心救生艇 (80% / Top-25%)
# Champion V5-P11 (M2) 周期对齐集成权重 & 尾部样本加权（严格仅用于 horizon>=20d 的 LGB 模型）
DEFAULT_V5_W_LGB10 = 0.0                   # 剔除 10 日短噪声模型（对齐 4批×5d 实际 ~31日持有期，训练提速 ~25%）
DEFAULT_V5_W_LGB20 = 0.40                  # 20 日中短周期 LGB42
DEFAULT_V5_W_LGB40 = 0.40                  # 40 日慢周期 LGB42 (W756 3年记忆)
DEFAULT_V5_W_RIDGE20 = 0.10                # 20 日线性 Ridge42 (Gaussian-rank)
DEFAULT_V5_W_RIDGE40 = 0.10                # 40 日线性 Ridge42 (Gaussian-rank)
DEFAULT_V5_TAIL_WEIGHT_MULT = 2.5          # TopTail mid35：首尾 32.5% 样本加权 2.5x，弱化中间 35% 平庸噪声
DEFAULT_V5_TAIL_ABS_Y = 0.35               # [-1, +1] 排序标签 |y| >= 0.35 阈值（对应 pct >= 0.675 或 <= 0.325）
DEFAULT_N_TRANCHES = 4
DEFAULT_TRANCHE_STEP_DAYS = 5
DEFAULT_SCORE_ALPHA = 0.5
DEFAULT_INV_VOL_BETA = 1.0
DEFAULT_MAX_VOL_PCT = 0.75                 # 高波赌场尾部过滤：买入剔除全市场波动率最高 25% 标的
DEFAULT_KEEP_VOL_PCT_PAD = 0.10            # 已持仓允许 +10% 波动缓冲带，防止临界抖动换手
DEFAULT_EQUITY_BUDGET_SCALE = 1.00         # 进取满攻默认 100% 权益预算（可调 0.85 切稳健均衡版）
DEFAULT_MIN_MCAP_YI = 0.0                  # 可选硬性总市值底线（亿元；0=全市场流动性过滤，可设 30/50）
DEFAULT_BULL_MOM_H120_WEIGHT = 0.25        # Legacy V3：OFFENSIVE 强牛期距120日新高叠加
DEFAULT_BULL_MOM_RET20_WEIGHT = 0.0        # Legacy V3：关闭易反转 20 日追高动量
DEFAULT_NON_BULL_DL250_WEIGHT = 0.10       # Legacy V3：非强牛期 250 日低位距离安全垫
DEFAULT_NON_BULL_BP250_WEIGHT = 0.10       # Legacy V3：非强牛期 250 日 PB 低位分位安全垫
DEFAULT_DRAWDOWN_WARN_PCT = 0.11           # 组合回撤预警线 -11%（前置风控中间件硬底线不变）
DEFAULT_DRAWDOWN_HALT_PCT = 0.12           # 组合硬熔断红线 -12%（前置风控中间件永不放宽）
DEFAULT_WARN_EXPOSURE_MULT = 0.70          # 预警态温和降仓至 70%
# Champion V5-P11 (M2) 连续净值软回撤刹车 + 0.15 迟滞死区（严格因果 · 零未来函数）
DEFAULT_ENABLE_SOFT_DD_BRAKE = True
DEFAULT_SOFT_DD_WARN_PCT = 0.065           # 相对控制峰回撤超 6.5% 起线性降档
DEFAULT_SOFT_DD_HARD_PCT = 0.125           # 回撤达 12.5% 降至防御底仓下限
DEFAULT_SOFT_DD_FLOOR_MULT = 0.15          # 软刹车最深仓位乘数（保留 15% 防彻底踏空）
DEFAULT_SOFT_DD_PEAK_WINDOW = 90           # 90 交易日滚动控制峰（0 = 历史最高峰）
DEFAULT_SOFT_DD_REC_MA = 10                # 净值重新站上自身 MA10×1.003 快速解除压制
DEFAULT_SOFT_DD_REC_FLOOR = 0.80           # 趋势恢复后的最低恢复仓位档位 (80%)
DEFAULT_SOFT_DD_DEADBAND = 0.15            # S1 乘数迟滞死区：|Δmult| >= 0.15 才调档（不延迟触底/恢复/归1）
DEFAULT_DUAL_RESCUE_MIN_MCAP_QUANTILE = 0.75  # Champion V5：二八分化大盘救生艇聚焦全市场前 25% 核心蓝筹
DEFAULT_NEW_ENTRY_MIN_EXPOSURE = 0.60      # >=60%仓位新开仓不受 add_tol 微调阈值阻挡
DEFAULT_BLOCK_NEW_ENTRY_BULL_HOLD = True   # Legacy V3：NEUTRAL 75% 高位转弱过渡期仅续持老赢家

# 4-Dimension 20 Core Factors Metadata
FACTOR_DEFINITIONS: list[dict[str, str | int]] = [
    # 1. 量价与动量反转
    {"name": "ret_20d", "label": "20日收益率", "dimension": "量价与动量反转", "direction": 1},
    {"name": "ret_60d", "label": "60日收益率", "dimension": "量价与动量反转", "direction": 1},
    {"name": "rev_5d", "label": "5日短期反转", "dimension": "量价与动量反转", "direction": 1},
    {"name": "pv_corr_20d", "label": "20日量价相关性", "dimension": "量价与动量反转", "direction": -1},
    {"name": "intraday_pos", "label": "日内收盘位置", "dimension": "量价与动量反转", "direction": -1},
    {"name": "smart_intra_minus_on_20d", "label": "20日日内-隔夜收益差", "dimension": "量价与动量反转", "direction": -1},
    # 2. 流动性与资金流
    {"name": "turnover_ratio_20_60", "label": "20/60日异常换手", "dimension": "流动性与资金流", "direction": -1},
    {"name": "turn_cv_20d", "label": "20日换手变异系数", "dimension": "流动性与资金流", "direction": -1},
    {"name": "turn_ratio_5_20", "label": "5/20日对数换手比", "dimension": "流动性与资金流", "direction": -1},
    {"name": "amihud_20d", "label": "Amihud非流动性", "dimension": "流动性与资金流", "direction": 1},
    {"name": "vol_ratio_5d", "label": "5日量比", "dimension": "流动性与资金流", "direction": 1},
    {"name": "main_net_inflow_ratio", "label": "主力净流入占比", "dimension": "流动性与资金流", "direction": 1},
    # 3. 波动率与筹码结构
    {"name": "idio_vol_20d", "label": "20日特质波动率", "dimension": "波动率与筹码结构", "direction": -1},
    {"name": "downside_vol_ratio_20d", "label": "下行波动率占比", "dimension": "波动率与筹码结构", "direction": -1},
    {"name": "price_pct_60d", "label": "60日价格分位数", "dimension": "波动率与筹码结构", "direction": -1},
    {"name": "high_120d_prox", "label": "距120日新高距离", "dimension": "波动率与筹码结构", "direction": 1},
    # 4. 基本面质量与排雷
    {"name": "ep_ttm", "label": "EP (1/PE_TTM)", "dimension": "基本面质量与排雷", "direction": 1},
    {"name": "bp", "label": "BP (1/PB)", "dimension": "基本面质量与排雷", "direction": 1},
    {"name": "roe_ttm", "label": "ROE_TTM (PIT)", "dimension": "基本面质量与排雷", "direction": 1},
    {"name": "np_yoy_q", "label": "单季归母净利同比 (PIT)", "dimension": "基本面质量与排雷", "direction": 1},
]

ALL_FACTOR_NAMES: list[str] = [str(f["name"]) for f in FACTOR_DEFINITIONS]
FACTOR_META_MAP: dict[str, dict[str, str | int]] = {str(f["name"]): f for f in FACTOR_DEFINITIONS}

# V5-P10 42-Factor Institutional Alpha & Style Library (17 Clean V3 + 9 V4 + 11 V5 + 5 Raw Style)
V5_DROPPED_NOISY_FACTORS: frozenset[str] = frozenset({"main_net_inflow_ratio", "intraday_pos", "vol_ratio_5d"})

V5_EXTRA_FACTOR_DEFINITIONS: list[dict[str, str | int]] = [
    # V4 9 项正交量价/红利/质量因子
    {"name": "div_yield_12m", "label": "12个月真实股息率", "dimension": "基本面质量与排雷", "direction": 1},
    {"name": "neg_intra_20d", "label": "20日日内反转", "dimension": "量价与动量反转", "direction": 1},
    {"name": "neg_turn_20d", "label": "20日低换手偏好", "dimension": "流动性与资金流", "direction": 1},
    {"name": "neg_max_ret_20d", "label": "20日反博彩极值", "dimension": "波动率与筹码结构", "direction": 1},
    {"name": "high_250d_prox", "label": "距250日新高距离", "dimension": "波动率与筹码结构", "direction": 1},
    {"name": "ep_pos_only", "label": "正盈利收益率", "dimension": "基本面质量与排雷", "direction": 1},
    {"name": "neg_skew_20d", "label": "20日收益负偏度", "dimension": "波动率与筹码结构", "direction": 1},
    {"name": "sharpe_60d", "label": "60日波动率调整趋势", "dimension": "量价与动量反转", "direction": 1},
    {"name": "quality_value", "label": "质量价值红利复合", "dimension": "基本面质量与排雷", "direction": 1},
    # V5 11 项全新正交低波/微结构/熊市抗跌因子
    {"name": "neg_turn_std_20d", "label": "20日换手稳定度", "dimension": "流动性与资金流", "direction": 1},
    {"name": "neg_amp_20d", "label": "20日低真实振幅", "dimension": "波动率与筹码结构", "direction": 1},
    {"name": "neg_intra_vol_20d", "label": "20日低日内波动", "dimension": "波动率与筹码结构", "direction": 1},
    {"name": "neg_overnight_vol_20d", "label": "20日低隔夜波动", "dimension": "波动率与筹码结构", "direction": 1},
    {"name": "neg_vol_of_vol_60d", "label": "60日低波之波", "dimension": "波动率与筹码结构", "direction": 1},
    {"name": "neg_ret_volchg_corr_20d", "label": "20日量变收益负相关", "dimension": "量价与动量反转", "direction": 1},
    {"name": "rev_10d", "label": "10日中期反转", "dimension": "量价与动量反转", "direction": 1},
    {"name": "turn_adj_rev_20d", "label": "换手调整20日反转", "dimension": "量价与动量反转", "direction": 1},
    {"name": "up_minus_dn_vol_20d", "label": "20日缩量下跌筹码", "dimension": "流动性与资金流", "direction": 1},
    {"name": "close_vs_vwap_20d", "label": "20日收盘偏离均价", "dimension": "量价与动量反转", "direction": 1},
    {"name": "float_ratio", "label": "流通市值占比", "dimension": "波动率与筹码结构", "direction": 1},
    # V5 5 项非中性化风格交互坐标 (支持模型自动捕捉风格×Alpha非线性交互)
    {"name": "raw_z_div_yield", "label": "风格·高股息坐标", "dimension": "风格交互坐标", "direction": 1},
    {"name": "raw_z_neg_vol20", "label": "风格·低波动坐标", "dimension": "风格交互坐标", "direction": 1},
    {"name": "raw_z_bp", "label": "风格·低估值BP坐标", "dimension": "风格交互坐标", "direction": 1},
    {"name": "raw_z_high250", "label": "风格·年线动量坐标", "dimension": "风格交互坐标", "direction": 1},
    {"name": "raw_z_log_mcap", "label": "风格·对数市值坐标", "dimension": "风格交互坐标", "direction": -1},
]

V5_STYLE_FEATURE_NAMES: list[str] = [
    "raw_z_div_yield",
    "raw_z_neg_vol20",
    "raw_z_bp",
    "raw_z_high250",
    "raw_z_log_mcap",
]

V5_NEUTRALIZED_FACTOR_NAMES: list[str] = (
    [n for n in ALL_FACTOR_NAMES if n not in V5_DROPPED_NOISY_FACTORS]
    + [str(f["name"]) for f in V5_EXTRA_FACTOR_DEFINITIONS if not str(f["name"]).startswith("raw_z_")]
)
V5_FEATURE_NAMES: list[str] = V5_NEUTRALIZED_FACTOR_NAMES + V5_STYLE_FEATURE_NAMES
ALL_FACTOR_META_MAP: dict[str, dict[str, str | int]] = {
    **FACTOR_META_MAP,
    **{str(f["name"]): f for f in V5_EXTRA_FACTOR_DEFINITIONS},
    # Additional L3 rescue composite style pillars (for structured explainability & webhook display)
    "raw_z_qv": {"name": "raw_z_qv", "label": "L3·质量估值综合", "dimension": "风格交互坐标", "direction": 1},
    "raw_z_sharpe60": {"name": "raw_z_sharpe60", "label": "L3·60日夏普趋势", "dimension": "风格交互坐标", "direction": 1},
}


def get_factor_meta(name: str) -> dict[str, str | int]:
    return ALL_FACTOR_META_MAP.get(name, {"name": name, "label": name, "dimension": "扩展因子", "direction": 1})


def normalize_ts_code(raw_code: str) -> str:
    """Normalize stock code (e.g. '600519', 'sh.600519', 'SH600519', '600519.SH') -> '600519.SH'."""
    code = raw_code.strip().upper()
    if "." in code:
        parts = code.split(".")
        if parts[0] in {"SH", "SZ", "BJ"}:
            return f"{parts[1].zfill(6)}.{parts[0]}"
        if parts[1] in {"SH", "SZ", "BJ"}:
            return f"{parts[0].zfill(6)}.{parts[1]}"
    for prefix in ("SH", "SZ", "BJ"):
        if code.startswith(prefix) and len(code) == 8:
            return f"{code[2:]}.{prefix}"
    digits = "".join(ch for ch in code if ch.isdigit()).zfill(6)
    if digits.startswith("159"):
        return f"{digits}.SZ"
    if digits.startswith(("51", "56", "58")):
        return f"{digits}.SH"
    if digits.startswith(("6", "9")):
        if digits.startswith("92"):
            return f"{digits}.BJ"
        return f"{digits}.SH"
    if digits.startswith(("0", "2", "3")):
        return f"{digits}.SZ"
    if digits.startswith(("4", "8")):
        return f"{digits}.BJ"
    return f"{digits}.SH"


def is_etf_code(ts_code: str) -> bool:
    """Detect Shanghai (51/56/58xxxx.SH) or Shenzhen (159xxx.SZ) exchange-traded funds."""
    norm = normalize_ts_code(ts_code)
    symbol, exch = norm.split(".")
    if exch == "SH" and symbol.startswith(("51", "56", "58")):
        return True
    if exch == "SZ" and symbol.startswith("159"):
        return True
    return False


def is_money_etf(ts_code: str) -> bool:
    return normalize_ts_code(ts_code) in MONEY_MARKET_ETF_CODES


def is_cross_border_etf(ts_code: str) -> bool:
    norm = normalize_ts_code(ts_code)
    symbol, exch = norm.split(".")
    return (norm in CROSS_BORDER_ETF_CODES) or (exch == "SH" and symbol.startswith("513"))


def is_safe_haven_etf(ts_code: str) -> bool:
    return normalize_ts_code(ts_code) in SAFE_HAVEN_ETF_CODES


def is_t0_etf(ts_code: str) -> bool:
    """Money (511), bond (511), commodity/gold (518), and cross-border (513) ETFs settle T+0 on SSE/SZSE."""
    norm = normalize_ts_code(ts_code)
    if norm in CORE_ETF_META_MAP:
        return bool(CORE_ETF_META_MAP[norm]["is_t0"])
    if not is_etf_code(norm):
        return False
    symbol, exch = norm.split(".")
    return exch == "SH" and symbol.startswith(("511", "513", "518"))


def ts_code_to_symbol(ts_code: str) -> str:
    return normalize_ts_code(ts_code).split(".")[0]


def ts_code_to_baostock(ts_code: str) -> str:
    norm = normalize_ts_code(ts_code)
    symbol, exch = norm.split(".")
    return f"{exch.lower()}.{symbol}"


def ts_code_to_ak_prefix(ts_code: str) -> str:
    norm = normalize_ts_code(ts_code)
    symbol, exch = norm.split(".")
    return f"{exch.lower()}{symbol}"


def detect_board(ts_code: str) -> BoardType:
    norm = normalize_ts_code(ts_code)
    if is_etf_code(norm):
        return "ETF"
    symbol, exch = norm.split(".")
    if exch == "BJ" or symbol.startswith(("4", "8", "92")):
        return "BSE"
    if symbol.startswith(("688", "689")):
        return "STAR"
    if symbol.startswith(("300", "301")):
        return "CHINEXT"
    return "MAIN"


def get_price_limit_pct(ts_code: str, is_st: bool = False) -> float:
    """Return A-share daily price limit ratio according to board/ETF type & ST status."""
    norm = normalize_ts_code(ts_code)
    board = detect_board(norm)
    if board == "ETF":
        symbol = norm.split(".")[0]
        if symbol.startswith(("588", "589")) or norm in ETF_20PCT_CODES:
            return 0.20
        return 0.10
    if board == "BSE":
        return 0.30
    if board in ("CHINEXT", "STAR"):
        return 0.20
    return 0.05 if is_st else 0.10


def round_price(value: float, is_etf: bool = False) -> float:
    tick = Decimal("0.001") if is_etf else Decimal("0.01")
    return float(Decimal(str(value)).quantize(tick, rounding=ROUND_HALF_UP))


def calc_limit_prices(pre_close: float, ts_code: str, is_st: bool = False) -> tuple[float, float]:
    """Calculate exact exchange rounded limit-up and limit-down prices (0.001 tick for ETFs, 0.01 for stocks)."""
    if pre_close is None or pre_close <= 0:
        return (0.0, 0.0)
    etf = is_etf_code(ts_code)
    pct = Decimal(str(get_price_limit_pct(ts_code, is_st=is_st)))
    base = Decimal(str(round(float(pre_close), 4)))
    tick = Decimal("0.001") if etf else Decimal("0.01")
    up = (base * (Decimal(1) + pct)).quantize(tick, rounding=ROUND_HALF_UP)
    down = (base * (Decimal(1) - pct)).quantize(tick, rounding=ROUND_HALF_UP)
    return (float(up), float(down))
