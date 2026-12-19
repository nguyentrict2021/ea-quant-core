"""ea-quant-core: Browser-safe & Colab-accelerated quant library."""
from .compat import jit_optional, USE_JIT
from .indicators import (
    STANDARD_TIMEFRAMES,
    TV_SOURCES,
    aggregate_ticks_to_bars,
    aggregate_ticks_to_bars_ohlcv,
    calc_tv_source,
    calc_sma,
    calc_ema,
    calc_wma,
    calc_smma,
    calc_sma_atr,
    calc_wilder_atr,
    calc_daily_vwap,
    calc_rsi,
    calc_bbands,
)
from .risk import is_in_session, is_friday_cutoff, apply_sl_cap

CORE_VERSION = "2.1.0"

__all__ = [
    "CORE_VERSION",
    "USE_JIT",
    "jit_optional",
    "STANDARD_TIMEFRAMES",
    "TV_SOURCES",
    "aggregate_ticks_to_bars",
    "aggregate_ticks_to_bars_ohlcv",
    "calc_tv_source",
    "calc_sma",
    "calc_ema",
    "calc_wma",
    "calc_smma",
    "calc_sma_atr",
    "calc_wilder_atr",
    "calc_daily_vwap",
    "calc_rsi",
    "calc_bbands",
    "is_in_session",
    "is_friday_cutoff",
    "apply_sl_cap",
]
