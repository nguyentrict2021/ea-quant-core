<<<<<<< HEAD
"""ea-quant-core: Browser-safe & Colab-accelerated quant library."""
=======
"""ea-quant-core: Browser-safe & Colab-accelerated quant library (v2.2.0)."""
>>>>>>> ff60d41 (feat: add MQL5 standard indicator pack & bootstrap_stage1 (v2.2.0))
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
<<<<<<< HEAD
    calc_sma_atr,
    calc_wilder_atr,
    calc_daily_vwap,
    calc_rsi,
    calc_bbands,
)
from .risk import is_in_session, is_friday_cutoff, apply_sl_cap

CORE_VERSION = "2.1.0"
=======
    calc_hma,
    calc_macd,
    calc_adx,
    calc_psar,
    calc_ichimoku,
    calc_supertrend,
    calc_sma_atr,
    calc_wilder_atr,
    calc_bbands,
    calc_keltner,
    calc_donchian,
    calc_fractals,
    calc_rsi,
    calc_stochastic,
    calc_cci,
    calc_wpr,
    calc_momentum,
    calc_daily_vwap,
    calc_obv,
    calc_mfi,
)
from .risk import is_in_session, is_friday_cutoff, apply_sl_cap

CORE_VERSION = "2.2.0"
>>>>>>> ff60d41 (feat: add MQL5 standard indicator pack & bootstrap_stage1 (v2.2.0))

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
<<<<<<< HEAD
    "calc_sma_atr",
    "calc_wilder_atr",
    "calc_daily_vwap",
    "calc_rsi",
    "calc_bbands",
=======
    "calc_hma",
    "calc_macd",
    "calc_adx",
    "calc_psar",
    "calc_ichimoku",
    "calc_supertrend",
    "calc_sma_atr",
    "calc_wilder_atr",
    "calc_bbands",
    "calc_keltner",
    "calc_donchian",
    "calc_fractals",
    "calc_rsi",
    "calc_stochastic",
    "calc_cci",
    "calc_wpr",
    "calc_momentum",
    "calc_daily_vwap",
    "calc_obv",
    "calc_mfi",
>>>>>>> ff60d41 (feat: add MQL5 standard indicator pack & bootstrap_stage1 (v2.2.0))
    "is_in_session",
    "is_friday_cutoff",
    "apply_sl_cap",
]
