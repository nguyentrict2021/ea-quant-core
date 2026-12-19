"""Shared NumPy/Numba indicators with 1:1 MT5 & TradingView parity (works on Colab & Browser Pyodide)."""
import numpy as np
from .compat import jit_optional

STANDARD_TIMEFRAMES = {
    "M1":  1 * 60_000,
    "M5":  5 * 60_000,
    "M15": 15 * 60_000,
    "M30": 30 * 60_000,
    "H1":  60 * 60_000,
    "H4":  240 * 60_000,
}

TV_SOURCES = ["close", "open", "high", "low", "hl2", "hlc3", "ohlc4", "hlcc4"]


@jit_optional(cache=False)
def aggregate_ticks_to_bars_ohlcv(times_ms, bids, tf_ms):
    n = len(times_ms)
    n_bars = 1
    prev_id = times_ms[0] // tf_ms
    for i in range(1, n):
        cid = times_ms[i] // tf_ms
        if cid != prev_id:
            n_bars += 1
            prev_id = cid
    bar_t = np.empty(n_bars, np.int64)
    bar_o = np.empty(n_bars, np.float64)
    bar_h = np.empty(n_bars, np.float64)
    bar_l = np.empty(n_bars, np.float64)
    bar_c = np.empty(n_bars, np.float64)
    bar_v = np.empty(n_bars, np.int64)
    b = 0
    prev_id = times_ms[0] // tf_ms
    bar_t[0] = prev_id * tf_ms
    bar_o[0] = bar_h[0] = bar_l[0] = bar_c[0] = bids[0]
    bar_v[0] = 1
    for i in range(1, n):
        cid = times_ms[i] // tf_ms
        px = bids[i]
        if cid != prev_id:
            b += 1
            prev_id = cid
            bar_t[b] = cid * tf_ms
            bar_o[b] = bar_h[b] = bar_l[b] = bar_c[b] = px
            bar_v[b] = 1
        else:
            if px > bar_h[b]:
                bar_h[b] = px
            if px < bar_l[b]:
                bar_l[b] = px
            bar_c[b] = px
            bar_v[b] += 1
    return bar_t, bar_o, bar_h, bar_l, bar_c, bar_v


@jit_optional(cache=False)
def aggregate_ticks_to_bars(times_ms, bids, tf_ms):
    bt, bo, bh, bl, bc, _ = aggregate_ticks_to_bars_ohlcv(times_ms, bids, tf_ms)
    return bt, bo, bh, bl, bc


@jit_optional(cache=False)
def calc_tv_source(o, h, l, c, src_id):
    """0=close, 1=open, 2=high, 3=low, 4=hl2, 5=hlc3, 6=ohlc4, 7=hlcc4."""
    if src_id == 0:
        return c.copy()
    if src_id == 1:
        return o.copy()
    if src_id == 2:
        return h.copy()
    if src_id == 3:
        return l.copy()
    if src_id == 4:
        return (h + l) * 0.5
    if src_id == 5:
        return (h + l + c) / 3.0
    if src_id == 6:
        return (o + h + l + c) * 0.25
    return (h + l + 2.0 * c) * 0.25


@jit_optional(cache=False)
def calc_sma(arr, period):
    """MT5 iMA(..., MODE_SMA) parity."""
    n = len(arr)
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    s = 0.0
    for i in range(period):
        s += arr[i]
    out[period - 1] = s / period
    for i in range(period, n):
        s += arr[i] - arr[i - period]
        out[i] = s / period
    return out


@jit_optional(cache=False)
def calc_ema(arr, period):
    """MT5 iMA(..., MODE_EMA) parity."""
    n = len(arr)
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    s = 0.0
    for i in range(period):
        s += arr[i]
    out[period - 1] = s / period
    alpha = 2.0 / (period + 1.0)
    for i in range(period, n):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


@jit_optional(cache=False)
def calc_wma(arr, period):
    """MT5 iMA(..., MODE_LWMA) / TradingView ta.wma() parity."""
    n = len(arr)
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    denom = period * (period + 1) * 0.5
    for i in range(period - 1, n):
        s = 0.0
        for k in range(period):
            s += arr[i - k] * (period - k)
        out[i] = s / denom
    return out


@jit_optional(cache=False)
def calc_smma(arr, period):
    """MT5 iMA(..., MODE_SMMA) / TradingView ta.rma() parity."""
    n = len(arr)
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    s = 0.0
    for i in range(period):
        s += arr[i]
    out[period - 1] = s / period
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + arr[i]) / period
    return out


@jit_optional(cache=False)
def calc_sma_atr(high, low, close, period):
    """MT5 iATR() parity (SMA of True Range)."""
    n = len(close)
    tr = np.empty(n, np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        m = hl
        if hc > m:
            m = hc
        if lc > m:
            m = lc
        tr[i] = m
    return calc_sma(tr, period)


@jit_optional(cache=False)
def calc_wilder_atr(high, low, close, period):
    """TradingView ta.atr() parity (Wilder RMA / SMMA of True Range)."""
    n = len(close)
    tr = np.empty(n, np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        m = hl
        if hc > m:
            m = hc
        if lc > m:
            m = lc
        tr[i] = m
    return calc_smma(tr, period)


@jit_optional(cache=False)
def calc_daily_vwap(bar_t, high, low, close, vol):
    """Daily session-reset VWAP using typical price (H+L+C)/3 and tick volume."""
    n = len(close)
    out = np.empty(n, np.float64)
    prev_day = -1
    cum_pv = 0.0
    cum_v = 0.0
    for i in range(n):
        d = bar_t[i] // 86_400_000
        if d != prev_day:
            prev_day = d
            cum_pv = 0.0
            cum_v = 0.0
        tp = (high[i] + low[i] + close[i]) / 3.0
        v = float(vol[i]) if vol[i] > 0 else 1.0
        cum_pv += tp * v
        cum_v += v
        out[i] = cum_pv / cum_v
    return out


@jit_optional(cache=False)
def calc_rsi(close, period=14):
    """MT5 iRSI() / TradingView ta.rsi() parity (Wilder smoothing)."""
    n = len(close)
    out = np.full(n, np.nan)
    if period <= 0 or n <= period:
        return out
    gains = np.zeros(n, np.float64)
    losses = np.zeros(n, np.float64)
    for i in range(1, n):
        diff = close[i] - close[i - 1]
        if diff > 0.0:
            gains[i] = diff
        elif diff < 0.0:
            losses[i] = -diff
    avg_g = 0.0
    avg_l = 0.0
    for i in range(1, period + 1):
        avg_g += gains[i]
        avg_l += losses[i]
    avg_g /= period
    avg_l /= period
    out[period] = 100.0 if avg_l == 0.0 else (100.0 - 100.0 / (1.0 + avg_g / avg_l))
    for i in range(period + 1, n):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        out[i] = 100.0 if avg_l == 0.0 else (100.0 - 100.0 / (1.0 + avg_g / avg_l))
    return out


@jit_optional(cache=False)
def calc_bbands(close, period=20, mult=2.0):
    """MT5 iBands() parity (SMA middle + population std dev upper/lower)."""
    n = len(close)
    mid = calc_sma(close, period)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    if period <= 0 or n < period:
        return mid, upper, lower
    for i in range(period - 1, n):
        m = mid[i]
        s2 = 0.0
        for k in range(period):
            d = close[i - k] - m
            s2 += d * d
        std = (s2 / period) ** 0.5
        upper[i] = m + mult * std
        lower[i] = m - mult * std
    return mid, upper, lower
