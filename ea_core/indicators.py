"""Shared NumPy/Numba indicators with 1:1 MT5 & TradingView parity (works on Colab & Browser Pyodide)."""
import math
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


# =====================================================================
# 1. TICK AGGREGATION & PRICE SOURCES
# =====================================================================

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


# =====================================================================
# 2. MOVING AVERAGES (SMA, EMA, WMA, SMMA, HMA)
# =====================================================================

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
def calc_hma(arr, period=14):
    """Hull Moving Average: WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    n = len(arr)
    out = np.full(n, np.nan)
    if period <= 1 or n < period:
        return out
    half_p = max(1, period // 2)
    sqrt_p = max(1, int(math.sqrt(period)))
    wma_half = calc_wma(arr, half_p)
    wma_full = calc_wma(arr, period)
    diff = np.full(n, np.nan)
    start = period - 1
    for i in range(start, n):
        diff[i] = 2.0 * wma_half[i] - wma_full[i]
    denom = sqrt_p * (sqrt_p + 1) * 0.5
    for i in range(start + sqrt_p - 1, n):
        s = 0.0
        for k in range(sqrt_p):
            s += diff[i - k] * (sqrt_p - k)
        out[i] = s / denom
    return out


# =====================================================================
# 3. TREND INDICATORS (MACD, ADX, PSAR, ICHIMOKU, SUPERTREND)
# =====================================================================

@jit_optional(cache=False)
def calc_macd(arr, fast=12, slow=26, signal=9, signal_ema=False):
    """
    MT5 iMACD() parity (signal_ema=False -> SMA signal) or TradingView ta.macd() (signal_ema=True -> EMA signal).
    Returns (macd_line, signal_line, histogram).
    """
    n = len(arr)
    macd = np.full(n, np.nan)
    sig = np.full(n, np.nan)
    hist = np.full(n, np.nan)
    if fast <= 0 or slow <= 0 or signal <= 0 or n < slow:
        return macd, sig, hist
    ef = calc_ema(arr, fast)
    es = calc_ema(arr, slow)
    start = slow - 1
    for i in range(start, n):
        macd[i] = ef[i] - es[i]
    sig_start = start + signal - 1
    if n <= sig_start:
        return macd, sig, hist
    s = 0.0
    for i in range(start, start + signal):
        s += macd[i]
    sig[sig_start] = s / signal
    if signal_ema:
        alpha = 2.0 / (signal + 1.0)
        for i in range(sig_start + 1, n):
            sig[i] = alpha * macd[i] + (1.0 - alpha) * sig[i - 1]
    else:
        for i in range(sig_start + 1, n):
            s += macd[i] - macd[i - signal]
            sig[i] = s / signal
    for i in range(sig_start, n):
        hist[i] = macd[i] - sig[i]
    return macd, sig, hist


@jit_optional(cache=False)
def calc_adx(high, low, close, period=14):
    """MT5 iADX() / Wilder ADX parity. Returns (adx, plus_di, minus_di)."""
    n = len(close)
    adx = np.full(n, np.nan)
    pdi = np.full(n, np.nan)
    mdi = np.full(n, np.nan)
    if period <= 0 or n < period * 2:
        return adx, pdi, mdi
    tr = np.zeros(n, np.float64)
    pdm = np.zeros(n, np.float64)
    mdm = np.zeros(n, np.float64)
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
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        if up > dn and up > 0.0:
            pdm[i] = up
        if dn > up and dn > 0.0:
            mdm[i] = dn
    sm_tr = 0.0
    sm_p = 0.0
    sm_m = 0.0
    for i in range(1, period + 1):
        sm_tr += tr[i]
        sm_p += pdm[i]
        sm_m += mdm[i]
    dx = np.full(n, np.nan)
    for i in range(period, n):
        if i > period:
            sm_tr = sm_tr - (sm_tr / period) + tr[i]
            sm_p = sm_p - (sm_p / period) + pdm[i]
            sm_m = sm_m - (sm_m / period) + mdm[i]
        if sm_tr > 0.0:
            pdi[i] = 100.0 * sm_p / sm_tr
            mdi[i] = 100.0 * sm_m / sm_tr
        else:
            pdi[i] = 0.0
            mdi[i] = 0.0
        denom = pdi[i] + mdi[i]
        dx[i] = 100.0 * abs(pdi[i] - mdi[i]) / denom if denom > 0.0 else 0.0
    s_dx = 0.0
    for i in range(period, 2 * period):
        s_dx += dx[i]
    adx[2 * period - 1] = s_dx / period
    for i in range(2 * period, n):
        adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period
    return adx, pdi, mdi


@jit_optional(cache=False)
def calc_psar(high, low, step=0.02, max_step=0.2):
    """MT5 iSAR() Parabolic SAR parity."""
    n = len(high)
    sar = np.full(n, np.nan)
    if n < 2:
        return sar
    bull = True
    af = step
    ep = high[0]
    sar[0] = low[0]
    for i in range(1, n):
        prev_sar = sar[i - 1]
        cur = prev_sar + af * (ep - prev_sar)
        if bull:
            if low[i - 1] < cur:
                cur = low[i - 1]
            if i >= 2 and low[i - 2] < cur:
                cur = low[i - 2]
            if low[i] < cur:
                bull = False
                cur = ep
                ep = low[i]
                af = step
            else:
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + step, max_step)
        else:
            if high[i - 1] > cur:
                cur = high[i - 1]
            if i >= 2 and high[i - 2] > cur:
                cur = high[i - 2]
            if high[i] > cur:
                bull = True
                cur = ep
                ep = high[i]
                af = step
            else:
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + step, max_step)
        sar[i] = cur
    return sar


@jit_optional(cache=False)
def calc_ichimoku(high, low, close, tenkan=9, kijun=26, senkou_b=52):
    """
    MT5 iIchimoku() parity (unshifted current-bar span values to prevent look-ahead).
    Returns (tenkan_sen, kijun_sen, senkou_span_a, senkou_span_b, chikou_span).
    """
    n = len(close)
    t_sen = np.full(n, np.nan)
    k_sen = np.full(n, np.nan)
    span_a = np.full(n, np.nan)
    span_b = np.full(n, np.nan)
    chikou = np.full(n, np.nan)
    for i in range(n):
        if i >= tenkan - 1:
            hh = high[i]
            ll = low[i]
            for k in range(1, tenkan):
                if high[i - k] > hh:
                    hh = high[i - k]
                if low[i - k] < ll:
                    ll = low[i - k]
            t_sen[i] = 0.5 * (hh + ll)
        if i >= kijun - 1:
            hh = high[i]
            ll = low[i]
            for k in range(1, kijun):
                if high[i - k] > hh:
                    hh = high[i - k]
                if low[i - k] < ll:
                    ll = low[i - k]
            k_sen[i] = 0.5 * (hh + ll)
            if not np.isnan(t_sen[i]):
                span_a[i] = 0.5 * (t_sen[i] + k_sen[i])
        if i >= senkou_b - 1:
            hh = high[i]
            ll = low[i]
            for k in range(1, senkou_b):
                if high[i - k] > hh:
                    hh = high[i - k]
                if low[i - k] < ll:
                    ll = low[i - k]
            span_b[i] = 0.5 * (hh + ll)
        if i + kijun < n:
            chikou[i] = close[i + kijun]
    return t_sen, k_sen, span_a, span_b, chikou


@jit_optional(cache=False)
def calc_supertrend(high, low, close, period=10, mult=3.0, use_wilder=True):
    """
    Supertrend indicator. Returns (supertrend_line, direction) where direction is +1 (up) or -1 (down).
    """
    n = len(close)
    atr = calc_wilder_atr(high, low, close, period) if use_wilder else calc_sma_atr(high, low, close, period)
    st = np.full(n, np.nan)
    direction = np.zeros(n, np.int64)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    start = period - 1
    if n <= start:
        return st, direction
    hl2 = 0.5 * (high[start] + low[start])
    upper[start] = hl2 + mult * atr[start]
    lower[start] = hl2 - mult * atr[start]
    direction[start] = 1
    st[start] = lower[start]
    for i in range(start + 1, n):
        hl2 = 0.5 * (high[i] + low[i])
        b_up = hl2 + mult * atr[i]
        b_lo = hl2 - mult * atr[i]
        upper[i] = b_up if (b_up < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = b_lo if (b_lo > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]
        prev_dir = direction[i - 1]
        if prev_dir == 1:
            if close[i] < lower[i]:
                direction[i] = -1
                st[i] = upper[i]
            else:
                direction[i] = 1
                st[i] = lower[i]
        else:
            if close[i] > upper[i]:
                direction[i] = 1
                st[i] = lower[i]
            else:
                direction[i] = -1
                st[i] = upper[i]
    return st, direction


# =====================================================================
# 4. VOLATILITY, CHANNELS & SWING (TR, ATR, BBANDS, KELTNER, DONCHIAN, FRACTALS)
# =====================================================================

@jit_optional(cache=False)
def calc_true_range(high, low, close):
    """True Range (TR) per bar: max(H-L, |H-C_prev|, |L-C_prev|)."""
    n = len(close)
    tr = np.empty(n, np.float64)
    if n == 0:
        return tr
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
    return tr


@jit_optional(cache=False)
def calc_sma_atr(high, low, close, period):
    """MT5 iATR() parity (SMA of True Range)."""
    return calc_sma(calc_true_range(high, low, close), period)


@jit_optional(cache=False)
def calc_wilder_atr(high, low, close, period):
    """TradingView ta.atr() parity (Wilder RMA / SMMA of True Range)."""
    return calc_smma(calc_true_range(high, low, close), period)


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


@jit_optional(cache=False)
def calc_keltner(high, low, close, ema_period=20, atr_period=10, mult=2.0, use_wilder=True):
    """Keltner Channels: EMA(close) +/- mult * ATR. Returns (mid, upper, lower)."""
    mid = calc_ema(close, ema_period)
    atr = calc_wilder_atr(high, low, close, atr_period) if use_wilder else calc_sma_atr(high, low, close, atr_period)
    n = len(close)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    for i in range(n):
        if not np.isnan(mid[i]) and not np.isnan(atr[i]):
            upper[i] = mid[i] + mult * atr[i]
            lower[i] = mid[i] - mult * atr[i]
    return mid, upper, lower


@jit_optional(cache=False)
def calc_donchian(high, low, period=20):
    """Donchian Channels: highest high / lowest low over period. Returns (mid, upper, lower)."""
    n = len(high)
    mid = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    if period <= 0 or n < period:
        return mid, upper, lower
    for i in range(period - 1, n):
        hh = high[i]
        ll = low[i]
        for k in range(1, period):
            if high[i - k] > hh:
                hh = high[i - k]
            if low[i - k] < ll:
                ll = low[i - k]
        upper[i] = hh
        lower[i] = ll
        mid[i] = 0.5 * (hh + ll)
    return mid, upper, lower


@jit_optional(cache=False)
def calc_fractals(high, low, left=2, right=2):
    """
    MT5 iFractals() parity (default left=2, right=2).
    Returns (up_fractal, down_fractal) with price at fractal bar i (note: confirmed at bar i + right).
    """
    n = len(high)
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    if n < left + right + 1:
        return up, dn
    for i in range(left, n - right):
        is_up = True
        is_dn = True
        h_val = high[i]
        l_val = low[i]
        for k in range(1, left + 1):
            if high[i - k] >= h_val:
                is_up = False
            if low[i - k] <= l_val:
                is_dn = False
        for k in range(1, right + 1):
            if high[i + k] > h_val:
                is_up = False
            if low[i + k] < l_val:
                is_dn = False
        if is_up:
            up[i] = h_val
        if is_dn:
            dn[i] = l_val
    return up, dn


# =====================================================================
# 5. MOMENTUM & OSCILLATORS (RSI, STOCHASTIC, CCI, WPR, MOMENTUM)
# =====================================================================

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
def calc_stochastic(high, low, close, k_period=5, d_period=3, slowing=3):
    """MT5 iStochastic(..., MODE_SMA, STO_LOWHIGH) parity. Returns (k_line, d_line)."""
    n = len(close)
    k_line = np.full(n, np.nan)
    d_line = np.full(n, np.nan)
    if k_period <= 0 or d_period <= 0 or slowing <= 0 or n < k_period + slowing - 1:
        return k_line, d_line
    num = np.full(n, np.nan)
    den = np.full(n, np.nan)
    for i in range(k_period - 1, n):
        hh = high[i]
        ll = low[i]
        for j in range(1, k_period):
            if high[i - j] > hh:
                hh = high[i - j]
            if low[i - j] < ll:
                ll = low[i - j]
        num[i] = close[i] - ll
        den[i] = hh - ll
    k_start = k_period - 1 + slowing - 1
    for i in range(k_start, n):
        sn = 0.0
        sd = 0.0
        for j in range(slowing):
            sn += num[i - j]
            sd += den[i - j]
        k_line[i] = 100.0 * sn / sd if sd > 0.0 else 50.0
    d_start = k_start + d_period - 1
    for i in range(d_start, n):
        s = 0.0
        for j in range(d_period):
            s += k_line[i - j]
        d_line[i] = s / d_period
    return k_line, d_line


@jit_optional(cache=False)
def calc_cci(high, low, close, period=14):
    """MT5 iCCI() parity using typical price (H+L+C)/3 and 0.015 Lambert constant."""
    n = len(close)
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    tp = (high + low + close) / 3.0
    sma_tp = calc_sma(tp, period)
    for i in range(period - 1, n):
        m = sma_tp[i]
        md = 0.0
        for k in range(period):
            md += abs(tp[i - k] - m)
        md /= period
        out[i] = (tp[i] - m) / (0.015 * md) if md > 0.0 else 0.0
    return out


@jit_optional(cache=False)
def calc_wpr(high, low, close, period=14):
    """MT5 iWPR() Williams' Percent Range (-100 to 0)."""
    n = len(close)
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    for i in range(period - 1, n):
        hh = high[i]
        ll = low[i]
        for k in range(1, period):
            if high[i - k] > hh:
                hh = high[i - k]
            if low[i - k] < ll:
                ll = low[i - k]
        rng = hh - ll
        out[i] = -100.0 * (hh - close[i]) / rng if rng > 0.0 else -50.0
    return out


@jit_optional(cache=False)
def calc_momentum(arr, period=14):
    """MT5 iMomentum() parity: 100.0 * arr[i] / arr[i - period]."""
    n = len(arr)
    out = np.full(n, np.nan)
    if period <= 0 or n <= period:
        return out
    for i in range(period, n):
        prev = arr[i - period]
        out[i] = 100.0 * arr[i] / prev if prev != 0.0 else 100.0
    return out


@jit_optional(cache=False)
def calc_rci(close, period=10):
    """
    Rank Correlation Index (Spearman rank vs time) in [-100, +100].
    Uses average rank on ties, zero heap allocations, 100% Numba @njit & Pyodide safe.
    """
    n = len(close)
    out = np.full(n, np.nan)
    if period < 3 or n < period:
        return out
    denom = float(period * (period * period - 1))
    for i in range(period - 1, n):
        start = i - period + 1
        d2 = 0.0
        for a in range(period):
            val_a = close[start + a]
            greater = 0
            equal = 0
            for b in range(period):
                val_b = close[start + b]
                if val_b > val_a:
                    greater += 1
                elif val_b == val_a:
                    equal += 1
            price_rank = (greater + 1.0) + (equal - 1.0) * 0.5
            time_rank = float(period - a)
            diff = time_rank - price_rank
            d2 += diff * diff
        out[i] = (1.0 - (6.0 * d2) / denom) * 100.0
    return out


# =====================================================================
# 6. VOLUME INDICATORS (VWAP, OBV, MFI)
# =====================================================================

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
def calc_obv(close, vol):
    """MT5 iOBV() On-Balance Volume parity."""
    n = len(close)
    out = np.zeros(n, np.float64)
    if n == 0:
        return out
    out[0] = float(vol[0])
    for i in range(1, n):
        if close[i] > close[i - 1]:
            out[i] = out[i - 1] + float(vol[i])
        elif close[i] < close[i - 1]:
            out[i] = out[i - 1] - float(vol[i])
        else:
            out[i] = out[i - 1]
    return out


@jit_optional(cache=False)
def calc_mfi(high, low, close, vol, period=14):
    """MT5 iMFI() Money Flow Index parity."""
    n = len(close)
    out = np.full(n, np.nan)
    if period <= 0 or n <= period:
        return out
    tp = (high + low + close) / 3.0
    pos_mf = np.zeros(n, np.float64)
    neg_mf = np.zeros(n, np.float64)
    for i in range(1, n):
        mf = tp[i] * float(vol[i])
        if tp[i] > tp[i - 1]:
            pos_mf[i] = mf
        elif tp[i] < tp[i - 1]:
            neg_mf[i] = mf
    for i in range(period, n):
        sp = 0.0
        sn = 0.0
        for k in range(period):
            sp += pos_mf[i - k]
            sn += neg_mf[i - k]
        if sn == 0.0:
            out[i] = 100.0
        else:
            out[i] = 100.0 - (100.0 / (1.0 + sp / sn))
    return out


@jit_optional(cache=False)
def calc_intraday_vwap(bar_open_ms: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, vols: np.ndarray):
    n = len(closes)
    vwap = np.full(n, np.nan, dtype=np.float64)
    cum_pv = 0.0
    cum_v = 0.0
    prev_day = np.int64(-1)
    for i in range(n):
        day = bar_open_ms[i] // 86_400_000
        if day != prev_day:
            cum_pv = 0.0
            cum_v = 0.0
            prev_day = day
        tp = (highs[i] + lows[i] + closes[i]) / 3.0
        v = vols[i] if vols[i] > 0.0 else 1.0
        cum_pv += tp * v
        cum_v += v
        vwap[i] = cum_pv / cum_v if cum_v > 0.0 else closes[i]
    return vwap


@jit_optional(cache=False)
def calc_pcr_proxy_pv(opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, lookback: int = 14):
    n = len(closes)
    pcr = np.full(n, 1.0, dtype=np.float64)
    up_w = np.empty(n, dtype=np.float64)
    dn_w = np.empty(n, dtype=np.float64)
    for i in range(n):
        rng = max(1e-9, highs[i] - lows[i])
        up_w[i] = max(0.0, closes[i] - lows[i]) / rng
        dn_w[i] = max(0.0, highs[i] - closes[i]) / rng
    for i in range(n):
        s = max(0, i - lookback + 1)
        su = 0.0
        sd = 0.0
        for j in range(s, i + 1):
            su += up_w[j]
            sd += dn_w[j]
        pcr[i] = sd / max(1e-6, su)
    return pcr

# =====================================================================
# 7. SQUEEZE & CANDLE WICK HELPERS (BB-KC Squeeze / Breakout)
# =====================================================================

@jit_optional(cache=False)
def calc_squeeze_flag(bb_up, bb_lo, kc_up, kc_lo, lookback=5):
    """
    Trả về (is_squeeze, had_recent_squeeze):
    - is_squeeze[i]: True nếu tại nến i, cả 2 biên BB nằm lọt trong Keltner.
    - had_recent_squeeze[i]: True nếu trong 1..lookback nến LIỀN TRƯỚC (i-lookback .. i-1) có nén.
    """
    n = len(bb_up)
    is_sq = np.zeros(n, np.bool_)
    had_sq = np.zeros(n, np.bool_)
    for i in range(n):
        if (
            not np.isnan(bb_up[i])
            and not np.isnan(bb_lo[i])
            and not np.isnan(kc_up[i])
            and not np.isnan(kc_lo[i])
        ):
            is_sq[i] = (bb_up[i] < kc_up[i]) and (bb_lo[i] > kc_lo[i])
    for i in range(1, n):
        start = i - lookback
        if start < 0:
            start = 0
        for j in range(start, i):
            if is_sq[j]:
                had_sq[i] = True
                break
    return is_sq, had_sq


@jit_optional(cache=False)
def calc_wick_ratio(opens, highs, lows, closes):
    """
    Trả về (upper_wick_ratio, lower_wick_ratio) = độ dài râu / thân nến.
    Dùng để lọc bẫy thanh khoản (ví dụ: bỏ qua nếu râu > 0.50 * thân nến).
    """
    n = len(closes)
    up_r = np.zeros(n, np.float64)
    lo_r = np.zeros(n, np.float64)
    for i in range(n):
        body = abs(closes[i] - opens[i])
        if body < 1e-9:
            body = 1e-9
        hi_body = closes[i] if closes[i] > opens[i] else opens[i]
        lo_body = closes[i] if closes[i] < opens[i] else opens[i]
        up_r[i] = (highs[i] - hi_body) / body
        lo_r[i] = (lo_body - lows[i]) / body
    return up_r, lo_r
