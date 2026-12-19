<<<<<<< HEAD
"""Parity & sanity unit tests (runs in GitHub Actions before publishing .whl)."""
=======
"""Parity & sanity unit tests for all MQL5/TV indicators (runs in GitHub Actions before publishing .whl)."""
>>>>>>> ff60d41 (feat: add MQL5 standard indicator pack & bootstrap_stage1 (v2.2.0))
import os
os.environ["EA_DISABLE_JIT"] = "1"

import numpy as np
from ea_core import (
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
>>>>>>> ff60d41 (feat: add MQL5 standard indicator pack & bootstrap_stage1 (v2.2.0))
    is_in_session,
    is_friday_cutoff,
    apply_sl_cap,
)


<<<<<<< HEAD
def test_moving_averages():
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    sma = calc_sma(arr, 3)
    assert np.isnan(sma[1]) and np.isclose(sma[2], 2.0) and np.isclose(sma[5], 5.0)

    ema = calc_ema(arr, 3)
    assert np.isclose(ema[2], 2.0) and np.isclose(ema[3], 3.0)

    wma = calc_wma(arr, 3)
    # (3*3 + 2*2 + 1*1)/6 = 14/6
    assert np.isclose(wma[2], 14.0 / 6.0)

    smma = calc_smma(arr, 3)
    assert np.isclose(smma[2], 2.0) and np.isclose(smma[3], (2.0 * 2 + 4.0) / 3.0)


def test_atr_and_vwap():
    bar_t = np.array([0, 900_000, 1_800_000, 86_400_000], dtype=np.int64)
    h = np.array([10.0, 12.0, 11.0, 15.0], dtype=np.float64)
    l = np.array([8.0, 9.0, 9.0, 12.0], dtype=np.float64)
    c = np.array([9.0, 11.0, 10.0, 14.0], dtype=np.float64)
    v = np.array([10, 20, 10, 5], dtype=np.int64)

    atr_mt5 = calc_sma_atr(h, l, c, 2)
    atr_tv = calc_wilder_atr(h, l, c, 2)
    assert np.isclose(atr_mt5[1], 2.5) and np.isclose(atr_tv[1], 2.5)

    vw = calc_daily_vwap(bar_t, h, l, c, v)
    # Day 2 resets VWAP to typical price of bar 3: (15+12+14)/3
    assert np.isclose(vw[3], (15.0 + 12.0 + 14.0) / 3.0)


def test_rsi_bbands_and_tv_sources():
    o = np.linspace(100.0, 130.0, 40)
    h = o + 2.0
    l = o - 2.0
    c = o + 1.0
    rsi = calc_rsi(c, 14)
    assert np.isclose(rsi[-1], 100.0)
    mid, up, lo = calc_bbands(c, 20, 2.0)
    assert up[-1] > mid[-1] > lo[-1]
    assert np.allclose(calc_tv_source(o, h, l, c, 4), (h + l) * 0.5)
=======
def _sample_ohlcv(n=120):
    rng = np.random.default_rng(42)
    base = 2000.0 + np.cumsum(rng.normal(0.15, 2.0, size=n))
    o = base
    c = base + rng.normal(0.0, 1.0, size=n)
    h = np.maximum(o, c) + rng.uniform(0.5, 3.0, size=n)
    l = np.minimum(o, c) - rng.uniform(0.5, 3.0, size=n)
    v = rng.integers(50, 500, size=n).astype(np.int64)
    t = np.arange(n, dtype=np.int64) * 900_000
    return t, o, h, l, c, v


def test_moving_averages():
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=np.float64)
    sma = calc_sma(arr, 3)
    assert np.isnan(sma[1]) and np.isclose(sma[2], 2.0) and np.isclose(sma[5], 5.0)
    ema = calc_ema(arr, 3)
    assert np.isclose(ema[2], 2.0) and np.isclose(ema[3], 3.0)
    wma = calc_wma(arr, 3)
    assert np.isclose(wma[2], 14.0 / 6.0)
    smma = calc_smma(arr, 3)
    assert np.isclose(smma[2], 2.0) and np.isclose(smma[3], (2.0 * 2 + 4.0) / 3.0)
    hma = calc_hma(arr, 4)
    assert not np.isnan(hma[-1]) and np.isclose(hma[-1], 10.0)


def test_trend_indicators():
    _, o, h, l, c, _ = _sample_ohlcv(120)
    macd, sig, hist = calc_macd(c, 12, 26, 9, signal_ema=False)
    assert not np.isnan(hist[-1]) and np.isclose(hist[-1], macd[-1] - sig[-1])

    adx, pdi, mdi = calc_adx(h, l, c, 14)
    assert 0.0 <= adx[-1] <= 100.0 and 0.0 <= pdi[-1] <= 100.0 and 0.0 <= mdi[-1] <= 100.0

    sar = calc_psar(h, l, 0.02, 0.2)
    assert not np.isnan(sar[-1])

    t_sen, k_sen, span_a, span_b, chikou = calc_ichimoku(h, l, c)
    assert not np.isnan(t_sen[-1]) and not np.isnan(k_sen[-1]) and not np.isnan(span_a[-1]) and not np.isnan(span_b[-1])

    st, direction = calc_supertrend(h, l, c, 10, 3.0)
    assert not np.isnan(st[-1]) and direction[-1] in (-1, 1)


def test_volatility_channels_and_fractals():
    _, o, h, l, c, _ = _sample_ohlcv(100)
    atr_mt5 = calc_sma_atr(h, l, c, 14)
    atr_tv = calc_wilder_atr(h, l, c, 14)
    assert atr_mt5[-1] > 0.0 and atr_tv[-1] > 0.0

    mid, up, lo = calc_bbands(c, 20, 2.0)
    assert up[-1] > mid[-1] > lo[-1]

    k_mid, k_up, k_lo = calc_keltner(h, l, c, 20, 10, 2.0)
    assert k_up[-1] > k_mid[-1] > k_lo[-1]

    d_mid, d_up, d_lo = calc_donchian(h, l, 20)
    assert d_up[-1] >= d_mid[-1] >= d_lo[-1]

    # Clear fractal peak at index 2
    fh = np.array([10.0, 11.0, 15.0, 12.0, 11.0])
    fl = np.array([9.0, 8.0, 5.0, 7.0, 8.0])
    f_up, f_dn = calc_fractals(fh, fl, 2, 2)
    assert np.isclose(f_up[2], 15.0) and np.isclose(f_dn[2], 5.0)


def test_oscillators_and_volume():
    t, o, h, l, c, v = _sample_ohlcv(100)
    rsi = calc_rsi(c, 14)
    assert 0.0 <= rsi[-1] <= 100.0

    k_l, d_l = calc_stochastic(h, l, c, 5, 3, 3)
    assert 0.0 <= k_l[-1] <= 100.0 and 0.0 <= d_l[-1] <= 100.0

    cci = calc_cci(h, l, c, 14)
    assert not np.isnan(cci[-1])

    wpr = calc_wpr(h, l, c, 14)
    assert -100.0 <= wpr[-1] <= 0.0

    mom = calc_momentum(c, 14)
    assert mom[-1] > 0.0

    vw = calc_daily_vwap(t, h, l, c, v)
    assert not np.isnan(vw[-1])

    obv = calc_obv(c, v)
    assert not np.isnan(obv[-1])

    mfi = calc_mfi(h, l, c, v, 14)
    assert 0.0 <= mfi[-1] <= 100.0
>>>>>>> ff60d41 (feat: add MQL5 standard indicator pack & bootstrap_stage1 (v2.2.0))


def test_tick_agg_and_risk_guards():
    t = np.array([0, 100_000, 300_000, 350_000], dtype=np.int64)
    b = np.array([2000.0, 2005.0, 2002.0, 1998.0], dtype=np.float64)
    bt, bo, bh, bl, bc, bv = aggregate_ticks_to_bars_ohlcv(t, b, 300_000)
    assert len(bt) == 2 and bh[0] == 2005.0 and bl[1] == 1998.0 and bv[0] == 2
<<<<<<< HEAD

    # 01:05 = 65 min -> True; 01:00 = 60 min -> False
    assert is_in_session(65 * 60_000) is True
    assert is_in_session(60 * 60_000) is False

    # CLAMP_SL_ONLY ($20 at 0.01 lot -> cap_dist=20.0)
=======
    assert is_in_session(65 * 60_000) is True
    assert is_in_session(60 * 60_000) is False
>>>>>>> ff60d41 (feat: add MQL5 standard indicator pack & bootstrap_stage1 (v2.2.0))
    ok, sl_d, tp_d = apply_sl_cap(35.0, 3, 20.0, 1.0)
    assert ok is True and sl_d == 20.0 and tp_d == 35.0
