"""Parity & sanity unit tests (runs in GitHub Actions before publishing .whl)."""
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
    calc_sma_atr,
    calc_wilder_atr,
    calc_daily_vwap,
    calc_rsi,
    calc_bbands,
    is_in_session,
    is_friday_cutoff,
    apply_sl_cap,
)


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


def test_tick_agg_and_risk_guards():
    t = np.array([0, 100_000, 300_000, 350_000], dtype=np.int64)
    b = np.array([2000.0, 2005.0, 2002.0, 1998.0], dtype=np.float64)
    bt, bo, bh, bl, bc, bv = aggregate_ticks_to_bars_ohlcv(t, b, 300_000)
    assert len(bt) == 2 and bh[0] == 2005.0 and bl[1] == 1998.0 and bv[0] == 2

    # 01:05 = 65 min -> True; 01:00 = 60 min -> False
    assert is_in_session(65 * 60_000) is True
    assert is_in_session(60 * 60_000) is False

    # CLAMP_SL_ONLY ($20 at 0.01 lot -> cap_dist=20.0)
    ok, sl_d, tp_d = apply_sl_cap(35.0, 3, 20.0, 1.0)
    assert ok is True and sl_d == 20.0 and tp_d == 35.0
