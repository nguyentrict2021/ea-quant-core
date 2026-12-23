# ea_core/exec_numba.py (trên GitHub)
import numpy as np
from numba import njit
from ea_core import apply_sl_cap, is_in_session

@njit(cache=False)
def compute_bar_first_ticks(times_ms: np.ndarray, bar_open_ms: np.ndarray) -> np.ndarray:
    n_bars = len(bar_open_ms)
    n_ticks = len(times_ms)
    first_tick = np.empty(n_bars, dtype=np.int64)
    b = 0
    for i in range(n_ticks):
        ts = times_ms[i]
        while b < n_bars and bar_open_ms[b] <= ts:
            first_tick[b] = i
            b += 1
        if b >= n_bars:
            break
    while b < n_bars:
        first_tick[b] = n_ticks
        b += 1
    return first_tick

@njit(cache=False)
def norm_lots_numba(lots: float, min_lot: float = 0.01, max_lot: float = 100.0, step: float = 0.01) -> float:
    v = np.floor((lots + 1e-12) / step) * step
    if v < min_lot: v = min_lot
    if v > max_lot: v = max_lot
    return np.round(v * 100.0) / 100.0

@njit(cache=False)
def simulate_bar_signals(
    times_ms, bids, asks,
    bar_open_ms, bar_closes, bar_first_tick,
    bar_sig, bar_sl_raw,          # <-- Mọi chiến lược chỉ cần truyền 2 mảng tín hiệu này!
    tp_rr=3.0, min_sl_usd=1.0, max_sl_usd=20.0,
    be_trigger_r=1.5, be_offset_pips=1.0,
    use_fixed_lot=True, fixed_lot=0.01, risk_percent=1.0,
    session_start_min=420, session_end_min=1260,
    warmup_bars=30, pip_size=0.10, contract_size=100.0,
    initial_balance=1000.0, record_trades=True, fast_idle_skip=True,
    sl_on_bar_close=True, hard_sl_cap_usd=20.0, sl_cap_mode=1,
    fri_close_min=1320, daily_loss_limit=100.0,
):
    # ... giữ nguyên 100% logic vòng lặp while i < n_ticks, BE, SL, TP,
    # HARD_SL_CAP, SL_M5_CLOSE, FRI_CLOSE, daily_loss_limit từ Stage 3 của bạn ...
    # Chỉ thay đoạn tính `sig` và `sl_p` bằng:
    #   sig = bar_sig[b - 1]
    #   sl_p = bar_sl_raw[b - 1]
    pass
