from __future__ import annotations

from enum import IntEnum
import numpy as np
from numba import njit


class Cond(IntEnum):
    OFF        = 0
    ABOVE      = 1   # A > B
    BELOW      = 2   # A < B
    CROSS_UP   = 3   # prev: A <= B, cur: A > B
    CROSS_DOWN = 4   # prev: A >= B, cur: A < B
    EQ         = 5   # A == B
    RISING     = 6   # A[i] > A[i-1]
    FALLING    = 7   # A[i] < A[i-1]


COND_NAME_MAP = {
    "OFF": Cond.OFF,
    "ABOVE": Cond.ABOVE,
    "BELOW": Cond.BELOW,
    "CROSS_UP": Cond.CROSS_UP,
    "CROSS_DOWN": Cond.CROSS_DOWN,
    "EQ": Cond.EQ,
    "RISING": Cond.RISING,
    "FALLING": Cond.FALLING,
}


def parse_cond(mode) -> int:
    if isinstance(mode, str):
        return int(COND_NAME_MAP.get(mode.strip().upper(), Cond.OFF))
    return int(mode)


@njit(cache=False)
def eval_cond(a: np.ndarray, b: np.ndarray, mode: int) -> np.ndarray:
    """Đánh giá 1 điều kiện Enum giữa 2 mảng float64 (a, b), trả về mảng bool."""
    n = len(a)
    out = np.zeros(n, dtype=np.bool_)
    if mode == 0:  # OFF -> luôn True (không lọc)
        out[:] = True
        return out

    for i in range(n):
        ai = a[i]
        bi = b[i]
        if np.isnan(ai) or (mode != 6 and mode != 7 and np.isnan(bi)):
            continue
        if mode == 1:    # ABOVE
            out[i] = ai > bi
        elif mode == 2:  # BELOW
            out[i] = ai < bi
        elif mode == 5:  # EQ
            out[i] = abs(ai - bi) < 1e-9
        elif i >= 1:
            ap = a[i - 1]
            bp = b[i - 1]
            if np.isnan(ap):
                continue
            if mode == 6:    # RISING
                out[i] = ai > ap
            elif mode == 7:  # FALLING
                out[i] = ai < ap
            elif not np.isnan(bp):
                if mode == 3:    # CROSS_UP
                    out[i] = (ap <= bp) and (ai > bi)
                elif mode == 4:  # CROSS_DOWN
                    out[i] = (ap >= bp) and (ai < bi)
    return out


@njit(cache=False)
def build_edge_signals(
    buy_ok: np.ndarray,
    sell_ok: np.ndarray,
    sl_bull: np.ndarray,
    sl_bear: np.ndarray,
    edge_only: bool = True,
):
    """
    Gộp mảng bool buy_ok / sell_ok thành (bar_sig, bar_sl_raw) để nạp vào simulate_bar_signals().
    - edge_only=True: chỉ bắn tín hiệu ở nến đầu tiên điều kiện chuyển False -> True (giống PCR+ST+VWAP).
    """
    n = len(buy_ok)
    bar_sig = np.zeros(n, dtype=np.int8)
    bar_sl_raw = np.full(n, np.nan, dtype=np.float64)

    for i in range(1, n):
        b_trig = buy_ok[i] and ((not edge_only) or (not buy_ok[i - 1]))
        s_trig = sell_ok[i] and ((not edge_only) or (not sell_ok[i - 1]))

        if b_trig and (not s_trig):
            bar_sig[i] = 1
            bar_sl_raw[i] = sl_bull[i]
        elif s_trig and (not b_trig):
            bar_sig[i] = -1
            bar_sl_raw[i] = sl_bear[i]

    return bar_sig, bar_sl_raw


def combine_and_signals(
    buy_cond_list: list,
    sell_cond_list: list,
    sl_bull: np.ndarray,
    sl_bear: np.ndarray,
    edge_only: bool = True,
):
    """Nhận list các mảng bool (từ eval_cond), AND toàn bộ lại rồi xuất (bar_sig, bar_sl_raw)."""
    n = len(sl_bull)
    buy_ok = np.ones(n, dtype=np.bool_)
    sell_ok = np.ones(n, dtype=np.bool_)
    for m in buy_cond_list:
        buy_ok &= m
    for m in sell_cond_list:
        sell_ok &= m
    return build_edge_signals(buy_ok, sell_ok, sl_bull, sl_bear, edge_only=edge_only)
