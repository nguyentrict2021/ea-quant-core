"""Shared session & risk management primitives (Colab + Browser Web parity)."""
from .compat import jit_optional


def is_crypto_24_7_symbol(symbol) -> bool:
    """Returns True if symbol ends with 'USDT' (case-insensitive) -> 24/7 crypto market."""
    s = str(symbol or "").strip().upper()
    return len(s) >= 4 and s.endswith("USDT")


def default_session_bounds(symbol, default_start: int = 65, default_end: int = 1435):
    """Returns (0, 1440) for 24/7 *USDT crypto symbols, otherwise (default_start, default_end)."""
    if is_crypto_24_7_symbol(symbol):
        return 0, 1440
    return int(default_start), int(default_end)


@jit_optional(cache=False)
def is_in_session(tms, sess_start_min=65, sess_end_min=1435):
    """Default 01:05 - 23:55 server time check; returns True 24/7 when sess_start_min <= 0 and sess_end_min >= 1440."""
    if sess_start_min <= 0 and sess_end_min >= 1440:
        return True
    cur_min = (tms // 60_000) % 1440
    return cur_min >= sess_start_min and cur_min < sess_end_min


@jit_optional(cache=False)
def is_friday_cutoff(tms, fri_close_min=0):
    """Returns True on Friday at/after fri_close_min (e.g. 1320 = 22:00)."""
    if fri_close_min <= 0:
        return False
    dow = ((tms // 86_400_000) + 3) % 7  # 0=Mon .. 4=Fri .. 6=Sun
    cur_min = (tms // 60_000) % 1440
    return dow == 4 and cur_min >= fri_close_min


@jit_optional(cache=False)
def apply_sl_cap(raw_sd, cap_mode, cap_usd, lot_mult):
    """
    Applies Max Initial SL USD cap.
    cap_mode: 0=OFF, 1=SKIP, 2=CLAMP_BOTH, 3=CLAMP_SL_ONLY.
    Returns (allowed: bool, sl_dist: float, tp_base_dist: float).
    """
    if cap_mode == 0 or cap_usd <= 0.0 or lot_mult <= 0.0:
        return True, raw_sd, raw_sd
    cap_dist = cap_usd / lot_mult
    if raw_sd <= cap_dist:
        return True, raw_sd, raw_sd
    if cap_mode == 1:
        return False, raw_sd, raw_sd
    if cap_mode == 2:
        return True, cap_dist, cap_dist
    return True, cap_dist, raw_sd
