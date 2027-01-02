from __future__ import annotations

import numpy as np
from ea_core.compat import jit_optional as njit
from ea_core import apply_sl_cap, is_in_session

# MT5 Order Execution Modes (1:1 parity with ENUM_EAQ_ORDER_MODE in RiskGuard.mqh)
ORDER_MODE_MARKET = 0  # Buy Market / Sell Market
ORDER_MODE_STOP   = 1  # Buy Stop / Sell Stop
ORDER_MODE_LIMIT  = 2  # Buy Limit / Sell Limit


@njit(cache=False)
def _is_valid_mt5_pending(
    pend_dir: int,
    pend_mode: int,
    pend_price: float,
    sl_price: float,
    tp_price: float,
    bid: float,
    ask: float,
    stop_level_usd: float,
) -> bool:
    """Validate BuyStop / SellStop / BuyLimit / SellLimit against MT5 SYMBOL_TRADE_STOPS_LEVEL."""
    sd = stop_level_usd if stop_level_usd > 0.0 else 0.0
    eps = 1e-9
    if pend_mode == 1:  # STOP
        if pend_dir == 1:  # BUY_STOP
            if pend_price < ask + sd - eps:
                return False
            if sl_price > 0.0 and (pend_price - sl_price) < sd - eps:
                return False
            if tp_price > 0.0 and (tp_price - pend_price) < sd - eps:
                return False
            return True
        else:  # SELL_STOP
            if pend_price > bid - sd + eps:
                return False
            if sl_price > 0.0 and (sl_price - pend_price) < sd - eps:
                return False
            if tp_price > 0.0 and (pend_price - tp_price) < sd - eps:
                return False
            return True
    elif pend_mode == 2:  # LIMIT
        if pend_dir == 1:  # BUY_LIMIT
            if pend_price > ask - sd + eps:
                return False
            if sl_price > 0.0 and (pend_price - sl_price) < sd - eps:
                return False
            if tp_price > 0.0 and (tp_price - pend_price) < sd - eps:
                return False
            return True
        else:  # SELL_LIMIT
            if pend_price < bid + sd - eps:
                return False
            if sl_price > 0.0 and (sl_price - pend_price) < sd - eps:
                return False
            if tp_price > 0.0 and (pend_price - tp_price) < sd - eps:
                return False
            return True
    return False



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
    if v < min_lot:
        v = min_lot
    if v > max_lot:
        v = max_lot
    return np.round(v * 100.0) / 100.0


@njit(cache=False)
def simulate_bar_signals(
    times_ms: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    bar_open_ms: np.ndarray,
    bar_closes: np.ndarray,
    bar_first_tick: np.ndarray,
    bar_sig: np.ndarray,
    bar_sl_raw: np.ndarray,
    tp_rr: float = 3.0,
    min_sl_usd: float = 1.0,
    max_sl_usd: float = 20.0,
    be_trigger_r: float = 1.5,
    be_offset_pips: float = 1.0,
    use_fixed_lot: bool = True,
    fixed_lot: float = 0.01,
    risk_percent: float = 1.0,
    session_start_min: int = 420,
    session_end_min: int = 1260,
    warmup_bars: int = 30,
    pip_size: float = 0.10,
    contract_size: float = 100.0,
    initial_balance: float = 1000.0,
    record_trades: bool = True,
    fast_idle_skip: bool = True,
    sl_on_bar_close: bool = True,
    hard_sl_cap_usd: float = 20.0,
    sl_cap_mode: int = 1,
    fri_close_min: int = 1320,
    daily_loss_limit: float = 100.0,
    use_trailing: bool = False,
    trail_start_r: float = 1.5,
    trail_dist_r: float = 1.0,
    trail_step_pips: float = 1.0,
    commission_per_lot: float = 0.0,
    swap_long_per_lot: float = 0.0,
    swap_short_per_lot: float = 0.0,
    swap_triple_dow: int = 2,
    stop_level_usd: float = 0.0,
    reverse_on_sig: bool = False,
    bar_exit_sig=None,
):
    n_ticks = len(times_ms)
    n_bars = len(bar_open_ms)
    min_warmup = warmup_bars if warmup_bars > 30 else 30

    eq_len = n_bars if (record_trades and n_bars > 0) else 1
    eq_curve = np.empty(eq_len, dtype=np.float64)
    eq_curve[:] = initial_balance

    max_trades = (n_bars + 16) if record_trades else 1
    t_open_ms = np.empty(max_trades, dtype=np.int64)
    t_close_ms = np.empty(max_trades, dtype=np.int64)
    t_dir = np.empty(max_trades, dtype=np.int8)
    t_vol = np.empty(max_trades, dtype=np.float64)
    t_open_p = np.empty(max_trades, dtype=np.float64)
    t_sl = np.empty(max_trades, dtype=np.float64)
    t_tp = np.empty(max_trades, dtype=np.float64)
    t_close_p = np.empty(max_trades, dtype=np.float64)
    t_reason = np.empty(max_trades, dtype=np.int8)
    t_profit = np.empty(max_trades, dtype=np.float64)
    t_bal = np.empty(max_trades, dtype=np.float64)

    balance = initial_balance
    peak_equity = initial_balance
    max_dd = 0.0
    gross_profit = 0.0
    gross_loss = 0.0
    wins = 0
    trade_count = 0

    pos_dir = 0
    pos_open_ms = np.int64(0)
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_init_sl_dist = 0.0
    pos_be_done = False
    pos_trail_active = False
    pos_lot = fixed_lot
    pos_swap = 0.0

    pending_bar_eval = False
    be_offset = be_offset_pips * pip_size
    trail_step = trail_step_pips * pip_size
    base_lot_mult = 0.01 * contract_size

    cur_day = np.int64(-1)
    daily_pnl = 0.0
    daily_paused = False

    b = 0
    i = 0

    while i < n_ticks:
        ts = times_ms[i]
        bid = bids[i]
        ask = asks[i]

        day = ts // 86_400_000
        if day != cur_day:
            if cur_day >= 0 and pos_dir != 0 and (swap_long_per_lot != 0.0 or swap_short_per_lot != 0.0):
                prev_dow = (cur_day + 3) % 7
                swap_mult = 3.0 if prev_dow == swap_triple_dow else 1.0
                swap_rate = swap_long_per_lot if pos_dir == 1 else swap_short_per_lot
                pos_swap += swap_rate * pos_lot * swap_mult
            cur_day = day
            daily_pnl = 0.0
            daily_paused = False

        while b + 1 < n_bars and bar_open_ms[b + 1] <= ts:
            b += 1
            pending_bar_eval = True

        dow = (day + 3) % 7
        cur_min = (ts // 60_000) % 1440
        mkt_open = (dow <= 4) and (cur_min >= 65) and (cur_min < 1435)
        fri_cut = (fri_close_min > 0) and (dow == 4) and (cur_min >= fri_close_min) and (cur_min < 1435)

        # 1. Per-tick BE, Optional Positive Trailing & SL / TP / HARD_SL_CAP / Friday Pre-Close
        if pos_dir != 0 and mkt_open:
            if (not fri_cut) and be_trigger_r > 0.0 and (not pos_be_done) and pos_init_sl_dist > 0.0:
                trig = pos_init_sl_dist * be_trigger_r
                if pos_dir == 1:
                    if (bid - pos_entry) >= trig:
                        ns = np.round((pos_entry + be_offset) * 100.0) / 100.0
                        if ns > pos_sl:
                            pos_sl = ns
                        pos_be_done = True
                else:
                    if (pos_entry - ask) >= trig:
                        ns = np.round((pos_entry - be_offset) * 100.0) / 100.0
                        if ns < pos_sl:
                            pos_sl = ns
                        pos_be_done = True

            # Optional Positive Profit Trailing Stop (Default OFF: use_trailing=False)
            if (not fri_cut) and use_trailing and trail_start_r > 0.0 and trail_dist_r > 0.0 and pos_init_sl_dist > 0.0:
                t_trig = pos_init_sl_dist * trail_start_r
                t_dist = pos_init_sl_dist * trail_dist_r
                if pos_dir == 1:
                    if (bid - pos_entry) >= t_trig:
                        cand_sl = np.round((bid - t_dist) * 100.0) / 100.0
                        if cand_sl >= pos_entry and (cand_sl >= pos_sl + trail_step):
                            pos_sl = cand_sl
                            pos_trail_active = True
                else:
                    if (pos_entry - ask) >= t_trig:
                        cand_sl = np.round((ask + t_dist) * 100.0) / 100.0
                        if cand_sl <= pos_entry and (pos_sl <= 0.0 or cand_sl <= pos_sl - trail_step):
                            pos_sl = cand_sl
                            pos_trail_active = True

            hit_reason = 0
            close_p = 0.0
            if fri_cut:
                hit_reason = 8
                close_p = bid if pos_dir == 1 else ask
            elif pos_dir == 1:
                if (not sl_on_bar_close) or pos_be_done or pos_trail_active:
                    if pos_sl > 0.0 and bid <= pos_sl:
                        hit_reason = 9 if pos_trail_active else (5 if pos_be_done else 1)
                        close_p = bid
                    elif pos_tp > 0.0 and bid >= pos_tp:
                        hit_reason = 2
                        close_p = bid
                else:
                    if hard_sl_cap_usd > 0.0 and ((pos_entry - bid) * pos_lot * contract_size >= hard_sl_cap_usd):
                        hit_reason = 6
                        close_p = bid
                    elif pos_tp > 0.0 and bid >= pos_tp:
                        hit_reason = 2
                        close_p = bid
            else:
                if (not sl_on_bar_close) or pos_be_done or pos_trail_active:
                    if pos_sl > 0.0 and ask >= pos_sl:
                        hit_reason = 9 if pos_trail_active else (5 if pos_be_done else 1)
                        close_p = ask
                    elif pos_tp > 0.0 and ask <= pos_tp:
                        hit_reason = 2
                        close_p = ask
                else:
                    if hard_sl_cap_usd > 0.0 and ((ask - pos_entry) * pos_lot * contract_size >= hard_sl_cap_usd):
                        hit_reason = 6
                        close_p = ask
                    elif pos_tp > 0.0 and ask <= pos_tp:
                        hit_reason = 2
                        close_p = ask

            if hit_reason != 0:
                pnl = (close_p - pos_entry) * pos_dir * pos_lot * contract_size - (pos_lot * commission_per_lot) + pos_swap
                balance += pnl
                daily_pnl += pnl
                if daily_loss_limit > 0.0 and daily_pnl <= -daily_loss_limit:
                    daily_paused = True
                if pnl > 0.0:
                    gross_profit += pnl
                    wins += 1
                else:
                    gross_loss += -pnl
                if record_trades and trade_count < max_trades:
                    t_open_ms[trade_count] = pos_open_ms
                    t_close_ms[trade_count] = ts
                    t_dir[trade_count] = pos_dir
                    t_vol[trade_count] = pos_lot
                    t_open_p[trade_count] = pos_entry
                    t_sl[trade_count] = pos_sl
                    t_tp[trade_count] = pos_tp
                    t_close_p[trade_count] = close_p
                    t_reason[trade_count] = hit_reason
                    t_profit[trade_count] = pnl
                    t_bal[trade_count] = balance
                trade_count += 1
                pos_dir = 0
                pos_be_done = False
                pos_trail_active = False
                pos_swap = 0.0

        # 2. Closed-bar evaluation inside open market (SL bar-close runs even outside session)
        if pending_bar_eval and mkt_open and (not fri_cut) and b >= min_warmup:
            pending_bar_eval = False

            # 2a. Optional SL on Bar Close (always active while market is open)
            if sl_on_bar_close and pos_dir != 0 and (not pos_be_done) and (not pos_trail_active) and pos_sl > 0.0:
                c_closed = bar_closes[b - 1]
                sl_bar_hit = (pos_dir == 1 and c_closed <= pos_sl) or (pos_dir == -1 and c_closed >= pos_sl)
                if sl_bar_hit:
                    close_p = bid if pos_dir == 1 else ask
                    pnl = (close_p - pos_entry) * pos_dir * pos_lot * contract_size - (pos_lot * commission_per_lot) + pos_swap
                    balance += pnl
                    daily_pnl += pnl
                    if daily_loss_limit > 0.0 and daily_pnl <= -daily_loss_limit:
                        daily_paused = True
                    if pnl > 0.0:
                        gross_profit += pnl
                        wins += 1
                    else:
                        gross_loss += -pnl
                    if record_trades and trade_count < max_trades:
                        t_open_ms[trade_count] = pos_open_ms
                        t_close_ms[trade_count] = ts
                        t_dir[trade_count] = pos_dir
                        t_vol[trade_count] = pos_lot
                        t_open_p[trade_count] = pos_entry
                        t_sl[trade_count] = pos_sl
                        t_tp[trade_count] = pos_tp
                        t_close_p[trade_count] = close_p
                        t_reason[trade_count] = 7
                        t_profit[trade_count] = pnl
                        t_bal[trade_count] = balance
                    trade_count += 1
                    pos_dir = 0
                    pos_be_done = False
                    pos_trail_active = False
                    pos_swap = 0.0

            # 2a-bis. Optional Reverse/Close on Opposite Signal (open BUY closes SELL, open SELL closes BUY)
            if (reverse_on_sig or (bar_exit_sig is not None)) and pos_dir != 0 and is_in_session(ts, session_start_min, session_end_min):
                if bar_exit_sig is not None:
                    opp_sig = bar_exit_sig[b - 1]
                else:
                    opp_sig = bar_sig[b - 1]
                if opp_sig != 0 and opp_sig == -pos_dir:
                    close_p = bid if pos_dir == 1 else ask
                    pnl = (close_p - pos_entry) * pos_dir * pos_lot * contract_size - (pos_lot * commission_per_lot) + pos_swap
                    balance += pnl
                    daily_pnl += pnl
                    if daily_loss_limit > 0.0 and daily_pnl <= -daily_loss_limit:
                        daily_paused = True
                    if pnl > 0.0:
                        gross_profit += pnl
                        wins += 1
                    else:
                        gross_loss += -pnl
                    if record_trades and trade_count < max_trades:
                        t_open_ms[trade_count] = pos_open_ms
                        t_close_ms[trade_count] = ts
                        t_dir[trade_count] = pos_dir
                        t_vol[trade_count] = pos_lot
                        t_open_p[trade_count] = pos_entry
                        t_sl[trade_count] = pos_sl
                        t_tp[trade_count] = pos_tp
                        t_close_p[trade_count] = close_p
                        t_reason[trade_count] = 3
                        t_profit[trade_count] = pnl
                        t_bal[trade_count] = balance
                    trade_count += 1
                    pos_dir = 0
                    pos_be_done = False
                    pos_trail_active = False
                    pos_swap = 0.0

            # 2b. Entry Signal from precomputed bar_sig / bar_sl_raw (active session only)
            if pos_dir == 0 and (not daily_paused) and is_in_session(ts, session_start_min, session_end_min):
                sig = bar_sig[b - 1]
                sl_raw = bar_sl_raw[b - 1]
                if sig != 0 and (not np.isnan(sl_raw)):
                    entry_p = ask if sig == 1 else bid
                    sl_p = np.round(sl_raw * 100.0) / 100.0
                    sl_ok = (sl_p < entry_p) if sig == 1 else (sl_p > entry_p)
                    sl_dist = abs(entry_p - sl_p)
                    sl_usd_001 = sl_dist * base_lot_mult
                    min_ok = (min_sl_usd <= 0.0) or (sl_usd_001 >= min_sl_usd)
                    eff_cap = sl_cap_mode if max_sl_usd > 0.0 else 0
                    cap_ok, sl_sd, tp_sd = apply_sl_cap(sl_dist, eff_cap, max_sl_usd, base_lot_mult)
                    stop_ok = (stop_level_usd <= 0.0) or (sl_sd >= stop_level_usd - 1e-9)

                    if sl_ok and sl_dist > 0.0 and min_ok and cap_ok and sl_sd > 0.0 and stop_ok:
                        sl_p = np.round((entry_p - sl_sd) * 100.0) / 100.0 if sig == 1 else np.round((entry_p + sl_sd) * 100.0) / 100.0
                        tp_p = 0.0
                        if tp_rr > 0.0:
                            tp_p = np.round((entry_p + tp_sd * tp_rr) * 100.0) / 100.0 if sig == 1 else np.round((entry_p - tp_sd * tp_rr) * 100.0) / 100.0
                        if use_fixed_lot:
                            lot = fixed_lot
                        else:
                            loss_per_lot = sl_sd * contract_size
                            lot = norm_lots_numba((balance * risk_percent / 100.0) / loss_per_lot) if loss_per_lot > 0.0 else 0.01
                        if lot > 0.0:
                            pos_dir = sig
                            pos_open_ms = ts
                            pos_entry = entry_p
                            pos_sl = sl_p
                            pos_tp = tp_p
                            pos_init_sl_dist = sl_sd
                            pos_be_done = False
                            pos_trail_active = False
                            pos_lot = lot
                            pos_swap = 0.0

        floating = 0.0
        if pos_dir == 1:
            floating = (bid - pos_entry) * pos_lot * contract_size + pos_swap
        elif pos_dir == -1:
            floating = (pos_entry - ask) * pos_lot * contract_size + pos_swap
        equity = balance + floating
        if equity > peak_equity:
            peak_equity = equity
        dd = peak_equity - equity
        if dd > max_dd:
            max_dd = dd
        if record_trades and b < eq_len:
            eq_curve[b] = equity

        if fast_idle_skip and pos_dir == 0 and ((not pending_bar_eval) or b < min_warmup):
            if b + 1 < n_bars:
                nxt = bar_first_tick[b + 1]
                i = nxt if nxt > i else (i + 1)
            else:
                break
        else:
            i += 1

    if pos_dir != 0 and n_ticks > 0:
        close_p = bids[n_ticks - 1] if pos_dir == 1 else asks[n_ticks - 1]
        pnl = (close_p - pos_entry) * pos_dir * pos_lot * contract_size - (pos_lot * commission_per_lot) + pos_swap
        balance += pnl
        if pnl > 0.0:
            gross_profit += pnl
            wins += 1
        else:
            gross_loss += -pnl
        if record_trades and trade_count < max_trades:
            t_open_ms[trade_count] = pos_open_ms
            t_close_ms[trade_count] = times_ms[n_ticks - 1]
            t_dir[trade_count] = pos_dir
            t_vol[trade_count] = pos_lot
            t_open_p[trade_count] = pos_entry
            t_sl[trade_count] = pos_sl
            t_tp[trade_count] = pos_tp
            t_close_p[trade_count] = close_p
            t_reason[trade_count] = 4
            t_profit[trade_count] = pnl
            t_bal[trade_count] = balance
        trade_count += 1

    net_profit = balance - initial_balance
    rf = (net_profit / max_dd) if max_dd > 1e-9 else (net_profit if net_profit > 0.0 else 0.0)
    pf = (gross_profit / gross_loss) if gross_loss > 1e-9 else (gross_profit if gross_profit > 0.0 else 0.0)
    winrate = (100.0 * wins / trade_count) if trade_count > 0 else 0.0

    return (
        net_profit, max_dd, rf, pf, trade_count, winrate, eq_curve,
        t_open_ms[:trade_count], t_close_ms[:trade_count], t_dir[:trade_count],
        t_vol[:trade_count], t_open_p[:trade_count], t_sl[:trade_count],
        t_tp[:trade_count], t_close_p[:trade_count], t_reason[:trade_count],
        t_profit[:trade_count], t_bal[:trade_count],
    )


@njit(cache=False)
def simulate_stop_reentry(
    times_ms: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    bar_open_ms: np.ndarray,
    bar_first_tick: np.ndarray,
    bar_sig: np.ndarray,
    bar_sl_orig: np.ndarray,
    tp_rr: float,
    sl_tight_usd: float,
    reentry_dist: float,
    reentry_delay_ms: int,
    commission_usd: float,
    fixed_lot: float = 0.01,
    contract_size: float = 100.0,
    initial_balance: float = 1000.0,
    sess_start_min: int = 65,
    sess_end_min: int = 1435,
    fri_close_min: int = 1320,
    daily_loss_limit: float = 100.0,
    record_sl_trades: bool = False,
    max_records: int = 50000,
    entry_mode: int = 0,
    entry_offset_usd: float = 0.0,
    reentry_mode: int = 1,
    stop_level_usd: float = 0.0,
    swap_long_per_lot: float = 0.0,
    swap_short_per_lot: float = 0.0,
    swap_triple_dow: int = 2,
    bb_upper=None,
    bb_lower=None,
    bb_exit_mode: int = 1,
):
    """
    Realistic full-tick MT5 Execution & Re-Entry Engine (Market / Stop / Limit).

    Supports all 6 MT5 order types:
      - entry_mode=0 (MARKET): Buy Market / Sell Market
      - entry_mode=1 (STOP):   Buy Stop / Sell Stop (ask + entry_offset_usd / bid - entry_offset_usd)
      - entry_mode=2 (LIMIT):  Buy Limit / Sell Limit (ask - entry_offset_usd / bid + entry_offset_usd)
      - reentry_mode=1 (STOP) or 2 (LIMIT) after SL hit (with reentry_delay_ms)
    Optional intrabar Bollinger Band early exit (active only when `bb_upper` and `bb_lower` are provided
    and `bb_exit_mode > 0`, always reading closed bar `b - 1` for Zero Look-Ahead):
      - bb_exit_mode=0: Disabled
      - bb_exit_mode=1 (default when bands passed): Early TP on target band (BUY: bid >= bb_upper[b-1], SELL: ask <= bb_lower[b-1])
      - bb_exit_mode=2: Early Exit on opposite band (BUY: bid <= bb_lower[b-1], SELL: ask >= bb_upper[b-1])
      - bb_exit_mode=3: Early Exit on either band (upper OR lower)
    Enforces MT5 SYMBOL_TRADE_STOPS_LEVEL (stop_level_usd), commission_usd,
    overnight swap (swap_long/short_per_lot with 3x Wednesday rollover),
    strict Session Lock (01:05–23:55 Mon–Fri) + Friday Close on EVERY tick,
    and per-tick Floating Equity Max_DD.
    """
    n_ticks = len(times_ms)
    n_bars = len(bar_open_ms)

    cap = max_records if record_sl_trades else 1
    out_open_ms = np.zeros(cap, dtype=np.int64)
    out_close_ms = np.zeros(cap, dtype=np.int64)
    out_dir = np.zeros(cap, dtype=np.int8)
    out_is_re = np.zeros(cap, dtype=np.int8)
    out_entry = np.zeros(cap, dtype=np.float64)
    out_sl = np.zeros(cap, dtype=np.float64)
    out_exit = np.zeros(cap, dtype=np.float64)
    out_spread = np.zeros(cap, dtype=np.float64)
    out_slip = np.zeros(cap, dtype=np.float64)
    out_pnl = np.zeros(cap, dtype=np.float64)
    rec_n = 0

    in_pos = False
    pos_dir = 0
    pos_is_re = 0
    pos_open_ms = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_sl_orig = 0.0
    pos_spread = 0.0
    pos_swap = 0.0

    has_pend = False
    pend_dir = 0
    pend_mode = 1   # 1=STOP, 2=LIMIT
    pend_is_re = 0
    pend_price = 0.0
    pend_tp = 0.0
    pend_sl_orig = 0.0
    pend_ready_ms = 0

    bal = initial_balance
    peak = initial_balance
    max_dd = 0.0
    gross_profit = 0.0
    gross_loss = 0.0
    n_trades = 0
    n_wins = 0
    n_reentries = 0

    sum_slip_sl = 0.0
    cnt_sl = 0
    sum_spread_entry = 0.0
    cnt_entry = 0

    # Pending order fill telemetry:
    # [0..4] BUY  (placed, filled, canceled_newbar, canceled_sess, rejected_stoplevel)
    # [5..9] SELL (placed, filled, canceled_newbar, canceled_sess, rejected_stoplevel)
    pend_stats = np.zeros(10, dtype=np.int64)

    cur_day = -1
    daily_pnl = 0.0

    for b in range(1, n_bars - 1):
        t0 = bar_first_tick[b]
        t1 = bar_first_tick[b + 1]
        if t0 >= n_ticks:
            break
        if t1 > n_ticks:
            t1 = n_ticks
        if t1 <= t0:
            continue

        # ZERO LOOK-AHEAD (1:1 MT5 shift=1): tại đầu nến `b` chỉ được đọc tín hiệu của nến ĐÃ ĐÓNG `b - 1`
        bsig = bar_sig[b - 1]
        sl_orig_use = bar_sl_orig[b - 1]
        t0_ms = times_ms[t0]
        day_id = t0_ms // 86_400_000
        t0_min = (t0_ms % 86_400_000) // 60_000
        t0_dow = ((t0_ms // 86_400_000) + 3) % 7

        if day_id != cur_day:
            if cur_day >= 0 and in_pos and (swap_long_per_lot != 0.0 or swap_short_per_lot != 0.0):
                prev_dow = (cur_day + 3) % 7
                sw_mult = 3.0 if prev_dow == swap_triple_dow else 1.0
                sw_rate = swap_long_per_lot if pos_dir == 1 else swap_short_per_lot
                pos_swap += sw_rate * fixed_lot * sw_mult
            cur_day = day_id
            daily_pnl = 0.0

        is_24_7 = (sess_start_min <= 0) and (sess_end_min >= 1440)
        t0_weekend = False if is_24_7 else (t0_dow >= 5)
        t0_fri_close = False if is_24_7 else ((t0_dow == 4) and (t0_min >= fri_close_min))
        t0_in_sess = True if is_24_7 else (
            (not t0_weekend)
            and (not t0_fri_close)
            and (t0_min >= sess_start_min)
            and (t0_min < sess_end_min)
        )

        # Hủy lệnh chờ nếu hết phiên / đổi tín hiệu / cuối tuần
        if has_pend and (bsig != pend_dir or (not t0_in_sess)):
            off_s = 0 if pend_dir == 1 else 5
            if not t0_in_sess:
                pend_stats[off_s + 3] += 1
            else:
                pend_stats[off_s + 2] += 1
            has_pend = False

        # Đóng lệnh cuối tuần (Friday Close) ở Bid/Ask thực tế
        if t0_fri_close:
            if in_pos:
                exit_p = bids[t0] if pos_dir == 1 else asks[t0]
                pnl = (exit_p - pos_entry) * pos_dir * fixed_lot * contract_size - commission_usd + pos_swap
                bal += pnl
                daily_pnl += pnl
                if pnl > 0.0:
                    gross_profit += pnl
                    n_wins += 1
                else:
                    gross_loss += -pnl
                n_trades += 1
                if bal > peak:
                    peak = bal
                if peak - bal > max_dd:
                    max_dd = peak - bal
                in_pos = False
                pos_swap = 0.0
            if has_pend:
                off_s = 0 if pend_dir == 1 else 5
                pend_stats[off_s + 3] += 1
                has_pend = False
            continue

        # Mở lệnh mới từ tín hiệu nến đã đóng `b - 1` (chỉ trong phiên Mon-Fri 01:05-23:55)
        if (not in_pos) and (not has_pend) and bsig != 0 and (not np.isnan(sl_orig_use)) and sl_orig_use > 0.0 and t0_in_sess and (daily_pnl > -daily_loss_limit):
            sl_ok = (stop_level_usd <= 0.0) or (sl_tight_usd >= stop_level_usd - 1e-9)
            if sl_ok:
                if entry_mode == 0:  # BUY_MARKET / SELL_MARKET
                    if bsig == 1:
                        pos_entry = asks[t0]
                        pos_sl = pos_entry - sl_tight_usd
                        pos_tp = pos_entry + sl_orig_use * tp_rr
                    else:
                        pos_entry = bids[t0]
                        pos_sl = pos_entry + sl_tight_usd
                        pos_tp = pos_entry - sl_orig_use * tp_rr
                    pos_dir = bsig
                    pos_is_re = 0
                    pos_open_ms = t0_ms
                    pos_sl_orig = sl_orig_use
                    pos_spread = asks[t0] - bids[t0]
                    pos_swap = 0.0
                    in_pos = True
                    sum_spread_entry += pos_spread
                    cnt_entry += 1
                elif entry_mode == 1 or entry_mode == 2:  # STOP or LIMIT initial entry
                    off = entry_offset_usd if entry_offset_usd > 0.0 else stop_level_usd
                    if entry_mode == 1:  # BUY_STOP / SELL_STOP
                        cand_p = (asks[t0] + off) if bsig == 1 else (bids[t0] - off)
                    else:                # BUY_LIMIT / SELL_LIMIT
                        cand_p = (asks[t0] - off) if bsig == 1 else (bids[t0] + off)
                    cand_sl = (cand_p - sl_tight_usd) if bsig == 1 else (cand_p + sl_tight_usd)
                    cand_tp = (cand_p + sl_orig_use * tp_rr) if bsig == 1 else (cand_p - sl_orig_use * tp_rr)
                    off_s = 0 if bsig == 1 else 5
                    if _is_valid_mt5_pending(bsig, entry_mode, cand_p, cand_sl, cand_tp, bids[t0], asks[t0], stop_level_usd):
                        has_pend = True
                        pend_dir = bsig
                        pend_mode = entry_mode
                        pend_is_re = 0
                        pend_price = cand_p
                        pend_tp = cand_tp
                        pend_sl_orig = sl_orig_use
                        pend_ready_ms = t0_ms
                        pend_stats[off_s + 0] += 1
                    else:
                        pend_stats[off_s + 4] += 1

        # Quét từng tick thực tế trong nến
        for k in range(t0, t1):
            t_ms = times_ms[k]
            bid = bids[k]
            ask = asks[k]

            tk_day = t_ms // 86_400_000
            tk_min = (t_ms % 86_400_000) // 60_000
            tk_dow = (tk_day + 3) % 7
            if tk_day != cur_day:
                if cur_day >= 0 and in_pos and (swap_long_per_lot != 0.0 or swap_short_per_lot != 0.0):
                    prev_dow = (cur_day + 3) % 7
                    sw_mult = 3.0 if prev_dow == swap_triple_dow else 1.0
                    sw_rate = swap_long_per_lot if pos_dir == 1 else swap_short_per_lot
                    pos_swap += sw_rate * fixed_lot * sw_mult
                cur_day = tk_day
                daily_pnl = 0.0

            tk_weekend = False if is_24_7 else (tk_dow >= 5)
            tk_fri_close = False if is_24_7 else ((tk_dow == 4) and (tk_min >= fri_close_min))
            tk_in_sess = True if is_24_7 else (
                (not tk_weekend)
                and (not tk_fri_close)
                and (tk_min >= sess_start_min)
                and (tk_min < sess_end_min)
            )

            # Đóng vị thế & hủy pending ngay khi chạm mốc Friday Close
            if tk_fri_close:
                if in_pos:
                    exit_p = bid if pos_dir == 1 else ask
                    pnl = (exit_p - pos_entry) * pos_dir * fixed_lot * contract_size - commission_usd + pos_swap
                    bal += pnl
                    daily_pnl += pnl
                    if pnl > 0.0:
                        gross_profit += pnl
                        n_wins += 1
                    else:
                        gross_loss += -pnl
                    n_trades += 1
                    if bal > peak:
                        peak = bal
                    if peak - bal > max_dd:
                        max_dd = peak - bal
                    in_pos = False
                    pos_swap = 0.0
                if has_pend:
                    off_s = 0 if pend_dir == 1 else 5
                    pend_stats[off_s + 3] += 1
                    has_pend = False
                continue

            # Hủy lệnh chờ nếu ra khỏi phiên (23:55-01:05 / cuối tuần)
            if has_pend and (not tk_in_sess):
                off_s = 0 if pend_dir == 1 else 5
                pend_stats[off_s + 3] += 1
                has_pend = False

            # Chỉ khớp SL/TP khi đang trong khung phiên hợp lệ (01:05-23:55 Mon-Fri, không đóng lúc thị trường đóng/rollover)
            if in_pos and tk_in_sess:
                hit_sl = (bid <= pos_sl) if pos_dir == 1 else (ask >= pos_sl)
                hit_tp = (bid >= pos_tp) if pos_dir == 1 else (ask <= pos_tp)

                if hit_sl:
                    exit_p = bid if pos_dir == 1 else ask
                    slip = (pos_sl - exit_p) if pos_dir == 1 else (exit_p - pos_sl)
                    sum_slip_sl += slip
                    cnt_sl += 1

                    pnl = (exit_p - pos_entry) * pos_dir * fixed_lot * contract_size - commission_usd + pos_swap
                    bal += pnl
                    daily_pnl += pnl
                    if pnl > 0.0:
                        gross_profit += pnl
                        n_wins += 1
                    else:
                        gross_loss += -pnl
                    n_trades += 1
                    if bal > peak:
                        peak = bal
                    if peak - bal > max_dd:
                        max_dd = peak - bal

                    if record_sl_trades and rec_n < cap:
                        out_open_ms[rec_n] = pos_open_ms
                        out_close_ms[rec_n] = t_ms
                        out_dir[rec_n] = pos_dir
                        out_is_re[rec_n] = pos_is_re
                        out_entry[rec_n] = pos_entry
                        out_sl[rec_n] = pos_sl
                        out_exit[rec_n] = exit_p
                        out_spread[rec_n] = pos_spread
                        out_slip[rec_n] = slip
                        out_pnl[rec_n] = pnl
                        rec_n += 1

                    # Chỉ đặt lệnh chờ Re-entry (STOP hoặc LIMIT) nếu trong phiên hợp lệ & thỏa StopLevel
                    if tk_in_sess and (daily_pnl > -daily_loss_limit) and (reentry_mode == 1 or reentry_mode == 2):
                        if reentry_mode == 1:  # BUY_STOP / SELL_STOP
                            cand_p = (
                                pos_entry
                                if reentry_dist == sl_tight_usd
                                else (pos_sl + pos_dir * reentry_dist)
                            )
                        else:                  # BUY_LIMIT / SELL_LIMIT (pullback deeper)
                            cand_p = pos_sl - pos_dir * reentry_dist
                        cand_sl = (cand_p - sl_tight_usd) if pos_dir == 1 else (cand_p + sl_tight_usd)
                        off_s = 0 if pos_dir == 1 else 5
                        if _is_valid_mt5_pending(pos_dir, reentry_mode, cand_p, cand_sl, pos_tp, bid, ask, stop_level_usd):
                            has_pend = True
                            pend_dir = pos_dir
                            pend_mode = reentry_mode
                            pend_is_re = 1
                            pend_price = cand_p
                            pend_tp = pos_tp
                            pend_sl_orig = pos_sl_orig
                            pend_ready_ms = t_ms + reentry_delay_ms
                            pend_stats[off_s + 0] += 1
                        else:
                            pend_stats[off_s + 4] += 1
                    in_pos = False
                    pos_swap = 0.0

                elif hit_tp:
                    exit_p = pos_tp
                    pnl = (exit_p - pos_entry) * pos_dir * fixed_lot * contract_size - commission_usd + pos_swap
                    bal += pnl
                    daily_pnl += pnl
                    if pnl > 0.0:
                        gross_profit += pnl
                        n_wins += 1
                    else:
                        gross_loss += -pnl
                    n_trades += 1
                    if bal > peak:
                        peak = bal
                    if peak - bal > max_dd:
                        max_dd = peak - bal
                    in_pos = False
                    pos_swap = 0.0
                    has_pend = False

                elif (bb_upper is not None) and (bb_lower is not None) and (bb_exit_mode > 0):
                    bb_up_v = bb_upper[b - 1]
                    bb_lo_v = bb_lower[b - 1]
                    hit_bb_early = False
                    if (not np.isnan(bb_up_v)) and (not np.isnan(bb_lo_v)):
                        if bb_exit_mode == 1:
                            hit_bb_early = (bid >= bb_up_v) if pos_dir == 1 else (ask <= bb_lo_v)
                        elif bb_exit_mode == 2:
                            hit_bb_early = (bid <= bb_lo_v) if pos_dir == 1 else (ask >= bb_up_v)
                        elif bb_exit_mode == 3:
                            hit_bb_early = (bid >= bb_up_v or bid <= bb_lo_v) if pos_dir == 1 else (ask <= bb_lo_v or ask >= bb_up_v)
                    if hit_bb_early:
                        exit_p = bid if pos_dir == 1 else ask
                        pnl = (exit_p - pos_entry) * pos_dir * fixed_lot * contract_size - commission_usd + pos_swap
                        bal += pnl
                        daily_pnl += pnl
                        if pnl > 0.0:
                            gross_profit += pnl
                            n_wins += 1
                        else:
                            gross_loss += -pnl
                        n_trades += 1
                        if bal > peak:
                            peak = bal
                        if peak - bal > max_dd:
                            max_dd = peak - bal
                        in_pos = False
                        pos_swap = 0.0
                        has_pend = False

            elif has_pend and tk_in_sess and (t_ms >= pend_ready_ms):
                if pend_mode == 1:  # STOP trigger (BuyStop: ask >= pend_price, SellStop: bid <= pend_price)
                    trig = (ask >= pend_price) if pend_dir == 1 else (bid <= pend_price)
                    fill_p = ask if pend_dir == 1 else bid
                else:               # LIMIT trigger (BuyLimit: ask <= pend_price, SellLimit: bid >= pend_price)
                    trig = (ask <= pend_price) if pend_dir == 1 else (bid >= pend_price)
                    fill_p = pend_price
                if trig and (daily_pnl > -daily_loss_limit):
                    off_s = 0 if pend_dir == 1 else 5
                    pend_stats[off_s + 1] += 1
                    pos_dir = pend_dir
                    pos_is_re = pend_is_re
                    pos_open_ms = t_ms
                    pos_entry = fill_p
                    pos_sl = pos_entry - sl_tight_usd if pos_dir == 1 else pos_entry + sl_tight_usd
                    pos_tp = pend_tp
                    pos_sl_orig = pend_sl_orig
                    pos_spread = ask - bid
                    pos_swap = 0.0
                    in_pos = True
                    has_pend = False
                    if pend_is_re == 1:
                        n_reentries += 1
                    sum_spread_entry += pos_spread
                    cnt_entry += 1

            # Cập nhật Floating Equity Max_DD theo từng tick (chuẩn MT5 Strategy Tester)
            if in_pos:
                flt_p = bid if pos_dir == 1 else ask
                eq = bal + (flt_p - pos_entry) * pos_dir * fixed_lot * contract_size + pos_swap
            else:
                eq = bal
            if eq > peak:
                peak = eq
            dd_now = peak - eq
            if dd_now > max_dd:
                max_dd = dd_now

    net = bal - initial_balance
    rf = (net / max_dd) if max_dd > 1e-9 else 0.0
    pf = (gross_profit / gross_loss) if gross_loss > 1e-9 else 0.0
    wr = (100.0 * n_wins / n_trades) if n_trades > 0 else 0.0
    avg_slip = (sum_slip_sl / cnt_sl) if cnt_sl > 0 else 0.0
    avg_spr = (sum_spread_entry / cnt_entry) if cnt_entry > 0 else 0.0

    return (
        net, max_dd, rf, pf, n_trades, wr, n_reentries, avg_slip, avg_spr,
        out_open_ms[:rec_n], out_close_ms[:rec_n], out_dir[:rec_n], out_is_re[:rec_n],
        out_entry[:rec_n], out_sl[:rec_n], out_exit[:rec_n],
        out_spread[:rec_n], out_slip[:rec_n], out_pnl[:rec_n],
        pend_stats,
    )


REASON_CODE_MAP = {
    1: "SL",
    2: "TP",
    3: "SIG_EXIT",
    4: "END_OF_TEST",
    5: "BE",
    6: "HARD_SL_CAP",
    7: "BAR_CLOSE_SL",
    8: "FRI_CLOSE",
    9: "TRAIL_SL",
}


def sim_result_to_trades_df(res: tuple, *, contract_size: float = 100.0):
    """
    Canonical converter from `simulate_bar_signals(...)` 18-tuple to a clean,
    tz-naive `colab_trades_df` (prevents manual tuple-index shift bugs like
    `Open_Price=0.01` or `Reason=CODE_3759`).
    """
    import pandas as pd

    if not isinstance(res, tuple) or len(res) < 18:
        raise ValueError(
            f"[sim_result_to_trades_df] Expected 18-element tuple from simulate_bar_signals, got {type(res).__name__} len={len(res) if isinstance(res, tuple) else 'N/A'}"
        )

    (
        _net, _mdd, _rf, _pf, _n_tr, _wr, _eq_curve,
        t_open_ms, t_close_ms, t_dir, t_vol, t_open_p, t_sl, t_tp,
        t_close_p, t_reason, t_profit, t_bal,
    ) = res[:18]

    n = len(t_open_ms)
    if n == 0:
        return pd.DataFrame(columns=[
            "Trade_No", "Open_Time", "Open_Time_UTC", "Close_Time", "Close_Time_UTC",
            "Dir", "Type", "Volume", "Open_Price", "SL", "TP", "Close_Price",
            "Reason", "PnL", "Balance", "Risk_USD", "R_Mult", "Streak_Before",
        ])

    open_dt = pd.to_datetime(np.asarray(t_open_ms, dtype=np.int64), unit="ms")
    close_dt = pd.to_datetime(np.asarray(t_close_ms, dtype=np.int64), unit="ms")
    dir_arr = np.asarray(t_dir, dtype=np.int64)
    vol_arr = np.asarray(t_vol, dtype=np.float64)
    op_arr = np.asarray(t_open_p, dtype=np.float64)
    sl_arr = np.asarray(t_sl, dtype=np.float64)
    tp_arr = np.asarray(t_tp, dtype=np.float64)
    cp_arr = np.asarray(t_close_p, dtype=np.float64)
    rsn_arr = np.asarray(t_reason, dtype=np.int64)
    pnl_arr = np.asarray(t_profit, dtype=np.float64)
    bal_arr = np.asarray(t_bal, dtype=np.float64)

    risk_usd = np.abs(op_arr - sl_arr) * vol_arr * float(contract_size)
    r_mult = np.where(risk_usd > 1e-6, pnl_arr / risk_usd, 0.0)
    streaks = np.zeros(n, dtype=np.int64)
    cur_st = 0
    for i in range(n):
        streaks[i] = cur_st
        if pnl_arr[i] <= 0.0:
            cur_st += 1
        else:
            cur_st = 0

    return pd.DataFrame({
        "Trade_No": np.arange(1, n + 1, dtype=np.int64),
        "Open_Time": open_dt,
        "Open_Time_UTC": open_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Close_Time": close_dt,
        "Close_Time_UTC": close_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Dir": dir_arr,
        "Type": np.where(dir_arr == 1, "buy", "sell"),
        "Volume": vol_arr,
        "Open_Price": op_arr,
        "SL": sl_arr,
        "TP": tp_arr,
        "Close_Price": cp_arr,
        "Reason": [REASON_CODE_MAP.get(int(c), f"CODE_{int(c)}") for c in rsn_arr],
        "PnL": pnl_arr,
        "Balance": bal_arr,
        "Risk_USD": risk_usd,
        "R_Mult": r_mult,
        "Streak_Before": streaks,
    })


@njit(cache=False)
def simulate_arithmetic_grid_hedge(
    times_ms: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    step_price: float,
    init_lot: float = 0.01,
    lot_inc: float = 0.01,
    target_profit_usd: float = 1.0,
    contract_value_usd: float = 72463.76811594203,
    max_levels: int = 0,
    initial_balance: float = 10000.0,
    start_min: int = 65,
    end_min: int = 1435,
    commission_per_lot: float = 0.0,
    swap_long_per_lot: float = 0.0,
    swap_short_per_lot: float = 0.0,
    swap_triple_dow: int = 2,
    record_cycles: bool = True,
    max_plot_pts: int = 1500,
):
    """
    Full-Tick Numba Engine for Symmetric Arithmetic Grid Hedge (Đối xứng 2 chiều):
    - Strictly enforces Session Lock (`start_min`..`end_min`, Mon-Fri, default 01:05-23:55).
    - Cycle Init: simultaneously opens BUY `init_lot` @ Ask & SELL `init_lot` @ Bid, sets `EquityA = current Equity`.
    - Arithmetic Grid Add (independent per side, `max_levels=0` => unlimited):
        * Price up:   `Bid >= last_sell_open + step_price` -> open SELL `init_lot + sell_lv * lot_inc`
        * Price down: `Ask <= last_buy_open  - step_price` -> open BUY  `init_lot + buy_lv  * lot_inc`
    - Cycle Close: `Equity - EquityA >= target_profit_usd` -> Close All & immediately start next cycle.
    - Uses O(1) scalar sums (`buy_lot_sum`, `buy_vp_sum`, `sell_lot_sum`, `sell_vp_sum`) so 30M+ ticks run in < 0.3s.
    """
    n_ticks = len(times_ms)
    cap = 50000 if record_cycles else 1
    c_id = np.empty(cap, dtype=np.int64)
    c_open_ms = np.empty(cap, dtype=np.int64)
    c_close_ms = np.empty(cap, dtype=np.int64)
    c_open_p = np.empty(cap, dtype=np.float64)
    c_close_p = np.empty(cap, dtype=np.float64)
    c_buy_lv = np.empty(cap, dtype=np.int64)
    c_sell_lv = np.empty(cap, dtype=np.int64)
    c_buy_lot = np.empty(cap, dtype=np.float64)
    c_sell_lot = np.empty(cap, dtype=np.float64)
    c_pnl = np.empty(cap, dtype=np.float64)
    c_max_dd = np.empty(cap, dtype=np.float64)
    c_bal = np.empty(cap, dtype=np.float64)

    n_pts = max(2, min(max_plot_pts, n_ticks if n_ticks > 0 else 2))
    plot_step = max(1, n_ticks // n_pts)
    h_cap = (n_ticks // plot_step) + 4
    h_t = np.empty(h_cap, dtype=np.int64)
    h_bal = np.empty(h_cap, dtype=np.float64)
    h_eq = np.empty(h_cap, dtype=np.float64)
    h_dd = np.empty(h_cap, dtype=np.float64)
    h_n = 0

    balance = initial_balance
    peak_equity = initial_balance
    max_dd_usd = 0.0
    max_float_dd = 0.0
    gross_profit = 0.0
    gross_loss = 0.0
    wins = 0
    cycle_count = 0
    rec_n = 0

    max_buy_lv_seen = 0
    max_sell_lv_seen = 0
    max_total_lot_seen = 0.0

    cycle_active = False
    cycle_open_ms = np.int64(0)
    cycle_open_p = 0.0
    equity_a = initial_balance
    buy_lv = 0
    sell_lv = 0
    buy_lot_sum = 0.0
    buy_vp_sum = 0.0
    sell_lot_sum = 0.0
    sell_vp_sum = 0.0
    last_buy_open = 0.0
    last_sell_open = 0.0
    cycle_swap = 0.0
    cycle_max_dd = 0.0

    cur_day = np.int64(-1)
    last_floating = 0.0

    for i in range(n_ticks):
        ts = times_ms[i]
        bid = bids[i]
        ask = asks[i]

        day = ts // 86_400_000
        if day != cur_day:
            if cur_day >= 0 and cycle_active and (swap_long_per_lot != 0.0 or swap_short_per_lot != 0.0):
                prev_dow = (cur_day + 3) % 7
                swap_mult = 3.0 if prev_dow == swap_triple_dow else 1.0
                cycle_swap += (swap_long_per_lot * buy_lot_sum + swap_short_per_lot * sell_lot_sum) * swap_mult
            cur_day = day

        in_sess = is_in_session(ts, start_min, end_min)

        if not cycle_active:
            if in_sess:
                cycle_active = True
                cycle_open_ms = ts
                cycle_open_p = 0.5 * (bid + ask)
                buy_lv = 1
                sell_lv = 1
                buy_lot_sum = init_lot
                buy_vp_sum = init_lot * ask
                sell_lot_sum = init_lot
                sell_vp_sum = init_lot * bid
                last_buy_open = ask
                last_sell_open = bid
                cycle_swap = 0.0
                cycle_max_dd = 0.0
                if buy_lv > max_buy_lv_seen:
                    max_buy_lv_seen = buy_lv
                if sell_lv > max_sell_lv_seen:
                    max_sell_lv_seen = sell_lv
                tot_l = buy_lot_sum + sell_lot_sum
                if tot_l > max_total_lot_seen:
                    max_total_lot_seen = tot_l
                floating = (
                    (bid * buy_lot_sum - buy_vp_sum) + (sell_vp_sum - ask * sell_lot_sum)
                ) * contract_value_usd - tot_l * commission_per_lot + cycle_swap
                equity_a = balance
                last_floating = floating
            continue

        tot_l = buy_lot_sum + sell_lot_sum
        floating = (
            (bid * buy_lot_sum - buy_vp_sum) + (sell_vp_sum - ask * sell_lot_sum)
        ) * contract_value_usd - tot_l * commission_per_lot + cycle_swap
        last_floating = floating
        equity = balance + floating

        if equity > peak_equity:
            peak_equity = equity
        dd_peak = peak_equity - equity
        if dd_peak > max_dd_usd:
            max_dd_usd = dd_peak

        float_dd = equity - balance
        if float_dd < max_float_dd:
            max_float_dd = float_dd
        if float_dd < cycle_max_dd:
            cycle_max_dd = float_dd

        if (i % plot_step == 0 or i == n_ticks - 1) and h_n < h_cap:
            h_t[h_n] = ts
            h_bal[h_n] = balance
            h_eq[h_n] = equity
            h_dd[h_n] = float_dd
            h_n += 1

        if not in_sess:
            continue

        # 1. Close All & immediately start new cycle when Equity - EquityA >= target_profit_usd
        if equity - equity_a >= target_profit_usd:
            pnl_cycle = equity - balance
            balance = equity
            cycle_count += 1
            if pnl_cycle >= 0.0:
                gross_profit += pnl_cycle
                wins += 1
            else:
                gross_loss += -pnl_cycle

            if record_cycles and rec_n < cap:
                c_id[rec_n] = cycle_count
                c_open_ms[rec_n] = cycle_open_ms
                c_close_ms[rec_n] = ts
                c_open_p[rec_n] = cycle_open_p
                c_close_p[rec_n] = 0.5 * (bid + ask)
                c_buy_lv[rec_n] = buy_lv
                c_sell_lv[rec_n] = sell_lv
                c_buy_lot[rec_n] = buy_lot_sum
                c_sell_lot[rec_n] = sell_lot_sum
                c_pnl[rec_n] = pnl_cycle
                c_max_dd[rec_n] = cycle_max_dd
                c_bal[rec_n] = balance
                rec_n += 1

            # Immediately open next cycle on same in-session tick
            cycle_open_ms = ts
            cycle_open_p = 0.5 * (bid + ask)
            buy_lv = 1
            sell_lv = 1
            buy_lot_sum = init_lot
            buy_vp_sum = init_lot * ask
            sell_lot_sum = init_lot
            sell_vp_sum = init_lot * bid
            last_buy_open = ask
            last_sell_open = bid
            cycle_swap = 0.0
            cycle_max_dd = 0.0
            tot_l = buy_lot_sum + sell_lot_sum
            new_float = (
                (bid * buy_lot_sum - buy_vp_sum) + (sell_vp_sum - ask * sell_lot_sum)
            ) * contract_value_usd - tot_l * commission_per_lot
            equity_a = balance
            last_floating = new_float
            continue

        # 2. Price Up -> Add Arithmetic SELL level
        if bid >= last_sell_open + step_price and (max_levels == 0 or sell_lv < max_levels):
            new_lot = init_lot + sell_lv * lot_inc
            sell_lv += 1
            sell_lot_sum += new_lot
            sell_vp_sum += new_lot * bid
            last_sell_open = bid
            if sell_lv > max_sell_lv_seen:
                max_sell_lv_seen = sell_lv
            tot_l = buy_lot_sum + sell_lot_sum
            if tot_l > max_total_lot_seen:
                max_total_lot_seen = tot_l

        # 3. Price Down -> Add Arithmetic BUY level
        if ask <= last_buy_open - step_price and (max_levels == 0 or buy_lv < max_levels):
            new_lot = init_lot + buy_lv * lot_inc
            buy_lv += 1
            buy_lot_sum += new_lot
            buy_vp_sum += new_lot * ask
            last_buy_open = ask
            if buy_lv > max_buy_lv_seen:
                max_buy_lv_seen = buy_lv
            tot_l = buy_lot_sum + sell_lot_sum
            if tot_l > max_total_lot_seen:
                max_total_lot_seen = tot_l

    net_realized = balance - initial_balance
    final_equity = balance + (last_floating if cycle_active else 0.0)
    net_equity = final_equity - initial_balance
    rf = (net_realized / max_dd_usd) if max_dd_usd > 1e-9 else 0.0
    pf = (gross_profit / gross_loss) if gross_loss > 1e-9 else (99.99 if gross_profit > 0.0 else 0.0)
    wr = (100.0 * wins / cycle_count) if cycle_count > 0 else 0.0

    return (
        net_realized,
        net_equity,
        max_dd_usd,
        abs(max_float_dd),
        rf,
        pf,
        cycle_count,
        wr,
        max_buy_lv_seen,
        max_sell_lv_seen,
        max_total_lot_seen,
        last_floating if cycle_active else 0.0,
        h_t[:h_n],
        h_bal[:h_n],
        h_eq[:h_n],
        h_dd[:h_n],
        c_id[:rec_n],
        c_open_ms[:rec_n],
        c_close_ms[:rec_n],
        c_open_p[:rec_n],
        c_close_p[:rec_n],
        c_buy_lv[:rec_n],
        c_sell_lv[:rec_n],
        c_buy_lot[:rec_n],
        c_sell_lot[:rec_n],
        c_pnl[:rec_n],
        c_max_dd[:rec_n],
        c_bal[:rec_n],
    )


def grid_hedge_result_to_df(res: tuple):
    """
    Canonical converter from `simulate_arithmetic_grid_hedge(...)` 28-tuple
    to a tz-naive DataFrame with real UTC timestamps (`Open_Time_UTC`, `Close_Time_UTC`).
    """
    import pandas as pd

    if not isinstance(res, tuple) or len(res) < 28:
        raise ValueError(
            f"[grid_hedge_result_to_df] Expected 28-element tuple from simulate_arithmetic_grid_hedge, got {type(res).__name__}"
        )

    (
        _net_r, _net_eq, _mdd, _mfdd, _rf, _pf, _n_cyc, _wr,
        _mblv, _mslv, _mlot, _u_pnl,
        _ht, _hb, _he, _hd,
        c_id, c_open_ms, c_close_ms, c_open_p, c_close_p,
        c_buy_lv, c_sell_lv, c_buy_lot, c_sell_lot, c_pnl, c_max_dd, c_bal,
    ) = res[:28]

    n = len(c_id)
    if n == 0:
        return pd.DataFrame(columns=[
            "Cycle", "Open_Time", "Open_Time_UTC", "Close_Time", "Close_Time_UTC",
            "Type", "Open_Price", "Close_Price", "BuyLv", "SellLv",
            "BuyLot", "SellLot", "Reason", "PnL", "Cycle_Max_DD", "Balance",
        ])

    open_dt = pd.to_datetime(np.asarray(c_open_ms, dtype=np.int64), unit="ms")
    close_dt = pd.to_datetime(np.asarray(c_close_ms, dtype=np.int64), unit="ms")

    return pd.DataFrame({
        "Cycle": np.asarray(c_id, dtype=np.int64),
        "Open_Time": open_dt,
        "Open_Time_UTC": open_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Close_Time": close_dt,
        "Close_Time_UTC": close_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Type": ["hedge"] * n,
        "Open_Price": np.asarray(c_open_p, dtype=np.float64),
        "Close_Price": np.asarray(c_close_p, dtype=np.float64),
        "BuyLv": np.asarray(c_buy_lv, dtype=np.int64),
        "SellLv": np.asarray(c_sell_lv, dtype=np.int64),
        "BuyLot": np.round(np.asarray(c_buy_lot, dtype=np.float64), 2),
        "SellLot": np.round(np.asarray(c_sell_lot, dtype=np.float64), 2),
        "Reason": ["TARGET_PROFIT"] * n,
        "PnL": np.round(np.asarray(c_pnl, dtype=np.float64), 2),
        "Cycle_Max_DD": np.round(np.asarray(c_max_dd, dtype=np.float64), 2),
        "Balance": np.round(np.asarray(c_bal, dtype=np.float64), 2),
    })


@njit(cache=False)
def _trace_grid_hedge_events_nb(
    times_ms: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    step_price: float,
    init_lot: float = 0.01,
    lot_inc: float = 0.01,
    target_profit_usd: float = 1.0,
    contract_value_usd: float = 72463.76811594203,
    max_levels: int = 0,
    initial_balance: float = 10000.0,
    start_min: int = 65,
    end_min: int = 1435,
    commission_per_lot: float = 0.0,
    swap_long_per_lot: float = 0.0,
    swap_short_per_lot: float = 0.0,
    swap_triple_dow: int = 2,
    max_events: int = 100,
):
    """
    Records the first `max_events` individual order actions (INIT_BUY=1, INIT_SELL=2,
    ADD_BUY=3, ADD_SELL=4, CLOSE_ALL=5) with 1:1 parity to `simulate_arithmetic_grid_hedge`.
    Stops immediately once `ev_n >= max_events` (< 1 ms runtime).
    """
    n_ticks = len(times_ms)
    cap = max(1, max_events)
    ev_cyc = np.empty(cap, dtype=np.int64)
    ev_ms = np.empty(cap, dtype=np.int64)
    ev_act = np.empty(cap, dtype=np.int8)   # 1=INIT_BUY, 2=INIT_SELL, 3=ADD_BUY, 4=ADD_SELL, 5=CLOSE_ALL
    ev_lot = np.empty(cap, dtype=np.float64)
    ev_prc = np.empty(cap, dtype=np.float64)
    ev_ref = np.empty(cap, dtype=np.float64)
    ev_blv = np.empty(cap, dtype=np.int64)
    ev_slv = np.empty(cap, dtype=np.int64)
    ev_eqa = np.empty(cap, dtype=np.float64)
    ev_eq = np.empty(cap, dtype=np.float64)
    ev_bal = np.empty(cap, dtype=np.float64)
    ev_pnl = np.empty(cap, dtype=np.float64)
    ev_n = 0

    balance = initial_balance
    cycle_id = 0
    cycle_active = False
    equity_a = initial_balance
    buy_lv = 0
    sell_lv = 0
    buy_lot_sum = 0.0
    buy_vp_sum = 0.0
    sell_lot_sum = 0.0
    sell_vp_sum = 0.0
    last_buy_open = 0.0
    last_sell_open = 0.0
    cycle_swap = 0.0
    cur_day = np.int64(-1)

    for i in range(n_ticks):
        if ev_n >= cap:
            break
        ts = times_ms[i]
        bid = bids[i]
        ask = asks[i]

        day = ts // 86_400_000
        if day != cur_day:
            if cur_day >= 0 and cycle_active and (swap_long_per_lot != 0.0 or swap_short_per_lot != 0.0):
                prev_dow = (cur_day + 3) % 7
                swap_mult = 3.0 if prev_dow == swap_triple_dow else 1.0
                cycle_swap += (swap_long_per_lot * buy_lot_sum + swap_short_per_lot * sell_lot_sum) * swap_mult
            cur_day = day

        in_sess = is_in_session(ts, start_min, end_min)

        if not cycle_active:
            if in_sess:
                cycle_active = True
                cycle_id += 1
                buy_lv = 1
                sell_lv = 1
                buy_lot_sum = init_lot
                buy_vp_sum = init_lot * ask
                sell_lot_sum = init_lot
                sell_vp_sum = init_lot * bid
                last_buy_open = ask
                last_sell_open = bid
                cycle_swap = 0.0
                tot_l = buy_lot_sum + sell_lot_sum
                floating = (
                    (bid * buy_lot_sum - buy_vp_sum) + (sell_vp_sum - ask * sell_lot_sum)
                ) * contract_value_usd - tot_l * commission_per_lot
                equity_a = balance
                eq_after_buy = balance + (bid - ask) * init_lot * contract_value_usd - init_lot * commission_per_lot
                eq_after_both = balance + floating
                # Log INIT_BUY (spread of BUY only)
                if ev_n < cap:
                    ev_cyc[ev_n] = cycle_id; ev_ms[ev_n] = ts; ev_act[ev_n] = 1
                    ev_lot[ev_n] = init_lot; ev_prc[ev_n] = ask; ev_ref[ev_n] = 0.0
                    ev_blv[ev_n] = 1; ev_slv[ev_n] = 0
                    ev_eqa[ev_n] = equity_a; ev_eq[ev_n] = eq_after_buy; ev_bal[ev_n] = balance; ev_pnl[ev_n] = 0.0
                    ev_n += 1
                # Log INIT_SELL (spread of BUY + SELL)
                if ev_n < cap:
                    ev_cyc[ev_n] = cycle_id; ev_ms[ev_n] = ts; ev_act[ev_n] = 2
                    ev_lot[ev_n] = init_lot; ev_prc[ev_n] = bid; ev_ref[ev_n] = 0.0
                    ev_blv[ev_n] = 1; ev_slv[ev_n] = 1
                    ev_eqa[ev_n] = equity_a; ev_eq[ev_n] = eq_after_both; ev_bal[ev_n] = balance; ev_pnl[ev_n] = 0.0
                    ev_n += 1
            continue

        tot_l = buy_lot_sum + sell_lot_sum
        floating = (
            (bid * buy_lot_sum - buy_vp_sum) + (sell_vp_sum - ask * sell_lot_sum)
        ) * contract_value_usd - tot_l * commission_per_lot + cycle_swap
        equity = balance + floating

        if not in_sess:
            continue

        # 1. Close All & immediately start new cycle
        if equity - equity_a >= target_profit_usd:
            pnl_cycle = equity - balance
            balance = equity
            if ev_n < cap:
                ev_cyc[ev_n] = cycle_id; ev_ms[ev_n] = ts; ev_act[ev_n] = 5
                ev_lot[ev_n] = tot_l; ev_prc[ev_n] = 0.5 * (bid + ask); ev_ref[ev_n] = equity - equity_a
                ev_blv[ev_n] = buy_lv; ev_slv[ev_n] = sell_lv
                ev_eqa[ev_n] = equity_a; ev_eq[ev_n] = equity; ev_bal[ev_n] = balance; ev_pnl[ev_n] = pnl_cycle
                ev_n += 1

            cycle_id += 1
            buy_lv = 1
            sell_lv = 1
            buy_lot_sum = init_lot
            buy_vp_sum = init_lot * ask
            sell_lot_sum = init_lot
            sell_vp_sum = init_lot * bid
            last_buy_open = ask
            last_sell_open = bid
            cycle_swap = 0.0
            tot_l = buy_lot_sum + sell_lot_sum
            new_float = (
                (bid * buy_lot_sum - buy_vp_sum) + (sell_vp_sum - ask * sell_lot_sum)
            ) * contract_value_usd - tot_l * commission_per_lot
            equity_a = balance
            eq_after_buy = balance + (bid - ask) * init_lot * contract_value_usd - init_lot * commission_per_lot
            eq_after_both = balance + new_float

            if ev_n < cap:
                ev_cyc[ev_n] = cycle_id; ev_ms[ev_n] = ts; ev_act[ev_n] = 1
                ev_lot[ev_n] = init_lot; ev_prc[ev_n] = ask; ev_ref[ev_n] = 0.0
                ev_blv[ev_n] = 1; ev_slv[ev_n] = 0
                ev_eqa[ev_n] = equity_a; ev_eq[ev_n] = eq_after_buy; ev_bal[ev_n] = balance; ev_pnl[ev_n] = 0.0
                ev_n += 1
            if ev_n < cap:
                ev_cyc[ev_n] = cycle_id; ev_ms[ev_n] = ts; ev_act[ev_n] = 2
                ev_lot[ev_n] = init_lot; ev_prc[ev_n] = bid; ev_ref[ev_n] = 0.0
                ev_blv[ev_n] = 1; ev_slv[ev_n] = 1
                ev_eqa[ev_n] = equity_a; ev_eq[ev_n] = eq_after_both; ev_bal[ev_n] = balance; ev_pnl[ev_n] = 0.0
                ev_n += 1
            continue

        # 2. Price Up -> Add Arithmetic SELL level
        if bid >= last_sell_open + step_price and (max_levels == 0 or sell_lv < max_levels):
            prev_ref = last_sell_open
            new_lot = init_lot + sell_lv * lot_inc
            sell_lv += 1
            sell_lot_sum += new_lot
            sell_vp_sum += new_lot * bid
            last_sell_open = bid
            if ev_n < cap:
                ev_cyc[ev_n] = cycle_id; ev_ms[ev_n] = ts; ev_act[ev_n] = 4
                ev_lot[ev_n] = new_lot; ev_prc[ev_n] = bid; ev_ref[ev_n] = prev_ref + step_price
                ev_blv[ev_n] = buy_lv; ev_slv[ev_n] = sell_lv
                ev_eqa[ev_n] = equity_a; ev_eq[ev_n] = equity; ev_bal[ev_n] = balance; ev_pnl[ev_n] = 0.0
                ev_n += 1

        # 3. Price Down -> Add Arithmetic BUY level
        if ask <= last_buy_open - step_price and (max_levels == 0 or buy_lv < max_levels):
            prev_ref = last_buy_open
            new_lot = init_lot + buy_lv * lot_inc
            buy_lv += 1
            buy_lot_sum += new_lot
            buy_vp_sum += new_lot * ask
            last_buy_open = ask
            if ev_n < cap:
                ev_cyc[ev_n] = cycle_id; ev_ms[ev_n] = ts; ev_act[ev_n] = 3
                ev_lot[ev_n] = new_lot; ev_prc[ev_n] = ask; ev_ref[ev_n] = prev_ref - step_price
                ev_blv[ev_n] = buy_lv; ev_slv[ev_n] = sell_lv
                ev_eqa[ev_n] = equity_a; ev_eq[ev_n] = equity; ev_bal[ev_n] = balance; ev_pnl[ev_n] = 0.0
                ev_n += 1

    return (
        ev_cyc[:ev_n], ev_ms[:ev_n], ev_act[:ev_n], ev_lot[:ev_n], ev_prc[:ev_n],
        ev_ref[:ev_n], ev_blv[:ev_n], ev_slv[:ev_n], ev_eqa[:ev_n], ev_eq[:ev_n],
        ev_bal[:ev_n], ev_pnl[:ev_n],
    )


def trace_arithmetic_grid_hedge_events(
    times_ms: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    *,
    step_price: float,
    init_lot: float = 0.01,
    lot_inc: float = 0.01,
    target_profit_usd: float = 1.0,
    contract_value_usd: float = 72463.76811594203,
    max_levels: int = 0,
    initial_balance: float = 10000.0,
    start_min: int = 65,
    end_min: int = 1435,
    commission_per_lot: float = 0.0,
    swap_long_per_lot: float = 0.0,
    swap_short_per_lot: float = 0.0,
    swap_triple_dow: int = 2,
    max_events: int = 100,
    price_digits: int = 5,
):
    """Return a readable audit DataFrame of the first `max_events` individual Grid Hedge actions."""
    import pandas as pd

    (
        ev_cyc, ev_ms, ev_act, ev_lot, ev_prc, ev_ref,
        ev_blv, ev_slv, ev_eqa, ev_eq, ev_bal, ev_pnl,
    ) = _trace_grid_hedge_events_nb(
        times_ms, bids, asks,
        float(step_price), float(init_lot), float(lot_inc), float(target_profit_usd),
        float(contract_value_usd), int(max_levels), float(initial_balance),
        int(start_min), int(end_min), float(commission_per_lot),
        float(swap_long_per_lot), float(swap_short_per_lot), int(swap_triple_dow),
        int(max_events),
    )

    n = len(ev_cyc)
    if n == 0:
        return pd.DataFrame(columns=[
            "#", "Cycle", "Time_UTC", "Action", "Side", "Lot", "Price",
            "BuyLv", "SellLv", "EquityA", "Equity", "dEq_vs_EqA", "Balance", "Note",
        ])

    dt_s = pd.to_datetime(np.asarray(ev_ms, dtype=np.int64), unit="ms").strftime("%Y-%m-%d %H:%M:%S")
    act_map = {1: "INIT_BUY", 2: "INIT_SELL", 3: "ADD_BUY", 4: "ADD_SELL", 5: "CLOSE_ALL"}
    side_map = {1: "BUY", 2: "SELL", 3: "BUY", 4: "SELL", 5: "ALL"}
    fmt = f"{{:.{int(price_digits)}f}}"

    actions, sides, notes = [], [], []
    for k in range(n):
        a = int(ev_act[k])
        actions.append(act_map.get(a, str(a)))
        sides.append(side_map.get(a, ""))
        if a == 1:
            notes.append(f"Khởi tạo vòng #{int(ev_cyc[k])}: BUY {ev_lot[k]:.2f} @ Ask")
        elif a == 2:
            notes.append(f"Khởi tạo vòng #{int(ev_cyc[k])}: SELL {ev_lot[k]:.2f} @ Bid (EqA={ev_eqa[k]:.2f})")
        elif a == 3:
            notes.append(f"Giá giảm: Ask <= {fmt.format(ev_ref[k])} -> nhồi BUY tầng {int(ev_blv[k])} ({ev_lot[k]:.2f})")
        elif a == 4:
            notes.append(f"Giá tăng: Bid >= {fmt.format(ev_ref[k])} -> nhồi SELL tầng {int(ev_slv[k])} ({ev_lot[k]:.2f})")
        else:
            notes.append(f"Close All (Eq-EqA={ev_ref[k]:+.2f}$ >= {target_profit_usd:.2f}$ | PnL={ev_pnl[k]:+.2f}$)")

    return pd.DataFrame({
        "#": np.arange(1, n + 1, dtype=np.int64),
        "Cycle": np.asarray(ev_cyc, dtype=np.int64),
        "Time_UTC": dt_s,
        "Action": actions,
        "Side": sides,
        "Lot": np.round(np.asarray(ev_lot, dtype=np.float64), 2),
        "Price": np.round(np.asarray(ev_prc, dtype=np.float64), int(price_digits)),
        "BuyLv": np.asarray(ev_blv, dtype=np.int64),
        "SellLv": np.asarray(ev_slv, dtype=np.int64),
        "EquityA": np.round(np.asarray(ev_eqa, dtype=np.float64), 2),
        "Equity": np.round(np.asarray(ev_eq, dtype=np.float64), 2),
        "dEq_vs_EqA": np.round(np.asarray(ev_eq, dtype=np.float64) - np.asarray(ev_eqa, dtype=np.float64), 2),
        "Balance": np.round(np.asarray(ev_bal, dtype=np.float64), 2),
        "Note": notes,
    })


# Re-export Crypto Netting DCA engine for unified `ea_core.exec_numba` access
from .crypto_dca import (  # noqa: E402,F401
    round_qty_step,
    simulate_crypto_dca_netting,
    crypto_dca_result_to_df,
    CryptoDCANettingEngine,
    trace_crypto_dca_events,
)




