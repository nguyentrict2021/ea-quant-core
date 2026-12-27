from __future__ import annotations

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
                pnl = (close_p - pos_entry) * pos_dir * pos_lot * contract_size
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

        # 2. Closed-bar evaluation inside open market (SL bar-close runs even outside session)
        if pending_bar_eval and mkt_open and (not fri_cut) and b >= min_warmup:
            pending_bar_eval = False

            # 2a. Optional SL on Bar Close (always active while market is open)
            if sl_on_bar_close and pos_dir != 0 and (not pos_be_done) and (not pos_trail_active) and pos_sl > 0.0:
                c_closed = bar_closes[b - 1]
                sl_bar_hit = (pos_dir == 1 and c_closed <= pos_sl) or (pos_dir == -1 and c_closed >= pos_sl)
                if sl_bar_hit:
                    close_p = bid if pos_dir == 1 else ask
                    pnl = (close_p - pos_entry) * pos_dir * pos_lot * contract_size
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

                    if sl_ok and sl_dist > 0.0 and min_ok and cap_ok and sl_sd > 0.0:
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

        floating = 0.0
        if pos_dir == 1:
            floating = (bid - pos_entry) * pos_lot * contract_size
        elif pos_dir == -1:
            floating = (pos_entry - ask) * pos_lot * contract_size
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
        pnl = (close_p - pos_entry) * pos_dir * pos_lot * contract_size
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
