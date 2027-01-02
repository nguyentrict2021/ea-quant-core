"""
Crypto Netting DCA / Martingale Engine (Colab Numba Backtest + Web Realtime Live 1:1 Parity).

Supports BOTH SHORT (side=-1) and LONG (side=+1) with:
- Netting position (all DCA entries merge into a single `total_qty` and weighted `avg_price`).
- Dynamic percentage step from last entry price (`step_pct`, e.g., +3% for SHORT / -3% for LONG).
- Exponential quantity scaling (`init_qty * (qty_mult ** level)`) rounded to `qty_step`.
- Take Profit percentage from weighted `avg_price` (`tp_pct`, e.g., -1% for SHORT / +1% for LONG).
- Crypto exchange fee model (`fee_pct` per side on notional `qty * price`, zero artificial spread).
- Optional `max_levels` (0 = unlimited) and `stop_loss_pct` (0.0 = disabled).
- Default 24/7 session (`start_min=0, end_min=1440`) for `*USDT` crypto markets.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from .compat import jit_optional as njit
from .risk import is_in_session


@njit(cache=False)
def round_qty_step(qty: float, qty_step: float) -> float:
    """Round coin quantity to exchange `qty_step` (0.0 = no rounding)."""
    if qty_step <= 0.0:
        return qty
    steps = np.floor((qty / qty_step) + 0.5)
    if steps < 1.0:
        steps = 1.0
    return steps * qty_step


@njit(cache=False)
def simulate_crypto_dca_netting(
    times_ms: np.ndarray,
    prices: np.ndarray,
    side: int = -1,
    init_qty: float = 1.0,
    step_pct: float = 3.0,
    qty_mult: float = 1.3,
    tp_pct: float = 1.0,
    fee_pct: float = 0.05,
    qty_step: float = 0.1,
    max_levels: int = 0,
    stop_loss_pct: float = 0.0,
    initial_balance: float = 1000.0,
    start_min: int = 0,
    end_min: int = 1440,
    record_cycles: bool = True,
    max_plot_pts: int = 1500,
):
    """
    Full-Tick Numba Engine for 1-Way Crypto Netting DCA (SHORT=-1 or LONG=+1).
    All parameters are dynamic inputs (zero hardcoded constants).
    Returns a 29-element tuple compatible with `crypto_dca_result_to_df(res)`.
    """
    n_ticks = len(times_ms)
    s_dir = -1 if side < 0 else 1
    step_frac = step_pct / 100.0
    tp_frac = tp_pct / 100.0
    sl_frac = stop_loss_pct / 100.0
    fee_rate = fee_pct / 100.0

    cap = 50000 if record_cycles else 1
    c_id = np.empty(cap, dtype=np.int64)
    c_open_ms = np.empty(cap, dtype=np.int64)
    c_close_ms = np.empty(cap, dtype=np.int64)
    c_side = np.empty(cap, dtype=np.int8)
    c_levels = np.empty(cap, dtype=np.int64)
    c_qty = np.empty(cap, dtype=np.float64)
    c_init_p = np.empty(cap, dtype=np.float64)
    c_avg_p = np.empty(cap, dtype=np.float64)
    c_close_p = np.empty(cap, dtype=np.float64)
    c_fees = np.empty(cap, dtype=np.float64)
    c_pnl = np.empty(cap, dtype=np.float64)
    c_max_dd = np.empty(cap, dtype=np.float64)
    c_bal = np.empty(cap, dtype=np.float64)
    c_reason = np.empty(cap, dtype=np.int8)  # 1=TP, 2=SL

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
    total_fees_paid = 0.0
    wins = 0
    cycle_count = 0
    rec_n = 0

    max_lv_seen = 0
    max_qty_seen = 0.0
    max_notional_seen = 0.0

    pos_active = False
    cycle_open_ms = np.int64(0)
    cycle_init_p = 0.0
    level = 0
    total_qty = 0.0
    avg_price = 0.0
    last_entry_price = 0.0
    cycle_open_fees = 0.0
    cycle_max_dd = 0.0
    last_floating = 0.0

    for i in range(n_ticks):
        ts = times_ms[i]
        px = prices[i]
        if px <= 0.0:
            continue

        in_sess = is_in_session(ts, start_min, end_min)

        if not pos_active:
            if in_sess:
                q0 = round_qty_step(init_qty, qty_step)
                f0 = q0 * px * fee_rate
                pos_active = True
                cycle_open_ms = ts
                cycle_init_p = px
                level = 1
                total_qty = q0
                avg_price = px
                last_entry_price = px
                cycle_open_fees = f0
                cycle_max_dd = 0.0
                if level > max_lv_seen:
                    max_lv_seen = level
                if total_qty > max_qty_seen:
                    max_qty_seen = total_qty
                nt = total_qty * px
                if nt > max_notional_seen:
                    max_notional_seen = nt
                last_floating = -f0 - (total_qty * px * fee_rate)
            continue

        est_close_fee = total_qty * px * fee_rate
        floating = s_dir * (px - avg_price) * total_qty - cycle_open_fees - est_close_fee
        last_floating = floating
        equity = balance + floating

        if equity > peak_equity:
            peak_equity = equity
        dd_peak = peak_equity - equity
        if dd_peak > max_dd_usd:
            max_dd_usd = dd_peak

        if floating < max_float_dd:
            max_float_dd = floating
        if floating < cycle_max_dd:
            cycle_max_dd = floating

        if (i % plot_step == 0 or i == n_ticks - 1) and h_n < h_cap:
            h_t[h_n] = ts
            h_bal[h_n] = balance
            h_eq[h_n] = equity
            h_dd[h_n] = floating
            h_n += 1

        if not in_sess:
            continue

        # 1. Check Take Profit (or optional Stop Loss) relative to weighted avg_price
        hit_tp = False
        hit_sl = False
        if s_dir == -1:
            if px <= avg_price * (1.0 - tp_frac):
                hit_tp = True
            elif sl_frac > 0.0 and px >= avg_price * (1.0 + sl_frac):
                hit_sl = True
        else:
            if px >= avg_price * (1.0 + tp_frac):
                hit_tp = True
            elif sl_frac > 0.0 and px <= avg_price * (1.0 - sl_frac):
                hit_sl = True

        if hit_tp or hit_sl:
            tot_c_fee = cycle_open_fees + est_close_fee
            pnl_cycle = s_dir * (px - avg_price) * total_qty - tot_c_fee
            balance += pnl_cycle
            total_fees_paid += tot_c_fee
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
                c_side[rec_n] = s_dir
                c_levels[rec_n] = level
                c_qty[rec_n] = total_qty
                c_init_p[rec_n] = cycle_init_p
                c_avg_p[rec_n] = avg_price
                c_close_p[rec_n] = px
                c_fees[rec_n] = tot_c_fee
                c_pnl[rec_n] = pnl_cycle
                c_max_dd[rec_n] = cycle_max_dd
                c_bal[rec_n] = balance
                c_reason[rec_n] = 1 if hit_tp else 2
                rec_n += 1

            # Immediately start next cycle on same tick
            q0 = round_qty_step(init_qty, qty_step)
            f0 = q0 * px * fee_rate
            cycle_open_ms = ts
            cycle_init_p = px
            level = 1
            total_qty = q0
            avg_price = px
            last_entry_price = px
            cycle_open_fees = f0
            cycle_max_dd = 0.0
            last_floating = -f0 - (total_qty * px * fee_rate)
            continue

        # 2. Check DCA Add condition (step_pct from last_entry_price)
        can_add = (max_levels == 0) or (level < max_levels)
        if can_add:
            need_add = False
            if s_dir == -1 and px >= last_entry_price * (1.0 + step_frac):
                need_add = True
            elif s_dir == 1 and px <= last_entry_price * (1.0 - step_frac):
                need_add = True

            if need_add:
                add_q = round_qty_step(init_qty * (qty_mult ** level), qty_step)
                new_tot_q = total_qty + add_q
                avg_price = (total_qty * avg_price + add_q * px) / new_tot_q
                total_qty = new_tot_q
                last_entry_price = px
                level += 1
                cycle_open_fees += add_q * px * fee_rate
                if level > max_lv_seen:
                    max_lv_seen = level
                if total_qty > max_qty_seen:
                    max_qty_seen = total_qty
                nt = total_qty * px
                if nt > max_notional_seen:
                    max_notional_seen = nt

    net_realized = balance - initial_balance
    final_equity = balance + (last_floating if pos_active else 0.0)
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
        max_lv_seen,
        max_qty_seen,
        max_notional_seen,
        total_fees_paid,
        last_floating if pos_active else 0.0,
        h_t[:h_n],
        h_bal[:h_n],
        h_eq[:h_n],
        h_dd[:h_n],
        c_id[:rec_n],
        c_open_ms[:rec_n],
        c_close_ms[:rec_n],
        c_side[:rec_n],
        c_levels[:rec_n],
        c_qty[:rec_n],
        c_init_p[:rec_n],
        c_avg_p[:rec_n],
        c_close_p[:rec_n],
        c_fees[:rec_n],
        c_pnl[:rec_n],
        c_max_dd[:rec_n],
        c_bal[:rec_n],
        c_reason[:rec_n],
    )


def crypto_dca_result_to_df(res: tuple, *, symbol: str = ""):
    """Convert 31-tuple from `simulate_crypto_dca_netting(...)` to a tz-naive DataFrame."""
    import pandas as pd

    if not isinstance(res, tuple) or len(res) < 31:
        raise ValueError(f"[crypto_dca_result_to_df] Expected 31-element tuple, got len={len(res) if isinstance(res, tuple) else 'N/A'}")

    (
        _nr, _ne, _mdd, _mfdd, _rf, _pf, _nc, _wr,
        _mlv, _mq, _mnt, _tfees, _upnl,
        _ht, _hb, _he, _hd,
        c_id, c_open_ms, c_close_ms, c_side, c_levels, c_qty,
        c_init_p, c_avg_p, c_close_p, c_fees, c_pnl, c_max_dd, c_bal, c_reason,
    ) = res[:31]

    n = len(c_id)
    cols = [
        "Cycle", "Open_Time", "Open_Time_UTC", "Close_Time", "Close_Time_UTC",
        "Type", "Levels", "Total_Qty", "Init_Price", "Avg_Price", "Close_Price",
        "Fees", "PnL", "Cycle_Max_DD", "Balance", "Reason",
    ]
    if symbol:
        cols.insert(1, "Symbol")
    if n == 0:
        return pd.DataFrame(columns=cols)

    open_dt = pd.to_datetime(np.asarray(c_open_ms, dtype=np.int64), unit="ms")
    close_dt = pd.to_datetime(np.asarray(c_close_ms, dtype=np.int64), unit="ms")
    side_arr = np.asarray(c_side, dtype=np.int64)
    rsn_arr = np.asarray(c_reason, dtype=np.int64)

    data = {
        "Cycle": np.asarray(c_id, dtype=np.int64),
        "Open_Time": open_dt,
        "Open_Time_UTC": open_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Close_Time": close_dt,
        "Close_Time_UTC": close_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Type": np.where(side_arr < 0, "short", "long"),
        "Levels": np.asarray(c_levels, dtype=np.int64),
        "Total_Qty": np.round(np.asarray(c_qty, dtype=np.float64), 6),
        "Init_Price": np.asarray(c_init_p, dtype=np.float64),
        "Avg_Price": np.asarray(c_avg_p, dtype=np.float64),
        "Close_Price": np.asarray(c_close_p, dtype=np.float64),
        "Fees": np.round(np.asarray(c_fees, dtype=np.float64), 4),
        "PnL": np.round(np.asarray(c_pnl, dtype=np.float64), 4),
        "Cycle_Max_DD": np.round(np.asarray(c_max_dd, dtype=np.float64), 4),
        "Balance": np.round(np.asarray(c_bal, dtype=np.float64), 4),
        "Reason": np.where(rsn_arr == 1, "TP_AVG", "SL_AVG"),
    }
    df = pd.DataFrame(data)
    if symbol:
        df.insert(1, "Symbol", str(symbol).strip().upper())
    return df


class CryptoDCANettingEngine:
    """
    Pure-Python Stateful Realtime Engine for Web Live / Browser execution.
    Mathematically 1:1 identical to `simulate_crypto_dca_netting(...)` in Colab.
    """

    def __init__(
        self,
        *,
        symbol: str = "XRPUSDT",
        side: int = -1,
        init_qty: float = 1.0,
        step_pct: float = 3.0,
        qty_mult: float = 1.3,
        tp_pct: float = 1.0,
        fee_pct: float = 0.05,
        qty_step: float = 0.1,
        max_levels: int = 0,
        stop_loss_pct: float = 0.0,
        initial_balance: float = 1000.0,
        start_min: int = 0,
        end_min: int = 1440,
    ):
        self.symbol = str(symbol).strip().upper()
        self.side = -1 if int(side) < 0 else 1
        self.init_qty = float(init_qty)
        self.step_pct = float(step_pct)
        self.qty_mult = float(qty_mult)
        self.tp_pct = float(tp_pct)
        self.fee_pct = float(fee_pct)
        self.qty_step = float(qty_step)
        self.max_levels = int(max_levels)
        self.stop_loss_pct = float(stop_loss_pct)
        self.initial_balance = float(initial_balance)
        self.start_min = int(start_min)
        self.end_min = int(end_min)

        self.balance = float(initial_balance)
        self.cycle_id = 0
        self.pos_active = False
        self.level = 0
        self.total_qty = 0.0
        self.avg_price = 0.0
        self.last_entry_price = 0.0
        self.cycle_open_fees = 0.0
        self.total_fees_paid = 0.0
        self.last_price = 0.0

    @staticmethod
    def _round_qty(qty: float, qty_step: float) -> float:
        if qty_step <= 0.0:
            return float(qty)
        steps = int(np.floor((qty / qty_step) + 0.5))
        if steps < 1:
            steps = 1
        return float(steps * qty_step)

    def next_dca_price(self) -> Optional[float]:
        if not self.pos_active:
            return None
        if self.max_levels > 0 and self.level >= self.max_levels:
            return None
        sf = self.step_pct / 100.0
        return self.last_entry_price * (1.0 + sf) if self.side == -1 else self.last_entry_price * (1.0 - sf)

    def tp_price(self) -> Optional[float]:
        if not self.pos_active:
            return None
        tf = self.tp_pct / 100.0
        return self.avg_price * (1.0 - tf) if self.side == -1 else self.avg_price * (1.0 + tf)

    def _open_new_cycle(self, ts_ms: int, price: float) -> Dict[str, Any]:
        q0 = self._round_qty(self.init_qty, self.qty_step)
        f0 = q0 * price * (self.fee_pct / 100.0)
        self.cycle_id += 1
        self.pos_active = True
        self.level = 1
        self.total_qty = q0
        self.avg_price = price
        self.last_entry_price = price
        self.cycle_open_fees = f0
        side_str = "SHORT" if self.side == -1 else "LONG"
        return {
            "cycle": self.cycle_id,
            "ts_ms": int(ts_ms),
            "action": f"INIT_{side_str}",
            "side": side_str,
            "qty": q0,
            "price": price,
            "level": 1,
            "total_qty": self.total_qty,
            "avg_price": self.avg_price,
            "next_dca": self.next_dca_price(),
            "tp_target": self.tp_price(),
            "fee": f0,
            "pnl": 0.0,
            "balance": self.balance,
        }

    def on_tick(self, ts_ms: int, price: float) -> List[Dict[str, Any]]:
        """Process one realtime tick and return any triggered execution events."""
        px = float(price)
        if px <= 0.0:
            return []
        self.last_price = px
        in_sess = True if (self.start_min <= 0 and self.end_min >= 1440) else bool(
            is_in_session(int(ts_ms), self.start_min, self.end_min)
        )
        if not in_sess:
            return []

        events: List[Dict[str, Any]] = []
        if not self.pos_active:
            events.append(self._open_new_cycle(ts_ms, px))
            return events

        step_frac = self.step_pct / 100.0
        tp_frac = self.tp_pct / 100.0
        sl_frac = self.stop_loss_pct / 100.0
        fee_rate = self.fee_pct / 100.0

        hit_tp = (px <= self.avg_price * (1.0 - tp_frac)) if self.side == -1 else (px >= self.avg_price * (1.0 + tp_frac))
        hit_sl = False
        if not hit_tp and sl_frac > 0.0:
            hit_sl = (px >= self.avg_price * (1.0 + sl_frac)) if self.side == -1 else (px <= self.avg_price * (1.0 - sl_frac))

        if hit_tp or hit_sl:
            close_fee = self.total_qty * px * fee_rate
            tot_c_fee = self.cycle_open_fees + close_fee
            pnl_cycle = self.side * (px - self.avg_price) * self.total_qty - tot_c_fee
            self.balance += pnl_cycle
            self.total_fees_paid += tot_c_fee
            events.append({
                "cycle": self.cycle_id,
                "ts_ms": int(ts_ms),
                "action": "CLOSE_TP" if hit_tp else "CLOSE_SL",
                "side": "ALL",
                "qty": self.total_qty,
                "price": px,
                "level": self.level,
                "total_qty": 0.0,
                "avg_price": self.avg_price,
                "next_dca": None,
                "tp_target": None,
                "fee": tot_c_fee,
                "pnl": pnl_cycle,
                "balance": self.balance,
            })
            events.append(self._open_new_cycle(ts_ms, px))
            return events

        can_add = (self.max_levels == 0) or (self.level < self.max_levels)
        if can_add:
            need_add = (px >= self.last_entry_price * (1.0 + step_frac)) if self.side == -1 else (px <= self.last_entry_price * (1.0 - step_frac))
            if need_add:
                add_q = self._round_qty(self.init_qty * (self.qty_mult ** self.level), self.qty_step)
                new_tot_q = self.total_qty + add_q
                self.avg_price = (self.total_qty * self.avg_price + add_q * px) / new_tot_q
                self.total_qty = new_tot_q
                self.last_entry_price = px
                self.level += 1
                add_fee = add_q * px * fee_rate
                self.cycle_open_fees += add_fee
                side_str = "SHORT" if self.side == -1 else "LONG"
                events.append({
                    "cycle": self.cycle_id,
                    "ts_ms": int(ts_ms),
                    "action": f"ADD_{side_str}",
                    "side": side_str,
                    "qty": add_q,
                    "price": px,
                    "level": self.level,
                    "total_qty": self.total_qty,
                    "avg_price": self.avg_price,
                    "next_dca": self.next_dca_price(),
                    "tp_target": self.tp_price(),
                    "fee": add_fee,
                    "pnl": 0.0,
                    "balance": self.balance,
                })
        return events

    def get_state(self) -> Dict[str, Any]:
        """Return a JSON-serializable state snapshot for Web Live UI."""
        est_close_fee = (self.total_qty * self.last_price * (self.fee_pct / 100.0)) if self.pos_active else 0.0
        floating = (
            self.side * (self.last_price - self.avg_price) * self.total_qty - self.cycle_open_fees - est_close_fee
            if self.pos_active and self.last_price > 0.0 else 0.0
        )
        return {
            "symbol": self.symbol,
            "side": "SHORT" if self.side == -1 else "LONG",
            "cycle_id": self.cycle_id,
            "pos_active": self.pos_active,
            "level": self.level,
            "total_qty": round(self.total_qty, 6),
            "avg_price": self.avg_price,
            "last_entry_price": self.last_entry_price,
            "next_dca_price": self.next_dca_price(),
            "tp_price": self.tp_price(),
            "last_price": self.last_price,
            "balance": round(self.balance, 4),
            "floating_pnl": round(floating, 4),
            "equity": round(self.balance + floating, 4),
            "total_fees_paid": round(self.total_fees_paid, 4),
        }


def trace_crypto_dca_events(
    times_ms: np.ndarray,
    prices: np.ndarray,
    *,
    symbol: str = "XRPUSDT",
    side: int = -1,
    init_qty: float = 1.0,
    step_pct: float = 3.0,
    qty_mult: float = 1.3,
    tp_pct: float = 1.0,
    fee_pct: float = 0.05,
    qty_step: float = 0.1,
    max_levels: int = 0,
    stop_loss_pct: float = 0.0,
    initial_balance: float = 1000.0,
    start_min: int = 0,
    end_min: int = 1440,
    max_events: int = 100,
    price_digits: int = 4,
):
    """
    Fast audit tracer returning the first `max_events` individual order actions
    using the exact `CryptoDCANettingEngine` (guaranteed 1:1 with Web Live & Numba).
    """
    import pandas as pd

    eng = CryptoDCANettingEngine(
        symbol=symbol, side=side, init_qty=init_qty, step_pct=step_pct,
        qty_mult=qty_mult, tp_pct=tp_pct, fee_pct=fee_pct, qty_step=qty_step,
        max_levels=max_levels, stop_loss_pct=stop_loss_pct,
        initial_balance=initial_balance, start_min=start_min, end_min=end_min,
    )
    rows: List[Dict[str, Any]] = []
    n_ticks = len(times_ms)
    for i in range(n_ticks):
        evs = eng.on_tick(int(times_ms[i]), float(prices[i]))
        if evs:
            for ev in evs:
                rows.append(ev)
                if len(rows) >= int(max_events):
                    break
        if len(rows) >= int(max_events):
            break

    if not rows:
        return pd.DataFrame(columns=[
            "#", "Cycle", "Time_UTC", "Action", "Side", "Qty", "Price",
            "Level", "Total_Qty", "Avg_Price", "Next_DCA", "TP_Target", "Fee", "PnL", "Balance",
        ])

    df = pd.DataFrame(rows)
    df.insert(0, "#", np.arange(1, len(df) + 1, dtype=np.int64))
    df["Time_UTC"] = pd.to_datetime(df["ts_ms"], unit="ms").dt.strftime("%Y-%m-%d %H:%M:%S")
    d = int(price_digits)
    return pd.DataFrame({
        "#": df["#"],
        "Cycle": df["cycle"],
        "Time_UTC": df["Time_UTC"],
        "Action": df["action"],
        "Side": df["side"],
        "Qty": np.round(df["qty"], 6),
        "Price": np.round(df["price"], d),
        "Level": df["level"],
        "Total_Qty": np.round(df["total_qty"], 6),
        "Avg_Price": np.round(df["avg_price"], d),
        "Next_DCA": df["next_dca"].apply(lambda x: round(x, d) if pd.notnull(x) else None),
        "TP_Target": df["tp_target"].apply(lambda x: round(x, d) if pd.notnull(x) else None),
        "Fee": np.round(df["fee"], 4),
        "PnL": np.round(df["pnl"], 4),
        "Balance": np.round(df["balance"], 4),
    })
