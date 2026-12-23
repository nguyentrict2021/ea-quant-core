import io
import re
import math
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional, Tuple


# =====================================================================
# NHÓM 1: CẮT & CHUẨN HÓA TICK TỪ RAM (times_ms, bids, asks)
# =====================================================================
def slice_ticks_by_range(
    times_ms: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    start_date: str,
    end_date: str,
    price_scale: int = 100,
    bid_offset_pts: int = 0,
    ask_offset_pts: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cắt tick từ RAM theo [start_date, end_date] (gồm trọn ngày end_date), trả về int64."""
    d_start = pd.Timestamp(start_date, tz="UTC")
    d_end   = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)
    lo, hi  = int(d_start.value // 10**6), int(d_end.value // 10**6)

    i0 = int(np.searchsorted(times_ms, lo, side="left"))
    i1 = int(np.searchsorted(times_ms, hi, side="left"))
    if i1 <= i0:
        raise ValueError(f"Không có tick nào từ {start_date} đến {end_date}")

    ts_sec  = (np.asarray(times_ms[i0:i1], dtype=np.int64) // 1000).astype(np.int64)
    cur_min = ((ts_sec % 86400) // 60).astype(np.int64)

    b_sl, a_sl = np.asarray(bids[i0:i1]), np.asarray(asks[i0:i1])
    if np.issubdtype(b_sl.dtype, np.floating):
        bid_p = np.round(b_sl * price_scale).astype(np.int64) + bid_offset_pts
        ask_p = np.round(a_sl * price_scale).astype(np.int64) + ask_offset_pts
    else:
        bid_p = b_sl.astype(np.int64) + bid_offset_pts
        ask_p = a_sl.astype(np.int64) + ask_offset_pts

    return ts_sec, cur_min, bid_p, ask_p


# =====================================================================
# NHÓM 2: NẠP & CHUẨN HÓA TICK CSV EXPORT TỪ MT5
# =====================================================================
def load_mt5_tick_csv(
    raw_bytes: bytes,
    start_date: str,
    end_date: str,
    price_scale: int = 100,
    bid_offset_pts: int = 0,
    ask_offset_pts: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Đọc CSV tick export từ MT5 (tự dò sep tab/comma/semicolon), trả về chuẩn int64."""
    text = raw_bytes.decode("utf-8-sig", errors="ignore")
    first_line = text.splitlines()[0] if text.splitlines() else ""
    sep = "\t" if "\t" in first_line else (";" if ";" in first_line else ",")

    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [re.sub(r"[<>]", "", str(c)).strip().upper() for c in df.columns]

    if "DATE" in df.columns and "TIME" in df.columns:
        ts = pd.to_datetime(
            df["DATE"].astype(str).str.strip() + " " + df["TIME"].astype(str).str.strip(),
            errors="coerce", utc=True
        )
    elif "TIME" in df.columns:
        ts = pd.to_datetime(df["TIME"].astype(str).str.strip(), errors="coerce", utc=True)
    else:
        raise ValueError(f"Thiếu cột DATE/TIME trong CSV: {list(df.columns)}")

    bid_col = next((c for c in df.columns if "BID" in c), None)
    ask_col = next((c for c in df.columns if "ASK" in c), None)
    if not bid_col or not ask_col:
        raise ValueError(f"Thiếu cột BID/ASK trong CSV: {list(df.columns)}")

    bid = pd.to_numeric(df[bid_col], errors="coerce")
    ask = pd.to_numeric(df[ask_col], errors="coerce")
    valid = ts.notna() & bid.notna() & ask.notna() & (bid > 0) & (ask > 0)
    ts, bid, ask = ts[valid], bid[valid], ask[valid]

    d_start = pd.Timestamp(start_date, tz="UTC")
    d_end   = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)
    m = (ts >= d_start) & (ts < d_end)
    if m.sum() == 0:
        raise ValueError(f"CSV không có tick nào từ {start_date} đến {end_date}")

    ts_sec  = (ts[m].astype("int64").to_numpy() // 10**9).astype(np.int64)
    cur_min = ((ts_sec % 86400) // 60).astype(np.int64)
    bid_p   = np.round(bid[m].to_numpy(np.float64) * price_scale).astype(np.int64) + bid_offset_pts
    ask_p   = np.round(ask[m].to_numpy(np.float64) * price_scale).astype(np.int64) + ask_offset_pts
    return ts_sec, cur_min, bid_p, ask_p


# =====================================================================
# NHÓM 3: BASE BROKER ENGINE 2-PHASE (INT64)
# =====================================================================
def normalize_lot(vol: float, lot_step: float = 0.01, min_lot: float = 0.01, max_lot: float = 100.0) -> float:
    v = math.floor((vol + 1e-9) / lot_step) * lot_step
    return 0.0 if v < min_lot - 1e-9 else round(min(v, max_lot), 2)

@dataclass
class Position:
    ticket: int; side: str; vol: float; open_p: int; tp_p: int; comment: str; open_time: int

@dataclass
class PendingOrder:
    ticket: int; otype: str; vol: float; price_p: int; tp_p: int; comment: str; placed_tick: int

@dataclass
class DealEvent:
    deal_type: str; entry: str; reason: str; pos_id: int; vol: float; price_p: int; pnl: float; comment: str


class BaseTickBroker:
    """Lớp khớp lệnh 2-Phase chuẩn int64 dùng chung cho mọi EA."""
    def __init__(self, balance: float, price_scale: int = 100, contract_size: float = 100.0,
                 lot_step: float = 0.01, min_lot: float = 0.01, max_lot: float = 100.0,
                 stops_level_pts: int = 0, freeze_level_pts: int = 0):
        self.balance = balance
        self.equity = balance
        self.price_scale = price_scale
        self.contract_size = contract_size
        self.lot_step = lot_step
        self.min_lot = min_lot
        self.max_lot = max_lot
        self.stops_level_pts = stops_level_pts
        self.freeze_level_pts = freeze_level_pts

        self.next_ticket = 1
        self.positions: List[Position] = []
        self.orders: List[PendingOrder] = []
        self.deals: List[dict] = []
        self.max_floating_dd = 0.0
        self.closed_vol_total = 0.0
        self.closed_pnl_total = 0.0
        self.ordercheck_rejects = 0

    def _new_ticket(self) -> int:
        t = self.next_ticket; self.next_ticket += 1; return t

    def _order_check_limit(self, otype: str, vol: float, price_p: int, tp_p: int, bid_p: int, ask_p: int) -> bool:
        if normalize_lot(vol, self.lot_step, self.min_lot, self.max_lot) < self.min_lot - 1e-9:
            self.ordercheck_rejects += 1; return False
        mr = max(self.stops_level_pts, self.freeze_level_pts)
        if otype == "BUY_LIMIT" and (price_p >= ask_p - mr or (tp_p > 0 and tp_p - price_p < mr)):
            self.ordercheck_rejects += 1; return False
        if otype == "SELL_LIMIT" and (price_p <= bid_p + mr or (tp_p > 0 and price_p - tp_p < mr)):
            self.ordercheck_rejects += 1; return False
        return True

    def _calc_pnl(self, side: str, vol: float, open_p: int, close_p: int) -> float:
        return (((close_p - open_p) if side == "BUY" else (open_p - close_p)) / self.price_scale) * vol * self.contract_size

    def _update_equity(self, bid_p: int, ask_p: int):
        fl = sum(self._calc_pnl(p.side, p.vol, p.open_p, bid_p if p.side == "BUY" else ask_p) for p in self.positions)
        self.equity = self.balance + fl
        if fl < self.max_floating_dd:
            self.max_floating_dd = fl

    def phase_a_broker_engine(self, tick_idx: int, ts_sec: int, bid_p: int, ask_p: int) -> List[DealEvent]:
        events, rem_pos = [], []
        for pos in self.positions:
            hit, cp = False, 0
            if pos.tp_p > 0:
                if pos.side == "BUY" and bid_p >= pos.tp_p: hit, cp = True, bid_p
                elif pos.side == "SELL" and ask_p <= pos.tp_p: hit, cp = True, ask_p
            if hit:
                pnl = self._calc_pnl(pos.side, pos.vol, pos.open_p, cp)
                deal_side = "SELL" if pos.side == "BUY" else "BUY"
                self.balance += pnl
                self.closed_vol_total = round(self.closed_vol_total + pos.vol, 2)
                self.closed_pnl_total += pnl
                events.append(DealEvent(deal_side, "OUT", "TP", pos.ticket, pos.vol, cp, pnl, pos.comment))
                self.deals.append({
                    "time": pd.to_datetime(ts_sec, unit="s"), "ticket": pos.ticket,
                    "action": "TP_OUT", "side": deal_side, "vol": pos.vol,
                    "price": cp / self.price_scale, "pnl": round(pnl, 2), "comment": pos.comment
                })
            else:
                rem_pos.append(pos)
        self.positions = rem_pos

        rem_ord = []
        for o in self.orders:
            if o.placed_tick >= tick_idx:
                rem_ord.append(o); continue
            trig, fp, side = False, 0, ("BUY" if o.otype == "BUY_LIMIT" else "SELL")
            if o.otype == "BUY_LIMIT" and ask_p <= o.price_p: trig, fp = True, ask_p
            elif o.otype == "SELL_LIMIT" and bid_p >= o.price_p: trig, fp = True, bid_p
            if trig:
                self.positions.append(Position(o.ticket, side, o.vol, fp, o.tp_p, o.comment, ts_sec))
                events.append(DealEvent(side, "IN", "LIMIT", o.ticket, o.vol, fp, 0.0, o.comment))
                self.deals.append({
                    "time": pd.to_datetime(ts_sec, unit="s"), "ticket": o.ticket,
                    "action": "LIMIT_IN", "side": side, "vol": o.vol,
                    "price": fp / self.price_scale, "pnl": 0.0, "comment": o.comment
                })
            else:
                rem_ord.append(o)
        self.orders = rem_ord
        self.positions.sort(key=lambda x: x.ticket)
        return events


# =====================================================================
# NHÓM 4: PARSE MT5 HTML REPORT & IN BẢNG ĐỐI CHIẾU PARITY
# =====================================================================
def _to_float(val) -> Optional[float]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val).replace("\xa0", "").replace(" ", "").replace(",", "")
    m = re.search(r"[-+]?\d*\.?\d+", s)
    return float(m.group(0)) if m else None


def parse_mt5_html_report(raw_bytes: bytes):
    html_text = None
    for enc in ("utf-16", "utf-16-le", "utf-8-sig", "utf-8", "latin-1"):
        try:
            t = raw_bytes.decode(enc)
            if "<table" in t.lower() or "net profit" in t.lower():
                html_text = t; break
        except Exception:
            continue
    if html_text is None:
        html_text = raw_bytes.decode("utf-8", errors="ignore")

    summary = {"net_profit": None, "total_deals": None, "total_trades": None,
               "balance_dd_abs": None, "equity_dd_abs": None, "closed_vol": None}

    def grab(pattern):
        m = re.search(pattern, html_text, flags=re.IGNORECASE | re.DOTALL)
        return _to_float(m.group(1)) if m else None

    summary["net_profit"]     = grab(r"Total\s+Net\s+Profit:?\s*</td>\s*<td[^>]*>\s*([^<]+)")
    summary["total_trades"]   = grab(r"Total\s+Trades:?\s*</td>\s*<td[^>]*>\s*([^<]+)")
    summary["total_deals"]    = grab(r"Total\s+Deals:?\s*</td>\s*<td[^>]*>\s*([^<]+)")
    summary["balance_dd_abs"] = grab(r"Balance\s+Drawdown\s+Maximal:?\s*</td>\s*<td[^>]*>\s*([^<(]+)")
    summary["equity_dd_abs"]  = grab(r"Equity\s+Drawdown\s+Maximal:?\s*</td>\s*<td[^>]*>\s*([^<(]+)")

    df_mt5_deals = pd.DataFrame()
    try:
        tables = pd.read_html(io.StringIO(html_text))
        for tbl in tables:
            flat = tbl.astype(str)
            header_hit = flat.apply(
                lambda row: row.str.contains("Direction", case=False, na=False).any()
                            and row.str.contains("Volume", case=False, na=False).any(),
                axis=1
            )
            if header_hit.any():
                idx = header_hit.idxmax()
                d = tbl.iloc[idx + 1:].copy()
                d.columns = [str(c).strip() for c in tbl.iloc[idx].tolist()]
                dir_col = next((c for c in d.columns if "direction" in c.lower()), None)
                vol_col = next((c for c in d.columns if "volume" in c.lower()), None)
                pnl_col = next((c for c in d.columns if "profit" in c.lower()), None)
                if dir_col and vol_col:
                    d = d[d[dir_col].astype(str).str.lower().isin(["in", "out", "in/out"])].copy()
                    d["_vol_f"] = d[vol_col].apply(_to_float).fillna(0.0)
                    out_mask = d[dir_col].astype(str).str.lower().isin(["out", "in/out"])
                    summary["closed_vol"] = round(float(d.loc[out_mask, "_vol_f"].sum()), 2)
                    if summary["total_deals"] is None:
                        summary["total_deals"] = float(len(d))
                    if pnl_col and summary["net_profit"] is None:
                        summary["net_profit"] = round(float(d[pnl_col].apply(_to_float).fillna(0.0).sum()), 2)
                    df_mt5_deals = d.reset_index(drop=True)
                    break
    except Exception as e:
        print(f"⚠️ Không đọc được bảng Deals chi tiết từ HTML: {e}")

    return summary, df_mt5_deals


def compare_mt5_parity(df_colab_deals: pd.DataFrame, mt5_sum: dict, df_mt5_deals: pd.DataFrame,
                       colab_net_profit: float, colab_closed_vol: float, colab_max_dd: float,
                       fname: str = "MT5 Report", cycle_comment: str = "INIT_BUY"):
    """Trả về 3 DataFrame: (df_summary, df_in_comments, df_cycles) để so sánh Parity."""
    def fmt_diff(c_val, m_val):
        return f"{c_val - m_val:+.2f}" if (c_val is not None and m_val is not None) else "N/A"

    df_summary = pd.DataFrame([
        {"Chỉ số": "Net Profit (gồm END_OF_TEST) ($)", "Colab (2-Phase)": colab_net_profit, "MT5 Report": mt5_sum["net_profit"], "Lệch (Colab-MT5)": fmt_diff(colab_net_profit, mt5_sum["net_profit"])},
        {"Chỉ số": "Closed Volume (lot)",              "Colab (2-Phase)": round(colab_closed_vol, 2), "MT5 Report": mt5_sum["closed_vol"], "Lệch (Colab-MT5)": fmt_diff(colab_closed_vol, mt5_sum["closed_vol"])},
        {"Chỉ số": "Total Deals",                      "Colab (2-Phase)": len(df_colab_deals), "MT5 Report": mt5_sum["total_deals"], "Lệch (Colab-MT5)": fmt_diff(len(df_colab_deals), mt5_sum["total_deals"])},
        {"Chỉ số": "Max Floating/Equity DD ($)",       "Colab (2-Phase)": round(abs(colab_max_dd), 2), "MT5 Report": mt5_sum["equity_dd_abs"], "Lệch (Colab-MT5)": fmt_diff(abs(colab_max_dd), mt5_sum["equity_dd_abs"])},
    ])

    df_in_comments, df_cycles = pd.DataFrame(), pd.DataFrame()
    if len(df_mt5_deals) > 0 and len(df_colab_deals) > 0:
        dir_col = next((c for c in df_mt5_deals.columns if "direction" in c.lower()), None)
        m_in = df_mt5_deals[df_mt5_deals[dir_col].astype(str).str.lower() == "in"] if dir_col else df_mt5_deals
        c_in = df_colab_deals[df_colab_deals["action"].isin(["MARKET_IN", "LIMIT_IN"])]
        cmt_m = m_in["Comment"].fillna("(NaN)").astype(str).value_counts() if "Comment" in m_in.columns else pd.Series(dtype=int)
        cmt_c = c_in["comment"].fillna("(NaN)").astype(str).value_counts()
        all_k = sorted(set(cmt_m.index).union(set(cmt_c.index)))
        df_in_comments = pd.DataFrame([
            {"Comment (chiều IN)": k, "MT5_IN": int(cmt_m.get(k, 0)), "Colab_IN": int(cmt_c.get(k, 0)), "Diff(C-M)": int(cmt_c.get(k, 0) - cmt_m.get(k, 0))}
            for k in all_k
        ]).sort_values("Diff(C-M)").reset_index(drop=True)

        m_inits = m_in[m_in["Comment"].astype(str) == cycle_comment][["Time", "Price", "Volume"]].reset_index(drop=True)
        c_inits = df_colab_deals[(df_colab_deals["comment"].astype(str) == cycle_comment) & (df_colab_deals["action"] == "MARKET_IN")][["time", "price", "vol"]].reset_index(drop=True)
        df_cycles = pd.DataFrame([
            {
                "Cycle": i + 1,
                "MT5_Time": m_inits.loc[i, "Time"] if i < len(m_inits) else "-",
                "MT5_Px": m_inits.loc[i, "Price"] if i < len(m_inits) else "-",
                "Colab_Time": str(c_inits.loc[i, "time"]) if i < len(c_inits) else "-",
                "Colab_Px": c_inits.loc[i, "price"] if i < len(c_inits) else "-",
            }
            for i in range(max(len(m_inits), len(c_inits)))
        ])

    return df_summary, df_in_comments, df_cycles
