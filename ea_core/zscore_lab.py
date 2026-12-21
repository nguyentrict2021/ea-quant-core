"""Universal MT5 Z-Score & Serial Correlation Lab for Google Colab notebooks.

Usage in ANY Colab .ipynb notebook:
    from ea_core import run_zscore_lab
    z_res = run_zscore_lab(colab_trades_df, ea_name=EXPECTED_EA_NAME)
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np


def _max_streaks(win_mask: np.ndarray) -> tuple[int, int]:
    max_w = cur_w = 0
    max_l = cur_l = 0
    for w in win_mask:
        if w:
            cur_w += 1
            cur_l = 0
            if cur_w > max_w:
                max_w = cur_w
        else:
            cur_l += 1
            cur_w = 0
            if cur_l > max_l:
                max_l = cur_l
    return int(max_w), int(max_l)


def calc_mt5_zscore(pnls: Sequence[float]) -> Dict[str, Any]:
    """Compute exact MT5 Strategy Tester Z-Score (Wald-Wolfowitz Runs Test).

    MT5 formula:
        P = 2 * W * L
        Z = (N * (R - 0.5) - P) / sqrt((P * (P - N)) / (N - 1))

    Interpretation:
        Z <= -1.96 (Conf >= 95%): Positive serial correlation (streaky: win->win, loss->loss)
        Z >= +1.96 (Conf >= 95%): Negative serial correlation (alternating: win->loss, loss->win)
        |Z| < 1.96              : Statistically independent / random trade sequence
    """
    arr = np.asarray(pnls, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n < 3:
        return {
            "trades": n, "wins": int(np.sum(arr > 0.0)), "losses": int(np.sum(arr <= 0.0)),
            "wr_pct": round(float(np.mean(arr > 0.0) * 100.0), 2) if n > 0 else 0.0,
            "runs_obs": 0, "runs_exp": 0.0, "max_win_streak": 0, "max_loss_streak": 0,
            "z_score": 0.0, "confidence_pct": 0.0, "p_value": 1.0,
            "pattern": "INSUFFICIENT_DATA",
            "action": "Can toi thieu >= 30 lenh de tinh Z-Score co y nghia thong ke.",
        }

    win_mask = arr > 0.0
    w = int(np.sum(win_mask))
    l = n - w
    max_w, max_l = _max_streaks(win_mask)
    wr_pct = round(100.0 * w / n, 2)

    if w == 0 or l == 0:
        return {
            "trades": n, "wins": w, "losses": l, "wr_pct": wr_pct,
            "runs_obs": 1, "runs_exp": 1.0, "max_win_streak": max_w, "max_loss_streak": max_l,
            "z_score": 0.0, "confidence_pct": 0.0, "p_value": 1.0,
            "pattern": "ONE_SIDED",
            "action": "Tat ca lenh deu thang hoac deu thua — khong tinh duoc Runs Test.",
        }

    r_obs = 1 + int(np.sum(win_mask[1:] != win_mask[:-1]))
    p_val_2wl = 2.0 * w * l
    r_exp = 1.0 + (p_val_2wl / n)
    var_num = p_val_2wl * (p_val_2wl - n)
    denom = math.sqrt(var_num / (n - 1)) if var_num > 0.0 else 0.0
    z = ((n * (r_obs - 0.5) - p_val_2wl) / denom) if denom > 1e-12 else 0.0
    p_two_tail = math.erfc(abs(z) / math.sqrt(2.0))
    conf_pct = (1.0 - p_two_tail) * 100.0

    if n < 30:
        pattern = "LOW_SAMPLE (<30)"
        action = "So lenh < 30: chi tham khao, chua du do tin cay thong ke."
    elif z <= -1.96:
        pattern = "STREAKY (Z <= -1.96)"
        action = "Thang noi thang / Thua noi thua (tin cay >=95%): co the xem xet giam lot sau chuoi thua."
    elif z >= 1.96:
        pattern = "ALTERNATING (Z >= +1.96)"
        action = "Thang-thua luan phien (tin cay >=95%): tranh tang lot nong sau lenh thang."
    else:
        pattern = "RANDOM / INDEPENDENT"
        action = "Cac lenh doc lap ngau nhien (chuan Quant): giu Fixed Lot hoac Linear Balance-Step, KHONG Martingale."

    return {
        "trades": n,
        "wins": w,
        "losses": l,
        "wr_pct": wr_pct,
        "runs_obs": r_obs,
        "runs_exp": round(r_exp, 1),
        "max_win_streak": max_w,
        "max_loss_streak": max_l,
        "z_score": round(z, 3),
        "confidence_pct": round(conf_pct, 2),
        "p_value": round(p_two_tail, 4),
        "pattern": pattern,
        "action": action,
    }


def _pick_col(df, candidates: Sequence[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    low_map = {str(col).lower(): col for col in df.columns}
    for c in candidates:
        if c.lower() in low_map:
            return low_map[c.lower()]
    return None


def _render_dark_table(df, title: str) -> str:
    ths = "".join(
        f"<th style='padding:6px 8px;border:1px solid #30363d;background:#161b22;color:#58a6ff;text-align:right'>{c}</th>"
        for c in df.columns
    )
    trs = []
    for _, rw in df.iterrows():
        pat = str(rw.get("Pattern", ""))
        bg = "#132a1c" if "RANDOM" in pat else ("#2b2210" if ("STREAKY" in pat or "ALTERNATING" in pat) else "#0d1117")
        tds = []
        for c in df.columns:
            align = "left" if c in ("Segment", "Condition", "Pattern") else "right"
            clr = "#3fb950" if ("RANDOM" in pat and c == "Pattern") else (
                "#ffd740" if (("STREAKY" in pat or "ALTERNATING" in pat) and c in ("Z_Score", "Pattern")) else "#e6edf3"
            )
            tds.append(f"<td style='padding:5px 8px;border:1px solid #30363d;color:{clr};text-align:{align}'>{rw[c]}</td>")
        trs.append(f"<tr style='background:{bg}'>{''.join(tds)}</tr>")
    return (
        f"<h3 style='color:#e6edf3;font-family:monospace;margin:14px 0 6px'>{title}</h3>"
        f"<table style='border-collapse:collapse;font-family:monospace;font-size:12px;width:100%'>"
        f"<thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
    )


def run_zscore_lab(
    trades_data: Union[Any, Sequence[float]],
    ea_name: str = "EA_Quant",
    label: str = "",
    pnl_col: Optional[str] = None,
    time_col: Optional[str] = None,
    dir_col: Optional[str] = None,
    save_to_drive: bool = True,
    show_html: bool = True,
) -> Dict[str, Any]:
    """Run full MT5 Z-Score & Conditional Serial-Correlation Lab on any trades DataFrame or PnL array.

    Works seamlessly across any .ipynb notebook (accepts PnL/Profit, Close_Time_UTC/CloseTime, Type/Dir).
    Automatically saves Dark-Mode .html and .txt reports to Google Drive when mounted.
    """
    import pandas as pd

    if isinstance(trades_data, pd.DataFrame):
        df = trades_data.copy()
        p_col = pnl_col or _pick_col(df, ("PnL", "Profit", "profit", "pnl", "Net_PnL", "PnL_001"))
        if p_col is None:
            raise KeyError(f"[ZScore Lab] Khong tim thay cot PnL/Profit trong columns={list(df.columns)}")
        t_col = time_col or _pick_col(df, ("Close_Time_UTC", "CloseTime", "Close_Time", "Open_Time_UTC", "OpenTime"))
        d_col = dir_col or _pick_col(df, ("Type", "Dir", "Direction", "Side"))
        if t_col is not None:
            df["_t_sort"] = pd.to_datetime(df[t_col], errors="coerce").dt.tz_localize(None)
            df = df.sort_values("_t_sort", kind="mergesort").reset_index(drop=True)
        pnls = pd.to_numeric(df[p_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
    else:
        pnls = np.asarray(trades_data, dtype=np.float64)
        pnls = pnls[np.isfinite(pnls)]
        df = pd.DataFrame({"PnL": pnls})
        p_col, t_col, d_col = "PnL", None, None

    overall = calc_mt5_zscore(pnls)

    # 1. Segment Breakdown: Overall + BUY/SELL + Yearly
    seg_rows = []
    def _add_seg(seg_name: str, sub_pnls: np.ndarray) -> None:
        st = calc_mt5_zscore(sub_pnls)
        seg_rows.append({
            "Segment": seg_name,
            "Trades": st["trades"],
            "Wins": st["wins"],
            "Losses": st["losses"],
            "WR_%": st["wr_pct"],
            "Runs_Obs": st["runs_obs"],
            "Runs_Exp": st["runs_exp"],
            "MaxWinStk": st["max_win_streak"],
            "MaxLossStk": st["max_loss_streak"],
            "Z_Score": st["z_score"],
            "Conf_%": st["confidence_pct"],
            "Pattern": st["pattern"],
        })

    _add_seg("OVERALL", pnls)

    if d_col is not None and d_col in df.columns:
        d_ser = df[d_col].astype(str).str.lower().str.strip()
        buy_mask = d_ser.isin(("buy", "long", "1"))
        sell_mask = d_ser.isin(("sell", "short", "-1"))
        if buy_mask.any():
            _add_seg("BUY", pd.to_numeric(df.loc[buy_mask, p_col], errors="coerce").dropna().to_numpy(dtype=np.float64))
        if sell_mask.any():
            _add_seg("SELL", pd.to_numeric(df.loc[sell_mask, p_col], errors="coerce").dropna().to_numpy(dtype=np.float64))

    if t_col is not None and "_t_sort" in df.columns and df["_t_sort"].notna().any():
        for yr, grp in df.groupby(df["_t_sort"].dt.year):
            if pd.notna(yr):
                sub_p = pd.to_numeric(grp[p_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                if len(sub_p) >= 3:
                    _add_seg(f"YEAR_{int(yr)}", sub_p)

    breakdown_df = pd.DataFrame(seg_rows)

    # 2. Conditional Winrate & Expectancy after Wins / Losing Streaks
    base_wr = overall["wr_pct"]
    cond_rows = []
    n_p = len(pnls)
    if n_p >= 5:
        win_b = pnls > 0.0
        # Compute streak length immediately before each trade i
        prev_w_stk = np.zeros(n_p, dtype=np.int32)
        prev_l_stk = np.zeros(n_p, dtype=np.int32)
        cw = cl = 0
        for idx in range(n_p):
            prev_w_stk[idx] = cw
            prev_l_stk[idx] = cl
            if win_b[idx]:
                cw += 1; cl = 0
            else:
                cl += 1; cw = 0

        cond_specs = [
            ("After >= 1 Win",    prev_w_stk >= 1),
            ("After >= 2 Wins",   prev_w_stk >= 2),
            ("After >= 1 Loss",   prev_l_stk >= 1),
            ("After >= 2 Losses", prev_l_stk >= 2),
            ("After >= 3 Losses", prev_l_stk >= 3),
        ]
        for cname, mask in cond_specs:
            sub = pnls[mask]
            cnt = int(len(sub))
            if cnt == 0:
                continue
            wr_c = float(np.mean(sub > 0.0) * 100.0)
            avg_c = float(np.mean(sub))
            gw = float(np.sum(sub[sub > 0.0]))
            gl = float(abs(np.sum(sub[sub <= 0.0])))
            pf_c = (gw / gl) if gl > 1e-9 else (99.0 if gw > 0 else 0.0)
            cond_rows.append({
                "Condition": cname,
                "Samples": cnt,
                "Next_WR_%": round(wr_c, 2),
                "dWR_vs_Base": f"{wr_c - base_wr:+.2f}%",
                "Next_Avg_PnL_$": round(avg_c, 2),
                "Next_PF": round(pf_c, 3),
            })

    conditional_df = pd.DataFrame(cond_rows)

    # 3. Render Dark-Mode HTML Banner + Tables
    tag_title = f"{ea_name}" + (f" [{label}]" if label else "")
    z_clr = "#3fb950" if "RANDOM" in overall["pattern"] else "#ffd740"
    banner_html = (
        f"<div style='background:#161b22;border:1px solid #30363d;border-left:4px solid {z_clr};"
        f"padding:12px 14px;border-radius:6px;font-family:monospace;color:#e6edf3;margin-bottom:10px'>"
        f"<div style='font-size:14px;font-weight:bold;color:{z_clr}'>"
        f"MT5 Z-Score Lab — {tag_title} | Z = {overall['z_score']:+.3f} (Conf: {overall['confidence_pct']:.2f}%) → {overall['pattern']}"
        f"</div>"
        f"<div style='font-size:12px;color:#c9d1d9;margin-top:4px'>"
        f"Trades={overall['trades']:,} | WR={overall['wr_pct']:.2f}% | Runs={overall['runs_obs']} (Exp: {overall['runs_exp']}) | "
        f"MaxWinStk={overall['max_win_streak']} | MaxLossStk={overall['max_loss_streak']}<br>"
        f"<b>Khuyen nghi Quant:</b> {overall['action']}"
        f"</div></div>"
    )
    html_out = banner_html + _render_dark_table(breakdown_df, "1. MT5 Z-Score Breakdown (Overall / Direction / Yearly)")
    if len(conditional_df) > 0:
        html_out += _render_dark_table(conditional_df, "2. Conditional Winrate & Expectancy (Sau chuoi Thang / Thua)")

    if show_html:
        try:
            from IPython.display import display, HTML
            display(HTML(html_out))
        except Exception:
            print(f"[ZScore Lab] {tag_title} | Z={overall['z_score']:+.3f} ({overall['confidence_pct']:.2f}%) | {overall['pattern']}")
            print(breakdown_df.to_string(index=False))

    # 4. Universal Google Drive Auto-Save
    saved_paths: list[str] = []
    if save_to_drive and os.path.exists("/content/drive/MyDrive"):
        drv_dir = f"/content/drive/MyDrive/EA_Reports/{ea_name}/Lab_Logs"
        os.makedirs(drv_dir, exist_ok=True)
        ts = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
        slug = ("_" + "".join(ch if ch.isalnum() else "_" for ch in label).strip("_")) if label else ""
        html_p = os.path.join(drv_dir, f"ZScore_Lab{slug}_{ts}.html")
        txt_p = os.path.join(drv_dir, f"ZScore_Lab{slug}_{ts}.txt")
        full_html = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<style>body{background:#0d1117;color:#e6edf3;font-family:monospace;padding:18px;}</style>"
            f"</head><body>{html_out}</body></html>"
        )
        with open(html_p, "w", encoding="utf-8") as f:
            f.write(full_html)
        txt_body = (
            f"=== MT5 Z-SCORE LAB: {tag_title} ===\n"
            f"Z={overall['z_score']:+.3f} | Conf={overall['confidence_pct']:.2f}% | Pattern={overall['pattern']}\n"
            f"Action: {overall['action']}\n\n"
            + breakdown_df.to_string(index=False)
            + ("\n\n=== CONDITIONAL STREAK ANALYSIS ===\n" + conditional_df.to_string(index=False) if len(conditional_df) else "")
            + "\n"
        )
        with open(txt_p, "w", encoding="utf-8") as f:
            f.write(txt_body)
        saved_paths = [html_p, txt_p]
        print(f"[Drive Auto-Saved] {html_p}")
        print(f"[Drive Auto-Saved] {txt_p}")

    return {
        "overall": overall,
        "breakdown_df": breakdown_df,
        "conditional_df": conditional_df,
        "html": html_out,
        "saved_paths": saved_paths,
    }
