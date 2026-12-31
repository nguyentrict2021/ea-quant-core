"""Universal Stage 6 Release module: Metrics, Equity, QA Charts, 3-page PDF Dossier, HTML Live Replay, Drive Upsert & Registry."""
from __future__ import annotations

import base64
import gzip
import html
import inspect
import json
import math
import os
import re
import shutil
import textwrap
import time
import zipfile
from typing import Any, Callable, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

try:
    from IPython.display import HTML, display
except ImportError:
    def HTML(x): return x
    def display(x): print(x)

from .colab_io import get_registry_db, log_backtest_run, run_monthly_block_mc
from .zscore_lab import calc_mt5_zscore as _core_calc_mt5_zscore

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False
try:
    plt.rcParams["text.parse_math"] = False
except Exception:
    pass


def _calc_zscore(pnls_arr: np.ndarray):
    try:
        res = _core_calc_mt5_zscore(pnls_arr)
        if isinstance(res, tuple) and len(res) == 3:
            return res
    except Exception:
        pass
    p = np.asarray(pnls_arr, dtype=np.float64)
    n = len(p)
    if n < 3:
        return 0.0, 0.0, 0
    w_arr = p > 0.0
    w = int(w_arr.sum())
    l = n - w
    if w == 0 or l == 0:
        return 0.0, 0.0, 1
    r = 1 + int(np.sum(w_arr[1:] != w_arr[:-1]))
    P = 2.0 * w * l
    denom = math.sqrt((P * (P - n)) / (n - 1))
    z = (n * (r - 0.5) - P) / denom
    conf = (1.0 - math.erfc(abs(z) / math.sqrt(2.0))) * 100.0
    return z, conf, r


def _group_stats_table(df_in: pd.DataFrame, col: str) -> pd.DataFrame:
    out = []
    for k, g in df_in.groupby(col):
        gw_g = g.loc[g["PnL"] > 0, "PnL"].sum()
        gl_g = abs(g.loc[g["PnL"] <= 0, "PnL"].sum())
        pf_s = f"{gw_g/gl_g:.2f}" if gl_g > 1e-9 else ("INF" if gw_g > 0 else "0.00")
        eq_g = g.sort_values("Close_Time_UTC")["PnL"].cumsum()
        cdd = float((eq_g.cummax() - eq_g).max()) if len(eq_g) else 0.0
        out.append({
            col: k,
            "Trades": len(g),
            "Net_USD": round(float(g["PnL"].sum()), 2),
            "Total_R": round(float(g["R_Mult"].sum()), 2),
            "Close_DD": round(cdd, 2),
            "PF": pf_s,
            "WR_%": round(float((g["PnL"] > 0).mean() * 100.0), 1),
            "AvgRisk_USD": round(float(g["Risk_USD"].mean()), 2),
        })
    return pd.DataFrame(out)


def _default_overlays(ctx: dict, row: pd.Series, s_i: int, e_i: int) -> List[dict]:
    out = []
    xs = np.arange(s_i, e_i + 1)
    n_bars = ctx["n_bars"]
    palette = ["#ffd740", "#00e5ff", "#00e676", "#ff9800", "#ff5252", "#ce93d8"]

    chart_ovs = ctx.get("chart_overlays") or []
    if chart_ovs:
        for i, ov in enumerate(chart_ovs):
            name = str(ov.get("name", f"Ind_{i+1}"))
            kind = str(ov.get("kind", "line")).lower()
            panel = str(ov.get("panel", "main")).lower()
            color = ov.get("color", palette[i % len(palette)])
            if kind in ("line", "bar", "hist"):
                arr = ov.get("data")
                if arr is not None and len(arr) == n_bars:
                    out.append({
                        "kind": kind, "panel": panel, "x": xs,
                        "y": np.asarray(arr, dtype=np.float64)[s_i:e_i + 1],
                        "color": color, "lw": float(ov.get("lw", ov.get("width", 1.3))),
                        "style": ov.get("style", "-"), "alpha": float(ov.get("alpha", 0.50 if kind in ("bar", "hist") else 0.95)),
                        "label": ov.get("label", name),
                    })
            elif kind == "band":
                hi, lo = ov.get("data_hi"), ov.get("data_lo")
                if hi is not None and lo is not None and len(hi) == n_bars and len(lo) == n_bars:
                    out.append({
                        "kind": "band", "panel": panel, "x": xs,
                        "y_hi": np.asarray(hi, dtype=np.float64)[s_i:e_i + 1],
                        "y_lo": np.asarray(lo, dtype=np.float64)[s_i:e_i + 1],
                        "color": color, "alpha": float(ov.get("alpha", 0.14)),
                        "label": ov.get("label", name),
                    })
            elif kind == "hline":
                yv = ov.get("y")
                if yv is None and ov.get("data") is not None and len(ov["data"]) == n_bars:
                    ei = int(row["Open_Bar"])
                    yv = float(ov["data"][ei])
                if yv is not None and not np.isnan(float(yv)):
                    out.append({
                        "kind": "hline", "panel": panel, "y": float(yv),
                        "x0": ov.get("x0", s_i), "x1": ov.get("x1", e_i),
                        "color": color, "style": ov.get("style", "--"),
                        "lw": float(ov.get("lw", 1.0)), "label": ov.get("label", name),
                    })
            elif kind in ("box", "zone"):
                zones = ov.get("zones")
                if not zones and ov.get("y0") is not None:
                    zones = [(ov.get("x0", s_i), ov.get("x1", e_i), ov["y0"], ov["y1"])]
                for zi, z in enumerate(zones or []):
                    if isinstance(z, dict):
                        zx0, zx1, zy0, zy1 = z.get("x0", s_i), z.get("x1", e_i), z["y0"], z["y1"]
                    else:
                        zx0, zx1, zy0, zy1 = z[0], z[1], z[2], z[3]
                    if zx1 >= s_i and zx0 <= e_i:
                        out.append({
                            "kind": "box", "panel": panel,
                            "x0": max(s_i, zx0), "x1": min(e_i, zx1),
                            "y0": min(zy0, zy1), "y1": max(zy0, zy1),
                            "facecolor": ov.get("facecolor", color),
                            "edgecolor": ov.get("edgecolor", color),
                            "alpha": float(ov.get("alpha", 0.18)),
                            "label": ov.get("label", name) if zi == 0 else None,
                        })
        return out

    styles = ctx.get("series_styles") or []
    series_dict = ctx.get("series_dict") or {}
    if styles:
        for st in styles:
            k = st.get("key")
            arr = series_dict.get(k)
            if arr is not None and len(arr) == n_bars:
                out.append({
                    "kind": "line", "panel": "main", "x": xs,
                    "y": arr[s_i:e_i + 1],
                    "color": st.get("color", "#00e5ff"),
                    "lw": float(st.get("width", 1.2)),
                    "label": st.get("label", k),
                })
    else:
        for i, (k, arr) in enumerate(series_dict.items()):
            if arr is not None and len(arr) == n_bars:
                out.append({
                    "kind": "line", "panel": "main", "x": xs,
                    "y": arr[s_i:e_i + 1],
                    "color": palette[i % len(palette)],
                    "lw": 1.2,
                    "label": k,
                })
    return out


def _default_trade_cards(ctx: dict, row: pd.Series, metrics: dict):
    ep, cp = float(row["Open_Price"]), float(row["Close_Price"])
    sl, tp = float(row["SL"]), float(row["TP"])
    lots = float(ctx.get("lots", 0.01))
    c1 = [f"Entry: {ep:.2f} | SL: {sl:.2f} | TP: {tp:.2f}", f"Open: {row['Open_Time_UTC']}"]
    c2 = [f"Risk: ${float(row['Risk_USD']):.2f} | Lot: {lots:.2f}", f"Streak trc: {int(row['Streak_Before'])}/{metrics['bt_max_streak']}"]
    c3 = [f"Exit: {row['Reason']} @ {cp:.2f}", f"PnL: {float(row['PnL']):+.2f} USD ({float(row['R_Mult']):+.2f}R)"]
    return c1, c2, c3


def validate_stage6_trades_sanity(
    df: pd.DataFrame,
    bar_h: np.ndarray,
    bar_l: np.ndarray,
    *,
    strict: bool = True,
) -> tuple[bool, List[str]]:
    """
    Chặn lỗi lệch cột `colab_trades_df` (ví dụ `Open_Price=0.01` do gán nhầm cột Lot,
    hoặc `Reason='CODE_3759'` do gán nhầm giá TP sang mã lý do) TRƯỚC khi vẽ chart Stage 6.
    """
    issues: List[str] = []
    if df is None or len(df) == 0:
        return True, issues

    bh_f = np.asarray(bar_h, dtype=np.float64)
    bl_f = np.asarray(bar_l, dtype=np.float64)
    fin_h = bh_f[np.isfinite(bh_f) & (bh_f > 0)]
    fin_l = bl_f[np.isfinite(bl_f) & (bl_f > 0)]
    if len(fin_h) > 0 and len(fin_l) > 0:
        px_lo = float(np.min(fin_l))
        px_hi = float(np.max(fin_h))
        for col in ("Open_Price", "Close_Price"):
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(vals) > 0:
                    bad = vals[(vals < px_lo * 0.5) | (vals > px_hi * 1.5)]
                    if len(bad) > 0:
                        issues.append(
                            f"[STAGE6_CORRUPT_TRADE_SCHEMA] Cột `{col}` có {len(bad)}/{len(vals)} giá trị bất thường "
                            f"(vd {float(bad.iloc[0]):.4f}) nằm ngoài biên giá nến [{px_lo:.2f} .. {px_hi:.2f}]! "
                            f"Rất có thể bị lệch index tuple (gán nhầm Lot=0.01 sang Open_Price). "
                            f"Hãy dùng `ea_core.exec_numba.sim_result_to_trades_df(res)` thay vì unpack tuple thủ công!"
                        )

    if "Reason" in df.columns:
        rsn_s = df["Reason"].astype(str)
        bad_rsn = rsn_s[rsn_s.str.match(r"^CODE_\d{2,}$", na=False)]
        if len(bad_rsn) > 0:
            issues.append(
                f"[STAGE6_CORRUPT_TRADE_SCHEMA] Cột `Reason` chứa {len(bad_rsn)} mã lạ dạng `{bad_rsn.iloc[0]}` "
                f"(thường do lệch cột lấy nhầm giá TP/SL ép sang int). "
                f"Hãy dùng `ea_core.exec_numba.sim_result_to_trades_df(res)`!"
            )

    if issues and strict:
        raise RuntimeError(
            "⛔ [STAGE6_CORRUPT_TRADE_SCHEMA] Phát hiện bảng lệnh `colab_trades_df` bị lệch cột:\n"
            + "\n".join(f"  - {m}" for m in issues)
        )
    return (len(issues) == 0), issues


def _draw_overlay_list(target_ax, ov_list: List[dict], s_i: int, e_i: int):
    has_label = False
    for ov in ov_list:
        kind = ov.get("kind", "line")
        lbl = ov.get("label")
        if lbl:
            has_label = True
        if kind == "line":
            target_ax.plot(
                ov["x"], ov["y"],
                color=ov.get("color", "#00e5ff"),
                ls=ov.get("style", "-"),
                lw=ov.get("lw", 1.2),
                alpha=ov.get("alpha", 0.95),
                label=lbl,
            )
        elif kind == "hist":
            yv = np.nan_to_num(np.asarray(ov["y"], dtype=np.float64), nan=0.0)
            cols = ["#26a69a" if v >= 0.0 else "#ef5350" for v in yv]
            target_ax.bar(
                ov["x"], yv,
                width=0.72,
                color=cols,
                alpha=ov.get("alpha", 0.45),
                label=lbl,
            )
        elif kind == "bar":
            yv = np.nan_to_num(np.asarray(ov["y"], dtype=np.float64), nan=0.0)
            c = ov.get("color", "#58a6ff")
            if str(c).lower() == "auto_sign":
                c = ["#26a69a" if v >= 0.0 else "#ef5350" for v in yv]
            target_ax.bar(
                ov["x"], yv,
                width=0.72,
                color=c,
                alpha=ov.get("alpha", 0.45),
                label=lbl,
            )
        elif kind == "band":
            target_ax.fill_between(
                ov["x"], ov["y_lo"], ov["y_hi"],
                color=ov.get("color", "#00e5ff"),
                alpha=ov.get("alpha", 0.14),
                label=lbl,
            )
        elif kind == "hline":
            target_ax.hlines(
                ov["y"], ov.get("x0", s_i), ov.get("x1", e_i),
                color=ov.get("color", "#ffd740"),
                ls=ov.get("style", "--"),
                lw=ov.get("lw", 1.0),
                label=lbl,
            )
        elif kind == "box":
            target_ax.add_patch(Rectangle(
                (ov["x0"], ov["y0"]),
                max(1, ov["x1"] - ov["x0"]),
                abs(ov["y1"] - ov["y0"]),
                facecolor=ov.get("facecolor", "#ba68c8"),
                edgecolor=ov.get("edgecolor", "#ce93d8"),
                alpha=ov.get("alpha", 0.18),
                lw=1.0,
                label=lbl,
            ))
    if has_label:
        target_ax.legend(
            loc="upper left", fontsize=7.5, ncol=4, framealpha=0.65,
            facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3",
        )


def _wrap_card_lines(lines_c: List[str], width: int = 44, max_lines: int = 4) -> str:
    wrapped: List[str] = []
    for ln in (lines_c or []):
        parts = textwrap.wrap(str(ln), width=width, break_long_words=True, break_on_hyphens=False) or [""]
        wrapped.extend(parts)
    if len(wrapped) > max_lines:
        wrapped = wrapped[:max_lines]
        if len(wrapped[-1]) > width - 3:
            wrapped[-1] = wrapped[-1][: width - 3] + "..."
    return "\n".join(wrapped)


def _render_trade_qa_chart(
    ctx: dict,
    row: pd.Series,
    out_png: str,
    symbol: str,
    tf_name: str,
    pre_entry_bars: int,
    post_exit_bars: int,
    chart_dpi: int,
    metrics: dict,
    overlays_fn: Callable,
    cards_fn: Callable,
):
    bo, bh, bl, bc, bt_dt, n_bars = ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"], ctx["bt_dt"], ctx["n_bars"]
    is_buy = int(row["Dir"]) == 1
    side = "BUY" if is_buy else "SELL"
    pnl = float(row["PnL"])
    is_win = pnl > 0.0
    ep, cp, sl, tp = float(row["Open_Price"]), float(row["Close_Price"]), float(row["SL"]), float(row["TP"])
    ei = int(row["Open_Bar"])
    si = int(row["Sig_Bar"]) if ("Sig_Bar" in row.index and pd.notna(row["Sig_Bar"])) else max(0, ei - 1)
    xi = max(ei, int(row["Close_Bar"]))
    s_i = max(0, min(si, ei) - pre_entry_bars)
    e_i = min(n_bars - 1, xi + post_exit_bars)
    xs = np.arange(s_i, e_i + 1)
    o_w, h_w, l_w, c_w = bo[s_i:e_i + 1], bh[s_i:e_i + 1], bl[s_i:e_i + 1], bc[s_i:e_i + 1]

    all_ovs = overlays_fn(ctx, row, s_i, e_i) or []
    main_ovs = [o for o in all_ovs if str(o.get("panel", "main")).lower() != "sub"]
    sub_ovs = [o for o in all_ovs if str(o.get("panel", "main")).lower() == "sub"]
    has_sub = len(sub_ovs) > 0

    fig = plt.figure(figsize=(13.2, 8.8 if has_sub else 7.8), facecolor="#0d1117")
    if has_sub:
        gs = fig.add_gridspec(3, 1, height_ratios=[3.25, 1.15, 1.15], hspace=0.14, left=0.055, right=0.975, top=0.92, bottom=0.03)
        ax = fig.add_subplot(gs[0])
        ax_sub = fig.add_subplot(gs[1], sharex=ax)
        ax_c = fig.add_subplot(gs[2])
        ax_sub.set_facecolor("#0d1117")
    else:
        gs = fig.add_gridspec(2, 1, height_ratios=[3.6, 1.15], hspace=0.18, left=0.055, right=0.975, top=0.915, bottom=0.03)
        ax = fig.add_subplot(gs[0])
        ax_sub = None
        ax_c = fig.add_subplot(gs[1])

    ax.set_facecolor("#0d1117")
    ax_c.set_facecolor("#0d1117")
    ax_c.axis("off")

    bull = c_w >= o_w
    body_lw = max(0.9, min(4.2, 220.0 / max(20, len(xs))))
    ax.vlines(xs[bull], l_w[bull], h_w[bull], color="#26a69a", lw=body_lw * 0.35)
    ax.vlines(xs[bull], o_w[bull], np.maximum(c_w[bull], o_w[bull] + 0.02), color="#26a69a", lw=body_lw)
    ax.vlines(xs[~bull], l_w[~bull], h_w[~bull], color="#ef5350", lw=body_lw * 0.35)
    ax.vlines(xs[~bull], c_w[~bull], np.maximum(o_w[~bull], c_w[~bull] + 0.02), color="#ef5350", lw=body_lw)

    _draw_overlay_list(ax, main_ovs, s_i, e_i)

    # Smart Y-Lim guard: keep candles + valid SL/TP/Entry/Exit sharp (never squished to 0!)
    med_px = float(np.nanmedian(c_w)) if len(c_w) > 0 else 0.0
    y_vals = [float(np.nanmin(l_w)), float(np.nanmax(h_w))]
    for _p in (ep, cp, sl, tp):
        if np.isfinite(_p) and _p > 0.0 and (med_px <= 0.0 or (med_px * 0.5 <= _p <= med_px * 1.5)):
            y_vals.append(float(_p))
    y_lo, y_hi = min(y_vals), max(y_vals)
    y_pad = max((y_hi - y_lo) * 0.08, max(0.5, med_px * 0.001))
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad)

    x_end_box = max(ei + 1, xi)
    if sl > 0 and (med_px <= 0.0 or med_px * 0.5 <= sl <= med_px * 1.5):
        ax.fill_between([ei, x_end_box], ep, sl, color="#ff5252", alpha=0.16)
        ax.hlines(sl, ei, x_end_box, color="#ef5350", lw=1.2, alpha=0.85)
    if tp > 0 and (med_px <= 0.0 or med_px * 0.5 <= tp <= med_px * 1.5):
        ax.fill_between([ei, x_end_box], ep, tp, color="#00e676", alpha=0.12)
        ax.hlines(tp, ei, x_end_box, color="#26a69a", lw=1.2, alpha=0.85)
    ax.hlines(ep, ei, x_end_box, color="#00e5ff", ls="--", lw=0.9, alpha=0.75)
    if s_i <= si <= e_i and si != ei:
        ax.axvline(si, color="#ffd740", ls=":", lw=1.0, alpha=0.65)
    ax.scatter([ei], [ep], marker="^" if is_buy else "v", s=95, color="#00e5ff", zorder=6)
    ax.scatter([xi], [cp], marker="X", s=95, color="#00e676" if is_win else "#ff5252", zorder=6)

    xticks = np.linspace(s_i, e_i, min(9, e_i - s_i + 1), dtype=int)
    xtick_lbls = [bt_dt[p].strftime("%Y-%m-%d\n%H:%M") for p in xticks]

    if ax_sub is not None:
        _draw_overlay_list(ax_sub, sub_ovs, s_i, e_i)
        ax_sub.axvline(ei, color="#00e5ff", ls=":", lw=0.9, alpha=0.7)
        ax_sub.axvline(xi, color="#00e676" if is_win else "#ff5252", ls=":", lw=0.9, alpha=0.7)
        if s_i <= si <= e_i:
            first_sub_line = next((o for o in sub_ovs if o.get("kind") == "line" and len(o.get("y", [])) == len(xs)), None)
            if first_sub_line is not None:
                yv_si = float(first_sub_line["y"][si - s_i])
                if np.isfinite(yv_si):
                    ax_sub.scatter([si], [yv_si], s=85, facecolors="none", edgecolors="#ffd740", linewidths=1.8, zorder=7)
        ax_sub.set_xticks(xticks)
        ax_sub.set_xticklabels(xtick_lbls, fontsize=7.5, color="#c9d1d9")
        ax_sub.tick_params(colors="#c9d1d9", labelsize=8)
        ax_sub.grid(color="#30363d", alpha=0.35)
        plt.setp(ax.get_xticklabels(), visible=False)
    else:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xtick_lbls, fontsize=7.5, color="#c9d1d9")

    ax.tick_params(colors="#c9d1d9", labelsize=8)
    ax.grid(color="#30363d", alpha=0.35)
    fig.suptitle(
        f"Trade #{int(row['Trade_No']):03d} | {symbol} {tf_name} | {side} | PnL: {pnl:+.2f} USD ({row['R_Mult']:+.2f}R) | {row['Reason']}",
        color="#00e676" if is_win else "#ff5252",
        fontsize=10.8,
        fontweight="bold",
        y=0.968,
    )

    c1, c2, c3 = cards_fn(ctx, row, metrics)
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    for cx, ec, tc, lines_c in [
        (0.005, "#00e5ff", "1. LY DO VAO LENH", c1),
        (0.340, "#ffd740", "2. BO LOC & QUAN TRI RUI RO", c2),
        (0.675, "#00e676" if is_win else "#ff5252", "3. DIEN BIEN & DONG LENH", c3),
    ]:
        ax_c.add_patch(FancyBboxPatch((cx, 0.04), 0.32, 0.90, boxstyle="round,pad=0.012", fc="#161b22", ec=ec, lw=1.3))
        ax_c.text(cx + 0.014, 0.82, tc, color=ec, fontsize=8.6, fontweight="bold", va="center")
        ax_c.text(cx + 0.014, 0.42, _wrap_card_lines(lines_c, width=44, max_lines=4), color="#e6edf3", fontsize=7.8, va="center", linespacing=1.38)

    fig.savefig(out_png, dpi=chart_dpi, facecolor="#0d1117")
    plt.close(fig)


def run_stage6_release(
    ea_name: str,
    ea_version: str,
    symbol: str,
    tf_name: str,
    colab_trades_df: pd.DataFrame,
    bar_t: np.ndarray,
    bar_o: np.ndarray,
    bar_h: np.ndarray,
    bar_l: np.ndarray,
    bar_c: np.ndarray,
    *,
    lots: float = 0.01,
    init_cap: float = 1000.0,
    max_sl_usd: float = 20.0,
    max_daily_loss_usd: float = 100.0,
    sess_start_min: int = 420,
    sess_end_min: int = 1260,
    ext_dict: Optional[Dict[str, Any]] = None,
    series_dict: Optional[Dict[str, np.ndarray]] = None,
    eq_curve: Optional[np.ndarray] = None,
    mc_stats: Optional[Dict[str, Any]] = None,
    parity_html: str = "",
    base_params: Optional[Dict[str, Any]] = None,
    pre_entry_bars: int = 60,
    post_exit_bars: int = 8,
    max_export_charts: Optional[int] = 100,
    chart_dpi: int = 110,
    upload_to_drive: bool = True,
    download_zip: bool = True,
    drive_root_folder: str = "EA_Reports",
    tv_max_bars: int = 80_000,
    log_registry: bool = True,
    chart_overlays: Any = None,
    strict_overlays: bool = True,
) -> Dict[str, Any]:
    """Chạy trọn gói Stage 6 chuẩn hóa cho mọi chiến lược trong ea-quant-core."""
    assert colab_trades_df is not None and len(colab_trades_df) > 0, "[STAGE6] colab_trades_df rỗng!"
    from . import validator as _val

    t_start = time.time()
    ext_dict = dict(ext_dict or {})
    series_dict = {k: np.asarray(v, dtype=np.float64) for k, v in (series_dict or {}).items() if v is not None}

    bo = np.asarray(bar_o, dtype=np.float64)
    bh = np.asarray(bar_h, dtype=np.float64)
    bl = np.asarray(bar_l, dtype=np.float64)
    bc = np.asarray(bar_c, dtype=np.float64)
    bt = np.asarray(bar_t, dtype=np.int64)
    n_bars = len(bc)
    bt_dt = pd.to_datetime(bt, unit="ms").tz_localize(None)

    # Validate open CHART_OVERLAYS contract BEFORE rendering 100 charts
    _, _, norm_overlays = _val.validate_chart_overlays(
        chart_overlays=chart_overlays,
        series_dict=series_dict,
        n_bars=n_bars,
        strict=strict_overlays,
        stage_name="Stage 6 Release",
    )
    # Auto-sync main-panel line overlays into series_dict so TradingView HTML chart displays them too
    for _ov in norm_overlays:
        if str(_ov.get("panel", "main")).lower() == "main" and str(_ov.get("kind", "line")).lower() == "line":
            _k = str(_ov.get("name", ""))
            if _k and _k not in series_dict and _ov.get("data") is not None:
                series_dict[_k] = np.asarray(_ov["data"], dtype=np.float64)

    # 1. Normalize trades & compute metrics
    df = colab_trades_df.copy().reset_index(drop=True)
    if "PnL" not in df.columns and "Profit" in df.columns:
        df["PnL"] = df["Profit"]
    df["Open_Time_UTC"] = pd.to_datetime(df["Open_Time_UTC"]).dt.tz_localize(None)
    df["Close_Time_UTC"] = pd.to_datetime(df["Close_Time_UTC"]).dt.tz_localize(None)
    if "Open_ms" not in df.columns:
        df["Open_ms"] = df["Open_Time_UTC"].astype("datetime64[ms]").astype("int64")
    if "Close_ms" not in df.columns:
        df["Close_ms"] = df["Close_Time_UTC"].astype("datetime64[ms]").astype("int64")
    if "Reason" not in df.columns:
        df["Reason"] = df["Exit_Reason"] if "Exit_Reason" in df.columns else "OTHER"
    if "Type" not in df.columns:
        df["Type"] = ["buy" if int(x) == 1 else "sell" for x in df.get("Dir", [1] * len(df))]
    df["Type"] = df["Type"].astype(str).str.lower()
    df["Dir"] = np.where(df["Type"] == "buy", 1, -1)
    validate_stage6_trades_sanity(df, bh, bl, strict=True)
    df["Risk_USD"] = (df["Open_Price"] - df["SL"]).abs() * (100.0 * lots)
    df["R_Mult"] = np.where(df["Risk_USD"] > 1e-6, df["PnL"] / df["Risk_USD"], 0.0)
    df["Year"] = df["Close_Time_UTC"].dt.year
    df["Month"] = df["Close_Time_UTC"].dt.to_period("M").astype(str)
    df["Trade_No"] = np.arange(1, len(df) + 1)
    df["Open_Bar"] = np.clip(np.searchsorted(bt, df["Open_ms"].to_numpy(dtype=np.int64), side="right") - 1, 0, max(0, n_bars - 1))
    df["Close_Bar"] = np.clip(np.searchsorted(bt, df["Close_ms"].to_numpy(dtype=np.int64), side="right") - 1, 0, max(0, n_bars - 1))
    df["Sig_Bar"] = df["Signal_Bar"].astype(int) if "Signal_Bar" in df.columns else np.maximum(0, df["Open_Bar"] - 1)

    if eq_curve is not None and len(eq_curve) == n_bars:
        eq_arr = np.asarray(eq_curve, dtype=np.float64)
    else:
        df_tmp = df.sort_values("Close_Time_UTC")
        eq_arr = init_cap + np.interp(bt, df_tmp["Close_ms"].to_numpy(), df_tmp["PnL"].cumsum().to_numpy(), left=0.0)

    net_profit = float(df["PnL"].sum())
    peak_eq = np.maximum.accumulate(eq_arr)
    dd_arr = eq_arr - peak_eq
    max_dd = float(abs(np.min(dd_arr))) if len(dd_arr) else 0.0
    rf = (net_profit / max_dd) if max_dd > 1e-9 else 0.0
    gw = float(df.loc[df["PnL"] > 0, "PnL"].sum())
    gl = float(abs(df.loc[df["PnL"] <= 0, "PnL"].sum()))
    pf = (gw / gl) if gl > 1e-9 else (99.0 if gw > 0 else 0.0)
    winrate = float((df["PnL"] > 0).mean() * 100.0)
    n_trades = len(df)

    df_ord = df.sort_values("Close_Time_UTC", kind="mergesort").copy()
    streak_before_map = {}
    cur_ls = bt_max_streak = 0
    cur_ls_usd = bt_max_streak_usd = 0.0
    for idx_r, row in df_ord.iterrows():
        streak_before_map[idx_r] = cur_ls
        if row["PnL"] <= 0.0:
            cur_ls += 1
            cur_ls_usd += abs(float(row["PnL"]))
            if cur_ls > bt_max_streak:
                bt_max_streak, bt_max_streak_usd = cur_ls, cur_ls_usd
        else:
            cur_ls = 0
            cur_ls_usd = 0.0
    df["Streak_Before"] = [streak_before_map[i] for i in df.index]
    largest_loss_usd = float(abs(df["PnL"].min())) if df["PnL"].min() < 0 else 0.0

    z_mt5, z_conf, n_runs = _calc_zscore(df_ord["PnL"].values)

    mc_res = dict(mc_stats or {})
    if not mc_res:
        mc_in = df.copy()
        mc_in["Profit"] = mc_in["PnL"]
        mc_in["CloseTime"] = mc_in["Close_Time_UTC"]
        sig_mc = inspect.signature(run_monthly_block_mc)
        kw_mc = {"n_iterations": 5000}
        if "init_cap" in sig_mc.parameters:
            kw_mc["init_cap"] = init_cap
        mc_res = run_monthly_block_mc(mc_in, **kw_mc)

    rng = np.random.default_rng(42)
    p_loss = float((df_ord["PnL"].values <= 0.0).mean())
    mc_streaks = np.zeros(5000, dtype=np.int32)
    for it in range(5000):
        sim = rng.random(len(df_ord)) < p_loss
        mx = c = 0
        for v in sim:
            if v:
                c += 1
                mx = max(mx, c)
            else:
                c = 0
        mc_streaks[it] = mx
    mc95_streak = int(np.percentile(mc_streaks, 95))
    mc99_streak = int(np.percentile(mc_streaks, 99))

    df_year = _group_stats_table(df, "Year")
    df_dir = _group_stats_table(df, "Type")
    df_reason = _group_stats_table(df, "Reason")
    monthly_pnl = df_ord.groupby("Month")["PnL"].sum()

    replay_meta_obj = dict(ext_dict.get("replay_meta") or {})
    ctx = {
        "bo": bo, "bh": bh, "bl": bl, "bc": bc, "bt": bt, "bt_dt": bt_dt,
        "n_bars": n_bars, "df": df, "lots": lots,
        "series_dict": series_dict,
        "chart_overlays": norm_overlays,
        "series_styles": replay_meta_obj.get("series_styles") or [],
        "bt_max_streak": bt_max_streak,
        "bt_max_streak_usd": bt_max_streak_usd,
        "largest_loss_usd": largest_loss_usd,
        "mc95_streak": mc95_streak,
        "mc99_streak": mc99_streak,
    }
    overlays_fn = ext_dict["overlays"] if callable(ext_dict.get("overlays")) else _default_overlays
    cards_fn = ext_dict["cards"] if callable(ext_dict.get("cards")) else _default_trade_cards
    extra_cols_fn = ext_dict["extra_cols"] if callable(ext_dict.get("extra_cols")) else (lambda r: {})

    suffix = str(ext_dict.get("run_tag_suffix", f"Cap{int(max_sl_usd)}_Day{int(max_daily_loss_usd)}")).strip("_")
    run_tag = f"{ea_name}_{tf_name}_{suffix}_{pd.Timestamp.utcnow():%Y%m%d_%H%M}"
    base_tmp = "/content" if os.path.exists("/content") else "reports"
    local_stage_dir = os.path.join(base_tmp, f"stage6_{run_tag}")
    local_charts_dir = os.path.join(local_stage_dir, "charts")
    drive_mount_out = f"/content/drive/MyDrive/{drive_root_folder}/{ea_name}/{run_tag}"
    if os.path.exists(local_stage_dir):
        shutil.rmtree(local_stage_dir)
    os.makedirs(local_charts_dir, exist_ok=True)

    # 2. Export .set & equity curve
    set_params = dict(base_params or {})
    set_params.update({
        "InpUseFixedLot": "true",
        "InpFixedLot": lots,
        "InpSessionStartMin": sess_start_min,
        "InpSessionEndMin": sess_end_min,
        "InpWarmupBars": 30,
        "InpEnableDashboard": "true",
        "InpEnableTelegram": "false",
    })
    if callable(ext_dict.get("set_extra")):
        set_params.update(ext_dict["set_extra"](ctx) or {})
    elif isinstance(ext_dict.get("set_extra"), dict):
        set_params.update(ext_dict["set_extra"])

    set_filename = f"{ea_name}_{tf_name}.set"
    set_path = os.path.join(local_stage_dir, set_filename)
    with open(set_path, "w", encoding="utf-8") as f:
        f.write("\r\n".join(f"{k}={v}" for k, v in set_params.items()))

    eq_path = os.path.join(local_stage_dir, "equity_curve.png")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.0]}, facecolor="#0d1117")
    ax1.set_facecolor("#0d1117")
    ax2.set_facecolor("#0d1117")
    ax1.plot(bt_dt, eq_arr, color="#00e676", lw=1.4, label=f"Equity (Net: {net_profit:+.2f} USD)")
    ax1.set_title(f"{ea_name} ({symbol} {tf_name}) | RF={rf:.2f} | PF={pf:.2f} | WR={winrate:.2f}% | Trades={n_trades}", color="#e6edf3", fontsize=10, fontweight="bold")
    ax1.tick_params(colors="#c9d1d9")
    ax1.grid(color="#30363d", alpha=0.45)
    ax1.legend(loc="upper left", facecolor="#161b22", labelcolor="#e6edf3")
    ax2.fill_between(bt_dt, dd_arr, 0, color="#ff5252", alpha=0.45, label=f"Tick Max DD: -{max_dd:.2f} USD")
    ax2.tick_params(colors="#c9d1d9")
    ax2.grid(color="#30363d", alpha=0.45)
    ax2.legend(loc="lower left", facecolor="#161b22", labelcolor="#e6edf3")
    plt.tight_layout()
    fig.savefig(eq_path, dpi=130, facecolor="#0d1117")
    plt.close(fig)
    eq_b64 = base64.b64encode(open(eq_path, "rb").read()).decode("utf-8")

    # 3. Render QA charts & 3-page PDF dossier
    idx_top_wins = df.sort_values("PnL", ascending=False).head(20).index.tolist()
    idx_worst_loss = df.sort_values("PnL", ascending=True).head(20).index.tolist()
    pdf_sample_win = idx_top_wins[:2]
    pdf_sample_loss = idx_worst_loss[:2]

    chosen = set(idx_top_wins + idx_worst_loss)
    if max_export_charts is None or max_export_charts >= len(df):
        selected_indices = list(df.index)
    else:
        remain = [i for i in df.index if i not in chosen]
        need = max(0, max_export_charts - len(chosen))
        if need > 0 and remain:
            chosen.update(remain[p] for p in np.linspace(0, len(remain) - 1, min(need, len(remain)), dtype=int))
        selected_indices = sorted(chosen)

    metrics_pack = {"rf": rf, "pf": pf, "bt_max_streak": bt_max_streak}
    chart_files_map = {}
    for cnt_i, idx_d in enumerate(selected_indices, 1):
        r = df.loc[idx_d]
        fn = f"trade_{int(r['Trade_No']):03d}_{r['Type']}_{'WIN' if r['PnL'] > 0 else 'LOSS'}_{r['Reason']}.png"
        lp = os.path.join(local_charts_dir, fn)
        _render_trade_qa_chart(ctx, r, lp, symbol, tf_name, pre_entry_bars, post_exit_bars, chart_dpi, metrics_pack, overlays_fn, cards_fn)
        chart_files_map[idx_d] = (fn, lp)
        if cnt_i % 20 == 0 or cnt_i == len(selected_indices):
            print(f"   Rendered {cnt_i}/{len(selected_indices)} charts...")

    pdf_filename = f"{ea_name}_Quant_Dossier.pdf"
    pdf_path = os.path.join(local_stage_dir, pdf_filename)
    with PdfPages(pdf_path) as pdf:
        fig1 = plt.figure(figsize=(11.69, 8.27), facecolor="#0d1117")
        fig1.text(0.04, 0.945, f"{ea_name} ({ea_version}) — EXECUTIVE QUANT DOSSIER ({tf_name})", color="#ffd740", fontsize=16, fontweight="bold")
        for ki, (klbl, kval, kclr) in enumerate([
            ("NET PROFIT", f"{net_profit:+.2f} USD", "#00e676"),
            ("MAX DD", f"-{max_dd:.2f} USD", "#ff5252"),
            ("RF", f"{rf:.2f}", "#00e5ff"),
            ("PF", f"{pf:.2f}", "#00e5ff"),
            ("WINRATE", f"{winrate:.2f}%", "#ffd740"),
            ("TRADES", f"{n_trades}", "#e6edf3"),
        ]):
            ra = fig1.add_axes([0.04 + ki * 0.155, 0.785, 0.142, 0.095], facecolor="#161b22")
            ra.set_xticks([])
            ra.set_yticks([])
            ra.text(0.5, 0.68, klbl, color="#8b949e", fontsize=7.2, ha="center", fontweight="bold")
            ra.text(0.5, 0.30, kval, color=kclr, fontsize=11.5, ha="center", fontweight="bold")
        ax_e = fig1.add_axes([0.06, 0.14, 0.90, 0.58])
        ax_e.imshow(mpimg.imread(eq_path))
        ax_e.axis("off")
        fig1.text(0.04, 0.05, f"MT5 Z-Score: {z_mt5:+.2f} ({z_conf:.1f}%, Runs={n_runs}) | Streak: {bt_max_streak} (-${bt_max_streak_usd:.2f}) | Largest Loss: -${largest_loss_usd:.2f}", color="#c9d1d9", fontsize=8.8)
        pdf.savefig(fig1, facecolor="#0d1117")
        plt.close(fig1)

        fig2 = plt.figure(figsize=(11.69, 8.27), facecolor="#0d1117")
        fig2.text(0.04, 0.945, f"{ea_name} — MONTHLY PnL, MONTE CARLO & BREAKDOWN", color="#00e5ff", fontsize=14.5, fontweight="bold")
        ax_m = fig2.add_axes([0.06, 0.56, 0.90, 0.33], facecolor="#161b22")
        ax_m.bar(range(len(monthly_pnl)), monthly_pnl.values, color=["#00e676" if v >= 0 else "#ff5252" for v in monthly_pnl.values], width=0.72)
        ax_m.set_xticks(range(len(monthly_pnl)))
        ax_m.set_xticklabels(list(monthly_pnl.index), rotation=60, ha="right", fontsize=6.5, color="#c9d1d9")
        ax_m.tick_params(axis="y", colors="#c9d1d9", labelsize=8)
        t_txt = f"MC DD95/99: {mc_res.get('BlockMC_DD95', 0):.0f}/{mc_res.get('BlockMC_DD99', 0):.0f} | SafeCap: {mc_res.get('Safe_Capital_001_Lot', init_cap):.2f} | Streak MC95/99: {mc95_streak}/{mc99_streak}\n\n"
        t_txt += df_year.to_string(index=False) + "\n\n" + df_dir.to_string(index=False) + "\n\n" + df_reason.to_string(index=False)
        ax_t = fig2.add_axes([0.04, 0.04, 0.92, 0.46], facecolor="#161b22")
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        ax_t.text(0.02, 0.5, t_txt, color="#e6edf3", fontsize=7.6, family="monospace", va="center")
        pdf.savefig(fig2, facecolor="#0d1117")
        plt.close(fig2)

        fig3 = plt.figure(figsize=(11.69, 8.27), facecolor="#0d1117")
        fig3.text(0.04, 0.96, f"{ea_name} — SAMPLE QA TRADES (2 BEST WINS & 2 WORST LOSSES)", color="#00e676", fontsize=13.5, fontweight="bold")
        for idx_s, coords in zip(pdf_sample_win + pdf_sample_loss, [(0.02, 0.50, 0.47, 0.43), (0.51, 0.50, 0.47, 0.43), (0.02, 0.03, 0.47, 0.43), (0.51, 0.03, 0.47, 0.43)]):
            if idx_s in chart_files_map:
                ai = fig3.add_axes(coords)
                ai.imshow(mpimg.imread(chart_files_map[idx_s][1]))
                ai.axis("off")
        pdf.savefig(fig3, facecolor="#0d1117")
        plt.close(fig3)

    # 4. Drive API v3 upsert
    drive_folder_url = drive_pdf_url = drive_set_url = drive_eq_url = drive_html_url = ""
    chart_drive_urls = {}
    drive_service = None
    run_folder_id = None
    existing_root = {}

    if upload_to_drive:
        try:
            from google.colab import auth
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaFileUpload
            auth.authenticate_user()
            drive_service = build("drive", "v3")

            def _folder(name, parent="root"):
                sn = name.replace("'", "\\'")
                res = drive_service.files().list(
                    q=f"name='{sn}' and mimeType='application/vnd.google-apps.folder' and '{parent}' in parents and trashed=false",
                    fields="files(id,webViewLink)",
                ).execute().get("files", [])
                if res:
                    return res[0]["id"], res[0].get("webViewLink", f"https://drive.google.com/drive/folders/{res[0]['id']}")
                fd = drive_service.files().create(
                    body={"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]},
                    fields="id,webViewLink",
                ).execute()
                return fd["id"], fd.get("webViewLink", f"https://drive.google.com/drive/folders/{fd['id']}")

            def _list_files(fid):
                out, tok = {}, None
                while True:
                    res = drive_service.files().list(q=f"'{fid}' in parents and trashed=false", fields="nextPageToken,files(id,name)", pageSize=1000, pageToken=tok).execute()
                    for it in res.get("files", []):
                        out[it["name"]] = it["id"]
                    tok = res.get("nextPageToken")
                    if not tok:
                        break
                return out

            def _upsert(lp, fn, fid, mime, ex_map, retries=3):
                media = MediaFileUpload(lp, mimetype=mime, resumable=False)
                for att in range(retries):
                    try:
                        if fn in ex_map:
                            obj = drive_service.files().update(fileId=ex_map[fn], media_body=media, fields="id,name,webViewLink").execute()
                        else:
                            obj = drive_service.files().create(body={"name": fn, "parents": [fid]}, media_body=media, fields="id,name,webViewLink").execute()
                        ex_map[fn] = obj["id"]
                        return obj.get("webViewLink", f"https://drive.google.com/file/d/{obj['id']}/view")
                    except Exception:
                        if att == retries - 1:
                            raise
                        time.sleep(1.5 * (att + 1))

            root_id, _ = _folder(drive_root_folder)
            ea_fid, _ = _folder(ea_name, root_id)
            run_folder_id, drive_folder_url = _folder(run_tag, ea_fid)
            charts_fid, _ = _folder("charts", run_folder_id)
            existing_root = _list_files(run_folder_id)
            existing_charts = _list_files(charts_fid)

            drive_pdf_url = _upsert(pdf_path, pdf_filename, run_folder_id, "application/pdf", existing_root)
            drive_set_url = _upsert(set_path, set_filename, run_folder_id, "text/plain", existing_root)
            drive_eq_url = _upsert(eq_path, "equity_curve.png", run_folder_id, "image/png", existing_root)
            for ci, (idx_d, (fn, lp)) in enumerate(chart_files_map.items(), 1):
                chart_drive_urls[idx_d] = _upsert(lp, fn, charts_fid, "image/png", existing_charts)
                if ci % 20 == 0 or ci == len(chart_files_map):
                    print(f"   Uploaded {ci}/{len(chart_files_map)} charts...")
        except Exception as e:
            print(f"⚠️ Drive upsert fallback: {e}")
            drive_service = None

    # 5. HTML Live Replay Report
    n_tv = min(n_bars, tv_max_bars)
    tv_offset = max(0, n_bars - n_tv)
    replay_obj = {
        "offset": int(tv_offset),
        "t": (bt[tv_offset:] // 1000).astype(np.int64).tolist(),
        "o": np.round(bo[tv_offset:], 2).tolist(),
        "h": np.round(bh[tv_offset:], 2).tolist(),
        "l": np.round(bl[tv_offset:], 2).tolist(),
        "c": np.round(bc[tv_offset:], 2).tolist(),
    }
    for s_key, arr_np in series_dict.items():
        if len(arr_np) == n_bars:
            replay_obj[s_key] = [None if (not np.isfinite(v)) else round(float(v), 2) for v in arr_np[tv_offset:]]
    tv_b64 = base64.b64encode(gzip.compress(json.dumps(replay_obj).encode("utf-8"))).decode("ascii")

    if not replay_meta_obj.get("series_styles"):
        palette = ["#00e676", "#ffd740", "#ff9800", "#00e5ff", "#ff5252"]
        replay_meta_obj["series_styles"] = [
            {"key": k, "label": k, "color": palette[i % len(palette)], "width": 1.5}
            for i, k in enumerate(series_dict.keys())
            if k in replay_obj
        ]
    replay_meta_obj.setdefault("default_speed", 5)

    trades_replay_list = [
        {
            "no": int(r["Trade_No"]), "side": str(r["Type"]),
            "open_bar": int(r["Open_Bar"]), "sig_bar": int(r["Sig_Bar"]),
            "entry": float(r["Open_Price"]), "sl": float(r["SL"]), "tp": float(r["TP"]),
            "pnl": float(r["PnL"]), "reason": str(r["Reason"]),
        }
        for _, r in df.iterrows()
    ]
    trades_replay_json = json.dumps(trades_replay_list).replace("</", "<\\/")
    replay_meta_json = json.dumps(replay_meta_obj).replace("</", "<\\/")

    extra_headers = list((extra_cols_fn(df.iloc[0]) or {}).keys())
    trade_rows_html = []
    for idx_d, r in df.iterrows():
        has_img = idx_d in chart_files_map
        link_url = chart_drive_urls.get(idx_d, f"charts/{chart_files_map[idx_d][0]}" if has_img else "")
        img_btn = f'<a class="img-btn" href="{html.escape(link_url)}" target="_blank" rel="noopener">🔍 Xem ảnh</a>' if has_img else "—"
        pcls = "win" if r["PnL"] > 0 else "loss"
        ext_map = extra_cols_fn(r) or {}
        ext_tds = "".join(f"<td>{html.escape(str(ext_map.get(h, '')))}</td>" for h in extra_headers)
        trade_rows_html.append(
            f'<tr data-type="{r["Type"]}" data-res="{pcls}" data-reason="{r["Reason"]}" data-img="{1 if has_img else 0}">'
            f'<td>{int(r["Trade_No"])}</td><td>{r["Open_Time_UTC"]}</td><td>{r["Close_Time_UTC"]}</td>'
            f'<td class="{r["Type"]}">{r["Type"]}</td>{ext_tds}'
            f'<td>{r["Open_Price"]:.2f}</td><td>{r["Close_Price"]:.2f}</td><td>{r["SL"]:.2f}</td><td>{r["TP"]:.2f}</td>'
            f'<td class="{pcls}">{r["PnL"]:+.2f}</td><td class="{pcls}">{r["R_Mult"]:+.2f}R</td>'
            f'<td>{r["Reason"]}</td><td>{int(r["Streak_Before"])}</td><td>{img_btn}</td>'
            f'<td><button class="live-btn" onclick="openTradeReplay({int(idx_d)})">📈 Chart Live</button></td></tr>'
        )

    nav_links = [x for x in [
        f'<a href="{drive_folder_url}" target="_blank">📁 Thư mục Drive</a>' if drive_folder_url else "",
        f'<a href="{drive_pdf_url}" target="_blank">📄 Quant Dossier PDF</a>' if drive_pdf_url else "",
        f'<a href="{drive_set_url}" target="_blank">⚙️ File .set MT5</a>' if drive_set_url else "",
        f'<a href="{drive_eq_url}" target="_blank">📈 equity_curve.png</a>' if drive_eq_url else "",
    ] if x]
    set_b64 = base64.b64encode(open(set_path, "rb").read()).decode("utf-8")
    nav_links.append(f'<a download="{set_filename}" href="data:text/plain;base64,{set_b64}">⬇️ Tải trực tiếp .set</a>')

    topbar_text = " | ".join(ext_dict.get("topbar_items") or [f"{ea_name} {ea_version}", f"{symbol} {tf_name}", f"Lot={lots:.2f}"])
    th_extra = "".join(f"<th>{html.escape(h)}</th>" for h in extra_headers)
    default_spd = int(replay_meta_obj.get("default_speed", 5))
    parity_block = f'<div class="panel"><h2>Stage 4 — Đối chiếu MT5 Parity</h2>{parity_html}</div>' if parity_html else ""

    html_path = os.path.join(local_stage_dir, "EA_Quant_Report.html")
    report_html = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>{ea_name} — Stage 6 Report</title>
<style>body{{background:#0d1117;color:#e6edf3;font-family:Segoe UI,Arial,sans-serif;margin:20px}}
h1,h2{{color:#ffd740}}.topbar{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin-bottom:16px;font-size:13.5px}}
.topbar a{{color:#00e5ff;text-decoration:none;font-weight:600;margin:0 6px}}.kpis{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;min-width:130px}}
.lbl{{color:#8b949e;font-size:11px;text-transform:uppercase}}.val{{font-size:19px;font-weight:bold;margin-top:4px}}
.grid3{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin:16px 0}}
.panel{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;margin:14px 0}}.eq-img{{width:100%;border-radius:8px;border:1px solid #30363d}}
table{{border-collapse:collapse;width:100%;font-size:12.5px}}th,td{{border:1px solid #30363d;padding:6px 8px;text-align:right;white-space:nowrap}}
th{{background:#161b22;color:#58a6ff;text-align:center;position:sticky;top:0}}.win,.buy{{color:#00e676;font-weight:600}}.loss,.sell{{color:#ff5252;font-weight:600}}
.img-btn{{color:#00e5ff;text-decoration:none;font-weight:600}}.live-btn{{background:#21262d;color:#00e676;border:1px solid #30363d;padding:3px 8px;border-radius:5px;cursor:pointer;font-size:11.5px}}
.live-btn:hover{{border-color:#00e676}}.filters{{margin:14px 0 8px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}}
.filters button{{background:#21262d;color:#e6edf3;border:1px solid #30363d;padding:6px 12px;border-radius:6px;cursor:pointer;font-size:12px}}
.filters button.active{{background:#1f6feb;border-color:#58a6ff}}.table-wrap{{max-height:680px;overflow:auto;border:1px solid #30363d;border-radius:8px}}</style></head><body>
<h1>{ea_name} ({ea_version}) — Stage 6 Quant Report ({symbol} {tf_name})</h1>
<div class="topbar">{html.escape(topbar_text)}<br><b>Liên kết nhanh:</b> {" | ".join(nav_links)}</div>
<div class="kpis">
  <div class="card"><div class="lbl">Net Profit</div><div class="val win">{net_profit:+.2f} USD</div></div>
  <div class="card"><div class="lbl">Max DD (Tick)</div><div class="val loss">-{max_dd:.2f} USD</div></div>
  <div class="card"><div class="lbl">Recovery Factor</div><div class="val" style="color:#00e5ff">{rf:.2f}</div></div>
  <div class="card"><div class="lbl">Profit Factor</div><div class="val" style="color:#00e5ff">{pf:.2f}</div></div>
  <div class="card"><div class="lbl">Winrate</div><div class="val" style="color:#ffd740">{winrate:.2f}%</div></div>
  <div class="card"><div class="lbl">Total Trades</div><div class="val">{n_trades}</div></div>
  <div class="card"><div class="lbl">MC DD95 / DD99</div><div class="val">{mc_res.get('BlockMC_DD95', 0):.0f} / {mc_res.get('BlockMC_DD99', 0):.0f}</div></div>
  <div class="card"><div class="lbl">Safe Cap (0.01)</div><div class="val">{mc_res.get('Safe_Capital_001_Lot', init_cap):.2f} USD</div></div>
  <div class="card"><div class="lbl">MT5 Z-Score</div><div class="val">{z_mt5:+.2f} ({z_conf:.1f}%)</div></div>
  <div class="card"><div class="lbl">Max Loss Streak</div><div class="val loss">{bt_max_streak} (-${bt_max_streak_usd:.2f})</div></div>
  <div class="card"><div class="lbl">Largest Loss</div><div class="val loss">-${largest_loss_usd:.2f}</div></div>
</div>
{parity_block}
<img class="eq-img" src="data:image/png;base64,{eq_b64}">
<div class="grid3">
  <div class="panel"><h2>Theo Năm</h2>{df_year.to_html(index=False, border=0)}</div>
  <div class="panel"><h2>BUY vs SELL</h2>{df_dir.to_html(index=False, border=0)}</div>
  <div class="panel"><h2>Lý do đóng lệnh</h2>{df_reason.to_html(index=False, border=0)}</div>
</div>
<div id="tv-panel" class="panel">
  <div id="replay-bar" style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:8px;font-size:12px">
    <button class="live-btn" onclick="stepTrade(-1)">◀ Lệnh trước</button>
    <button class="live-btn" onclick="stepTrade(1)">Lệnh sau ▶</button>
    <span id="replay-title" style="color:#ffd740;font-weight:700;margin:0 6px">Chưa chọn lệnh</span>
    <button class="live-btn" onclick="jumpTo('entry')">🎯 Về Entry</button>
    <button class="live-btn" onclick="jumpTo('signal')">⏮ Replay từ Signal</button>
    <button class="live-btn" id="btn-play" onclick="togglePlay()">▶ Chạy</button>
    <button class="live-btn" onclick="stepBar(1)">▶| +1 Nến</button>
    <button class="live-btn" onclick="zoomBars(-15)">🔍 +</button>
    <button class="live-btn" onclick="zoomBars(15)">🔍 -</button>
    <select id="replay-speed" style="background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:5px;padding:3px 6px">
      <option value="1" {"selected" if default_spd == 1 else ""}>1 nến/s</option>
      <option value="5" {"selected" if default_spd == 5 else ""}>5 nến/s</option>
      <option value="15" {"selected" if default_spd == 15 else ""}>15 nến/s</option>
      <option value="30" {"selected" if default_spd == 30 else ""}>30 nến/s</option>
    </select>
    <button class="live-btn" style="color:#ff5252" onclick="stopPlay();document.getElementById('tv-panel').style.display='none'">✕ Đóng</button>
  </div>
  <input id="replay-slider" type="range" min="0" max="1" value="0" style="width:100%;accent-color:#00e5ff;margin-bottom:6px" oninput="scrubTo(Number(this.value))">
  <div id="tv-hud" style="background:#0d1117;border:1px solid #30363d;border-radius:5px;padding:5px 10px;font-size:11.5px;color:#c9d1d9;margin-bottom:6px;font-family:Consolas,monospace"></div>
  <canvas id="tvCanvas" width="1280" height="460" style="width:100%;background:#0d1117;border:1px solid #30363d;border-radius:6px;cursor:grab"></canvas>
</div>
<h2>Danh sách toàn bộ {n_trades} lệnh</h2>
<div class="filters">
  <button class="active" onclick="flt('all',this)">Tất cả ({n_trades})</button>
  <button onclick="flt('img',this)">Chỉ lệnh có ảnh ({len(chart_files_map)})</button>
  <button onclick="flt('win',this)">Thắng</button><button onclick="flt('loss',this)">Thua</button>
  <button onclick="flt('buy',this)">BUY</button><button onclick="flt('sell',this)">SELL</button>
  <button onclick="flt('TP',this)">TP</button><button onclick="flt('SL',this)">SL</button><button onclick="flt('BE',this)">BE</button>
  <span id="cnt-lbl" style="color:#8b949e;font-size:12px;margin-left:8px">Hiển thị: {n_trades}</span>
</div>
<div class="table-wrap"><table id="tr-tbl"><thead><tr><th>#</th><th>Open</th><th>Close</th><th>Type</th>{th_extra}<th>Open</th><th>Close</th><th>SL</th><th>TP</th><th>PnL</th><th>R</th><th>Reason</th><th>Streak</th><th>QA</th><th>Chart Live</th></tr></thead><tbody>{''.join(trade_rows_html)}</tbody></table></div>
<script>
const TV_B64="{tv_b64}";const TRADES_META={trades_replay_json};const REPLAY_META={replay_meta_json};
let TV_D=null,curTradeIdx=0,curBar=0,playTimer=null,viewBars=80,isDrag=false,dragStartX=0,dragStartBar=0;
async function loadTV(){{if(TV_D)return TV_D;const bin=Uint8Array.from(atob(TV_B64),c=>c.charCodeAt(0));const ds=new DecompressionStream("gzip");const w=ds.writable.getWriter();w.write(bin);w.close();TV_D=JSON.parse(await new Response(ds.readable).text());const sl=document.getElementById("replay-slider");sl.min=TV_D.offset;sl.max=TV_D.offset+TV_D.c.length-1;bindCanvasEvents();return TV_D;}}
function bindCanvasEvents(){{const cv=document.getElementById("tvCanvas");cv.addEventListener("wheel",e=>{{e.preventDefault();zoomBars(e.deltaY>0?12:-12);}},{{passive:false}});cv.addEventListener("mousedown",e=>{{isDrag=true;dragStartX=e.clientX;dragStartBar=curBar;cv.style.cursor="grabbing";}});window.addEventListener("mouseup",()=>{{isDrag=false;cv.style.cursor="grab";}});window.addEventListener("mousemove",e=>{{if(!isDrag||!TV_D)return;const pxPerBar=cv.getBoundingClientRect().width/Math.max(10,viewBars);curBar=dragStartBar+Math.round((dragStartX-e.clientX)/Math.max(1,pxPerBar));drawReplay();}});}}
function zoomBars(d){{viewBars=Math.max(20,Math.min(320,viewBars+d));drawReplay();}}
function stopPlay(){{if(playTimer){{clearInterval(playTimer);playTimer=null;}}const b=document.getElementById("btn-play");if(b)b.textContent="▶ Chạy";}}
function togglePlay(){{if(playTimer){{stopPlay();return;}}const fps=Number(document.getElementById("replay-speed").value||5);document.getElementById("btn-play").textContent="⏸ Tạm dừng";playTimer=setInterval(()=>{{if(!TV_D)return;if(curBar>=TV_D.offset+TV_D.c.length-1){{stopPlay();return;}}curBar+=1;drawReplay();}},Math.max(35,Math.round(1000/fps)));}}
function stepBar(d){{stopPlay();curBar+=d;drawReplay();}}
function stepTrade(d){{if(!TRADES_META.length)return;openTradeReplay((curTradeIdx+d+TRADES_META.length)%TRADES_META.length);}}
function scrubTo(a){{stopPlay();curBar=a;drawReplay();}}
function jumpTo(m){{stopPlay();const tr=TRADES_META[curTradeIdx];if(!tr)return;curBar=(m==="signal")?(tr.sig_bar??tr.open_bar):tr.open_bar;drawReplay();}}
async function openTradeReplay(i){{await loadTV();stopPlay();curTradeIdx=Math.max(0,Math.min(TRADES_META.length-1,i));curBar=TRADES_META[curTradeIdx].open_bar;document.getElementById("tv-panel").style.display="block";drawReplay();document.getElementById("tv-panel").scrollIntoView({{behavior:"smooth",block:"nearest"}});}}
function priceToY(p,lo,hi,h){{return h-28-((p-lo)/((hi-lo)||1))*(h-52);}}
function drawReplay(){{if(!TV_D)return;const d=TV_D,absMax=d.offset+d.c.length-1;curBar=Math.max(d.offset,Math.min(absMax,curBar));document.getElementById("replay-slider").value=curBar;const relCur=curBar-d.offset,halfR=Math.max(5,Math.round(viewBars*0.18)),winRight=Math.min(d.c.length-1,relCur+halfR),winLeft=Math.max(0,winRight-viewBars+1),tr=TRADES_META[curTradeIdx]||{{}};let lo=Infinity,hi=-Infinity;for(let i=winLeft;i<=winRight;i++){{if(d.l[i]<lo)lo=d.l[i];if(d.h[i]>hi)hi=d.h[i];}}for(const st of (REPLAY_META.series_styles||[])){{const arr=d[st.key];if(!Array.isArray(arr))continue;for(let i=winLeft;i<=winRight;i++){{const v=arr[i];if(typeof v==="number"&&isFinite(v)){{if(v<lo)lo=v;if(v>hi)hi=v;}}}}}}const pad=((hi-lo)||1)*0.10;lo-=pad;hi+=pad;const cv=document.getElementById("tvCanvas"),ctx=cv.getContext("2d"),W=cv.width,H=cv.height,plotW=W-78;ctx.clearRect(0,0,W,H);ctx.fillStyle="#0d1117";ctx.fillRect(0,0,W,H);ctx.strokeStyle="#1f2937";ctx.lineWidth=1;ctx.font="11px Consolas,monospace";ctx.fillStyle="#9ca3af";for(let g=0;g<=6;g++){{const pv=lo+(g/6)*(hi-lo),y=priceToY(pv,lo,hi,H);ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(plotW,y);ctx.stroke();ctx.fillText(pv.toFixed(2),plotW+6,y+4);}}const inView=p=>(typeof p==="number"&&p>=lo&&p<=hi);if(inView(tr.entry)&&inView(tr.sl)){{const yE=priceToY(tr.entry,lo,hi,H),yS=priceToY(tr.sl,lo,hi,H);ctx.fillStyle="rgba(255,82,82,0.14)";ctx.fillRect(0,Math.min(yE,yS),plotW,Math.abs(yS-yE));}}if(inView(tr.entry)&&inView(tr.tp)){{const yE=priceToY(tr.entry,lo,hi,H),yT=priceToY(tr.tp,lo,hi,H);ctx.fillStyle="rgba(0,230,118,0.10)";ctx.fillRect(0,Math.min(yE,yT),plotW,Math.abs(yT-yE));}}const nVis=Math.max(1,winRight-winLeft+1),stepX=plotW/nVis,bodyW=Math.max(2,Math.min(12,stepX*0.68));for(let i=winLeft;i<=winRight;i++){{const x=(i-winLeft+0.5)*stepX,yO=priceToY(d.o[i],lo,hi,H),yC=priceToY(d.c[i],lo,hi,H),yH=priceToY(d.h[i],lo,hi,H),yL=priceToY(d.l[i],lo,hi,H),bull=d.c[i]>=d.o[i];ctx.strokeStyle=bull?"#26a69a":"#ef5350";ctx.lineWidth=1.2;ctx.beginPath();ctx.moveTo(x,yH);ctx.lineTo(x,yL);ctx.stroke();ctx.fillStyle=bull?"#26a69a":"#ef5350";ctx.fillRect(x-bodyW/2,Math.min(yO,yC),bodyW,Math.max(1.5,Math.abs(yC-yO)));}}const hudParts=[];for(const st of (REPLAY_META.series_styles||[])){{const arr=d[st.key];if(!Array.isArray(arr))continue;ctx.strokeStyle=st.color||"#00e5ff";ctx.lineWidth=st.width||1.6;ctx.beginPath();let started=false;for(let i=winLeft;i<=winRight;i++){{const v=arr[i];if(v===null||v===undefined||Number.isNaN(v)){{started=false;continue;}}const x=(i-winLeft+0.5)*stepX,y=priceToY(v,lo,hi,H);if(!started){{ctx.moveTo(x,y);started=true;}}else{{ctx.lineTo(x,y);}}}}ctx.stroke();const cvVal=arr[relCur];if(typeof cvVal==="number")hudParts.push(`<span style="color:${{st.color}}">${{st.label}}: ${{cvVal.toFixed(2)}}</span>`);}}for(const [val,col,lbl] of [[tr.entry,"#00e5ff","Entry"],[tr.sl,"#ff5252","SL"],[tr.tp,"#00e676","TP"]]){{if(inView(val)){{const y=priceToY(val,lo,hi,H);ctx.save();ctx.setLineDash([5,4]);ctx.strokeStyle=col;ctx.lineWidth=1.2;ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(plotW,y);ctx.stroke();ctx.restore();ctx.fillStyle=col;ctx.fillText(lbl+" "+val.toFixed(2),8,y-4);}}}}const tsStr=new Date(d.t[relCur]*1000).toISOString().replace("T"," ").slice(0,16);document.getElementById("replay-title").textContent="Trade #"+(tr.no||(curTradeIdx+1))+" | "+(tr.side||"").toUpperCase()+" | "+(Number(tr.pnl||0)>=0?"+":"")+Number(tr.pnl||0).toFixed(2)+" USD | "+(tr.reason||"")+" [REPLAY: "+tsStr+" UTC]";document.getElementById("tv-hud").innerHTML="Bar #"+curBar+" | "+tsStr+" UTC | O:"+d.o[relCur].toFixed(2)+" H:"+d.h[relCur].toFixed(2)+" L:"+d.l[relCur].toFixed(2)+" C:"+d.c[relCur].toFixed(2)+(hudParts.length?" | "+hudParts.join(" | "):"");}}
function flt(mode,btn){{document.querySelectorAll('.filters button').forEach(b=>b.classList.remove('active'));btn.classList.add('active');let vis=0;document.querySelectorAll('#tr-tbl tbody tr').forEach(tr=>{{let s=true;if(mode==='img')s=tr.dataset.img==='1';else if(mode==='win'||mode==='loss')s=tr.dataset.res===mode;else if(mode==='buy'||mode==='sell')s=tr.dataset.type===mode;else if(mode==='TP'||mode==='SL'||mode==='BE')s=tr.dataset.reason===mode;tr.style.display=s?'':'none';if(s)vis++;}});document.getElementById('cnt-lbl').textContent='Hiển thị: '+vis;}}
loadTV().then(()=>{{if(TRADES_META.length)openTradeReplay(0);}});
</script></body></html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(report_html)

    report_dir_str = drive_mount_out
    if drive_service and run_folder_id:
        drive_html_url = _upsert(html_path, "EA_Quant_Report.html", run_folder_id, "text/html", existing_root)
        report_dir_str = drive_folder_url
    elif os.path.exists("/content/drive/MyDrive"):
        os.makedirs(drive_mount_out, exist_ok=True)
        shutil.copytree(local_stage_dir, drive_mount_out, dirs_exist_ok=True)

    # 6. Registry log & zip bundle
    if log_registry:
        try:
            log_backtest_run(
                ea_name=ea_name, symbol=symbol, timeframe=tf_name,
                mode="STAGE6_LIVE",
                metrics={
                    "Net_Profit": round(net_profit, 2), "Max_DD": round(max_dd, 2),
                    "RF": round(rf, 3), "PF": round(pf, 3), "Winrate": round(winrate, 2),
                    "Trades": n_trades, "BT_Max_Streak": bt_max_streak,
                    "BT_Max_Streak_USD": round(bt_max_streak_usd, 2),
                    "Largest_Loss": round(largest_loss_usd, 2),
                    "BlockMC_DD95": float(mc_res.get("BlockMC_DD95", 0.0)),
                    "BlockMC_DD99": float(mc_res.get("BlockMC_DD99", 0.0)),
                    "Safe_Capital_001_Lot": float(mc_res.get("Safe_Capital_001_Lot", init_cap)),
                },
                params_dict=set_params, status="LIVE", tags="stage6_release", report_dir=report_dir_str,
                db_path=get_registry_db(),
            )
            print("✅ Logged LIVE release to EA_Quant_Registry.db")
        except Exception as e:
            print(f"⚠️ Registry log warning: {e}")

    zip_path = os.path.join(base_tmp, f"{run_tag}_Stage6.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files_in in os.walk(local_stage_dir):
            for fn in files_in:
                fp = os.path.join(root, fn)
                zf.write(fp, os.path.relpath(fp, local_stage_dir))

    print(f"\n{'='*76}\nSTAGE 6 RELEASE HOAN TAT TRONG {time.time()-t_start:.1f}s")
    print(f"  Folder Drive : {drive_folder_url or report_dir_str}")
    print(f"  HTML Report  : {drive_html_url or html_path}")
    print(f"  PDF Dossier  : {drive_pdf_url or pdf_path}")
    print(f"  File .set    : {drive_set_url or set_path}")
    print(f"  Bundle .zip  : {zip_path}\n{'='*76}")

    if drive_html_url:
        display(HTML(
            f'<div style="background:#161b22;border:1px solid #00e5ff;padding:12px 16px;border-radius:8px;color:#e6edf3;">'
            f'<b>✅ Stage 6 ({ea_name}) đã đẩy lên Google Drive:</b> '
            f'📁 <a style="color:#00e5ff" href="{drive_folder_url}" target="_blank">{run_tag}</a> | '
            f'🌐 <a style="color:#00e676" href="{drive_html_url}" target="_blank"><b>EA_Quant_Report.html</b></a> | '
            f'📄 <a style="color:#ffd740" href="{drive_pdf_url}" target="_blank">Quant Dossier PDF</a> | '
            f'⚙️ <a style="color:#58a6ff" href="{drive_set_url}" target="_blank">{set_filename}</a></div>'
        ))
    if download_zip:
        try:
            from google.colab import files
            files.download(zip_path)
        except Exception:
            pass

    return {
        "run_tag": run_tag,
        "local_dir": local_stage_dir,
        "html_path": html_path,
        "pdf_path": pdf_path,
        "set_path": set_path,
        "zip_path": zip_path,
        "drive_folder_url": drive_folder_url,
        "drive_html_url": drive_html_url,
        "drive_pdf_url": drive_pdf_url,
        "drive_set_url": drive_set_url,
        "metrics": {
            "Net_Profit": round(net_profit, 2),
            "Max_DD": round(max_dd, 2),
            "RF": round(rf, 3),
            "PF": round(pf, 3),
            "Winrate": round(winrate, 2),
            "Trades": n_trades,
        },
    }


def run_stage6_standard(
    ns: Dict[str, Any],
    *,
    ea_version: str = "v1.0",
    trade_source: str = "auto_champion",
    max_export_charts: int = 100,
    download_zip: bool = False,
    run_validator: bool = True,
    extra_base_params: Optional[Dict[str, Any]] = None,
    series_dict: Optional[Dict[str, np.ndarray]] = None,
    chart_overlays: Any = None,
    drive_root_folder: str = "EA_Reports",
) -> Dict[str, Any]:
    """
    Hàm Stage 6 dùng chung 1-call cho MỌI project EA (không hardcode số lệnh hay tên notebook):
      - Tự đọc Champion / Base hiện tại từ `*_base_history.json`.
      - Tự chọn bảng lệnh theo `trade_source`:
          * 'auto_champion': oos_df_cache[champion_plan] -> b1_oos_trades_df -> colab_trades_df
          * 'live_oos'     : live_oos_trades_df
          * 'noai'         : colab_trades_df
      - Đối chiếu động `len(trades_s6) == base_cur['Trades']` (khi dùng auto_champion).
      - Tự gom OHLC + chuẩn hóa cột + chạy run_stage6_release + ghi Changelog + chạy check_pipeline.
    """
    from . import ui as eui
    from . import validator as val

    t0 = time.time()
    proj_nb = str(ns.get("PROJECT_NOTEBOOK") or eui.get_colab_notebook_name(default="EA_Project.ipynb"))
    proj_name = os.path.splitext(os.path.basename(proj_nb))[0]
    proj_dir = str(
        ns.get("PROJECT_DIR")
        or (f"/content/drive/MyDrive/{drive_root_folder}/{proj_name}" if os.path.exists("/content/drive/MyDrive") else f"/content/{drive_root_folder}/{proj_name}")
    )
    ea_name = str(ns.get("EA_NAME") or ns.get("PROJECT_NAME") or proj_name)
    symbol = str(ns.get("SYMBOL", "XAUUSD"))
    tf_name = str(ns.get("TARGET_TF", "M5"))
    stage_title = f"Stage 6 [{ea_name}]: Release Report (HTML/PDF/.set + Live Charts + Registry)"

    # 1. Đọc Champion / Base hiện tại từ *_base_history.json
    hist_path = os.path.join(proj_dir, f"{proj_name}_base_history.json")
    base_cur = None
    if os.path.isfile(hist_path):
        try:
            with open(hist_path, "r", encoding="utf-8") as f:
                base_cur = (json.load(f) or {}).get("current")
        except Exception:
            base_cur = None

    champion_plan = str(base_cur.get("Plan", "A_Base_B1_LightGBM")) if isinstance(base_cur, dict) else "Base_NoAI"

    # 2. Tự động gom mảng nến OHLC từ ns
    def _pick_arr(*keys):
        for k in keys:
            if k in ns and ns[k] is not None:
                return np.asarray(ns[k])
        bd = ns.get("bar_data")
        if isinstance(bd, dict):
            for k in keys:
                if k in bd and bd[k] is not None:
                    return np.asarray(bd[k])
        raise KeyError(f"[Stage 6] Không tìm thấy mảng nến trong: {keys}. Hãy chạy Stage 1 → Stage 2 & 3 trước!")

    bar_t = _pick_arr("bar_t", "bar_open_ms", "b_ms")
    bar_o = _pick_arr("bar_o", "bar_open", "b_open")
    bar_h = _pick_arr("bar_h", "bar_high", "b_high")
    bar_l = _pick_arr("bar_l", "bar_low", "b_low")
    bar_c = _pick_arr("bar_c", "bar_close", "b_close")

    # 3. Chọn động bảng lệnh theo trade_source (0% hardcode số lượng lệnh)
    src_df, src_label = None, ""
    oos_cache = ns.get("oos_df_cache") if isinstance(ns.get("oos_df_cache"), dict) else {}
    if trade_source == "live_oos":
        src_df = ns.get("live_oos_trades_df")
        src_label = f"live_oos_trades_df ({ns.get('LIVE_PLAN_NAME', champion_plan)})"
    elif trade_source == "noai":
        src_df = ns.get("colab_trades_df")
        src_label = "colab_trades_df (NoAI)"
    else:
        if champion_plan in oos_cache and isinstance(oos_cache[champion_plan], pd.DataFrame) and len(oos_cache[champion_plan]) > 0:
            src_df = oos_cache[champion_plan]
            src_label = f"oos_df_cache['{champion_plan}']"
        elif isinstance(ns.get("b1_oos_trades_df"), pd.DataFrame) and len(ns["b1_oos_trades_df"]) > 0:
            src_df = ns["b1_oos_trades_df"]
            src_label = "b1_oos_trades_df"
        elif isinstance(ns.get("colab_trades_df"), pd.DataFrame) and len(ns["colab_trades_df"]) > 0:
            src_df = ns["colab_trades_df"]
            src_label = "colab_trades_df"

    if not isinstance(src_df, pd.DataFrame) or len(src_df) == 0:
        val.require_stage_data(
            ns,
            required_any=["b1_oos_trades_df", "live_oos_trades_df", "colab_trades_df"],
            stage_name="Stage 6",
            run_first="Stage 1 → Stage 2 & 3 → Stage 4C",
        )

    trades_s6 = src_df.copy()

    # Đối chiếu động số lệnh & Net Profit với Global Champion (Stage 3..3Z) và base_cur
    if trade_source == "auto_champion":
        s3_champ = val.get_stage3_champion(ea_name=ea_name, tf=tf_name)
        if isinstance(s3_champ, dict) and s3_champ.get("exp_id"):
            champion_plan = str(s3_champ["exp_id"])
            ok_s6, det_s6 = val.verify_champion_trades_synced({"colab_trades_df": trades_s6}, s3_champ)
            if not ok_s6:
                doc_s6 = val._VALIDATOR_FIX_DOCS.get("STAGE6_STALE_TRADES_VS_CHAMPION", "")
                raise RuntimeError(
                    f"⛔ [STAGE6_STALE_TRADES_VS_CHAMPION] {det_s6}\n"
                    f"Champion Params: {s3_champ.get('params', {})}\n\n"
                    f"📖 HƯỚNG DẪN SỬA NHANH:\n{doc_s6}"
                )
        elif isinstance(base_cur, dict) and "Trades" in base_cur:
            exp_trades = int(base_cur["Trades"])
            if len(trades_s6) != exp_trades:
                raise RuntimeError(
                    f"⛔ [Stage 6 Parity] Nguồn {src_label} có {len(trades_s6)} lệnh, không khớp với Base hiện tại "
                    f"'{champion_plan}' ({exp_trades} lệnh trong {os.path.basename(hist_path)}). "
                    f"Hãy chạy lại Stage 4C trước!"
                )

    # Chuẩn hóa đầy đủ cột cho run_stage6_release
    if "PnL" not in trades_s6.columns and "Profit" in trades_s6.columns:
        trades_s6["PnL"] = trades_s6["Profit"]

    if "Close_Time_UTC" not in trades_s6.columns:
        for _alt in ("Exit_Time_UTC", "Close_Time", "Exit_Time", "close_time"):
            if _alt in trades_s6.columns:
                trades_s6["Close_Time_UTC"] = trades_s6[_alt]
                break
        else:
            trades_s6["Close_Time_UTC"] = trades_s6["Open_Time_UTC"]

    for _target, _alts in {
        "Open_Price":  ("Entry_Price", "open_price", "entry_price", "Price_Open", "OpenPrice", "Entry"),
        "Close_Price": ("Exit_Price", "close_price", "exit_price", "Price_Close", "ClosePrice", "Exit"),
        "SL":          ("sl", "SL_Price", "StopLoss", "sl_price"),
        "TP":          ("tp", "TP_Price", "TakeProfit", "tp_price"),
        "Type":        ("type", "Dir_Str", "Side", "side", "Action"),
    }.items():
        if _target not in trades_s6.columns:
            for _a in _alts:
                if _a in trades_s6.columns:
                    trades_s6[_target] = trades_s6[_a]
                    break

    if "Type" not in trades_s6.columns:
        trades_s6["Type"] = np.where(trades_s6.get("Dir", 1) > 0, "buy", "sell")

    _bar_ms_arr = np.asarray(bar_t, dtype=np.int64)
    _bar_c_arr = np.asarray(bar_c, dtype=np.float64)
    if "Open_Price" not in trades_s6.columns:
        _o_ms = (pd.to_datetime(trades_s6["Open_Time_UTC"], utc=True).astype("datetime64[ns, UTC]").astype("int64") // 1_000_000).to_numpy()
        _idx_o = np.clip(np.searchsorted(_bar_ms_arr, _o_ms, side="left") - 1, 0, len(_bar_c_arr) - 1)
        trades_s6["Open_Price"] = _bar_c_arr[_idx_o]
    if "Close_Price" not in trades_s6.columns:
        _c_ms = (pd.to_datetime(trades_s6["Close_Time_UTC"], utc=True).astype("datetime64[ns, UTC]").astype("int64") // 1_000_000).to_numpy()
        _idx_c = np.clip(np.searchsorted(_bar_ms_arr, _c_ms, side="left") - 1, 0, len(_bar_c_arr) - 1)
        trades_s6["Close_Price"] = _bar_c_arr[_idx_c]
    if "SL" not in trades_s6.columns:
        trades_s6["SL"] = trades_s6["Open_Price"]
    if "TP" not in trades_s6.columns:
        trades_s6["TP"] = trades_s6["Open_Price"]

    # 4. Gom tham số động từ Stage 2 & 3 (BASE_PARAMS hoặc biến toàn cục)
    bp = dict(ns.get("BASE_PARAMS") or {})
    for k_ns, k_bp in (
        ("FIXED_LOT", "fixed_lot"),
        ("MAX_SL_USD", "max_sl_usd"),
        ("MAX_DAILY_LOSS", "max_daily_loss"),
        ("SESS_START_MIN", "sess_start_min"),
        ("SESS_END_MIN", "sess_end_min"),
        ("FRI_CLOSE_MIN", "fri_close_min"),
        ("SWING_LB", "swing_lb"),
        ("SL_ATR_BUF", "sl_atr_buf"),
        ("TP_RR", "tp_rr"),
        ("VOL_MULT", "vol_mult"),
    ):
        if k_bp not in bp and k_ns in ns and ns[k_ns] is not None:
            bp[k_bp] = ns[k_ns]
    if extra_base_params:
        bp.update(extra_base_params)
    bp["Champion_Plan"] = champion_plan

    print(f"✅ Dữ liệu Stage 6: {src_label} ({len(trades_s6)} lệnh) | Tổng PnL: {trades_s6['PnL'].sum():.2f}")

    resolved_overlays = chart_overlays if chart_overlays is not None else ns.get("CHART_OVERLAYS")
    res_s6 = run_stage6_release(
        ea_name=ea_name,
        ea_version=ea_version,
        symbol=symbol,
        tf_name=tf_name,
        colab_trades_df=trades_s6,
        bar_t=bar_t,
        bar_o=bar_o,
        bar_h=bar_h,
        bar_l=bar_l,
        bar_c=bar_c,
        lots=float(bp.get("fixed_lot", 0.01)),
        init_cap=float(ns.get("INIT_BALANCE", 1000.0)),
        max_sl_usd=float(bp.get("max_sl_usd", 20.0)),
        max_daily_loss_usd=float(bp.get("max_daily_loss", 100.0)),
        sess_start_min=int(bp.get("sess_start_min", 65)),
        sess_end_min=int(bp.get("sess_end_min", 1435)),
        series_dict=series_dict,
        chart_overlays=resolved_overlays,
        strict_overlays=bool(ns.get("STRICT_GUARD", True)),
        mc_stats=(ns.get("mc_stats") or None),
        base_params=bp,
        pre_entry_bars=60,
        post_exit_bars=8,
        max_export_charts=int(max_export_charts),
        chart_dpi=110,
        upload_to_drive=True,
        download_zip=bool(download_zip),
        drive_root_folder=drive_root_folder,
        log_registry=True,
    )

    html_path = res_s6.get("html_path") if isinstance(res_s6, dict) else None
    pdf_path = res_s6.get("pdf_path") if isinstance(res_s6, dict) else None
    m_s6 = (res_s6.get("metrics") or {}) if isinstance(res_s6, dict) else {}

    summary_df = pd.DataFrame([{
        "Plan": champion_plan,
        "Source": src_label,
        "Symbol": symbol,
        "TF": tf_name,
        "Net_Profit": round(float(m_s6.get("Net_Profit", trades_s6["PnL"].sum())), 2),
        "Max_DD": round(float(m_s6.get("Max_DD", 0.0)), 2),
        "RF": round(float(m_s6.get("RF", 0.0)), 3),
        "PF": round(float(m_s6.get("PF", 0.0)), 3),
        "Trades": int(m_s6.get("Trades", len(trades_s6))),
        "HTML": "✅" if (html_path and os.path.isfile(str(html_path))) else "❌",
        "PDF": "✅" if (pdf_path and os.path.isfile(str(pdf_path))) else "❌",
    }])

    table_html = eui.render_table(
        summary_df,
        title=f"📦 {stage_title} ({time.time() - t0:.1f}s)",
        subtitle=f"Nguồn: <b>{src_label}</b> | HTML: {html_path} | PDF: {pdf_path}",
        center_cols=["Symbol", "TF", "HTML", "PDF"],
        pin_baseline=False,
        show_html=True,
    )

    ns["res_s6"] = res_s6
    ns["trades_s6"] = trades_s6
    val_tbl_html = ""
    if run_validator:
        _vdf = val.check_pipeline(ns)
        ns["val_df"] = _vdf
        if hasattr(_vdf, "attrs"):
            val_tbl_html = str(_vdf.attrs.get("table_html") or "")

    eui.append_stage_changelog(
        project_notebook=proj_nb,
        stage_num=6,
        stage_title=stage_title,
        inputs_dict={
            "PLAN": champion_plan,
            "TRADE_SOURCE": src_label,
            "EA_VERSION": ea_version,
            "SYMBOL": symbol,
            "TF": tf_name,
            "TRADES": len(trades_s6),
            "MAX_EXPORT_CHARTS": max_export_charts,
            "HTML_FILE": str(html_path),
            "PDF_FILE": str(pdf_path),
        },
        result_table_html=table_html + val_tbl_html,
        summary_metrics={
            "Net_USD": round(float(m_s6.get("Net_Profit", trades_s6["PnL"].sum())), 2),
            "Max_DD": round(float(m_s6.get("Max_DD", 0.0)), 2),
            "RF": round(float(m_s6.get("RF", 0.0)), 3),
            "PF": round(float(m_s6.get("PF", 0.0)), 3),
            "Trades": int(m_s6.get("Trades", len(trades_s6))),
        },
    )

    return res_s6

