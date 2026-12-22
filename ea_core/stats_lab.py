from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd


def calc_tstat_sqn(pnls: Any) -> dict[str, Any]:
    """
    Tính T-Statistic, p-value (two-sided) và SQN (Van Tharp) cho mảng PnL từng lệnh.
    - t_stat = (mean / std_ddof1) * sqrt(n)
    - p_value: kiểm định 2 phía (xấp xỉ chuẩn qua erfc, không phụ thuộc scipy)
    - sqn_capped_100: chuẩn hóa với min(n, 100) để tránh thổi phồng khi mẫu lớn (M5)
    """
    arr = np.asarray(pnls, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)

    if n < 2:
        return {
            "n_trades": n,
            "mean_pnl": float(arr.mean()) if n == 1 else 0.0,
            "std_pnl": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "sqn": 0.0,
            "sqn_capped_100": 0.0,
            "verdict": "INSUFFICIENT_TRADES",
        }

    mean_pnl = float(arr.mean())
    std_pnl = float(arr.std(ddof=1))
    if std_pnl <= 1e-12:
        return {
            "n_trades": n,
            "mean_pnl": mean_pnl,
            "std_pnl": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "sqn": 0.0,
            "sqn_capped_100": 0.0,
            "verdict": "ZERO_VARIANCE",
        }

    t_stat = (mean_pnl / std_pnl) * math.sqrt(n)
    p_value = math.erfc(abs(t_stat) / math.sqrt(2.0))
    sqn = t_stat
    sqn_capped_100 = (mean_pnl / std_pnl) * math.sqrt(min(n, 100))

    if n < 30:
        verdict = "LOW_SAMPLE"
    elif t_stat > 2.0 and sqn_capped_100 > 2.0:
        verdict = "PASS"
    elif t_stat > 2.0:
        verdict = "TSTAT_OK_SQN_LOW"
    else:
        verdict = "REJECT_LOW_TSTAT"

    return {
        "n_trades": n,
        "mean_pnl": round(mean_pnl, 4),
        "std_pnl": round(std_pnl, 4),
        "t_stat": round(t_stat, 3),
        "p_value": round(p_value, 6),
        "sqn": round(sqn, 3),
        "sqn_capped_100": round(sqn_capped_100, 3),
        "verdict": verdict,
    }


def run_stats_lab(trades_df: pd.DataFrame, pnl_col: str = "PnL") -> dict[str, Any]:
    """Wrapper tiện dụng cho Colab nhận DataFrame lệnh (tự fallback sang cột Profit)."""
    if trades_df is None or len(trades_df) == 0:
        return calc_tstat_sqn([])
    col = pnl_col if pnl_col in trades_df.columns else ("Profit" if "Profit" in trades_df.columns else None)
    if col is None:
        raise KeyError(f"Không tìm thấy cột '{pnl_col}' hoặc 'Profit' trong trades_df.")
    return calc_tstat_sqn(trades_df[col].to_numpy())
