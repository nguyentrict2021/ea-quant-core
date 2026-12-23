from __future__ import annotations

import base64
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

try:
    from IPython.display import HTML, display
except ImportError:
    def HTML(x): return x
    def display(x): print(x)


def make_set_link(filename: str, text_content: str, label: str = "⬇️ .set") -> str:
    """Tạo link tải file .set (base64) hiển thị gọn trong ô bảng."""
    b64 = base64.b64encode(text_content.encode("utf-8")).decode("ascii")
    return (
        f'<a style="color:#00e5ff;font-weight:600;text-decoration:none;white-space:nowrap;" '
        f'download="{filename}" href="data:text/plain;base64,{b64}">{label}</a>'
    )


def add_ab_deltas(
    df: pd.DataFrame,
    baseline_idx: int = 0,
    net_col: str = "Net_Profit",
    dd_col: str = "Max_DD",
    rf_col: str = "RF",
) -> pd.DataFrame:
    """Tự động tính ΔNet, ΔDD, ΔRF và Verdict so với dòng Baseline."""
    out = df.copy()
    if out.empty or not all(c in out.columns for c in (net_col, dd_col, rf_col)):
        return out
    base = out.iloc[baseline_idx]
    out["ΔNet_vs_A"] = np.round(out[net_col] - base[net_col], 2)
    out["ΔDD_vs_A"]  = np.round(out[dd_col] - base[dd_col], 2)
    out["ΔRF_vs_A"]  = np.round(out[rf_col] - base[rf_col], 3)
    out["Verdict"] = [
        "BASELINE (A)" if i == baseline_idx
        else ("✅ BEAT A (RF & Net)" if (rf > base[rf_col] and net > base[net_col])
              else ("⚡ TĂNG RF" if rf > base[rf_col] else "❌ KÉM HƠN A"))
        for i, (rf, net) in enumerate(zip(out[rf_col], out[net_col]))
    ]
    return out


def render_table(
    df: pd.DataFrame,
    title: str = "EA QUANT TABLE",
    subtitle: str = "",
    left_cols: Optional[List[str]] = None,
    center_cols: Optional[List[str]] = None,
    wrap_cols: Optional[List[str]] = None,
    fmt_map: Optional[Dict[str, str]] = None,
    col_order: Optional[List[str]] = None,
    show_html: bool = True,
) -> str:
    """
    Render bảng dark-mode dùng chung cho mọi Stage trên Colab.
    - left_cols / center_cols: căn lề từng cột (mặc định còn lại căn phải).
    - wrap_cols: các cột cho phép xuống dòng gọn gàng (tránh lỗi đè chữ).
    - fmt_map: định dạng số từng cột, ví dụ {"Net_Profit": "{:.2f}", "RF": "{:.3f}"}.
    - col_order: tùy chọn thứ tự / lọc bớt cột hiển thị.
    """
    work = df.copy()
    if col_order:
        keep = [c for c in col_order if c in work.columns]
        work = work[keep]

    left_set   = set(left_cols or ["Plan", "Mô_tả", "Verdict", "Reason", "Type"])
    center_set = set(center_cols or ["Setting", "Link"])
    wrap_set   = set(wrap_cols or ["Mô_tả"])
    fmt_map    = fmt_map or {}

    # Format số theo từng cột trước khi dựng HTML
    for col, fmt in fmt_map.items():
        if col in work.columns:
            work[col] = work[col].apply(lambda v: fmt.format(v) if pd.notnull(v) and isinstance(v, (int, float, np.number)) else v)

    # Dựng header & body thủ công để kiểm soát style từng cột chính xác (không bị đè chữ)
    ths = "".join(f"<th>{col}</th>" for col in work.columns)
    rows_html = []
    for _, row in work.iterrows():
        tds = []
        for col in work.columns:
            val = row[col]
            align = "left" if col in left_set else ("center" if col in center_set else "right")
            wrap = "normal;min-width:190px;max-width:260px;" if col in wrap_set else "nowrap;"
            extra_style = ""
            if col == "Verdict":
                sval = str(val)
                if "BEAT" in sval:
                    extra_style = "color:#3fb950;font-weight:600;"
                elif "KÉM" in sval:
                    extra_style = "color:#f85149;font-weight:600;"
                elif "TĂNG RF" in sval:
                    extra_style = "color:#d29922;font-weight:600;"
            tds.append(f'<td style="text-align:{align};white-space:{wrap}{extra_style}">{val}</td>')
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    sub_div = f'<div style="margin-top:8px;font-size:12px;color:#8b949e;">{subtitle}</div>' if subtitle else ""
    html = f"""
<style>
.ea-ui-tbl{{border-collapse:collapse;width:100%;font-size:12.5px;background:#0d1117 !important;color:#e6edf3 !important;table-layout:auto;}}
.ea-ui-tbl th{{background:#161b22 !important;color:#58a6ff !important;border:1px solid #30363d;padding:7px 10px;text-align:center;white-space:nowrap;}}
.ea-ui-tbl td{{border:1px solid #30363d;padding:6px 10px;color:#e6edf3;line-height:1.35;}}
.ea-ui-tbl tbody tr:nth-child(odd){{background:#0d1117 !important;}}
.ea-ui-tbl tbody tr:nth-child(even){{background:#161b22 !important;}}
.ea-ui-tbl tbody tr:hover{{background:#1f2937 !important;}}
</style>
<div style="background:#0d1117;color:#e6edf3;padding:12px 14px;border-radius:8px;border:1px solid #30363d;font-family:Segoe UI,Arial,sans-serif;">
  <div style="font-size:14px;font-weight:700;color:#ffd740;margin-bottom:8px;">{title}</div>
  <div style="overflow-x:auto;">
    <table class="ea-ui-tbl">
      <thead><tr>{ths}</tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
  {sub_div}
</div>
"""
    if show_html:
        display(HTML(html))
    return html
