from __future__ import annotations

import base64
import datetime
import json
import os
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

    left_set   = set(left_cols or ["Plan", "Strategy", "Mô_tả", "Verdict", "Stats_Verdict", "Reason", "Type"])
    center_set = set(center_cols or ["Setting", "Link", "TF"])
    wrap_set   = set(wrap_cols or ["Mô_tả"])
    fmt_map    = fmt_map or {}

    for col, fmt in fmt_map.items():
        if col in work.columns:
            work[col] = work[col].apply(
                lambda v: fmt.format(v) if pd.notnull(v) and isinstance(v, (int, float, np.number)) else v
            )

    ths = "".join(f"<th>{col}</th>" for col in work.columns)
    rows_html = []
    for _, row in work.iterrows():
        tds = []
        for col in work.columns:
            val = row[col]
            align = "left" if col in left_set else ("center" if col in center_set else "right")
            wrap = "normal;min-width:190px;max-width:260px;" if col in wrap_set else "nowrap;"
            extra_style = ""
            if col in ("Verdict", "Stats_Verdict"):
                sval = str(val)
                if "BEAT" in sval or "PASS" in sval:
                    extra_style = "color:#3fb950;font-weight:600;"
                elif "KÉM" in sval or "REJECT" in sval:
                    extra_style = "color:#f85149;font-weight:600;"
                elif "TĂNG RF" in sval or "WARN" in sval:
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


def append_stage_changelog(
    project_notebook: str,
    stage_num: int,
    stage_title: str,
    inputs_dict: dict,
    result_table_html: str,
    summary_metrics: Optional[Dict[str, float]] = None,
    lower_is_better: Optional[List[str]] = None,
    drive_root: str = "/content/drive/MyDrive/EA_Reports",
    show_saved_msg: bool = True,
) -> Optional[str]:
    """
    Ghi nối tiếp changelog HTML dùng chung cho mọi project & mọi Stage trên Google Drive:
    - Tự tạo thư mục: {drive_root}/{tên_file_ipynb}/
    - Tự tạo/cập nhật: {tên_file_ipynb}_changelog.html và file state JSON kèm theo
    - Sắp xếp ưu tiên theo Stage (1 -> 2 -> 3...), trong mỗi Stage mới nhất nằm trên cùng
    - Tự động highlight input thay đổi (old -> new), gắn badge trên <summary>, và tính dải Δ xanh/đỏ
    """
    if not os.path.exists("/content/drive/MyDrive"):
        return None

    proj_name = os.path.splitext(os.path.basename(project_notebook))[0]
    proj_dir = os.path.join(drive_root, proj_name)
    os.makedirs(proj_dir, exist_ok=True)

    html_path = os.path.join(proj_dir, f"{proj_name}_changelog.html")
    state_path = os.path.join(proj_dir, f"{proj_name}_changelog_data.json")

    now = datetime.datetime.now()
    ts_display = now.strftime("%H:%M %d/%m/%Y")
    ts_sort = now.strftime("%Y%m%d_%H%M%S_%f")

    entries = []
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                entries = json.load(f)
        except Exception:
            entries = []

    entries.append({
        "stage_num": int(stage_num),
        "ts_display": ts_display,
        "ts_sort": ts_sort,
        "title": stage_title,
        "inputs": {k: str(v) for k, v in inputs_dict.items()},
        "metrics": summary_metrics or {},
        "table_html": result_table_html,
    })

    # Ưu tiên Stage tăng dần (1, 2, 3...), trong cùng Stage thời gian mới nhất nằm trên cùng
    entries.sort(key=lambda x: (int(x["stage_num"]), -int(x["ts_sort"].replace("_", ""))))

    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

    by_stage: Dict[int, list] = {}
    for e in entries:
        by_stage.setdefault(int(e["stage_num"]), []).append(e)

    lib_set = set(lower_is_better or ["Max_DD", "Max_Loss_$", "DD"])

    blocks = []
    for stg in sorted(by_stage.keys()):
        stage_entries = by_stage[stg]
        blocks.append(
            f'<h2 style="color:#ffd740;border-bottom:1px solid #30363d;padding-bottom:6px;margin-top:24px;">Stage {stg}</h2>'
        )

        for idx, e in enumerate(stage_entries):
            prev_e = stage_entries[idx + 1] if idx + 1 < len(stage_entries) else None
            diff_keys = {}
            if prev_e:
                all_keys = set(e["inputs"].keys()) | set(prev_e["inputs"].keys())
                for k in all_keys:
                    old_v = prev_e["inputs"].get(k, "∅")
                    new_v = e["inputs"].get(k, "∅")
                    try:
                        is_diff = float(old_v) != float(new_v)
                    except ValueError:
                        is_diff = str(old_v) != str(new_v)
                    if is_diff:
                        diff_keys[k] = (old_v, new_v)

            if prev_e is None:
                badges_html = '<span class="ea-badge ea-badge-base">BASELINE</span>'
            elif diff_keys:
                badges_html = " ".join(
                    f'<span class="ea-badge ea-badge-diff">{k}: {old_v} → {new_v}</span>'
                    for k, (old_v, new_v) in diff_keys.items()
                )
            else:
                badges_html = '<span class="ea-badge ea-badge-same">Same Inputs</span>'

            inp_rows = []
            for k, v in e["inputs"].items():
                if k in diff_keys:
                    old_v, new_v = diff_keys[k]
                    inp_rows.append(
                        f"<tr class='ea-inp-diff'>"
                        f"<td style='padding:3px 10px 3px 6px;'>⚡ {k}</td>"
                        f"<td style='padding:3px 6px;'>"
                        f"<span style='color:#8b949e;text-decoration:line-through;margin-right:6px;'>{old_v}</span>"
                        f"<span style='color:#ffd740;font-weight:700;'>→ {new_v}</span>"
                        f"</td></tr>"
                    )
                else:
                    inp_rows.append(
                        f"<tr><td style='color:#8b949e;padding:3px 10px 3px 6px;'>{k}</td>"
                        f"<td style='color:#00e5ff;font-weight:600;padding:3px 6px;'>{v}</td></tr>"
                    )

            delta_html = ""
            if prev_e and e.get("metrics") and prev_e.get("metrics"):
                chips = []
                for mk in e["metrics"].keys():
                    if mk in prev_e["metrics"]:
                        cur_val = float(e["metrics"][mk])
                        old_val = float(prev_e["metrics"][mk])
                        dv = cur_val - old_val
                        if abs(dv) < 1e-9:
                            continue
                        is_good = (dv < 0) if mk in lib_set else (dv > 0)
                        color = "#3fb950" if is_good else "#f85149"
                        sign = "+" if dv > 0 else ""
                        fmt = (
                            f"{dv:.3f}" if mk in ("RF", "PF")
                            else (f"{int(round(dv))}" if mk == "Trades" else f"{dv:.2f}")
                        )
                        chips.append(
                            f"<span style='display:inline-block;margin-right:10px;font-size:12px;'>"
                            f"<span style='color:#8b949e;'>Δ{mk}:</span> "
                            f"<b style='color:{color};'>{sign}{fmt}</b></span>"
                        )
                if chips:
                    delta_html = (
                        f"<div style='margin:6px 0 10px 0;padding:6px 10px;background:#0d1117;"
                        f"border-left:3px solid #ffd740;border-radius:4px;'>"
                        f"<span style='color:#ffd740;font-size:11.5px;font-weight:700;margin-right:8px;'>"
                        f"SO VỚI {prev_e['ts_display']}:</span>"
                        f"{''.join(chips)}</div>"
                    )

            is_open = " open" if e["ts_sort"] == ts_sort else ""
            blocks.append(f"""
<details{is_open} style="background:#161b22;border:1px solid #30363d;border-radius:8px;margin:10px 0;padding:10px 14px;">
  <summary style="cursor:pointer;font-weight:700;color:#58a6ff;font-size:13.5px;outline:none;line-height:1.7;">
    change log time {e['ts_display']} — {e['title']} {badges_html}
  </summary>
  <div style="margin-top:10px;padding-top:10px;border-top:1px solid #30363d;">
    <div style="font-size:12px;color:#e6edf3;margin-bottom:6px;font-weight:600;">Inputs:</div>
    <table style="border-collapse:collapse;font-size:12px;margin-bottom:12px;">{"".join(inp_rows)}</table>
    {delta_html}
    <div style="overflow-x:auto;">{e['table_html']}</div>
  </div>
</details>
""")

    doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>{proj_name} — Colab Run Changelog</title>
<style>
  body {{ background:#0d1117; color:#e6edf3; font-family:Segoe UI,Arial,sans-serif; padding:20px; margin:0; }}
  .ea-ui-tbl {{ border-collapse:collapse; width:100%; font-size:12.5px; background:#0d1117; color:#e6edf3; table-layout:auto; }}
  .ea-ui-tbl th {{ background:#161b22; color:#58a6ff; border:1px solid #30363d; padding:7px 10px; text-align:center; white-space:nowrap; }}
  .ea-ui-tbl td {{ border:1px solid #30363d; padding:6px 10px; color:#e6edf3; line-height:1.35; }}
  .ea-ui-tbl tbody tr:nth-child(odd) {{ background:#0d1117; }}
  .ea-ui-tbl tbody tr:nth-child(even) {{ background:#161b22; }}
  .ea-ab-tbl {{ border-collapse:collapse; width:100%; font-size:12.5px; background:#0d1117; color:#e6edf3; }}
  .ea-ab-tbl th {{ background:#161b22; color:#58a6ff; border:1px solid #30363d; padding:7px 8px; text-align:center; white-space:nowrap; }}
  .ea-ab-tbl td {{ border:1px solid #30363d; padding:6px 8px; text-align:right; white-space:nowrap; color:#e6edf3; }}
  .ea-inp-diff {{ background:#3b2e00; color:#ffd740; font-weight:700; border-left:3px solid #ffd740; }}
  .ea-badge {{ display:inline-block; padding:1px 7px; border-radius:10px; font-size:11px; margin-left:6px; font-weight:600; vertical-align:middle; }}
  .ea-badge-diff {{ background:#3b2e00; color:#ffd740; border:1px solid #9e6a03; }}
  .ea-badge-base {{ background:#1f3a52; color:#79c0ff; border:1px solid #388bfd; }}
  .ea-badge-same {{ background:#21262d; color:#8b949e; border:1px solid #30363d; }}
  summary::-webkit-details-marker {{ color:#58a6ff; }}
</style>
</head>
<body>
  <h1 style="color:#e6edf3;margin:0 0 4px 0;font-size:20px;">📓 {proj_name} — Colab Run Changelog</h1>
  <div style="color:#8b949e;font-size:12px;margin-bottom:16px;">
    Cập nhật gần nhất: {ts_display} | Sắp xếp: Stage 1 → 2 → 3... (mới nhất nằm trên cùng trong mỗi Stage)
  </div>
  {"".join(blocks)}
</body>
</html>"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc)

    if show_saved_msg:
        print(f"✅ Updated Changelog:\n  - {html_path}")
    return html_path

def get_colab_notebook_name(default: str = "EA_Project.ipynb") -> str:
    # Cách 1: Lấy trực tiếp tên file từ Colab frontend metadata
    try:
        from google.colab import _message
        meta = _message.blocking_request("get_ipynb", request="", timeout_sec=5)
        name = meta.get("ipynb", {}).get("metadata", {}).get("colab", {}).get("name")
        if name:
            return name
    except Exception:
        pass

    # Cách 2: Fallback qua globals (nếu bạn có khai báo ở Stage 1)
    if globals().get("PROJECT_NOTEBOOK"):
        return str(globals()["PROJECT_NOTEBOOK"])

    return default

import re
from IPython import get_ipython
from IPython.display import display, HTML

_CHANGELOG_GUARD_REGISTERED = False

def enable_changelog_guard(
    stage_pattern: str = r"^\s*#@title\s+Stage\s+\d+",
    required_call: str = "append_stage_changelog",
    strict: bool = False,
):
    """
    Tự động kiểm tra mỗi khi chạy xong 1 cell trên Colab:
    - Chỉ kiểm tra các cell có #@title Stage ...
    - Bỏ qua các cell không khớp (vd: cell tiện ích, cài đặt, plot phụ).
    - Nếu thiếu `append_stage_changelog` -> in cảnh báo màu vàng (hoặc raise RuntimeError nếu strict=True).
    """
    global _CHANGELOG_GUARD_REGISTERED
    ip = get_ipython()
    if ip is None or _CHANGELOG_GUARD_REGISTERED:
        return

    stage_re = re.compile(stage_pattern, re.IGNORECASE | re.MULTILINE)

    def _check_cell(result):
        code = (getattr(result.info, "raw_cell", "") or "")
        # Bỏ qua nếu cell bị lỗi sẵn khi đang chạy
        if result.error_in_exec is not None or result.error_before_exec is not None:
            return
        # Chỉ kiểm tra cell là Stage chính
        if not stage_re.search(code):
            return
        if required_call not in code:
            msg = (
                f"⚠️ [CHANGELOG GUARD] Cell Stage này chưa gọi `{required_call}(...)` — "
                f"kết quả chạy chưa được ghi vào changelog HTML!"
            )
            if strict:
                raise RuntimeError(msg)
            display(HTML(
                f'<div style="margin-top:8px;padding:8px 12px;border-radius:6px;'
                f'background:#3b2e00;border-left:4px solid #ffd740;color:#ffd740;'
                f'font-family:Segoe UI,Arial,sans-serif;font-size:12.5px;font-weight:600;">'
                f'{msg}</div>'
            ))

    ip.events.register("post_run_cell", _check_cell)
    _CHANGELOG_GUARD_REGISTERED = True
    print("✅ Changelog Guard đã bật (sẽ tự nhắc nếu cell Stage nào thiếu append_stage_changelog).")
