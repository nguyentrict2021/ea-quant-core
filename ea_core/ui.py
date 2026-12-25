from __future__ import annotations

import base64
import datetime
import json
import os
import re
import uuid
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

try:
    from IPython import get_ipython
    from IPython.display import HTML, display
except ImportError:
    def get_ipython(): return None
    def HTML(x): return x
    def display(x): print(x)


_CHANGELOG_GUARD_REGISTERED = False


def get_colab_notebook_name(default: str = "EA_Project.ipynb") -> str:
    """Lấy tự động tên file .ipynb đang mở trên Google Colab."""
    try:
        from google.colab import _message
        meta = _message.blocking_request("get_ipynb", request="", timeout_sec=5)
        name = meta.get("ipynb", {}).get("metadata", {}).get("colab", {}).get("name")
        if name:
            return name
    except Exception:
        pass
    if globals().get("PROJECT_NOTEBOOK"):
        return str(globals()["PROJECT_NOTEBOOK"])
    return default


def enable_changelog_guard(
    stage_pattern: str = r"^\s*#@title\s+Stage\s+\d+",
    required_call: str = "append_stage_changelog",
    strict: bool = False,
):
    """Tự động nhắc (hoặc báo lỗi nếu strict=True) khi cell Stage thiếu append_stage_changelog."""
    global _CHANGELOG_GUARD_REGISTERED
    ip = get_ipython()
    if ip is None or _CHANGELOG_GUARD_REGISTERED:
        return

    stage_re = re.compile(stage_pattern, re.IGNORECASE | re.MULTILINE)

    def _check_cell(result):
        code = (getattr(result.info, "raw_cell", "") or "")
        if result.error_in_exec is not None or result.error_before_exec is not None:
            return
        if not stage_re.search(code):
            return
        if "# skip append_stage_changelog" in code:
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
    sort_by_rf: bool = True,
) -> pd.DataFrame:
    """
    Tự động tính ΔNet, ΔDD, ΔRF và Verdict so với dòng Baseline.
    - Luôn giữ dòng Baseline (A) ở hàng đầu tiên (index 0).
    - Từ hàng 2 trở đi, tự động sắp xếp theo RF giảm dần (cao nhất nằm trên cùng).
    """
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

    base_row = out.iloc[[baseline_idx]]
    others = out.drop(index=out.index[baseline_idx])
    if sort_by_rf and rf_col in others.columns and not others.empty:
        others = others.sort_values(by=rf_col, ascending=False, kind="mergesort")

    return pd.concat([base_row, others], ignore_index=True)


# JS dùng chung để sắp xếp bảng trực tiếp trên Colab & HTML Changelog, luôn khóa dòng Baseline ở hàng 1
_SORT_JS = """
<script>
function eaSortTable(tblId, colIdx) {
  const tbl = document.getElementById(tblId);
  if (!tbl) return;
  const tbody = tbl.tBodies[0];
  if (!tbody) return;
  const allRows = Array.from(tbody.rows);
  if (allRows.length <= 1) return;

  // Tách dòng Baseline (data-ea-pin="1") để luôn giữ ở hàng đầu tiên
  const pinnedRows = allRows.filter(r => r.dataset.eaPin === "1");
  const sortRows   = allRows.filter(r => r.dataset.eaPin !== "1");

  const ths = tbl.tHead ? Array.from(tbl.tHead.rows[0].cells) : [];
  const th = ths[colIdx];
  const prevDir = th ? (th.dataset.sortDir || "") : "";
  const dir = (prevDir === "desc") ? "asc" : "desc";

  ths.forEach((h, i) => {
    h.dataset.sortDir = "";
    const sp = h.querySelector(".ea-sort-icon");
    if (sp) sp.textContent = "▲▼";
  });
  if (th) {
    th.dataset.sortDir = dir;
    const sp = th.querySelector(".ea-sort-icon");
    if (sp) sp.textContent = (dir === "asc") ? "▲" : "▼";
  }

  sortRows.sort((a, b) => {
    const ta = (a.cells[colIdx]?.innerText || "").trim();
    const tb = (b.cells[colIdx]?.innerText || "").trim();
    const na = parseFloat(ta.replace(/,/g, ""));
    const nb = parseFloat(tb.replace(/,/g, ""));
    const bothNum = !isNaN(na) && !isNaN(nb) && /^[-+]?[\\d,.]+%?$/.test(ta) && /^[-+]?[\\d,.]+%?$/.test(tb);
    let cmp = 0;
    if (bothNum) {
      cmp = na - nb;
    } else {
      cmp = ta.localeCompare(tb, undefined, { numeric: true, sensitivity: "base" });
    }
    return dir === "asc" ? cmp : -cmp;
  });

  pinnedRows.concat(sortRows).forEach(r => tbody.appendChild(r));
}
</script>
"""


def render_table(
    df: pd.DataFrame,
    title: str = "EA QUANT TABLE",
    subtitle: str = "",
    left_cols: Optional[List[str]] = None,
    center_cols: Optional[List[str]] = None,
    wrap_cols: Optional[List[str]] = None,
    fmt_map: Optional[Dict[str, str]] = None,
    col_order: Optional[List[str]] = None,
    pin_baseline: bool = True,
    sortable: bool = True,
    show_html: bool = True,
) -> str:
    """
    Render bảng dark-mode dùng chung cho mọi Stage trên Colab & Changelog HTML.
    - pin_baseline=True: khóa dòng BASELINE (A) luôn ở hàng 1 (khi mở & khi sắp xếp).
    - sortable=True: hiển thị 2 mũi tên nhỏ ▲▼ trên header để bấm sắp xếp tăng/giảm.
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

    tbl_id = f"ea_tbl_{uuid.uuid4().hex[:8]}"

    ths_list = []
    for c_idx, col in enumerate(work.columns):
        if sortable:
            ths_list.append(
                f'<th style="cursor:pointer;user-select:none;" onclick="eaSortTable(\'{tbl_id}\', {c_idx})">'
                f'{col}<span class="ea-sort-icon" style="font-size:9px;margin-left:4px;opacity:0.65;">▲▼</span></th>'
            )
        else:
            ths_list.append(f"<th>{col}</th>")
    ths = "".join(ths_list)

    rows_html = []
    for r_idx, (_, row) in enumerate(work.iterrows()):
        is_base_row = False
        if pin_baseline:
            verdict_s = str(row["Verdict"]) if "Verdict" in work.columns else ""
            plan_s = str(row["Plan"]) if "Plan" in work.columns else ""
            if "BASELINE" in verdict_s.upper() or plan_s.startswith("A_Base"):
                is_base_row = True

        pin_attr = ' data-ea-pin="1"' if is_base_row else ""
        tr_style = ' style="border-bottom:2px solid #ffd740 !important;"' if is_base_row else ""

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
        rows_html.append(f"<tr{pin_attr}{tr_style}>{''.join(tds)}</tr>")

    sub_div = f'<div style="margin-top:8px;font-size:12px;color:#8b949e;">{subtitle}</div>' if subtitle else ""
    html = f"""
<style>
.ea-ui-tbl{{border-collapse:collapse;width:100%;font-size:12.5px;background:#0d1117 !important;color:#e6edf3 !important;table-layout:auto;}}
.ea-ui-tbl th{{background:#161b22 !important;color:#58a6ff !important;border:1px solid #30363d;padding:7px 10px;text-align:center;white-space:nowrap;}}
.ea-ui-tbl th:hover{{background:#1f2937 !important;}}
.ea-ui-tbl td{{border:1px solid #30363d;padding:6px 10px;color:#e6edf3;line-height:1.35;}}
.ea-ui-tbl tbody tr:nth-child(odd){{background:#0d1117 !important;}}
.ea-ui-tbl tbody tr:nth-child(even){{background:#161b22 !important;}}
.ea-ui-tbl tbody tr:hover{{background:#1f2937 !important;}}
</style>
{_SORT_JS if sortable else ""}
<div style="background:#0d1117;color:#e6edf3;padding:12px 14px;border-radius:8px;border:1px solid #30363d;font-family:Segoe UI,Arial,sans-serif;">
  <div style="font-size:14px;font-weight:700;color:#ffd740;margin-bottom:8px;">{title}</div>
  <div style="overflow-x:auto;">
    <table id="{tbl_id}" class="ea-ui-tbl">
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
    project_notebook: Optional[str] = None,
    stage_num: int = 1,
    stage_title: str = "Stage",
    inputs_dict: Optional[dict] = None,
    result_table_html: str = "",
    summary_metrics: Optional[Dict[str, float]] = None,
    lower_is_better: Optional[List[str]] = None,
    drive_root: str = "/content/drive/MyDrive/EA_Reports",
    show_saved_msg: bool = True,
) -> Optional[str]:
    """
    Ghi nối tiếp changelog HTML dùng chung cho mọi project & mọi Stage trên Google Drive:
    - Tự lấy tên file .ipynb nếu project_notebook=None.
    - Sắp xếp Stage 1 -> 2 -> 3..., trong mỗi Stage mới nhất nằm trên cùng.
    - Nhúng sẵn JS sort (eaSortTable) để các bảng trong file HTML mở từ Drive cũng sort được
      và vẫn khóa dòng Baseline ở hàng 1.
    """
    if not os.path.exists("/content/drive/MyDrive"):
        return None

    if not project_notebook:
        project_notebook = get_colab_notebook_name()

    inputs_dict = inputs_dict or {}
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
  .ea-ui-tbl th:hover {{ background:#1f2937; }}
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
{_SORT_JS}
</head>
<body>
  <h1 style="color:#e6edf3;margin:0 0 4px 0;font-size:20px;">📓 {proj_name} — Colab Run Changelog</h1>
  <div style="color:#8b949e;font-size:12px;margin-bottom:16px;">
    Cập nhật gần nhất: {ts_display} | Sắp xếp: Stage 1 → 2 → 3... (mới nhất nằm trên cùng trong mỗi Stage) | Bấm ▲▼ trên tiêu đề cột để sắp xếp (Baseline luôn cố định ở hàng 1)
  </div>
  {"".join(blocks)}
</body>
</html>"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc)

    if show_saved_msg:
        print(f"✅ Updated Changelog:\n  - {html_path}")
    return html_path
