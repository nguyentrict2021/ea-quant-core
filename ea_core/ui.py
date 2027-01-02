from __future__ import annotations

import base64
import datetime
import json
import os
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

try:
    from IPython.display import HTML, display
except ImportError:
    def HTML(x): return x
    def display(x): print(x)

# Chuyển toàn bộ logic kiểm soát / guard về validator.py,
# giữ re-export tại đây để tương thích ngược với các notebook cũ gọi eui.enable_changelog_guard()
from .validator import enable_changelog_guard  # noqa: F401

_LAST_CHANGELOG_WRITE: Dict[str, Any] = {}
_RENDERED_TABLES_IN_CELL: List[str] = []
_RENDERED_MQ5_IN_CELL: bool = False
_MQ5_AUDIT_FAILURES_IN_CELL: List[str] = []
_MQ5_SKELETONS_IN_CELL: List[str] = []
_MQ5_GEN_MTIME: float = 0.0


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


_ACTIVE_MQ5_SPEC: Optional[Dict[str, Any]] = None


def register_mq5_spec(spec: Optional[Dict[str, Any]]) -> None:
    """Đăng ký StrategySpec dùng chung để mọi bảng có cột .set tự động sinh cột tải ⬇️ .mq5."""
    global _ACTIVE_MQ5_SPEC
    _ACTIVE_MQ5_SPEC = dict(spec) if isinstance(spec, dict) else None


def make_set_link(filename: str, text_content: str, label: str = "⬇️ .set") -> str:
    """Tạo link tải file .set (base64) hiển thị gọn trong ô bảng."""
    b64 = base64.b64encode(text_content.encode("utf-8")).decode("ascii")
    return (
        f'<a style="color:#00e5ff;font-weight:600;text-decoration:none;white-space:nowrap;" '
        f'download="{filename}" href="data:text/plain;base64,{b64}">{label}</a>'
    )


def make_mq5_link(
    filename: str,
    mq5_content: str,
    label: Optional[str] = None,
    *,
    is_skeleton: bool = False,
    tooltip: str = "",
) -> str:
    """Tạo link tải file .mq5 (base64) đã qua Validator, phân biệt rõ bản chạy thật (xanh) vs khung skeleton (vàng)."""
    b64 = base64.b64encode(mq5_content.encode("utf-8")).decode("ascii")
    if is_skeleton:
        color = "#d29922"
        text = label or "🧩 .mq5 (skeleton)"
        tip = tooltip or (
            "Khung .mq5 chuẩn Validator (chưa có logic chỉ báo mới). "
            "Bổ sung hàm vào Indicators.mqh / eui.register_mq5_spec({'custom_signal_mql5': ...}) trước khi chạy MT5."
        )
    else:
        color = "#3fb950"
        text = label or "⬇️ .mq5"
        tip = tooltip or "File .mq5 đầy đủ (đã pass Validator) — sẵn sàng biên dịch F7 trên MT5."
    safe_tip = tip.replace('"', "'")
    return (
        f'<a style="color:{color};font-weight:600;text-decoration:none;white-space:nowrap;" '
        f'title="{safe_tip}" download="{filename}" href="data:text/plain;base64,{b64}">{text}</a>'
    )


def _auto_attach_mq5_column(
    df: pd.DataFrame,
    mq5_spec: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Tự động phát hiện cột chứa link `.set` (`Set_File` / `Setting` / `Set`) và chèn thêm
    cột `MQ5_File` ngay bên cạnh, sinh file `.mq5` chuẩn 100% Validator cho từng dòng.
    """
    if df is None or df.empty:
        return df
    existing_mq5 = [c for c in df.columns if str(c).strip().lower() in ("mq5_file", "mq5", "ea_file")]
    if existing_mq5:
        return df

    set_col = None
    for cand in ("Set_File", "Setting", "Settings", "Set"):
        if cand in df.columns:
            set_col = cand
            break
    if set_col is None:
        return df

    # Chỉ chèn nếu thực sự có ít nhất 1 ô chứa link base64 .set
    has_set_link = any(isinstance(v, str) and "base64," in v for v in df[set_col].tolist())
    if not has_set_link:
        return df

    global _MQ5_GEN_MTIME
    import importlib as _imp
    from . import mq5_gen as _mq5
    try:
        _mf = getattr(_mq5, "__file__", "") or ""
        if _mf and os.path.exists(_mf):
            _mt = os.path.getmtime(_mf)
            if _MQ5_GEN_MTIME > 0.0 and _mt > _MQ5_GEN_MTIME:
                _imp.reload(_mq5)
            _MQ5_GEN_MTIME = _mt
    except Exception:
        pass

    active_spec = mq5_spec if isinstance(mq5_spec, dict) else _ACTIVE_MQ5_SPEC
    mq5_cells: List[str] = []

    for idx, row in df.iterrows():
        cell = row[set_col]
        set_fn, row_params = _mq5.extract_set_from_html_link(cell)
        if not row_params:
            mq5_cells.append("—")
            continue

        variant = ""
        for vc in ("Variant", "Plan", "Strategy"):
            if vc in df.columns and pd.notnull(row[vc]):
                variant = str(row[vc]).strip()
                break
        if not variant and set_fn:
            variant = os.path.splitext(os.path.basename(set_fn))[0]
        if not variant:
            variant = f"Row{idx}"

        ea_name = str((active_spec or {}).get("ea_name") or "").strip()
        if not ea_name and set_fn:
            stem = os.path.splitext(os.path.basename(set_fn))[0]
            if variant and stem.endswith("_" + variant):
                ea_name = stem[: -(len(variant) + 1)]
            elif variant and stem == variant:
                ea_name = "EA"
            else:
                ea_name = stem
        if not ea_name:
            ea_name = "EA_AutoGen"

        tf_val = str((active_spec or {}).get("tf") or "").strip()
        if not tf_val and "TF" in df.columns and pd.notnull(row["TF"]):
            tf_val = str(row["TF"]).strip()
        if not tf_val:
            tf_val = str(row_params.get("InpTimeframe") or "M5").replace("PERIOD_", "")

        sym_val = str((active_spec or {}).get("symbol") or row_params.get("InpSymbol") or "XAUUSD")

        try:
            gen = _mq5.generate_mq5(
                row_params,
                ea_name=ea_name,
                variant=variant,
                symbol=sym_val,
                tf=tf_val,
                spec=active_spec,
                strict_audit=True,
                show_audit_html=False,
            )
            mq5_fn = os.path.splitext(os.path.basename(set_fn))[0] + ".mq5" if set_fn else gen["filename"]
            is_skel = bool(gen.get("is_skeleton", False))
            if is_skel:
                _MQ5_SKELETONS_IN_CELL.append(f"{variant} ({mq5_fn}): preset='{gen.get('preset', 'hybrid')}' (skeleton)")
            mq5_cells.append(make_mq5_link(mq5_fn, gen["code"], is_skeleton=is_skel))
        except Exception as exc:
            err_title = str(exc).splitlines()[0].replace('"', "'")[:200]
            _MQ5_AUDIT_FAILURES_IN_CELL.append(f"{variant}: {err_title}")
            mq5_cells.append(f'<span style="color:#f85149;font-weight:600;" title="{err_title}">⚠️ Audit Fail</span>')

    out = df.copy()
    insert_pos = list(out.columns).index(set_col) + 1
    out.insert(insert_pos, "MQ5_File", mq5_cells)
    return out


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


# ==============================================================================
# CHUẨN ĐỒNG BỘ TITLE CỘT & UI SCHEMA VALIDATOR (dùng chung mọi project)
# ==============================================================================
STANDARD_TRADES_COLUMNS = [
    "#", "Open_Time", "Close_Time", "Type", "Lot",
    "Entry", "SL", "TP", "Exit", "PnL_USD", "Reason",
]
STANDARD_TRADES_REQUIRED = ["Open_Time", "Type", "Entry", "SL", "TP", "Exit", "PnL_USD", "Reason"]
TRADES_COL_ALIASES = {
    "Trade_No": "#", "No": "#", "ID": "#",
    "Open_Time_UTC": "Open_Time", "Entry_Time": "Open_Time", "OpenTime": "Open_Time",
    "Close_Time_UTC": "Close_Time", "Exit_Time": "Close_Time", "CloseTime": "Close_Time",
    "Side": "Type", "Action": "Type", "Dir_Str": "Type",
    "Volume": "Lot", "Lots": "Lot", "Vol": "Lot",
    "Open_Price": "Entry", "Entry_Price": "Entry", "OpenPrice": "Entry",
    "StopLoss": "SL", "SL_Price": "SL", "sl": "SL",
    "TakeProfit": "TP", "TP_Price": "TP", "tp": "TP",
    "Close_Price": "Exit", "Exit_Price": "Exit", "ClosePrice": "Exit",
    "PnL": "PnL_USD", "Profit": "PnL_USD", "Profit_USD": "PnL_USD", "Net_USD": "PnL_USD",
    "Exit_Reason": "Reason",
}

STANDARD_SUMMARY_COLUMNS = [
    "Plan", "TF", "Net_USD", "Max_DD", "RF", "PF", "Trades", "WR_%", "Setting", "MQ5_File", "Max_Loss_$",
]
STANDARD_SUMMARY_REQUIRED = ["Net_USD", "Max_DD", "RF", "PF", "Trades"]
SUMMARY_COL_ALIASES = {
    "Strategy": "Plan",
    "Net_Profit": "Net_USD", "Net_Profit ($)": "Net_USD", "Net": "Net_USD",
    "Max_DD ($)": "Max_DD", "DD": "Max_DD",
    "Winrate": "WR_%", "Winrate (%)": "WR_%", "WR": "WR_%",
    "Max_Loss": "Max_Loss_$", "Largest_Loss": "Max_Loss_$",
}

_SCHEMA_DOC_SNIPPETS = {
    "trades": (
        "# Chuẩn bảng Danh sách lệnh (11 cột chuẩn + cột mở rộng tự do ở phía sau):\n"
        "eui.render_trades_table(\n"
        "    df,  # Cần có: Open_Time, Type, Entry, SL, TP, Exit, PnL_USD, Reason (tự map từ Open_Time_UTC/Open_Price/PnL...)\n"
        "    title='📋 Danh sách lệnh Stage 2',\n"
        ")"
    ),
    "summary": (
        "# Chuẩn bảng Tổng hợp hiệu suất / A-B:\n"
        "eui.render_summary_table(\n"
        "    df,  # Cần có: Net_USD, Max_DD, RF, PF, Trades (tự map từ Net_Profit/Winrate...)\n"
        "    title='📊 Tổng hợp hiệu suất',\n"
        ")"
    ),
}


def validate_table_schema(
    df: pd.DataFrame,
    schema: str,
    *,
    auto_normalize: bool = True,
    strict: bool = True,
) -> pd.DataFrame:
    """
    Chuẩn hóa & kiểm duyệt Title cột theo chuẩn chung (`schema='trades'` hoặc `'summary'`).
    Khi thiếu cột bắt buộc sẽ hiện khung đỏ kèm Doc mẫu gọi lại cho đúng.
    """
    key = str(schema).strip().lower()
    if key == "trades":
        std_cols, req_cols, aliases = STANDARD_TRADES_COLUMNS, STANDARD_TRADES_REQUIRED, TRADES_COL_ALIASES
    elif key == "summary":
        std_cols, req_cols, aliases = STANDARD_SUMMARY_COLUMNS, STANDARD_SUMMARY_REQUIRED, SUMMARY_COL_ALIASES
    else:
        raise ValueError(f"Unsupported schema='{schema}'. Choose 'trades' or 'summary'.")

    work = df.copy()
    if auto_normalize:
        rename_map = {}
        for c in work.columns:
            target = aliases.get(c)
            if target and target not in work.columns and target not in rename_map.values():
                rename_map[c] = target
        if rename_map:
            work = work.rename(columns=rename_map)
        if key == "trades" and "#" not in work.columns:
            work.insert(0, "#", np.arange(1, len(work) + 1))

    missing = [c for c in req_cols if c not in work.columns]
    if missing:
        doc_snip = _SCHEMA_DOC_SNIPPETS[key]
        msg = (
            f"⛔ [UI_TABLE_SCHEMA_MISMATCH] Bảng schema='{key}' thiếu cột bắt buộc: {missing}. "
            f"Hiện có: {list(work.columns)}.\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_snip}"
        )
        safe_doc = doc_snip.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        try:
            display(HTML(
                f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                f"<b style='color:#f85149;'>⛔ [UI_TABLE_SCHEMA_MISMATCH] Bảng '{key}' thiếu cột: {missing}</b><br>"
                f"<span style='color:#8b949e;'>Cột hiện có: {list(work.columns)}</span>"
                f"<div style='margin-top:8px;padding:8px 10px;background:#0d1117;border-left:3px solid #58a6ff;border-radius:4px;'>"
                f"<div style='color:#58a6ff;font-weight:700;font-size:11.5px;margin-bottom:4px;'>📖 HƯỚNG DẪN GỌI ĐÚNG CHUẨN (DOC):</div>"
                f"<pre style='margin:0;color:#e6edf3;font-size:11.5px;white-space:pre-wrap;'>{safe_doc}</pre>"
                f"</div></div>"
            ))
        except Exception:
            pass
        if strict:
            raise RuntimeError(msg)

    # Sắp xếp đúng thứ tự cột chuẩn, giữ nguyên các cột mở rộng đặc thù từng project ở phía sau
    ordered = [c for c in std_cols if c in work.columns] + [c for c in work.columns if c not in std_cols]
    return work[ordered]


def render_trades_table(
    df: pd.DataFrame,
    title: str = "📋 DANH SÁCH LỆNH CHUẨN",
    subtitle: str = "",
    *,
    auto_normalize: bool = True,
    strict_schema: bool = True,
    max_rows: Optional[int] = None,
    show_html: bool = True,
) -> str:
    """Render bảng danh sách lệnh theo đúng 11 cột chuẩn `STANDARD_TRADES_COLUMNS` + cột mở rộng."""
    work = validate_table_schema(df, "trades", auto_normalize=auto_normalize, strict=strict_schema)
    if max_rows is not None and len(work) > int(max_rows):
        work = work.head(int(max_rows))
    return render_table(
        work,
        title=title,
        subtitle=subtitle,
        left_cols=["Open_Time", "Close_Time", "Reason", "Snapshot", "Audit", "Chart"],
        center_cols=["#", "Type"],
        pin_baseline=False,
        show_html=show_html,
    )


def render_summary_table(
    df: pd.DataFrame,
    title: str = "📊 TỔNG HỢP HIỆU SUẤT CHUẨN",
    subtitle: str = "",
    *,
    auto_normalize: bool = True,
    strict_schema: bool = True,
    pin_baseline: bool = True,
    show_html: bool = True,
    auto_mq5: bool = True,
    mq5_spec: Optional[Dict[str, Any]] = None,
) -> str:
    """Render bảng tổng hợp hiệu suất / A-B theo đúng chuẩn `STANDARD_SUMMARY_COLUMNS`."""
    work = validate_table_schema(df, "summary", auto_normalize=auto_normalize, strict=strict_schema)
    return render_table(
        work,
        title=title,
        subtitle=subtitle,
        pin_baseline=pin_baseline,
        show_html=show_html,
        auto_mq5=auto_mq5,
        mq5_spec=mq5_spec,
    )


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
    schema: Optional[str] = None,
    auto_normalize_schema: bool = True,
    strict_schema: bool = True,
    auto_mq5: bool = True,
    mq5_spec: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Render bảng dark-mode dùng chung cho mọi Stage trên Colab & Changelog HTML.
    - pin_baseline=True: khóa dòng BASELINE (A) luôn ở hàng 1 (khi mở & khi sắp xếp).
    - sortable=True: hiển thị 2 mũi tên nhỏ ▲▼ trên header để bấm sắp xếp tăng/giảm.
    - schema: 'trades' hoặc 'summary' để tự động chuẩn hóa & kiểm duyệt tên cột.
    - auto_mq5=True: khi bảng có cột chứa link `.set` (`Set_File`/`Setting`), tự động sinh thêm
      cột `MQ5_File` (nút `⬇️ .mq5` đã qua Validator) ngay bên cạnh.
    """
    work = df.copy()
    if auto_mq5:
        work = _auto_attach_mq5_column(work, mq5_spec=mq5_spec)
    if schema:
        work = validate_table_schema(work, schema, auto_normalize=auto_normalize_schema, strict=strict_schema)
    if col_order:
        keep = [c for c in col_order if c in work.columns]
        if "MQ5_File" in work.columns and "MQ5_File" not in keep:
            for sc in ("Set_File", "Setting", "Settings", "Set"):
                if sc in keep:
                    keep.insert(keep.index(sc) + 1, "MQ5_File")
                    break
        work = work[keep]

    left_set   = set(left_cols or ["Plan", "Strategy", "Variant", "Mô_tả", "Note", "Verdict", "Stats_Verdict", "Reason", "Type", "Open_Time", "Close_Time"])
    center_set = set(center_cols or ["#", "Setting", "Set_File", "MQ5_File", "MQ5", "Link", "TF"])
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
    if ".mq5" in html:
        global _RENDERED_MQ5_IN_CELL
        _RENDERED_MQ5_IN_CELL = True
    if show_html:
        _RENDERED_TABLES_IN_CELL.append(tbl_id)
        display(HTML(html))
    return html


_MQ5_TPL_JS = """<script>
let _EA_MQ5_TPL_CACHE = null;
function eaDownloadMq5FromTpl(el) {
  try {
    if (!_EA_MQ5_TPL_CACHE) {
      const node = document.getElementById("ea-mq5-templates");
      _EA_MQ5_TPL_CACHE = node ? JSON.parse(node.textContent || "{}") : {};
    }
    const tplId = el.getAttribute("data-mq5-tpl");
    const fn = el.getAttribute("data-mq5-fn") || "EA.mq5";
    const ovB64 = el.getAttribute("data-mq5-ov") || "";
    let code = _EA_MQ5_TPL_CACHE[tplId];
    if (!code) { alert("Không tìm thấy template MQ5: " + tplId); return false; }
    const bin = atob(ovB64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const ov = JSON.parse(new TextDecoder("utf-8").decode(bytes));
    for (const [k, v] of Object.entries(ov)) {
      code = code.split("/*@@" + k + "@@*/").join(v);
    }
    const blob = new Blob([code], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = fn;
    document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 500);
  } catch (err) {
    alert("Lỗi giải nén MQ5: " + err);
  }
  return false;
}
</script>"""

_RE_MQ5_INPUT_LINE = re.compile(
    r"^([ \t]*input[ \t]+[A-Za-z0-9_]+[ \t]+([A-Za-z0-9_]+)[ \t]*=[ \t]*)([^;\n]+)(;.*)$",
    re.MULTILINE,
)
_RE_MQ5_LINK_TAG = re.compile(
    r'<a\b([^>]*?)>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_RE_STYLE_OR_SCRIPT = re.compile(
    r"<(?:style|script)\b[^>]*>.*?</(?:style|script)>",
    re.IGNORECASE | re.DOTALL,
)


def _extract_mq5_template_and_overrides(mq5_code: str) -> Tuple[str, str, Dict[str, str]]:
    """
    Cách 2: Tách 1 file .mq5 thành (tpl_id, template_str, overrides_dict) sao cho
    tái dựng lại bằng JS/Python khớp 100% từng byte (`reconstruct == original`).
    """
    import hashlib

    norm = mq5_code.replace("\r\n", "\n")
    overrides: Dict[str, str] = {}

    # 1. Tách dòng header đầu tiên chứa tên file `//| Foo.mq5 ...` để các biến thể dùng chung 1 template
    lines = norm.split("\n")
    for idx in range(min(5, len(lines))):
        if lines[idx].startswith("//|") and ".mq5" in lines[idx]:
            overrides["__HDR_LINE__"] = lines[idx]
            lines[idx] = "/*@@__HDR_LINE__@@*/"
            break
    body = "\n".join(lines)

    # 2. Tách toàn bộ giá trị `input <type> <name> = <val>;`
    def _sub_inp(m):
        prefix, name, val, suffix = m.group(1), m.group(2), m.group(3), m.group(4)
        overrides[name] = val
        return f"{prefix}/*@@{name}@@*/{suffix}"

    tpl_str = _RE_MQ5_INPUT_LINE.sub(_sub_inp, body)
    tpl_id = hashlib.sha1(tpl_str.encode("utf-8")).hexdigest()[:12]
    return tpl_id, tpl_str, overrides


def _reconstruct_mq5_from_template(tpl_str: str, overrides: Dict[str, str]) -> str:
    """Python mirror of JS `eaDownloadMq5FromTpl` (used for parity verification)."""
    code = tpl_str
    for k, v in overrides.items():
        code = code.replace(f"/*@@{k}@@*/", v)
    return code


def _compact_table_html_for_changelog(html_str: str, mq5_templates: Dict[str, str]) -> str:
    """
    Cách 2 + 4A:
      - Loại bỏ thẻ <style>/<script> trùng lặp trong từng bảng (file changelog tổng đã có 1 bản chung).
      - Chuyển mọi link `<a download="...mq5" href="data:text/plain;base64,...">` thành nút JS siêu nhẹ
        (~200 byte/dòng thay vì ~30 KB/dòng) dùng chung 1 template duy nhất trong `mq5_templates`.
    """
    if not html_str:
        return ""
    out = _RE_STYLE_OR_SCRIPT.sub("", str(html_str))

    def _replace_mq5_link(m):
        attrs, inner = m.group(1), m.group(2)
        dl_m = re.search(r'download=["\']([^"\']+\.mq5)["\']', attrs, re.IGNORECASE)
        href_m = re.search(r'href=["\']data:text/plain;base64,([A-Za-z0-9+/=\s]+)["\']', attrs, re.IGNORECASE)
        if not (dl_m and href_m):
            return m.group(0)
        fn = dl_m.group(1)
        b64_raw = re.sub(r"\s+", "", href_m.group(1))
        try:
            mq5_text = base64.b64decode(b64_raw).decode("utf-8", errors="replace")
            tpl_id, tpl_str, overrides = _extract_mq5_template_and_overrides(mq5_text)
            mq5_templates[tpl_id] = tpl_str
            ov_json = json.dumps(overrides, ensure_ascii=False, separators=(",", ":"))
            ov_b64 = base64.b64encode(ov_json.encode("utf-8")).decode("ascii")
        except Exception:
            return m.group(0)

        style_m = re.search(r'style=["\']([^"\']*)["\']', attrs, re.IGNORECASE)
        title_m = re.search(r'title=["\']([^"\']*)["\']', attrs, re.IGNORECASE)
        style_attr = f' style="{style_m.group(1)}"' if style_m else ""
        title_attr = f' title="{title_m.group(1)}"' if title_m else ""
        return (
            f'<a{style_attr}{title_attr} href="#" '
            f'data-mq5-tpl="{tpl_id}" data-mq5-fn="{fn}" data-mq5-ov="{ov_b64}" '
            f'onclick="return eaDownloadMq5FromTpl(this);">{inner}</a>'
        )

    return _RE_MQ5_LINK_TAG.sub(_replace_mq5_link, out).strip()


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
    max_entries_per_stage: int = 20,
) -> Optional[str]:
    """
    Ghi nối tiếp changelog HTML siêu nhẹ (Cách 2 + Cách 4) dùng chung cho mọi project trên Google Drive:
    - Cách 2 (JS MQ5 Template Dedup): 1000 nút `⬇️ .mq5` chỉ lưu 1 template chung (~20 KB), tải 1-click offline khớp 100% từng byte.
    - Cách 4 (Chống phình file): Strip `<style>`/`<script>` trùng lặp, ghi đè khi chạy lại `Same Inputs`,
      thu gọn các lần chạy cũ trong `<details>`, giữ tối đa `max_entries_per_stage` lần gần nhất trong file chính
      và tự động lưu trữ bản cũ vào `archive/`.
    """
    if drive_root.startswith("/content/drive/MyDrive") and not os.path.exists("/content/drive/MyDrive"):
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

    entries: List[Dict[str, Any]] = []
    mq5_templates: Dict[str, str] = {}
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                raw_state = json.load(f)
            if isinstance(raw_state, dict) and "entries" in raw_state:
                entries = list(raw_state.get("entries") or [])
                mq5_templates = dict(raw_state.get("mq5_templates") or {})
            elif isinstance(raw_state, list):
                # Tự động nâng cấp & nén lại toàn bộ lịch sử v1 cũ (vd 78.9 MB -> < 1 MB)!
                entries = raw_state
        except Exception:
            entries, mq5_templates = [], {}

    # Đảm bảo mọi entry cũ (nếu còn base64 .mq5 thô hoặc <style>/<script> lặp) đều được nén đồng bộ
    for old_e in entries:
        th = str(old_e.get("table_html") or "")
        if ("data:text/plain;base64," in th and ".mq5" in th.lower()) or ("<style" in th.lower()) or ("<script" in th.lower()):
            old_e["table_html"] = _compact_table_html_for_changelog(th, mq5_templates)

    norm_inputs = {str(k): str(v) for k, v in inputs_dict.items()}
    compact_new_html = _compact_table_html_for_changelog(str(result_table_html or ""), mq5_templates)
    new_entry = {
        "stage_num": int(stage_num),
        "ts_display": ts_display,
        "ts_sort": ts_sort,
        "title": stage_title,
        "inputs": norm_inputs,
        "metrics": summary_metrics or {},
        "table_html": compact_new_html,
    }

    # Cách 4B: Ghi đè nếu lần chạy gần nhất của cùng Stage có đúng Same Inputs & Same Title
    entries.sort(key=lambda x: (int(x["stage_num"]), -int(str(x["ts_sort"]).replace("_", ""))))
    replaced = False
    for idx_e, ex_e in enumerate(entries):
        if int(ex_e["stage_num"]) == int(stage_num):
            if ex_e.get("inputs") == norm_inputs and str(ex_e.get("title", "")) == str(stage_title):
                entries[idx_e] = new_entry
                replaced = True
            break
    if not replaced:
        entries.append(new_entry)

    entries.sort(key=lambda x: (int(x["stage_num"]), -int(str(x["ts_sort"]).replace("_", ""))))

    # Cách 4D: Giới hạn retention mỗi Stage (mặc định 20 lần gần nhất) + tự động đẩy bản cũ sang archive/
    by_stage: Dict[int, list] = {}
    for e in entries:
        by_stage.setdefault(int(e["stage_num"]), []).append(e)

    kept_entries: List[Dict[str, Any]] = []
    cap_per_stg = max(1, int(max_entries_per_stage))
    for stg in sorted(by_stage.keys()):
        stg_list = by_stage[stg]
        kept_entries.extend(stg_list[:cap_per_stg])
        overflow = stg_list[cap_per_stg:]
        if overflow:
            try:
                arch_dir = os.path.join(proj_dir, "archive")
                os.makedirs(arch_dir, exist_ok=True)
                arch_path = os.path.join(arch_dir, f"{proj_name}_archive_stage{stg}.json")
                prev_arch: List[Dict[str, Any]] = []
                if os.path.exists(arch_path):
                    with open(arch_path, "r", encoding="utf-8") as af:
                        prev_arch = json.load(af)
                seen_ts = {str(x.get("ts_sort")) for x in prev_arch}
                for ov_e in overflow:
                    if str(ov_e.get("ts_sort")) not in seen_ts:
                        prev_arch.append(ov_e)
                with open(arch_path, "w", encoding="utf-8") as af:
                    json.dump(prev_arch, af, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                pass
        by_stage[stg] = stg_list[:cap_per_stg]

    entries = kept_entries

    # Garbage-collect: chỉ giữ lại các mq5_templates đang thực sự được tham chiếu
    used_tpls = set()
    for e in entries:
        for tid in re.findall(r'data-mq5-tpl="([a-f0-9]+)"', str(e.get("table_html") or "")):
            used_tpls.add(tid)
    mq5_templates = {k: v for k, v in mq5_templates.items() if k in used_tpls}

    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(
            {"version": 2, "mq5_templates": mq5_templates, "entries": entries},
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    lib_set = set(lower_is_better or ["Max_DD", "Max_Loss_$", "DD"])

    blocks = []
    for stg in sorted(by_stage.keys()):
        stage_entries = by_stage[stg]
        blocks.append(
            f'<h2 style="color:#ffd740;border-bottom:1px solid #30363d;padding-bottom:6px;margin-top:24px;">Stage {stg} ({len(stage_entries)} runs)</h2>'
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
                        try:
                            cur_val = float(e["metrics"][mk])
                            old_val = float(prev_e["metrics"][mk])
                        except (ValueError, TypeError):
                            continue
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

            is_open = " open" if (idx == 0 and int(stg) == int(stage_num)) else ""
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

    tpl_json_safe = json.dumps(mq5_templates, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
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
{_MQ5_TPL_JS}
</head>
<body>
  <h1 style="color:#e6edf3;margin:0 0 4px 0;font-size:20px;">📓 {proj_name} — Colab Run Changelog (Compact v2)</h1>
  <div style="color:#8b949e;font-size:12px;margin-bottom:16px;">
    Cập nhật gần nhất: {ts_display} | Templates MQ5 dùng chung: {len(mq5_templates)} | Tối đa {cap_per_stg} runs/Stage (bản cũ tự lưu tại <code>archive/</code>) | Bấm ▲▼ để sắp xếp
  </div>
  {"".join(blocks)}
  <script id="ea-mq5-templates" type="application/json">{tpl_json_safe}</script>
</body>
</html>"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc)

    reg_logged = False
    reg_db_path = ""
    if int(stage_num) >= 2:
        try:
            from . import colab_io as _cio
            _m = summary_metrics or {}
            _reg_metrics = {
                "Net_Profit": float(_m.get("Net_Profit", _m.get("Net_USD", _m.get("Net", 0.0))) or 0.0),
                "Max_DD": float(_m.get("Max_DD", _m.get("DD", 0.0)) or 0.0),
                "RF": float(_m.get("RF", 0.0) or 0.0),
                "PF": float(_m.get("PF", 0.0) or 0.0),
                "Winrate": float(_m.get("Winrate", _m.get("WR_%", _m.get("WR", 0.0))) or 0.0),
                "Trades": int(round(float(_m.get("Trades", 0) or 0))),
                "Largest_Loss": float(_m.get("Largest_Loss", _m.get("Max_Loss_$", 0.0)) or 0.0),
            }
            _sym = str((inputs_dict or {}).get("SYMBOL") or (inputs_dict or {}).get("symbol") or "XAUUSD")
            _tf = str((inputs_dict or {}).get("TF") or (inputs_dict or {}).get("TARGET_TF") or (inputs_dict or {}).get("tf") or "M5")
            reg_db_path = _cio.get_registry_db()
            _cio.log_backtest_run(
                ea_name=proj_name,
                symbol=_sym,
                timeframe=_tf,
                mode=f"STAGE{int(stage_num)}",
                metrics=_reg_metrics,
                params_dict=dict(inputs_dict or {}),
                status="LIVE" if int(stage_num) == 6 else "TEST",
                tags=f"stage{int(stage_num)}_changelog",
                report_dir=proj_dir,
                db_path=reg_db_path,
            )
            reg_logged = True
        except Exception:
            reg_logged = False

    global _LAST_CHANGELOG_WRITE
    _r_html = str(result_table_html or "")
    _r_low = _r_html.lower()
    _has_set_link = ('.set"' in _r_low or ".set'" in _r_low) and ("base64," in _r_low)
    _has_mq5_link = ('.mq5"' in _r_low or ".mq5'" in _r_low) and ("base64," in _r_low)
    _LAST_CHANGELOG_WRITE = {
        "ts": datetime.datetime.now(datetime.timezone.utc).timestamp(),
        "path": os.path.abspath(html_path),
        "stage_num": int(stage_num),
        "proj_name": proj_name,
        "ea_tbl_count": _r_html.count("ea-ui-tbl"),
        "raw_table_count": _r_low.count("<table"),
        "matched_tbl_ids": [tid for tid in _RENDERED_TABLES_IN_CELL if tid in _r_html],
        "inputs_dict": dict(inputs_dict or {}),
        "registry_logged": reg_logged,
        "registry_db": reg_db_path,
        "has_set_link": _has_set_link,
        "has_mq5_link": _has_mq5_link,
    }

    if show_saved_msg:
        print(f"✅ Updated Changelog:\n  - {html_path}")
    return html_path


def handle_stage2_json_config(
    ns: dict,
    cfg_keys: Sequence[str],
    *,
    config_action: str = "RUN_FORM",
    config_name: str = "AUTO",
    config_dir: Optional[str] = None,
    name_builder: Optional[Callable[[dict, str], str]] = None,
) -> Dict[str, Any]:
    """
    Hàm chuẩn dùng chung cho mọi Stage 2: Quản lý Export/Import cấu hình JSON trên Google Drive
    (chống ghi đè bằng hậu tố _v2, tự đặt tên theo hash 6 ký tự, hỗ trợ Dropdown widget trên Colab).
    """
    import glob
    import hashlib

    proj = str(ns.get("PROJECT_NAME") or ns.get("EA_NAME") or "EA_Project")
    if not config_dir:
        if ns.get("PROJECT_DIR"):
            config_dir = os.path.join(str(ns["PROJECT_DIR"]), "configs")
        elif os.path.exists("/content/drive/MyDrive"):
            config_dir = f"/content/drive/MyDrive/EA_Reports/{proj}/configs"
        else:
            config_dir = f"/content/EA_Reports/{proj}/configs"
    os.makedirs(config_dir, exist_ok=True)
    ns["CONFIG_DIR"] = config_dir

    keys = list(cfg_keys)

    def _list_presets():
        return [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob.glob(os.path.join(config_dir, "*.json")))]

    def _default_name(cfg: dict, tf: str) -> str:
        raw = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
        h6 = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:6]
        rr = cfg.get("TP_RR", "")
        return f"{tf}_RR{rr}_{h6}" if rr != "" else f"{tf}_{h6}"

    def _apply_preset(name: str):
        path = os.path.join(config_dir, f"{name}.json")
        with open(path, "r", encoding="utf-8") as _f:
            data = json.load(_f)
        for k, v in data.items():
            if k in keys:
                ns[k] = v
        return data, path

    tf_tag = str(ns.get("TARGET_TF", "M5"))
    raw_name = str(config_name or "AUTO").strip().replace(" ", "_")
    saved_list = _list_presets()
    action = str(config_action or "RUN_FORM").strip().upper()
    active_cfg = {k: ns.get(k) for k in keys}
    used_path = None

    if action == "EXPORT_JSON":
        auto_fn = name_builder or _default_name
        final_name = auto_fn(active_cfg, tf_tag) if (not raw_name or raw_name.upper() == "AUTO") else raw_name
        cfg_path = os.path.join(config_dir, f"{final_name}.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as _f:
                old_data = json.load(_f)
            if old_data == active_cfg:
                print(f"ℹ️ [EXPORT SKIP] Cấu hình giống hệt file đã có → {cfg_path}")
            else:
                ver = 2
                while os.path.exists(os.path.join(config_dir, f"{final_name}_v{ver}.json")):
                    ver += 1
                final_name = f"{final_name}_v{ver}"
                cfg_path = os.path.join(config_dir, f"{final_name}.json")
                with open(cfg_path, "w", encoding="utf-8") as _f:
                    json.dump(active_cfg, _f, indent=2, ensure_ascii=False)
                print(f"📤 [EXPORT NEW] Đã tạo file mới (tránh ghi đè) → {cfg_path}")
        else:
            with open(cfg_path, "w", encoding="utf-8") as _f:
                json.dump(active_cfg, _f, indent=2, ensure_ascii=False)
            print(f"📤 [EXPORT OK] Đã lưu {len(active_cfg)} tham số → {cfg_path}")
        used_path = cfg_path
        saved_list = _list_presets()

    elif action == "IMPORT_JSON":
        if not saved_list:
            raise FileNotFoundError(f"Chưa có file JSON nào trong {config_dir}")
        if raw_name and raw_name.upper() != "AUTO" and raw_name in saved_list:
            active_cfg, used_path = _apply_preset(raw_name)
            print(f"📥 [IMPORT OK] Đã nạp {len(active_cfg)} tham số từ {used_path}")
        else:
            try:
                import ipywidgets as widgets
                from IPython.display import clear_output

                dd = widgets.Dropdown(options=saved_list, value=saved_list[-1], description="Chọn preset:", layout=widgets.Layout(width="460px"))
                btn = widgets.Button(description="📥 Nạp vào RAM", button_style="info")
                out = widgets.Output()

                def _on_load(_):
                    with out:
                        clear_output()
                        d, p = _apply_preset(dd.value)
                        print(f"✅ [IMPORT OK] Đã nạp {len(d)} tham số từ {p}")
                        print(json.dumps(d, indent=2, ensure_ascii=False))
                        print("👉 Đổi CONFIG_ACTION='RUN_FORM' hoặc gõ tên preset vào CONFIG_NAME rồi chạy lại cell.")

                btn.on_click(_on_load)
                print(f"📂 Chọn 1 trong {len(saved_list)} preset đã lưu trong {config_dir}:")
                display(widgets.VBox([widgets.HBox([dd, btn]), out]))
            except Exception:
                active_cfg, used_path = _apply_preset(saved_list[-1])
                print(f"📥 [IMPORT AUTO-LATEST] Đã nạp preset mới nhất: {used_path}")

    print(f"📁 Preset hiện có ({len(saved_list)}): {saved_list}")
    return {"config_dir": config_dir, "saved_presets": saved_list, "active_config": active_cfg, "path": used_path}

