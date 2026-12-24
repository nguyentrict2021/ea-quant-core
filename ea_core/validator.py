"""Universal pipeline validator for ea-quant-core projects.
Khi thêm Stage mới hoặc quy tắc kiểm tra mới, chỉ cần cập nhật PIPELINE_STAGES ở đây.
"""
from __future__ import annotations

import os
import sqlite3
from typing import Any, Callable, Dict, List, Optional
import pandas as pd

try:
    from IPython.display import HTML, display
except ImportError:
    def HTML(x): return x
    def display(x): print(x)


def _check_drive_write(ns: dict) -> bool:
    """Kiểm tra folder project tồn tại và có quyền ghi thực tế trên Drive."""
    pdir = ns.get("PROJECT_DIR")
    if not pdir or not os.path.isdir(pdir):
        return False
    probe = os.path.join(pdir, ".ea_validator_write_test")
    try:
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        if os.path.exists(probe):
            os.remove(probe)
        return True
    except OSError:
        return False


def _count_project_files(ns: dict) -> str:
    pdir = ns.get("PROJECT_DIR")
    if not pdir or not os.path.isdir(pdir):
        return "Chưa có PROJECT_DIR"
    counts = {}
    for sub, exts in [
        ("configs", (".json",)),
        ("reports", (".html", ".pdf")),
        ("sets", (".set",)),
        ("logs", (".txt", ".html", ".csv")),
    ]:
        d = os.path.join(pdir, sub)
        if os.path.isdir(d):
            n = sum(1 for fn in os.listdir(d) if fn.lower().endswith(exts))
            counts[sub] = n
        else:
            counts[sub] = 0
    return ", ".join(f"{k}:{v}" for k, v in counts.items())


def _check_registry_db(ns: dict) -> bool:
    """Kiểm tra SQLite EA_Quant_Registry.db có bảng backtest_runs và ghi được."""
    try:
        from .colab_io import get_registry_db
        db_path = ns.get("REGISTRY_DB") or get_registry_db()
    except Exception:
        db_path = ns.get("REGISTRY_DB") or "/content/drive/MyDrive/EA_Reports/EA_Quant_Registry.db"

    if not db_path or not os.path.exists(db_path):
        return False
    try:
        with sqlite3.connect(db_path) as con:
            tbl = con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='backtest_runs'"
            ).fetchone()
            if not tbl:
                return False
            ea = ns.get("EA_NAME") or ns.get("PROJECT_NAME")
            if ea:
                cnt = con.execute(
                    "SELECT COUNT(*) FROM backtest_runs WHERE ea_name = ?", (str(ea),)
                ).fetchone()[0]
                return cnt > 0
            return True
    except Exception:
        return False


def _registry_info(ns: dict) -> str:
    try:
        from .colab_io import get_registry_db
        db_path = ns.get("REGISTRY_DB") or get_registry_db()
    except Exception:
        db_path = ns.get("REGISTRY_DB") or "/content/drive/MyDrive/EA_Reports/EA_Quant_Registry.db"

    if not db_path or not os.path.exists(db_path):
        return f"Chưa thấy DB: {db_path}"
    try:
        ea = ns.get("EA_NAME") or ns.get("PROJECT_NAME")
        with sqlite3.connect(db_path) as con:
            total = con.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0]
            ea_cnt = con.execute(
                "SELECT COUNT(*) FROM backtest_runs WHERE ea_name = ?", (str(ea),)
            ).fetchone()[0] if ea else total
        return f"DB OK | Tổng: {total} runs | {ea}: {ea_cnt} runs"
    except Exception as exc:
        return f"Lỗi đọc DB: {exc}"


# ---------------------------------------------------------------------------
# NGUỒN SỰ THẬT DUY NHẤT (Single Source of Truth) CHO TOÀN BỘ PROJECT
# ---------------------------------------------------------------------------
PIPELINE_STAGES: List[Dict[str, Any]] = [
    {
        "stage": "Stage 1",
        "name": "Bootstrap & Tick Data",
        "required": True,
        "vars_any": [],
        "vars_all": ["times_ms", "bids", "asks", "PROJECT_DIR"],
        "hint": "Chạy init_stage1() để nạp tick & tạo thư mục project trên Drive.",
    },
    {
        "stage": "Stage 2",
        "name": "Strategy Simulation",
        "required": True,
        "vars_any": ["colab_trades_df"],
        "vars_all": [],
        "hint": "Chạy mô phỏng chiến lược để tạo colab_trades_df.",
    },
    {
        "stage": "Stage 3",
        "name": "A/B Lab & Filter Sweep",
        "required": True,
        "vars_any": ["ab_df", "ab_results_df", "lab_df", "summary"],
        "vars_all": [],
        "hint": "Chạy so sánh A/B hoặc tối ưu biến thể.",
    },
    {
        "stage": "Stage 4",
        "name": "MT5 Parity Audit",
        "required": False,
        "vars_any": ["mt5_parity_summary", "parity_df", "parity_report"],
        "vars_all": [],
        "hint": "Đối chiếu lệnh Colab với file HTML từ MT5 Strategy Tester.",
    },
    {
        "stage": "Stage 5",
        "name": "WFO & Monte Carlo",
        "required": True,
        "vars_any": ["mc_stats", "mc_summary", "wfo_df", "wfo_results"],
        "vars_all": [],
        "hint": "Chạy Walk-Forward Optimization và 5,000 vòng Monte Carlo.",
    },
    {
        "stage": "Stage 6",
        "name": "Release Report (HTML/PDF/.set)",
        "required": True,
        "vars_any": ["res_s6", "html_path", "pdf_path"],
        "vars_all": [],
        "hint": "Chạy ea_core.stage6.run_stage6_release() để xuất báo cáo chuẩn.",
    },
    {
        "stage": "Check Drive",
        "name": "Kiểm tra ghi file vào Drive",
        "required": True,
        "vars_any": [],
        "vars_all": ["PROJECT_DIR"],
        "check_fn": _check_drive_write,
        "info_fn": _count_project_files,
        "hint": "Kiểm tra lại Drive mount (ensure_drive_mounted) và quyền ghi vào PROJECT_DIR.",
    },
    {
        "stage": "Check Registry",
        "name": "Kiểm tra ghi vào Registry DB",
        "required": True,
        "vars_any": [],
        "vars_all": [],
        "check_fn": _check_registry_db,
        "info_fn": _registry_info,
        "hint": "Chạy Stage 6 hoặc log_backtest_run() để ghi kết quả EA hiện tại vào EA_Quant_Registry.db.",
    },
]


def _has_value(ns: dict, var_name: str) -> bool:
    if var_name not in ns or ns[var_name] is None:
        return False
    val = ns[var_name]
    if isinstance(val, (pd.DataFrame, pd.Series)):
        return len(val) > 0
    if isinstance(val, str):
        return len(val.strip()) > 0
    return True


def check_pipeline(
    ns: dict,
    stages: Optional[List[Dict[str, Any]]] = None,
    custom_stages: Optional[List[Dict[str, Any]]] = None,
    render_ui: bool = True,
) -> pd.DataFrame:
    """Kiểm tra toàn bộ notebook theo quy trình chuẩn PIPELINE_STAGES."""
    spec = list(stages if stages is not None else PIPELINE_STAGES)
    if custom_stages:
        spec.extend(custom_stages)

    rows = []
    pass_cnt = 0
    miss_req = 0

    for item in spec:
        v_all = item.get("vars_all") or []
        v_any = item.get("vars_any") or []
        check_fn: Optional[Callable[[dict], bool]] = item.get("check_fn")
        info_fn: Optional[Callable[[dict], str]] = item.get("info_fn")

        ok_all = all(_has_value(ns, k) for k in v_all)
        ok_any = True if not v_any else any(_has_value(ns, k) for k in v_any)
        ok_fn = True if not callable(check_fn) else bool(check_fn(ns))
        passed = ok_all and ok_any and ok_fn

        found_vars = [k for k in (v_all + v_any) if _has_value(ns, k)]
        detail_str = info_fn(ns) if callable(info_fn) else (", ".join(found_vars) if found_vars else "—")

        missing_vars = [k for k in v_all if not _has_value(ns, k)]
        if not ok_any and v_any:
            missing_vars.append(" hoặc ".join(v_any))
        if not ok_fn and not missing_vars:
            missing_vars.append("check_fn failed")

        is_req = bool(item.get("required", True))
        if passed:
            status = "✅ PASS"
            pass_cnt += 1
        elif is_req:
            status = "❌ MISSING"
            miss_req += 1
        else:
            status = "⚠️ OPTIONAL"

        rows.append({
            "Stage": item["stage"],
            "Tên bước": item["name"],
            "Bắt buộc": "Có" if is_req else "Tùy chọn",
            "Trạng thái": status,
            "Chi tiết": detail_str,
            "Gợi ý": "Đủ" if passed else (f"Thiếu: {', '.join(missing_vars)} — {item.get('hint', '')}"),
        })

    df = pd.DataFrame(rows)
    ea_name = ns.get("EA_NAME", ns.get("PROJECT_NAME", "Unknown_EA"))
    total = len(spec)
    verdict = (
        f"✅ ĐẠT CHUẨN ({pass_cnt}/{total} mục)"
        if miss_req == 0
        else f"❌ CHƯA ĐỦ ({pass_cnt}/{total} pass, thiếu {miss_req} mục bắt buộc)"
    )

    if render_ui:
        try:
            from . import ui
            ui.render_table(
                df,
                title=f"🔎 PIPELINE VALIDATOR — {ea_name}",
                subtitle=f"Kết luận: <b>{verdict}</b> | Chuẩn hiện hành: {total} mục (ea_core.validator)",
                left_cols=["Stage", "Tên bước", "Trạng thái", "Chi tiết", "Gợi ý"],
                center_cols=["Bắt buộc"],
                wrap_cols=["Chi tiết", "Gợi ý"],
            )
        except Exception:
            print(f"=== PIPELINE VALIDATOR [{ea_name}]: {verdict} ===")
            print(df.to_string(index=False))

    return df
