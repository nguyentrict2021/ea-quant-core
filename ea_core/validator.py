"""Universal pipeline validator for ea-quant-core projects.
Khi thêm Stage 7, Stage 8... chỉ cần cập nhật PIPELINE_STAGES ở đây.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional
import pandas as pd

try:
    from IPython.display import HTML, display
except ImportError:
    def HTML(x): return x
    def display(x): print(x)

# ---------------------------------------------------------------------------
# NGUỒN SỰ THẬT DUY NHẤT (Single Source of Truth) CHO TOÀN BỘ PROJECT
# Sau này thêm Stage 7 -> chỉ cần append 1 dict vào list này trên GitHub!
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
        "required": False,  # Đổi thành True nếu bắt buộc mọi EA đều phải có parity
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
    # --- VÍ DỤ KHI THÊM STAGE 7 TRONG TƯƠNG LAI (chỉ cần bỏ dấu #) ---
    # {
    #     "stage": "Stage 7",
    #     "name": "Live Shadow / Webhook Bridge",
    #     "required": False,
    #     "vars_any": ["webhook_ok", "shadow_status"],
    #     "vars_all": [],
    #     "hint": "Kiểm tra kết nối webhook Cloudflare Worker / MT5 live.",
    # },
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
    """Kiểm tra toàn bộ notebook theo quy trình chuẩn PIPELINE_STAGES.

    - ns: truyền `globals()` từ Colab.
    - custom_stages: dùng nếu 1 project cụ thể muốn kiểm tra thêm điều kiện riêng.
    """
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

        ok_all = all(_has_value(ns, k) for k in v_all)
        ok_any = True if not v_any else any(_has_value(ns, k) for k in v_any)
        ok_fn = True if not callable(check_fn) else bool(check_fn(ns))
        passed = ok_all and ok_any and ok_fn

        found_vars = [k for k in (v_all + v_any) if _has_value(ns, k)]
        missing_vars = [k for k in v_all if not _has_value(ns, k)]
        if not ok_any and v_any:
            missing_vars.append(" hoặc ".join(v_any))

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
            "Đã thấy": ", ".join(found_vars) if found_vars else "—",
            "Thiếu / Gợi ý": "Đủ" if passed else (f"Thiếu: {', '.join(missing_vars)} — {item.get('hint', '')}"),
        })

    df = pd.DataFrame(rows)
    ea_name = ns.get("EA_NAME", ns.get("PROJECT_NAME", "Unknown_EA"))
    total = len(spec)
    verdict = (
        f"✅ ĐẠT CHUẨN ({pass_cnt}/{total} stage)"
        if miss_req == 0
        else f"❌ CHƯA ĐỦ ({pass_cnt}/{total} pass, thiếu {miss_req} stage bắt buộc)"
    )

    if render_ui:
        try:
            from . import ui
            ui.render_table(
                df,
                title=f"🔎 PIPELINE VALIDATOR — {ea_name}",
                subtitle=f"Kết luận: <b>{verdict}</b> | Chuẩn hiện hành: {total} stage (ea_core.validator)",
                left_cols=["Stage", "Tên bước", "Trạng thái", "Đã thấy", "Thiếu / Gợi ý"],
                center_cols=["Bắt buộc"],
                wrap_cols=["Thiếu / Gợi ý"],
            )
        except Exception:
            print(f"=== PIPELINE VALIDATOR [{ea_name}]: {verdict} ===")
            print(df.to_string(index=False))

    return df
