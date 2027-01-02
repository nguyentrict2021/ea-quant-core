"""Universal pipeline validator, Changelog Guard & Experiment/Base Tracker for ea-quant-core.
Khi thêm Stage mới hoặc quy tắc kiểm tra mới, chỉ cần cập nhật PIPELINE_STAGES ở đây.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from IPython import get_ipython
    from IPython.display import HTML, display
except ImportError:
    def get_ipython(): return None
    def HTML(x): return x
    def display(x): print(x)

DEFAULT_MASTER_CSV_DRIVE = "/content/drive/MyDrive/EA_Reports/EA_Quant_Pipeline_Master.csv"
DEFAULT_MASTER_CSV_LOCAL = "/content/EA_Quant_Pipeline_Master.csv"
DEFAULT_EXPERIMENTS_CSV_DRIVE = "/content/drive/MyDrive/EA_Reports/EA_Quant_Experiments.csv"
DEFAULT_EXPERIMENTS_CSV_LOCAL = "/content/EA_Quant_Experiments.csv"

_CHANGELOG_GUARD_REGISTERED = False
_LAST_STAGE2_AUDIT: Optional[Dict[str, Any]] = None
_STAGE3_REGISTRY: Dict[str, Dict[str, Any]] = {}
_GLOBAL_CHAMPION_BY_KEY: Dict[str, Dict[str, Any]] = {}
_LAST_PROMOTED_CHAMPION: Optional[Dict[str, Any]] = None
_MIN_CHAMPION_TRADES = 30


def _calc_date_span_days(date_from: str, date_to: str) -> int:
    """Tính số ngày inclusive giữa date_from và date_to (trả 0 nếu thiếu hoặc lỗi định dạng)."""
    s0 = str(date_from or "").strip()
    s1 = str(date_to or "").strip()
    if not s0 or not s1:
        return 0
    try:
        t0 = pd.Timestamp(s0)
        t1 = pd.Timestamp(s1)
        if pd.isna(t0) or pd.isna(t1) or t1 < t0:
            return 0
        return int((t1 - t0).days) + 1
    except Exception:
        return 0


def _extract_dates_from_params(params: Optional[Dict[str, Any]]) -> Tuple[str, str, int]:
    """Trích (date_from, date_to, span_days) từ params dict hoặc fallback về khung ngày chuẩn Stage 1."""
    p = params or {}
    d0 = ""
    d1 = ""
    for k in ("DATE_FROM", "date_from", "START_DATE", "start_date", "FROM_DATE", "from_date"):
        v = str(p.get(k, "") or "").strip()
        if v and v.upper() != "AUTO":
            d0 = v
            break
    for k in ("DATE_TO", "date_to", "END_DATE", "end_date", "TO_DATE", "to_date"):
        v = str(p.get(k, "") or "").strip()
        if v and v.upper() != "AUTO":
            d1 = v
            break
    if not d0 or not d1:
        proj_d0, proj_d1 = get_project_date_range()
        d0 = d0 or proj_d0
        d1 = d1 or proj_d1
    return d0, d1, _calc_date_span_days(d0, d1)



def _get_master_csv_path(ns: Optional[dict] = None) -> str:
    if ns and ns.get("MASTER_CSV_PATH"):
        return str(ns["MASTER_CSV_PATH"])
    try:
        from .colab_io import is_drive_mounted
        if is_drive_mounted("/content/drive"):
            return DEFAULT_MASTER_CSV_DRIVE
    except Exception:
        pass
    return DEFAULT_MASTER_CSV_LOCAL if os.path.exists("/content") else "EA_Quant_Pipeline_Master.csv"


def get_experiments_csv_path(custom_path: Optional[str] = None) -> str:
    if custom_path:
        return str(custom_path)
    try:
        from .colab_io import is_drive_mounted
        if is_drive_mounted("/content/drive"):
            return DEFAULT_EXPERIMENTS_CSV_DRIVE
    except Exception:
        pass
    return DEFAULT_EXPERIMENTS_CSV_LOCAL if os.path.exists("/content") else "EA_Quant_Experiments.csv"


# ---------------------------------------------------------------------------
# 1. CHANGELOG & STAGE GUARD (IPython post_run_cell hook)
# ---------------------------------------------------------------------------
_ALLOW_NO_OVERLAYS = False
_ALLOW_HARDCODED_STAGE2 = False
_ALLOW_CUSTOM_INDICATORS = False
_ALLOW_CUSTOM_SIMULATORS = False
DEFAULT_DATE_FROM = "2024-01-01"
DEFAULT_DATE_TO = "2026-12-31"
_REQUIRE_DATE_RANGE = True
_PROJECT_DATE_FROM = DEFAULT_DATE_FROM
_PROJECT_DATE_TO = DEFAULT_DATE_TO

_INDICATOR_NAME_TOKENS = (
    "ema", "sma", "wma", "smma", "rma", "hma", "vwap",
    "atr", "adx", "rsi", "macd", "bband", "bollinger", "bb_mid", "bb_up", "bb_lo", "bb_std",
    "stoch", "cci", "wpr", "obv", "mfi", "psar", "ichimoku", "supertrend",
    "keltner", "donchian", "fractal", "momentum", "rci", "true_range", "pcr",
)


def list_github_indicators() -> List[str]:
    """Liệt kê toàn bộ hàm chỉ báo chuẩn (`calc_*`) hiện có trong `ea_core.indicators` trên GitHub."""
    try:
        from . import indicators as _ind
        return sorted(n for n in dir(_ind) if n.startswith("calc_") and callable(getattr(_ind, n, None)))
    except Exception:
        return []


_DATE_FROM_NAMES = ("START_DATE", "DATE_FROM", "FROM_DATE", "start_date", "date_from", "from_date")
_DATE_TO_NAMES   = ("END_DATE", "DATE_TO", "TO_DATE", "end_date", "date_to", "to_date")


def get_project_date_range(ns: Optional[dict] = None) -> Tuple[str, str]:
    """
    Trả về khoảng ngày mặc định của toàn project `(date_from, date_to)`.
    Ưu tiên: biến trong `ns` (nếu truyền) -> cấu hình Stage 1 (`_PROJECT_DATE_FROM`/`_PROJECT_DATE_TO`)
    -> mặc định hệ thống (`2024-01-01` -> `2026-12-31`).
    """
    d_from = _PROJECT_DATE_FROM or DEFAULT_DATE_FROM
    d_to = _PROJECT_DATE_TO or DEFAULT_DATE_TO
    if isinstance(ns, dict):
        for k in _DATE_FROM_NAMES:
            v = str(ns.get(k, "") or "").strip()
            if v and v.upper() != "AUTO":
                d_from = v
                break
        for k in _DATE_TO_NAMES:
            v = str(ns.get(k, "") or "").strip()
            if v and v.upper() != "AUTO":
                d_to = v
                break
    return d_from, d_to


_COND_ENUM_TOKENS = (
    "ABOVE", "BELOW", "CROSS_UP", "CROSS_DOWN",
    "ABOVE_EQ", "BELOW_EQ", "RISING", "FALLING", "TOUCH_UP", "TOUCH_DOWN",
)

STAGE1_DIR_CONTRACT_KEYS = (
    "PROJECT_DIR", "CONFIG_DIR", "CONFIGS_DIR",
    "LOG_DIR", "LOGS_DIR", "REPORT_DIR", "REPORTS_DIR", "SET_DIR", "SETS_DIR",
)

_VALIDATOR_FIX_DOCS: Dict[str, str] = {
    "HARDCODED_LEN_ASSERT": (
        "# Thay assert len(df) == 555 bằng đối chiếu động với base_cur:\n"
        "assert len(trades_s6) == int(base_cur['Trades'])"
    ),
    "WRONG_PROJECT_FALLBACK": (
        "# Dùng tên notebook hiện tại làm default:\n"
        "PROJECT_NOTEBOOK = globals().get('PROJECT_NOTEBOOK') or eui.get_colab_notebook_name()"
    ),
    "LOOKAHEAD_SEARCHSORT": (
        "# Lấy đúng nến đóng cửa (b-1) kể cả với tick trễ mili-giây:\n"
        "open_bar = np.searchsorted(bar_t, open_ms, side='right') - 1\n"
        "sig_bar  = np.maximum(0, open_bar - 1)  # tức side='right' - 2"
    ),
    "PANDAS_MS_UNIT_BUG": (
        "# Ép chuẩn datetime64[ns, UTC] trước khi chia 1_000_000:\n"
        "open_ms = (pd.to_datetime(df['Open_Time_UTC'], utc=True).astype('datetime64[ns, UTC]').astype('int64') // 1_000_000).to_numpy()"
    ),
    "ILLEGAL_ALLOW_": (
        "# Chỉ đặt ALLOW_NO_OVERLAYS / ALLOW_HARDCODED_STAGE2 trong Stage 1:\n"
        "val.enable_changelog_guard(strict=STRICT_GUARD, allow_no_overlays=False, allow_hardcoded_stage2=False)"
    ),
    "STAGE2_": (
        "# Chuẩn Stage 2 Modular (ea_core.signals + #@param dropdown):\n"
        "EMA_BUY_COND = 'ABOVE'  #@param ['OFF', 'ABOVE', 'BELOW', 'CROSS_UP', 'CROSS_DOWN', 'TOUCH_UP', 'TOUCH_DOWN']\n"
        "buy_ok = sig.eval_cond(b_close, ema_arr, sig.parse_cond(EMA_BUY_COND), low=b_low, high=b_high)"
    ),
    "UNDEFINED_STAGE1_DIR_VAR": (
        "# Chạy lại Stage 1 với init_stage1() để nạp đủ PROJECT_DIR/CONFIG_DIR/REPORTS_DIR/SETS_DIR:\n"
        "globals().update(colab_io.init_stage1(EA_NAME, symbol=SYMBOL, target_tf=TARGET_TF))"
    ),
    "OVERLAY_GUARD": (
        "# Khai báo CHART_OVERLAYS trong Stage 2 (hỗ trợ main: line/band/hline/zone & sub: bar/line/hline):\n"
        "CHART_OVERLAYS = [\n"
        "    {'name': 'VWAP',      'kind': 'line', 'panel': 'main', 'data': vwap_a,    'color': '#ffd740'},\n"
        "    {'name': 'EMA50',     'kind': 'line', 'panel': 'main', 'data': ema50_a,   'color': '#00e5ff'},\n"
        "    {'name': 'Volume',    'kind': 'bar',  'panel': 'sub',  'data': b_vol,     'color': '#58a6ff'},\n"
        "    {'name': 'Vol_SMA20', 'kind': 'line', 'panel': 'sub',  'data': vol_sma_a, 'color': '#ff9800', 'style': '--'},\n"
        "]"
    ),
    "CHANGELOG_GUARD": (
        "# BẮT BUỘC gom toàn bộ HTML trả về từ eui.render_table(...) (KHÔNG dùng df.to_html() thô) vào append_stage_changelog:\n"
        "h1 = eui.render_summary_table(kpi_df, title='1. KPI Summary')\n"
        "h2 = eui.render_trades_table(trades_df.head(10), title='2. First 10 Trades')\n"
        "eui.append_stage_changelog(\n"
        "    project_notebook=PROJECT_NOTEBOOK, stage_num=STAGE_NUM, stage_title=STAGE_TITLE,\n"
        "    inputs_dict=inputs_meta, result_table_html=h1 + h2, summary_metrics=summary_metrics,\n"
        ")"
    ),
    "STAGE_DATA_GUARD": (
        "# Dùng ensure_stage_ready ở đầu cell hoặc chạy lại Stage tiên quyết trước:\n"
        "val.ensure_stage_ready(globals(), stage_name='Stage 4C', run_first='Stage 1 → Stage 2 & 3',\n"
        "                       required_any=['trades_wide_df', 'colab_trades_df'])"
    ),
    "CROSS_TABLE_GUARD": (
        "# Nếu vừa đổi logic/khoảng ngày khiến Base cũ bị stale, bật FORCE_RESET_BASE = True 1 lần:\n"
        "base_state, promoted, _ = val.update_base_history(\n"
        "    project_notebook=PROJECT_NOTEBOOK, candidate_row=best_row, stage_label=STAGE_TITLE,\n"
        "    baseline_fallback=rows[0], force_reset=True, fingerprint=stage4_fp,\n"
        ")"
    ),
    "STAGE2_AUDIT_GUARD": (
        "# Kiểm tra lại điều kiện buy_rules/sell_rules và đảm bảo tín hiệu tính trên nến đóng (b-1):\n"
        "stage2_audit = val.audit_stage2_trades(\n"
        "    colab_trades_df, b_ms, b_open, b_high, b_low, b_close,\n"
        "    buy_rules=buy_rules_map, sell_rules=sell_rules_map, chart_overlays=CHART_OVERLAYS,\n"
        ")"
    ),
    "MISSING_STAGE2_LOGIC_AUDIT": (
        "# BẮT BUỘC gọi val.audit_stage2_trades(...) trong Stage 2 để kiểm chứng 100% lệnh + hiển thị cột Audit & 🔍 Xem Chart:\n"
        "stage2_audit = val.audit_stage2_trades(\n"
        "    colab_trades_df, b_ms, b_open, b_high, b_low, b_close,\n"
        "    buy_rules=buy_rules_map, sell_rules=sell_rules_map,\n"
        "    chart_overlays=CHART_OVERLAYS, max_sample_charts=6, strict=True,\n"
        ")\n"
        "# Và nối stage2_audit['html'] vào result_table_html khi gọi eui.append_stage_changelog(...)"
    ),
    "HARDCODED_BASE_REF": (
        "# KHÔNG gán cứng chuỗi base_ref (vd 'B3_REF') trong Stage 3+ — hãy đọc động từ base_history hoặc biến Base của Stage trước:\n"
        "base_ref = (base_state['current']['Plan'] if isinstance(globals().get('base_state'), dict) else globals().get('CURRENT_BASE_PLAN', 'BASE'))\n"
        "# Dùng biến động trong cả log_experiment và append_stage_changelog:\n"
        "val.log_experiment(..., is_base=(exp_id == base_ref))\n"
        "ui.append_stage_changelog(..., inputs_dict={'num_variants': len(grid), 'base_ref': base_ref})"
    ),
    "MT5_PARITY_GUARD": (
        "# Cách gọi chuẩn Stage 4 — Đối chiếu Colab ↔ MT5 (3 tầng + Tự nhận diện Setting từ MT5 HTML + Chặn lệch Inp*):\n"
        "DATE_FROM = '2024-01-01'  #@param {type:'string'}\n"
        "DATE_TO   = '2026-12-31'  #@param {type:'string'}\n"
        "# (Tùy chọn) Tự nhận diện Variant trong Stage 3..3G từ file MT5 HTML trước khi chạy Colab:\n"
        "# meta = tp.parse_mt5_html_meta(mt5_bytes)\n"
        "# det  = val.match_mt5_inputs_to_stage3(meta['inputs'], ea_name=PROJECT_NAME)\n"
        "parity_res = val.audit_mt5_parity(\n"
        "    colab_trades_df,\n"
        "    mt5_source='/content/drive/MyDrive/.../ReportTester.html',  # hoặc bytes / DataFrame MT5 Deals/Trades\n"
        "    colab_params=colab_p_dict, colab_variant=variant_name, ea_name=PROJECT_NAME,\n"
        "    date_from=DATE_FROM, date_to=DATE_TO, auto_clip_to_mt5_range=True,\n"
        "    tolerance_sec=5.0, spread_est=0.25, bar_sec=300.0, auto_tz_offset=True,\n"
        "    strict_inputs=True, strict_champion=False, min_match_rate=95.0, strict=False,\n"
        ")\n"
        "# Ghi vào Changelog HTML & truyền thẳng sang Stage 6:\n"
        "# eui.append_stage_changelog(..., result_table_html=parity_res['html'])\n"
        "# s6.run_stage6_release(..., parity_html=parity_res['html'])"
    ),
    "MISSING_STAGE_DATE_RANGE": (
        "# BẮT BUỘC mọi Stage khai báo hoặc kế thừa từ ngày → đến ngày (mặc định 2024-01-01 → 2026-12-31):\n"
        "# Cách 1 — Khai báo form #@param trên Stage hiện tại:\n"
        "DATE_FROM = '2024-01-01'  #@param {type:'string'}\n"
        "DATE_TO   = '2026-12-31'  #@param {type:'string'}\n"
        "# Cách 2 — Kế thừa tự động từ Stage 1 (nếu Stage 1 không chọn sẽ lấy mặc định 2024-01-01 → 2026-12-31):\n"
        "DATE_FROM, DATE_TO = val.get_project_date_range(globals())\n"
        "# Muốn tắt bắt buộc cho toàn project (CHỈ được cấu hình trong Stage 1):\n"
        "# val.enable_changelog_guard(strict=STRICT_GUARD, require_date_range=False)"
    ),
    "TRADES_OUT_OF_DATE_RANGE": (
        "# PHẢI lọc tín hiệu `bar_sig` theo [DATE_FROM, DATE_TO] (vẫn giữ nguyên nến trước DATE_FROM để warm-up EMA/ADX/BB):\n"
        "ts_d0_ms = int(pd.Timestamp(DATE_FROM, tz='UTC').value // 1_000_000)\n"
        "ts_d1_ms = int((pd.Timestamp(DATE_TO, tz='UTC') + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)).value // 1_000_000)\n"
        "bar_sig[(bar_t < ts_d0_ms) | (bar_t > ts_d1_ms)] = 0\n"
        "# Sau đó mới truyền `bar_sig` vào `simulate_bar_signals(...)`!"
    ),
    "GITHUB_INDICATOR_": (
        "# BẮT BUỘC dùng chỉ báo chuẩn từ GitHub `ea_core.indicators` — KHÔNG tự viết hàm / rolling / ewm tính chỉ báo trên Colab!\n"
        "import ea_core.indicators as ind\n"
        "bb_mid, bb_up, bb_lo = ind.calc_bbands(bar_c, period=bb_period, mult=bb_std)\n"
        "adx, pdi, mdi        = ind.calc_adx(bar_h, bar_l, bar_c, period=adx_period)\n"
        "atr                  = ind.calc_sma_atr(bar_h, bar_l, bar_c, atr_period)  # MT5 iATR\n"
        "ema200               = ind.calc_ema(bar_c, 200)\n"
        "vwap                 = ind.calc_daily_vwap(bar_t, bar_h, bar_l, bar_c, bar_v)\n"
        "# Xem toàn bộ hàm hiện có trên GitHub: print(val.list_github_indicators())\n"
        "# Nếu chỉ báo bạn cần CHƯA CÓ trong ea_core.indicators -> DỪNG LẠI để bổ sung lên GitHub `ea-quant-core` trước!"
    ),
    "MQ5_AUDIT_GUARD": (
        "# Quy chuẩn MQL5 (Hard Cap $20 trên Broker + Virtual SL chỉ đóng khi kết thúc nến OnNewBar):\n"
        "#include <EAQuant/RiskGuard.mqh>\n"
        "double hardSL = EAQ_CalcHardCapSL(_Symbol, isBuy, entryPrice, lot, InpMaxSLUSD);\n"
        "trade.Buy(lot, _Symbol, ask, hardSL, tpPrice);  // Gửi hardSL ($20), KHÔNG gửi virtSL lên Broker!\n"
        "// Trong OnTick() khi phát hiện nến mới (isNewBar == true):\n"
        "EAQ_CheckBarCloseVirtSL(trade, _Symbol, _Period, InpMagic, g_virtSL, InpSessStartMin, InpSessEndMin);\n"
        "// Quét tĩnh file .mq5 trước khi chạy MT5 Strategy Tester:\n"
        "mq5_res = val.audit_mq5_source('/path/to/MyEA.mq5', sl_on_bar_close=True, hard_sl_cap_usd=20.0, strict=True)"
    ),
    "REGISTRY_DB_GUARD": (
        "# Từ Stage 2 trở đi, mỗi lần chạy PHẢI có bản ghi của EA hiện tại trong EA_Quant_Registry.db:\n"
        "# Cách 1 (Tự động): gọi eui.append_stage_changelog(..., stage_num=2, summary_metrics={...}) -> tự ghi vào Registry DB!\n"
        "# Cách 2 (Trực tiếp): gọi ea_core.colab_io.log_backtest_run(ea_name=PROJECT_NAME, symbol=SYMBOL, timeframe=TARGET_TF, ...)\n"
        "# Lưu ý: đảm bảo EA_NAME / PROJECT_NAME nhất quán giữa Stage 1 và các Stage sau."
    ),
    "STAGE3_CHAMPION_NOT_SYNCED": (
        "# Khi vòng Stage 3 vừa tìm ra Global Champion mới (RF cao hơn trên cùng/dài khoảng ngày & Net>0, Trades>=30):\n"
        "# BẮT BUỘC chạy lại 1 lần `record_trades=True` cho đúng Champion đó để đồng bộ `colab_trades_df` & `BASE_PARAMS`!\n"
        "champ = val.get_stage3_champion(ea_name=PROJECT_NAME, tf=TARGET_TF)\n"
        "# Chạy lại simulate_bar_signals(..., record_trades=True) với champ['params'] và gán:\n"
        "colab_trades_df = champ_trades_df\n"
        "BASE_PARAMS = dict(champ['params'])"
    ),
    "STAGE6_STALE_TRADES_VS_CHAMPION": (
        "# Stage 6 phát hiện `colab_trades_df` trong RAM KHÔNG khớp với Global Champion tốt nhất đã lưu ở Stage 3!\n"
        "champ = val.get_stage3_champion(ea_name=PROJECT_NAME, tf=TARGET_TF)\n"
        "print('Champion cần xuất:', champ['exp_id'], '| RF:', champ['rf'], '| Trades:', champ['trades'], '| Params:', champ['params'])\n"
        "# Hãy chạy lại mô phỏng với `record_trades=True` bằng `champ['params']` và cập nhật `colab_trades_df` trước khi chạy Stage 6!"
    ),
    "MISSING_SET_AND_MQ5_LINKS": (
        "# Mọi cell Stage 2 & Stage 3 (3, 3B, 3C, 3E...) BẮT BUỘC có cột tải `.set` và `.mq5` cho từng dòng biến thể!\n"
        "# Chỉ cần thêm cột `Set_File` bằng `eui.make_set_link(...)`, `eui.render_table(df)` sẽ TỰ ĐỘNG chèn cột `MQ5_File` (⬇️ .mq5) ngay bên cạnh:\n"
        "row['Set_File'] = eui.make_set_link(f'{PROJECT_NAME}_{TARGET_TF}_{variant}.set', set_txt)\n"
        "tbl_html = eui.render_table(df, title='Stage 3 ...')  # tự sinh thêm cột MQ5_File đã qua Validator!"
    ),
    "GITHUB_SIM_CUSTOM_DEF": (
        "# BẮT BUỘC dùng engine khớp lệnh chuẩn từ GitHub `ea_core.exec_numba` — KHÔNG tự viết `@njit def sim_*` cục bộ trên Colab!\n"
        "import ea_core.exec_numba as exn\n"
        "res = exn.simulate_bar_signals(times_ms, bids, asks, bar_t, bar_c, b_first, bar_sig, bar_sl_raw, ...)\n"
        "# Nếu cần cơ chế khớp lệnh mới (như Pending Stop Re-Entry) chưa có trong `ea_core.exec_numba`:\n"
        "# Hãy DỪNG LẠI để bổ sung đồng bộ vào GitHub `ea-quant-core` (`exec_numba.py` + `mq5_gen.py`) trước!"
    ),
    "CELL_TRADES_SESSION_VIOLATION": (
        "# Mọi lệnh sinh ra trong BẤT KỲ cell nào đều PHẢI tuân thủ Session Lock 01:05–23:55 Mon–Fri (không mở lệnh cuối tuần/rollover)!\n"
        "# Dùng engine chuẩn `ea_core.exec_numba.simulate_bar_signals(..., session_start_min=65, session_end_min=1435, fri_close_min=1320)`\n"
        "# để đảm bảo 0% lệnh mở ngoài phiên và khớp 1:1 với `RiskGuard.mqh` trên MT5."
    ),
    "STAGE1_PIP_MISSING_NO_DEPS": (
        "# Khi cài `ea-quant-core` trên Colab, LUÔN thêm `--no-deps` và dùng `sys.executable -m pip` (hoặc `%pip`) để không ghi đè `numpy`/`numba`/`scipy`:\n"
        "import sys, subprocess, importlib\n"
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', '--no-cache-dir',\n"
        "                       'git+https://github.com/nguyentrict2021/ea-quant-core.git'])\n"
        "importlib.invalidate_caches()"
    ),
    "SUSPICIOUS_RF_ANOMALY": (
        "# Cảnh báo bất thường định lượng (RF > 25 hoặc PF > 5 với >= 100 lệnh) — RẤT DỄ DO LOOK-AHEAD BIAS HOẶC ZERO-COST!\n"
        "# Kiểm tra ngay 3 điểm trước khi mang sang MT5:\n"
        "# 1. Tín hiệu vào lệnh có đọc đúng nến đã đóng `b - 1` (MT5 shift=1) hay đang nhìn trước nến `b`?\n"
        "# 2. Đã bật phí thực tế (`commission_usd=0.07`, `stop_level_usd=0.20`, `swap_long_per_lot`) chưa?\n"
        "# 3. Chạy Stage 4 đối chiếu 1:1 với MT5 Strategy Tester (Every tick based on real ticks) để xác nhận!"
    ),
}

_BASE_REF_KEY_NAMES = (
    "base_ref", "base_plan", "champion_plan", "champion", "base_id", "current_base",
)


def _validator_doc_html(doc_text: str) -> str:
    safe = doc_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f"<div style='margin-top:8px;padding:8px 10px;background:#0d1117;"
        f"border-left:3px solid #58a6ff;border-radius:4px;'>"
        f"<div style='color:#58a6ff;font-weight:700;font-size:11.5px;margin-bottom:4px;'>"
        f"📖 HƯỚNG DẪN SỬA NHANH / QUY CÁCH GỌI ĐÚNG (DOC):</div>"
        f"<pre style='margin:0;color:#e6edf3;font-size:11.5px;white-space:pre-wrap;'>{safe}</pre>"
        f"</div>"
    )


def _pick_static_fix_docs(issues: List[str]) -> str:
    snippets: List[str] = []
    seen = set()
    for it in issues:
        for prefix, doc in _VALIDATOR_FIX_DOCS.items():
            if prefix in it and prefix not in seen:
                seen.add(prefix)
                snippets.append(doc)
    return "\n\n".join(snippets) if snippets else _VALIDATOR_FIX_DOCS["STAGE2_"]


def _extract_cell_stage_info(raw_cell: str, stage_re: Any = None) -> Tuple[Optional[int], str, str]:
    """
    Trích xuất tự động từ dòng `#@title` của block code đang chạy:
      - `stg_num`: số nguyên Stage (vd 3) để chạy đúng các quy tắc logic
      - `stg_label`: nhãn Stage đầy đủ theo title (vd 'Stage 3B', 'Stage 4C', 'Stage 2 & 3')
      - `cell_title`: tiêu đề sạch sau `#@title` (bỏ `{ display-mode: ... }`)
    """
    if not raw_cell:
        return None, "", ""
    rx = stage_re or re.compile(r"^\s*#\s*@title\b.*?\bStage\s+(\d+)", re.IGNORECASE | re.MULTILINE)
    m_stg = rx.search(raw_cell)
    if not m_stg:
        return None, "", ""
    stg_num = int(m_stg.group(1)) if m_stg.lastindex else None

    # Lấy nguyên dòng chứa #@title để trích nhãn Stage chính xác (vd Stage 3B, Stage 4C, Stage 2 & 3)
    line_start = raw_cell.rfind("\n", 0, m_stg.start()) + 1
    line_end = raw_cell.find("\n", m_stg.end())
    title_line = raw_cell[line_start:(line_end if line_end != -1 else len(raw_cell))]
    cell_title = re.sub(r"^\s*#\s*@title\s*", "", title_line, flags=re.IGNORECASE)
    cell_title = re.sub(r"\{\s*display-mode\s*:[^}]*\}\s*$", "", cell_title, flags=re.IGNORECASE).strip()

    m_lbl = re.search(r"\b(Stage\s+\d+(?:\s*&\s*\d+|[A-Za-z][A-Za-z0-9_.-]*)?)", cell_title, re.IGNORECASE)
    stg_label = m_lbl.group(1).strip() if m_lbl else (f"Stage {stg_num}" if stg_num is not None else "Stage")
    return stg_num, stg_label, cell_title


def scan_cell_antipatterns(
    raw_cell: str,
    project_notebook: Optional[str] = None,
    stage_num: Optional[int] = None,
    known_ns: Optional[dict] = None,
    stage_label: Optional[str] = None,
) -> List[str]:
    """
    Quét tĩnh AST trước khi chạy cell trên Colab để chặn các lỗi AI hay sinh ra:
      1. Hardcode số lượng lệnh trong assert: `assert len(df) == 555`
      2. Hardcode tên notebook sai với `PROJECT_NOTEBOOK` đang mở
      3. Nguy cơ Look-Ahead: `searchsorted(..., side="right") - 1` trên dữ liệu Open_Time
      4. Lỗi đơn vị thời gian Pandas 2.x/3.x: `.astype("int64") // 1_000_000` thiếu `datetime64[ns`
      5. Cấm tự ý bật `ALLOW_NO_OVERLAYS` hoặc `ALLOW_HARDCODED_STAGE2` ở ngoài Stage 1
      6. Stage 2 Modular Condition Guard: bắt buộc dùng `ea_core.signals` (`eval_cond` + `parse_cond`)
         và khai báo điều kiện qua dropdown `#@param` (không gán cứng điều kiện trong code).
      7. Kiểm tra biến thư mục Stage 1 (`REPORTS_DIR`/`SETS_DIR`...) chưa tồn tại trong `globals()`.
    """
    import ast

    issues: List[str] = []
    if not raw_cell or "# skip static_guard" in raw_cell:
        return issues

    # 0. Kiểm tra lệnh pip install ea-quant-core thiếu --no-deps (dễ ghi đè numpy gây vỡ numba/scipy & ép Colab restart)
    for _ln_idx, _ln in enumerate(raw_cell.splitlines(), start=1):
        _s = _ln.strip()
        if not _s or _s.startswith("#"):
            continue
        if ("pip" in _s and "install" in _s and "ea-quant-core" in _s and "--no-deps" not in _s):
            issues.append(
                f"[STAGE1_PIP_MISSING_NO_DEPS] Dòng {_ln_idx}: Cài `ea-quant-core` thiếu cờ `--no-deps` "
                f"(có thể ghi đè `numpy` gây xung đột `numba`/`scipy` và ép Colab reset session!). "
                f"Hãy thêm `--no-deps` và dùng `sys.executable -m pip` (hoặc `%pip`)."
            )

    # Làm sạch dòng IPython magic/shell (%... / !...) giữ nguyên thụt lề & số dòng để ast.parse không bị SyntaxError
    _ast_src = "\n".join(
        ((ln[:len(ln) - len(ln.lstrip())] + "pass") if ln.lstrip().startswith(("%", "!")) else ln)
        for ln in raw_cell.splitlines()
    )

    tree = None
    # 1 & 5. AST checks: hardcoded len assert + illegal Stage-1-only flag overrides
    try:
        tree = ast.parse(_ast_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                left = node.test.left
                if (
                    len(node.test.ops) == 1
                    and isinstance(node.test.ops[0], ast.Eq)
                    and len(node.test.comparators) == 1
                ):
                    comp = node.test.comparators[0]
                    is_len_left = isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == "len"
                    is_const_int = isinstance(comp, ast.Constant) and isinstance(comp.value, int) and not isinstance(comp.value, bool) and comp.value > 1
                    if is_len_left and is_const_int:
                        issues.append(
                            f"[HARDCODED_LEN_ASSERT] Dòng {node.lineno}: Phát hiện `assert len(...) == {comp.value}` "
                            f"(gán số tĩnh!). Hãy so sánh động với `base_cur['Trades']` hoặc bỏ hardcode."
                        )
            elif stage_num is not None and stage_num != 1 and isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in (
                        "ALLOW_NO_OVERLAYS", "ALLOW_HARDCODED_STAGE2",
                        "REQUIRE_DATE_RANGE", "ALLOW_NO_DATE_RANGE",
                        "ALLOW_CUSTOM_INDICATORS",
                    ):
                        issues.append(
                            f"[ILLEGAL_{tgt.id}_OVERRIDE] Dòng {node.lineno}: "
                            f"`{tgt.id}` chỉ được phép cấu hình trong Stage 1!"
                        )
    except SyntaxError:
        pass

    # 2. Wrong notebook fallback check
    if project_notebook:
        cur_nb = os.path.basename(str(project_notebook))
        for m in re.finditer(r'default\s*=\s*["\']([^"\']+\.ipynb)["\']', raw_cell):
            fb_nb = os.path.basename(m.group(1))
            if fb_nb != cur_nb and fb_nb != "EA_Project.ipynb":
                issues.append(
                    f"[WRONG_PROJECT_FALLBACK] Phát hiện `default=\"{fb_nb}\"` khác với notebook đang mở `{cur_nb}`."
                )

    # 3. Look-ahead searchsorted(side="right") - 1 on open_ms / Open_Time_UTC
    if "# allow_right_searchsorted" not in raw_cell:
        if ("open_ms" in raw_cell or "Open_Time_UTC" in raw_cell) and re.search(
            r'searchsorted\s*\([^)]*side\s*=\s*["\']right["\']\s*\)\s*-\s*1', raw_cell
        ):
            issues.append(
                "[LOOKAHEAD_SEARCHSORT] Phát hiện `searchsorted(..., side='right') - 1` trên Open_Time — "
                "có thể gây Look-Ahead 1 nến (lấy nến đang chạy b thay vì nến đóng b-1). Dùng `searchsorted(..., side='right') - 2` (`open_bar - 1`)."
            )

    # 4. Pandas 2.x/3.x int64 ms conversion without datetime64[ns
    for ln_no, line in enumerate(raw_cell.splitlines(), start=1):
        if '.astype("int64") // 1_000_000' in line or ".astype('int64') // 1_000_000" in line:
            if "datetime64[ns" not in line:
                issues.append(
                    f"[PANDAS_MS_UNIT_BUG] Dòng {ln_no}: `.astype('int64') // 1_000_000` thiếu `.astype('datetime64[ns, UTC]')` "
                    f"(dễ sai đơn vị 10^6 lần trên Pandas 2.x/3.x)."
                )

    # 6. Stage 2 Modular Condition Guard (cấm gán cứng điều kiện trong Stage 2)
    if stage_num == 2 and (not _ALLOW_HARDCODED_STAGE2):
        has_sim_or_sig = ("simulate_bar_signals" in raw_cell) or ("bar_sig" in raw_cell)
        if has_sim_or_sig:
            uses_modular_sig = ("eval_cond" in raw_cell) and ("parse_cond" in raw_cell)
            if not uses_modular_sig:
                issues.append(
                    "[STAGE2_NOT_MODULAR] Stage 2 đang gán cứng điều kiện vào lệnh mà không dùng `ea_core.signals` "
                    "(`eval_cond` + `parse_cond`). Hãy chuyển các điều kiện sang Enum input `#@param` "
                    "(hoặc nếu chiến lược quá đặc thù thì bật `ALLOW_HARDCODED_STAGE2 = True` trong Stage 1)."
                )

            has_cond_dropdown = False
            for line in raw_cell.splitlines():
                if "#@param" in line and "[" in line:
                    if any(f'"{tok}"' in line or f"'{tok}'" in line for tok in _COND_ENUM_TOKENS):
                        has_cond_dropdown = True
                        break
            if not has_cond_dropdown:
                issues.append(
                    "[STAGE2_MISSING_COND_PARAMS] Stage 2 thiếu dropdown `#@param` tùy chọn điều kiện "
                    "(ví dụ `EMA_BUY_COND = \"ABOVE\" #@param [\"OFF\", \"ABOVE\", \"BELOW\", \"CROSS_UP\", \"CROSS_DOWN\", ...]`)."
                )

            if tree is not None:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        fn_name = (
                            node.func.id if isinstance(node.func, ast.Name)
                            else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                        )
                        if fn_name == "parse_cond" and node.args:
                            arg0 = node.args[0]
                            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                                if arg0.value.strip().upper() != "OFF":
                                    issues.append(
                                        f"[STAGE2_HARDCODED_COND_STR] Dòng {node.lineno}: Không được gán cứng "
                                        f"`parse_cond(\"{arg0.value}\")` — hãy truyền biến `#@param` (vd `parse_cond(EMA_BUY_COND)`)."
                                    )

    # 6B. Stage 2 Logic Audit & Visual QA Guard (bắt buộc gọi audit_stage2_trades có cột Audit + Xem Chart)
    if stage_num == 2 and "# skip stage2_audit" not in raw_cell:
        has_sim_or_sig = ("simulate_bar_signals" in raw_cell) or ("bar_sig" in raw_cell)
        if has_sim_or_sig and ("audit_stage2_trades" not in raw_cell):
            issues.append(
                "[MISSING_STAGE2_LOGIC_AUDIT] Stage 2 bắt buộc phải gọi `val.audit_stage2_trades(...)` "
                "để kiểm chứng 100% lệnh khớp logic chiến lược gốc và hiển thị bảng Audit + cột `🔍 Xem Chart`!"
            )

    # 7. Undefined Stage 1 directory variable check (tránh NameError kiểu REPORTS_DIR / SETS_DIR)
    if tree is not None and isinstance(known_ns, dict) and stage_num is not None and stage_num != 1:
        assigned_in_cell = set()
        loaded_dirs = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    assigned_in_cell.add(node.id)
                elif isinstance(node.ctx, ast.Load) and node.id in STAGE1_DIR_CONTRACT_KEYS:
                    loaded_dirs.append((node.lineno, node.id))
        seen_err = set()
        for ln_no, var_id in loaded_dirs:
            if var_id not in known_ns and var_id not in assigned_in_cell and var_id not in seen_err:
                seen_err.add(var_id)
                avail = [k for k in STAGE1_DIR_CONTRACT_KEYS if k in known_ns]
                issues.append(
                    f"[UNDEFINED_STAGE1_DIR_VAR] Dòng {ln_no}: Biến `{var_id}` chưa có trong bộ nhớ Stage 1 "
                    f"(hiện có: {avail or 'trống — hãy chạy lại Stage 1 với init_stage1()'})."
                )

    # 8. Hardcoded Base reference check in Stage 3+ (inputs_dict={'base_ref': 'B3_REF'}, is_base=(exp_id == 'B3_REF'))
    if tree is not None and stage_num is not None and stage_num >= 3 and "# skip base_ref_guard" not in raw_cell:
        _ignore_vals = {"", "AUTO", "NONE", "N/A"}

        def _check_dict_for_hardcoded_base(dict_node: ast.Dict, ctx_label: str) -> None:
            for k_node, v_node in zip(dict_node.keys, dict_node.values):
                if (
                    isinstance(k_node, ast.Constant)
                    and isinstance(k_node.value, str)
                    and k_node.value.strip().lower() in _BASE_REF_KEY_NAMES
                    and isinstance(v_node, ast.Constant)
                    and isinstance(v_node.value, str)
                    and v_node.value.strip().upper() not in _ignore_vals
                ):
                    issues.append(
                        f"[HARDCODED_BASE_REF] Dòng {v_node.lineno}: Đang gán cứng `{k_node.value!r}: {v_node.value!r}` "
                        f"trong `{ctx_label}`! Hãy đọc động từ `base_state['current']['Plan']` hoặc biến Base của Stage trước."
                    )

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in ("inputs_dict", "inputs_meta"):
                        _check_dict_for_hardcoded_base(node.value, tgt.id)
            elif isinstance(node, ast.Call):
                fn_name = (
                    node.func.id if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                )
                if fn_name == "append_stage_changelog":
                    for kw in node.keywords:
                        if kw.arg == "inputs_dict" and isinstance(kw.value, ast.Dict):
                            _check_dict_for_hardcoded_base(kw.value, "append_stage_changelog(inputs_dict=...)")
                elif fn_name == "log_experiment":
                    for kw in node.keywords:
                        if kw.arg == "is_base" and isinstance(kw.value, ast.Compare):
                            for comp in kw.value.comparators:
                                if (
                                    isinstance(comp, ast.Constant)
                                    and isinstance(comp.value, str)
                                    and comp.value.strip().upper() not in _ignore_vals
                                ):
                                    issues.append(
                                        f"[HARDCODED_BASE_REF] Dòng {comp.lineno}: Đang gán cứng `is_base=(... == {comp.value!r})` "
                                        f"trong `log_experiment(...)`! Hãy so sánh với biến `base_ref` đọc động từ Stage trước / `base_history.json`."
                                    )

    # 9. Mandatory Date Range Guard (tất cả Stage phải có từ ngày -> đến ngày; mặc định 2024-01-01 -> 2026-12-31; chỉ tắt được ở Stage 1)
    if _REQUIRE_DATE_RANGE and stage_num is not None and "# skip date_range_guard" not in raw_cell:
        has_helper = "get_project_date_range" in raw_cell
        has_from = bool(re.search(r"\b(" + "|".join(_DATE_FROM_NAMES) + r")\b", raw_cell))
        has_to   = bool(re.search(r"\b(" + "|".join(_DATE_TO_NAMES) + r")\b", raw_cell))
        if not (has_helper or (has_from and has_to)):
            stg_lbl = stage_label or _extract_cell_stage_info(raw_cell)[1] or f"Stage {stage_num}"
            issues.append(
                f"[MISSING_STAGE_DATE_RANGE] {stg_lbl} thiếu khoảng ngày (Từ ngày → Đến ngày)! "
                f"Mặc định toàn project là `{_PROJECT_DATE_FROM}` → `{_PROJECT_DATE_TO}` (hoặc `2024-01-01` → `2026-12-31`). "
                f"Hãy thêm `DATE_FROM`/`DATE_TO` (`#@param`) hoặc gọi `val.get_project_date_range(globals())` "
                f"(hoặc tắt bắt buộc trong Stage 1 bằng `require_date_range=False`)."
            )

    # 10. Mandatory GitHub Indicators Guard (áp dụng MỌI cell ngoài Stage 1, bất kể title; cấm tự viết hàm / rolling / ewm tính chỉ báo)
    if (
        tree is not None
        and (not _ALLOW_CUSTOM_INDICATORS)
        and stage_num != 1
        and "# skip indicator_guard" not in raw_cell
    ):
        gh_inds = list_github_indicators()
        gh_inds_l = {fn.lower(): fn for fn in gh_inds}
        stg_lbl = stage_label or _extract_cell_stage_info(raw_cell)[1] or (f"Stage {stage_num}" if stage_num else "Cell")

        def _rhs_has_attr_call(expr: ast.AST, attr_name: str) -> bool:
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == attr_name:
                    return True
            return False

        def _match_ind_token(name_str: str) -> Optional[str]:
            nl = str(name_str or "").lower()
            for tok in _INDICATOR_NAME_TOKENS:
                if tok in nl:
                    return tok
            return None

        # 10A. Cấm tự `def` hàm tính chỉ báo trên Colab (kể cả _fallback_*, calc_*, compute_*, my_*)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                fn_l = node.name.lower()
                tok = _match_ind_token(fn_l)
                is_ind_def = bool(
                    tok
                    and (
                        fn_l.startswith(("_fallback_", "calc_", "compute_", "my_", "custom_", "get_", "build_"))
                        or fn_l in _INDICATOR_NAME_TOKENS
                    )
                    and not fn_l.endswith("_signals")
                )
                if is_ind_def:
                    cands = [orig for low_k, orig in gh_inds_l.items() if tok in low_k]
                    if cands:
                        hint = f"GitHub `ea_core.indicators` ĐÃ CÓ sẵn: `{', '.join(cands[:5])}` — hãy gọi trực tiếp thay vì tự viết!"
                    else:
                        hint = (
                            f"Hàm chỉ báo `{node.name}` CHƯA CÓ trên GitHub `ea_core.indicators` — "
                            f"hãy DỪNG LẠI để bổ sung vào repo `nguyentrict2021/ea-quant-core` trước, KHÔNG tự xây dựng trên Colab!"
                        )
                    issues.append(
                        f"[GITHUB_INDICATOR_CUSTOM_DEF] Dòng {node.lineno} ({stg_lbl}): Cấm tự định nghĩa hàm tính chỉ báo `def {node.name}(...)` trên Colab! {hint}"
                    )

            # 10B. Cấm tự tính tay chỉ báo bằng pandas `.ewm(...)` hoặc `.rolling(...)`
            elif isinstance(node, ast.Assign):
                tgt_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                has_ewm = _rhs_has_attr_call(node.value, "ewm")
                has_rolling = _rhs_has_attr_call(node.value, "rolling")
                if has_ewm:
                    t_disp = ", ".join(tgt_names) or "biến chỉ báo"
                    issues.append(
                        f"[GITHUB_INDICATOR_HANDCODED] Dòng {node.lineno} ({stg_lbl}): Phát hiện tự tính `{t_disp}` bằng `.ewm(...)` trên Colab! "
                        f"Hãy dùng `ind.calc_ema(...)` / `ind.calc_smma(...)` từ GitHub `ea_core.indicators`."
                    )
                elif has_rolling and tgt_names:
                    for tn in tgt_names:
                        tl = tn.lower()
                        # Chỉ bắt các biến chỉ báo chuẩn (tránh false-positive trên cờ boolean kiểu recent_sq)
                        if any(
                            tl == p or tl.startswith(p + "_") or tl.startswith(p)
                            for p in ("ema", "sma", "wma", "smma", "bb_mid", "bb_up", "bb_lo", "bb_std", "bbw_ma", "atr", "adx", "rsi", "macd", "vwap", "vol_sma", "vol_ma")
                        ):
                            tok = _match_ind_token(tl) or "sma"
                            cands = [orig for low_k, orig in gh_inds_l.items() if tok in low_k]
                            hint = f"Hãy dùng `{', '.join(cands[:4])}` trong GitHub `ea_core.indicators`." if cands else "Nếu chưa có trên GitHub, hãy dừng để bổ sung vào `ea_core.indicators` trước!"
                            issues.append(
                                f"[GITHUB_INDICATOR_HANDCODED] Dòng {node.lineno} ({stg_lbl}): Phát hiện tự tính chỉ báo `{tn}` bằng `.rolling(...)` trên Colab! {hint}"
                            )
                            break

        # 10C. Stage 2 chạy simulation bắt buộc phải gọi ít nhất 1 chỉ báo chuẩn từ GitHub `ea_core`
        if stage_num == 2 and (("simulate_bar_signals" in raw_cell) or ("bar_sig" in raw_cell)):
            uses_gh_ind = (
                "ea_core.indicators" in raw_cell
                or "ea_core.calc_" in raw_cell
                or bool(re.search(r"\b(ind|ea_core)\.calc_[a-z0-9_]+\s*\(", raw_cell))
                or any(fn in raw_cell for fn in gh_inds)
            )
            if not uses_gh_ind:
                issues.append(
                    f"[GITHUB_INDICATOR_MISSING] {stg_lbl} chạy backtest nhưng không gọi chỉ báo nào từ GitHub `ea_core.indicators`! "
                    f"Nếu chiến lược cần chỉ báo mới chưa có trên GitHub, hãy DỪNG LẠI để bổ sung vào `ea-quant-core` trước."
                )

    # 11. Universal Custom Simulator Guard (áp dụng MỌI cell ngoài Stage 1, bất kể title):
    # Cấm tự viết hàm engine khớp lệnh `@njit def sim_*` / `def simulate_*` / `def backtest_*` cục bộ trên Colab!
    if (
        tree is not None
        and (not _ALLOW_CUSTOM_SIMULATORS)
        and stage_num != 1
        and "# skip sim_guard" not in raw_cell
    ):
        stg_lbl = stage_label or _extract_cell_stage_info(raw_cell)[1] or (f"Stage {stage_num}" if stage_num else "Cell")
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                fn_l = node.name.lower()
                is_sim_name = fn_l.startswith(("sim_", "simulate_", "backtest_", "run_sim_"))
                has_njit = any(
                    (isinstance(d, ast.Name) and d.id in ("njit", "jit"))
                    or (isinstance(d, ast.Attribute) and d.attr in ("njit", "jit"))
                    or (
                        isinstance(d, ast.Call)
                        and (
                            (isinstance(d.func, ast.Name) and d.func.id in ("njit", "jit"))
                            or (isinstance(d.func, ast.Attribute) and d.func.attr in ("njit", "jit"))
                        )
                    )
                    for d in node.decorator_list
                )
                arg_names = {a.arg.lower() for a in node.args.args}
                takes_ticks = bool({"bids", "asks"} <= arg_names or {"times_ms", "bids"} <= arg_names)
                if is_sim_name or (has_njit and takes_ticks and not fn_l.endswith("_signals")):
                    issues.append(
                        f"[GITHUB_SIM_CUSTOM_DEF] Dòng {node.lineno} ({stg_lbl}): Cấm tự viết engine khớp lệnh cục bộ `def {node.name}(...)` trên Colab! "
                        f"Hãy dùng `ea_core.exec_numba.simulate_bar_signals(...)` từ GitHub (nếu cần cơ chế khớp lệnh mới, hãy bổ sung vào `ea-quant-core` trước)."
                    )

        # (5) Chặn tạo dữ liệu tick GIẢ LẬP (np.random.*) ghi đè lên bids / asks / times_ms thật từ Stage 1 (MỌI cell ngoài Stage 1)
        if stage_num != 1 and "# skip synthetic_guard" not in raw_cell:
            has_random_call = bool(re.search(r"\b(?:np\.random\.|random\.(?:normal|gauss|uniform|randn))", raw_cell))
            if has_random_call:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name) and tgt.id in ("bids", "asks", "times_ms"):
                                issues.append(
                                    f"[SYNTHETIC_RANDOM_TICKS_FORBIDDEN] Dòng {node.lineno} ({stg_lbl}): Cấm dùng `np.random.*` để tạo dữ liệu giả lập "
                                    f"và ghi đè biến `{tgt.id}` thật từ Stage 1! Hãy dùng trực tiếp `times_ms, bids, asks` đã nạp từ Stage 1."
                                )
                                break

        # (6) Chặn vòng lặp mô phỏng tick cục bộ ở top-level (`for i in range(..., len(bids)):`) không dùng ea_core.exec_numba
        if stage_num != 1 and "# skip github_sim_guard" not in raw_cell:
            uses_github_exec = any(k in raw_cell for k in ("simulate_bar_signals", "simulate_stop_reentry", "simulate_arithmetic_grid_hedge", "simulate_crypto_dca_netting"))
            if not uses_github_exec:
                for node in tree.body:
                    if isinstance(node, ast.For):
                        iter_src = ast.unparse(node.iter) if hasattr(ast, "unparse") else ""
                        if re.search(r"len\s*\(\s*(?:bids|asks|times_ms|b_arr|a_arr|t_ms)\s*\)", iter_src):
                            body_names = {
                                n.id.lower() for n in ast.walk(node) if isinstance(n, ast.Name)
                            }
                            sim_state_hits = body_names & {
                                "balance", "equity", "floating", "pnl", "cyclepnl",
                                "buy_vols", "sell_vols", "pos_dir", "max_dd", "cycles",
                            }
                            if len(sim_state_hits) >= 2:
                                issues.append(
                                    f"[LOCAL_TOPLEVEL_SIM_LOOP_FORBIDDEN] Dòng {node.lineno} ({stg_lbl}): Phát hiện vòng lặp backtest tick cục bộ "
                                    f"`for ... in {iter_src}` (trạng thái: {', '.join(sorted(sim_state_hits)[:4])}) viết thẳng trên Colab! "
                                    f"Cấm tự viết engine khớp lệnh cục bộ — hãy dùng hoặc bổ sung engine chuẩn vào `ea_core.exec_numba` trên GitHub."
                                )

    return issues


def normalize_chart_overlays(overlays: Any) -> List[Dict[str, Any]]:
    """
    Chuẩn hóa `CHART_OVERLAYS` (hỗ trợ list[dict] hoặc dict[name -> array/spec])
    về danh sách chuẩn: [{"name", "kind", "panel", "data", ...}, ...].
    """
    if not overlays:
        return []
    out: List[Dict[str, Any]] = []
    if isinstance(overlays, dict):
        for k, v in overlays.items():
            if isinstance(v, dict):
                item = dict(v)
                item.setdefault("name", str(k))
                item.setdefault("kind", "line")
                item.setdefault("panel", "main")
                out.append(item)
            elif v is not None:
                out.append({"name": str(k), "kind": "line", "panel": "main", "data": v})
    elif isinstance(overlays, (list, tuple)):
        for i, v in enumerate(overlays):
            if isinstance(v, dict):
                item = dict(v)
                item.setdefault("name", f"Overlay_{i+1}")
                item.setdefault("kind", "line")
                item.setdefault("panel", "main")
                out.append(item)
    return out


def validate_chart_overlays(
    ns: Optional[dict] = None,
    *,
    chart_overlays: Any = None,
    series_dict: Optional[dict] = None,
    n_bars: Optional[int] = None,
    strict: bool = True,
    stage_name: str = "Stage 6",
) -> Tuple[bool, List[str], List[Dict[str, Any]]]:
    """
    Kiểm tra hợp đồng minh họa biểu đồ mở (`CHART_OVERLAYS` / `series_dict`) trước khi vẽ Stage 6:
      - Mặc định `_ALLOW_NO_OVERLAYS = False` (chỉ cấu hình được ở Stage 1).
      - Bắt buộc có ít nhất 1 overlay (line/bar/band/hline/box/zone trên main hoặc subpanel).
      - Mọi mảng dữ liệu 1D phải khớp `n_bars` và không bị toàn NaN.
    """
    raw = chart_overlays
    if raw is None and isinstance(ns, dict):
        raw = ns.get("CHART_OVERLAYS")
    norm = normalize_chart_overlays(raw)

    # Bổ sung từ series_dict nếu người dùng truyền riêng series_dict
    if not norm and series_dict:
        norm = normalize_chart_overlays(series_dict)

    if n_bars is None and isinstance(ns, dict):
        for k in ("bar_c", "bar_close", "b_close"):
            arr_c = ns.get(k)
            if arr_c is not None:
                n_bars = len(arr_c)
                break

    issues: List[str] = []
    if not norm:
        if not _ALLOW_NO_OVERLAYS:
            issues.append(
                "[MISSING_CHART_OVERLAYS] Chưa khai báo `CHART_OVERLAYS` (hoặc `series_dict`) để minh họa "
                "chỉ báo / Price Action lên ảnh Stage 6! Hãy khai báo `CHART_OVERLAYS` ở Stage 2 & 3 "
                "(ví dụ: `CHART_OVERLAYS = [{'name':'VWAP','kind':'line','panel':'main','data':vwap_a}, ...]`), "
                "hoặc chỉ khi chiến lược thuần nến mới bật `ALLOW_NO_OVERLAYS = True` trong Stage 1."
            )
    else:
        for ov in norm:
            name = str(ov.get("name", "Overlay"))
            kind = str(ov.get("kind", "line")).lower()
            panel = str(ov.get("panel", "main")).lower()
            if panel not in ("main", "sub"):
                issues.append(f"[INVALID_OVERLAY_PANEL] '{name}' có panel='{panel}' không hợp lệ (chỉ hỗ trợ 'main' hoặc 'sub').")

            if kind in ("line", "bar"):
                data = ov.get("data")
                if data is None:
                    issues.append(f"[OVERLAY_MISSING_DATA] '{name}' (kind={kind}) bị thiếu trường `data`.")
                else:
                    arr = np.asarray(data, dtype=np.float64)
                    if n_bars is not None and len(arr) != int(n_bars):
                        issues.append(f"[OVERLAY_LENGTH_MISMATCH] '{name}' có len={len(arr)} != n_bars={n_bars}.")
                    elif len(arr) == 0 or bool(np.all(np.isnan(arr))):
                        issues.append(f"[OVERLAY_ALL_NAN] '{name}' toàn NaN hoặc rỗng — không thể hiển thị trên chart.")
            elif kind == "band":
                hi, lo = ov.get("data_hi"), ov.get("data_lo")
                if hi is None or lo is None:
                    issues.append(f"[OVERLAY_MISSING_DATA] '{name}' (kind=band) cần đủ `data_hi` và `data_lo`.")
                else:
                    ahi, alo = np.asarray(hi, dtype=np.float64), np.asarray(lo, dtype=np.float64)
                    if n_bars is not None and (len(ahi) != int(n_bars) or len(alo) != int(n_bars)):
                        issues.append(f"[OVERLAY_LENGTH_MISMATCH] '{name}' band có len=({len(ahi)},{len(alo)}) != n_bars={n_bars}.")
            elif kind == "hline":
                if ov.get("y") is None and ov.get("data") is None:
                    issues.append(f"[OVERLAY_MISSING_DATA] '{name}' (kind=hline) cần `y` hoặc `data`.")
            elif kind in ("box", "zone"):
                if not ov.get("zones") and ov.get("y0") is None:
                    issues.append(f"[OVERLAY_MISSING_DATA] '{name}' (kind={kind}) cần danh sách `zones` hoặc (`x0`,`x1`,`y0`,`y1`).")

    passed = (len(issues) == 0)
    if not passed:
        li_html = "".join(f"<li style='margin:3px 0;'>{it}</li>" for it in issues)
        doc_txt = _VALIDATOR_FIX_DOCS["OVERLAY_GUARD"]
        try:
            display(HTML(
                f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                f"border-radius:6px;color:#ffa198;font-size:12.5px;'>"
                f"<b style='color:#f85149;'>⛔ VALIDATOR OVERLAY GUARD — CHẶN {stage_name} ({len(issues)} lỗi):</b>"
                f"<ul style='margin:6px 0 0 18px;padding:0;'>{li_html}</ul>"
                f"{_validator_doc_html(doc_txt)}"
                f"</div>"
            ))
        except Exception:
            pass
        if strict:
            raise RuntimeError(
                f"⛔ [VALIDATOR OVERLAY GUARD] Chặn {stage_name} vì thiếu/sai minh họa biểu đồ:\n"
                + "\n".join(f"  - {it}" for it in issues)
                + f"\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_txt}"
            )
    return passed, issues, norm


def verify_changelog_written(
    last_write: Optional[dict],
    ref_ts: float,
    stage_num: Optional[int] = None,
    project_notebook: Optional[str] = None,
    require_drive_if_mounted: bool = True,
    rendered_tbl_ids: Optional[List[str]] = None,
    stage_label: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Xác minh THỰC TẾ cell Stage vừa chạy đã ghi file changelog đúng chuẩn:
      1. Đã gọi `append_stage_changelog(...)` trong lần chạy này và file tồn tại đúng chuẩn Drive.
      2. Không dùng `df.to_html()` thô (phải dùng HTML từ `eui.render_table(...)` có class `ea-ui-tbl`).
      3. Ghi ĐẦY ĐỦ toàn bộ các bảng vừa hiển thị trên Colab (`rendered_tbl_ids`) vào Changelog HTML.
    """
    stg_lbl = stage_label or (f"Stage {stage_num}" if stage_num is not None else "Stage ?")
    expected_proj = os.path.splitext(os.path.basename(str(project_notebook)))[0] if project_notebook else "<PROJECT_NAME>"
    expected_fmt = f"/content/drive/MyDrive/EA_Reports/{expected_proj}/{expected_proj}_changelog.html"

    if not isinstance(last_write, dict) or float(last_write.get("ts", 0.0)) < float(ref_ts):
        return False, (
            f"{stg_lbl} chưa ghi Changelog trong lần chạy này! "
            f"Bắt buộc phải gọi `eui.append_stage_changelog(...)` để xuất ra đúng định dạng:\n"
            f"Updated Changelog:\n  - {expected_fmt}"
        )

    w_path = str(last_write.get("path", "")).replace("\\", "/")
    if not w_path or not os.path.isfile(w_path):
        return False, f"File Changelog báo đã ghi nhưng không tồn tại trên đĩa: `{w_path}`."

    if not w_path.endswith("_changelog.html") or "/EA_Reports/" not in w_path:
        return False, (
            f"Đường dẫn Changelog `{w_path}` không đúng định dạng chuẩn "
            f"`.../EA_Reports/<PROJECT_NAME>/<PROJECT_NAME>_changelog.html`."
        )

    if require_drive_if_mounted and os.path.exists("/content/drive/MyDrive") and not w_path.startswith("/content/drive/MyDrive/EA_Reports/"):
        return False, (
            f"Google Drive đã mount nhưng Changelog đang ghi ra `{w_path}` thay vì `{expected_fmt}`."
        )

    ea_cnt = int(last_write.get("ea_tbl_count", 0))
    raw_cnt = int(last_write.get("raw_table_count", 0))
    if raw_cnt > 0 and ea_cnt == 0:
        return False, (
            f"[CHANGELOG_RAW_TO_HTML] {stg_lbl} đang truyền `df.to_html()` thô vào `append_stage_changelog` "
            f"thay vì HTML chuẩn từ `eui.render_table(...)` (nên bảng trong Changelog HTML bị vỡ/khác Colab)!"
        )

    ren_ids = list(rendered_tbl_ids or [])
    if ren_ids:
        matched = set(last_write.get("matched_tbl_ids") or [])
        missing_cnt = len([tid for tid in ren_ids if tid not in matched])
        if missing_cnt > 0:
            return False, (
                f"[CHANGELOG_MISSING_RENDERED_TABLES] {stg_lbl} vừa hiển thị {len(ren_ids)} bảng trên Colab "
                f"nhưng chỉ ghi {len(ren_ids) - missing_cnt}/{len(ren_ids)} bảng vào Changelog HTML (thiếu {missing_cnt} bảng)! "
                f"Hãy cộng dồn toàn bộ HTML trả về từ `eui.render_table(...)` (vd `h1 + h2 + h3`) vào `result_table_html`."
            )

    if stage_num is not None and int(stage_num) >= 3:
        in_dict = last_write.get("inputs_dict") or {}
        if isinstance(in_dict, dict):
            proj_n = str(last_write.get("proj_name") or expected_proj)
            hist_path = os.path.join(os.path.dirname(w_path), f"{proj_n}_base_history.json")
            if os.path.isfile(hist_path):
                try:
                    with open(hist_path, "r", encoding="utf-8") as _hf:
                        _hs = json.load(_hf)
                    valid_plans = set()
                    cur_plan = str((_hs.get("current") or {}).get("Plan", "")).strip()
                    if cur_plan:
                        valid_plans.add(cur_plan.lower())
                    hist_list = _hs.get("history") or []
                    if len(hist_list) >= 2:
                        prev_plan = str((hist_list[-2] or {}).get("Plan", "")).strip()
                        if prev_plan:
                            valid_plans.add(prev_plan.lower())
                    if valid_plans:
                        for _k, _v in in_dict.items():
                            if str(_k).strip().lower() in _BASE_REF_KEY_NAMES:
                                _vs = str(_v or "").strip()
                                if _vs and _vs.upper() not in ("AUTO", "NONE", "N/A") and _vs.lower() not in valid_plans:
                                    return False, (
                                        f"[CHANGELOG_BASE_REF_MISMATCH] {stg_lbl} ghi `{_k}={_vs!r}` vào Changelog "
                                        f"nhưng Base thực tế trong `{os.path.basename(hist_path)}` là `{cur_plan}`! "
                                        f"Hãy đọc động từ `base_state['current']['Plan']` thay vì gán cứng."
                                    )
                except Exception:
                    pass

    return True, w_path


def verify_stage2_audit_ran(
    last_audit: Optional[dict],
    ref_ts: float,
) -> Tuple[bool, str]:
    """
    Xác minh THỰC TẾ cell Stage 2 vừa chạy đã gọi `val.audit_stage2_trades(...)`
    kèm sinh ảnh Chart mẫu (cột Audit + 🔍 Xem Chart).
    """
    if not isinstance(last_audit, dict) or float(last_audit.get("ts", 0.0)) < float(ref_ts):
        return False, (
            "[MISSING_STAGE2_LOGIC_AUDIT] Stage 2 chưa thực thi `val.audit_stage2_trades(...)` trong lần chạy này! "
            "Bắt buộc phải chạy Audit 100% lệnh + hiển thị bảng Audit & cột `🔍 Xem Chart`."
        )
    n_total = int(last_audit.get("n_total", 0))
    n_charts = int(last_audit.get("n_charts", 0))
    if n_total > 0 and n_charts <= 0:
        return False, (
            "[STAGE2_AUDIT_NO_CHARTS] Stage 2 đã gọi `audit_stage2_trades` nhưng không sinh được ảnh Chart mẫu nào "
            "(`max_sample_charts=0` hoặc lỗi vẽ chart). Bắt buộc đặt `max_sample_charts >= 4` để có cột `🔍 Xem Chart`!"
        )
    return True, f"PASS ({n_total} trades audited, {n_charts} sample charts)"


def verify_trades_within_date_range(
    trades_df: Optional[pd.DataFrame],
    date_from: Optional[str],
    date_to: Optional[str],
    stage_num: Optional[int] = None,
    df_name: str = "colab_trades_df",
    stage_label: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Xác minh THỰC TẾ các lệnh trong `trades_df` có `Open_Time_UTC` nằm gọn trong `[date_from, date_to]`.
    Chặn lỗi khai báo `date_from`/`date_to` làm cảnh trong `inputs_dict` nhưng không lọc `bar_sig`/dữ liệu chạy backtest.
    """
    if trades_df is None or not isinstance(trades_df, pd.DataFrame) or len(trades_df) == 0:
        return True, "SKIP (empty trades_df)"
    d0 = str(date_from or "").strip()
    d1 = str(date_to or "").strip()
    if not d0 and not d1:
        return True, "SKIP (no date bounds)"

    low = {c.lower().strip(): c for c in trades_df.columns}
    o_col = next((low[k] for k in ("open_time_utc", "open_time", "entry_time", "time") if k in low), None)
    if not o_col:
        return True, "SKIP (no Open_Time column)"

    ts_ser = pd.to_datetime(trades_df[o_col], errors="coerce")
    if getattr(ts_ser.dt, "tz", None) is not None:
        ts_ser = ts_ser.dt.tz_convert("UTC").dt.tz_localize(None)
    ts_ser = ts_ser.dropna()
    if len(ts_ser) == 0:
        return True, "SKIP (no valid timestamps)"

    ts_d0 = pd.to_datetime(d0, errors="coerce") if d0 else pd.NaT
    ts_d1 = pd.to_datetime(d1, errors="coerce") if d1 else pd.NaT
    if pd.notna(ts_d1) and ts_d1.hour == 0 and ts_d1.minute == 0 and ts_d1.second == 0:
        ts_d1 = ts_d1 + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    out_mask = pd.Series(False, index=ts_ser.index)
    if pd.notna(ts_d0):
        out_mask = out_mask | (ts_ser < ts_d0)
    if pd.notna(ts_d1):
        out_mask = out_mask | (ts_ser > ts_d1)

    n_out = int(out_mask.sum())
    if n_out > 0:
        n_tot = len(ts_ser)
        t_min = ts_ser.min().strftime("%Y-%m-%d %H:%M")
        t_max = ts_ser.max().strftime("%Y-%m-%d %H:%M")
        stg_lbl = stage_label or (f"Stage {stage_num}" if stage_num is not None else "Stage ?")
        return False, (
            f"[TRADES_OUT_OF_DATE_RANGE] {stg_lbl} khai báo khoảng ngày "
            f"`{d0 or '...'} → {d1 or '...'}` nhưng `{df_name}` có **{n_out}/{n_tot} lệnh nằm ngoài khoảng này** "
            f"(thực tế: `{t_min} → {t_max}`)! Biến `date_from`/`date_to` đang chỉ ghi làm cảnh mà chưa lọc `bar_sig` / dữ liệu backtest."
        )
    return True, f"PASS ({len(ts_ser)} trades within {d0} → {d1})"


def check_rf_anomaly(
    summary_df: Any,
    *,
    df_name: str = "summary_df",
    rf_warn: float = 25.0,
    pf_warn: float = 5.0,
    min_trades: int = 100,
    stage_label: str = "Cell",
) -> Tuple[bool, str]:
    """
    Phát hiện chỉ số RF / PF cao bất thường (RF > 25 hoặc PF > 5 với >= 100 lệnh)
    để cảnh báo sớm Look-Ahead Bias hoặc Zero-Cost trước khi đưa sang MT5.
    """
    if summary_df is None or not isinstance(summary_df, pd.DataFrame) or len(summary_df) == 0:
        return True, "skip"

    rf_col = next((c for c in ("RF", "Recovery_Factor", "rf") if c in summary_df.columns), None)
    pf_col = next((c for c in ("PF", "Profit_Factor", "pf") if c in summary_df.columns), None)
    tr_col = next((c for c in ("Trades", "Total_Trades", "trades", "N_Trades") if c in summary_df.columns), None)
    var_col = next((c for c in ("Variant", "Plan", "Model", "Strategy", "Name") if c in summary_df.columns), None)

    if (rf_col is None and pf_col is None) or tr_col is None:
        return True, "skip"

    flagged: List[str] = []
    for idx, row in summary_df.iterrows():
        try:
            n_tr = float(row[tr_col])
        except Exception:
            continue
        if np.isnan(n_tr) or n_tr < min_trades:
            continue
        rf_v = float(row[rf_col]) if rf_col is not None else 0.0
        pf_v = float(row[pf_col]) if pf_col is not None else 0.0
        if (rf_col is not None and not np.isnan(rf_v) and rf_v > rf_warn) or (
            pf_col is not None and not np.isnan(pf_v) and pf_v > pf_warn
        ):
            lbl = str(row[var_col]) if var_col is not None else f"row#{idx}"
            flagged.append(f"<b>{lbl}</b> (RF={rf_v:.2f}, PF={pf_v:.2f}, Trades={int(n_tr):,})")

    if flagged:
        return False, (
            f"Phát hiện {len(flagged)} biến thể trong `{df_name}` ({stage_label}) vượt ngưỡng cảnh báo "
            f"(RF > {rf_warn:.0f} hoặc PF > {pf_warn:.1f} với ≥ {min_trades} lệnh): "
            + "; ".join(flagged[:5])
            + ". Nghi ngờ <b>Look-Ahead Bias (`b` thay vì `b-1`)</b> hoặc <b>chưa tính phí Commission/StopLevel</b>!"
        )
    return True, "PASS"


def verify_cell_df_has_mq5_with_set(
    df: Any,
    *,
    df_name: str = "df",
    rendered_mq5_in_cell: bool = False,
    stage_label: str = "Cell",
) -> Tuple[bool, str]:
    """
    Universal Tầng 1 Guard: Bất kỳ cell nào (không phân biệt tiêu đề Stage 3 / Stage 4 / Lab 4D...)
    tạo DataFrame có cột tải `.set` (`Setting` / `Set_File` / link `.set`) thì BẮT BUỘC phải có
    cột tải `.mq5` đi kèm (tự động có khi gọi `ea_core.ui.render_table(df)`).
    """
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return True, "skip"

    cols = [str(c) for c in df.columns]
    cols_l = [c.lower() for c in cols]

    has_set_col = any(c in ("setting", "set_file", "set", "download_set", "mt5_set") for c in cols_l)
    has_mq5_col = any(c in ("mq5_file", "mq5", "ea_mq5", "download_mq5") for c in cols_l)

    has_set_val = False
    has_mq5_val = False
    # Quét nhanh tối đa 5 dòng đầu ở các cột object/string để phát hiện link `.set` / `.mq5`
    sample = df.head(5)
    for col in df.columns:
        if pd.api.types.is_object_dtype(sample[col]) or pd.api.types.is_string_dtype(sample[col]):
            joined = " ".join(str(x) for x in sample[col].dropna().tolist())
            if ".set" in joined and ("download=" in joined or "<a " in joined or "data:text" in joined):
                has_set_val = True
            if ".mq5" in joined and ("download=" in joined or "<a " in joined or "data:text" in joined):
                has_mq5_val = True

    if not (has_set_col and has_set_val) and not has_set_val:
        return True, "no_set_links"

    if has_mq5_col or has_mq5_val or rendered_mq5_in_cell:
        return True, "PASS"

    return False, (
        f"DataFrame `{df_name}` ({stage_label}) có cột tải `.set` nhưng THIẾU cột tải `.mq5` "
        f"(và cell không gọi `ea_core.ui.render_table({df_name})` để tự động sinh cột `MQ5_File`)! "
        f"Hãy thay `HTML({df_name}.to_html(...))` bằng `ea_core.ui.render_table({df_name}, title=...)`."
    )


def verify_trades_session_compliance(
    trades_df: Any,
    *,
    df_name: str = "trades_df",
    sess_start_min: int = 65,
    sess_end_min: int = 1435,
    stage_label: str = "Cell",
    symbol: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Universal Session & Weekend Guard cho MỌI bảng lệnh mới tạo trong bất kỳ cell nào (bất kể `# @title`):
      - Bỏ qua hoàn toàn cho các symbol Crypto 24/7 có 4 chữ cuối là `USDT` (vd: `BTCUSDT`, `ETHUSDT`).
      - Chặn mọi lệnh MỞ vào Thứ 7 / Chủ nhật (`dayofweek >= 5`).
      - Chặn mọi lệnh MỞ ngoài khung phiên `01:05–23:55` (`cur_min < 65` hoặc `cur_min >= 1435`).
    """
    from .risk import is_crypto_24_7_symbol

    if not isinstance(trades_df, pd.DataFrame) or len(trades_df) == 0:
        return True, "SKIP (empty)"

    if is_crypto_24_7_symbol(symbol):
        return True, f"PASS (Crypto 24/7 bypass: {str(symbol).strip().upper()})"

    # Auto-detect *USDT from DataFrame Symbol column if caller omitted symbol
    for _sc in ("Symbol", "symbol", "SYMBOL"):
        if _sc in trades_df.columns:
            _syms = [str(x).strip() for x in trades_df[_sc].dropna().unique().tolist() if str(x).strip()]
            if _syms and all(is_crypto_24_7_symbol(x) for x in _syms):
                return True, f"PASS (Crypto 24/7 bypass from {_sc}: {', '.join(_syms[:3])})"
            break

    o_col = None
    for c in ("Open_Time_UTC", "Open_Time", "Entry_Time", "OpenTime"):
        if c in trades_df.columns:
            o_col = c
            break
    if o_col is None:
        return True, "SKIP (no Open_Time column)"

    ts_ser = pd.to_datetime(trades_df[o_col], errors="coerce")
    if getattr(ts_ser.dt, "tz", None) is not None:
        ts_ser = ts_ser.dt.tz_convert("UTC").dt.tz_localize(None)
    ts_ser = ts_ser.dropna()
    if len(ts_ser) == 0:
        return True, "SKIP (no valid timestamps)"

    mins = ts_ser.dt.hour * 60 + ts_ser.dt.minute
    wknd_mask = ts_ser.dt.dayofweek >= 5
    outsess_mask = (mins < int(sess_start_min)) | (mins >= int(sess_end_min))
    bad_mask = wknd_mask | outsess_mask
    n_bad = int(bad_mask.sum())
    if n_bad > 0:
        n_wknd = int(wknd_mask.sum())
        n_out = int((outsess_mask & (~wknd_mask)).sum())
        samples = [t.strftime("%Y-%m-%d %H:%M:%S") for t in ts_ser[bad_mask].head(5)]
        return False, (
            f"Phát hiện **{n_bad}/{len(ts_ser)} lệnh vi phạm khóa phiên** trong `{df_name}` ({stage_label}): "
            f"Mở ngoài phiên ({sess_start_min//60:02d}:{sess_start_min%60:02d}–{sess_end_min//60:02d}:{sess_end_min%60:02d}): {n_out} | "
            f"Mở Thứ 7/CN: {n_wknd}. Ví dụ: {', '.join(samples)}."
        )
    return True, f"PASS ({len(ts_ser)} trades in session)"


def enable_changelog_guard(
    stage_pattern: str = r"^\s*#\s*@title\b.*?\bStage\s+(\d+)",
    required_call: str = "append_stage_changelog",
    strict: bool = False,
    enable_static_guard: bool = True,
    allow_no_overlays: bool = False,
    allow_hardcoded_stage2: bool = False,
    allow_custom_indicators: bool = False,
    allow_custom_simulators: bool = False,
    require_date_range: Optional[bool] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> None:
    """
    Chốt bảo vệ toàn cục kích hoạt từ Stage 1 (IPython pre_run_cell + post_run_cell):
    - Bắt mọi cell `#@title ... Stage <số>` (kể cả có emoji ở đầu và bao gồm cả Stage 1!).
    - `allow_no_overlays` (mặc định False): CHỈ được cấu hình tại Stage 1.
    - `allow_hardcoded_stage2` (mặc định False): CHỈ được cấu hình tại Stage 1.
    - `allow_custom_indicators` (mặc định False): cấm Colab tự viết hàm/rolling/ewm tính chỉ báo,
      bắt buộc dùng hàm chuẩn từ GitHub `ea_core.indicators` (nếu thiếu sẽ dừng để bổ sung lên GitHub).
    - `require_date_range` (mặc định True): bắt buộc mọi Stage khai báo/kế thừa Từ ngày → Đến ngày;
      CHỈ được tắt tại Stage 1 (`require_date_range=False` hoặc biến `REQUIRE_DATE_RANGE = False`).
    - `date_from` / `date_to`: thiết lập khoảng ngày cho toàn project tại Stage 1
      (nếu không chọn sẽ tự đọc `START_DATE`/`END_DATE` của Stage 1, mặc định `2024-01-01` → `2026-12-31`).
    - pre_run_cell:
        1) Quét tĩnh AST chặn hardcode `assert len(...) == <số>`, sai tên notebook,
           Look-Ahead `side='right'`, lỗi Pandas ms, cấm override cờ Stage 1,
           bắt buộc Stage 2 dùng `ea_core.signals` + dropdown `#@param` + `audit_stage2_trades`,
           chặn gán cứng `base_ref` ở Stage 3+, bắt buộc khoảng ngày mọi Stage,
           bắt buộc dùng chỉ báo từ GitHub `ea_core.indicators`, và kiểm tra biến thư mục Stage 1.
        2) Nếu là cell Stage 6 Release (`run_stage6_standard` / `run_stage6_release`),
           kiểm tra `CHART_OVERLAYS` ngay trước khi chạy.
    - post_run_cell:
        Xác minh THỰC TẾ mọi cell Stage (kể cả Stage 1) đã thực thi `append_stage_changelog(...)`,
        không dùng `df.to_html()` thô, và ghi đầy đủ 100% các bảng vừa hiển thị trên Colab.
    """
    global _CHANGELOG_GUARD_REGISTERED, _ALLOW_NO_OVERLAYS, _ALLOW_HARDCODED_STAGE2, _ALLOW_CUSTOM_INDICATORS, _ALLOW_CUSTOM_SIMULATORS
    global _REQUIRE_DATE_RANGE, _PROJECT_DATE_FROM, _PROJECT_DATE_TO
    _ALLOW_NO_OVERLAYS = bool(allow_no_overlays)
    _ALLOW_HARDCODED_STAGE2 = bool(allow_hardcoded_stage2)
    _ALLOW_CUSTOM_INDICATORS = bool(allow_custom_indicators)
    _ALLOW_CUSTOM_SIMULATORS = bool(allow_custom_simulators)

    ip = get_ipython()
    ns_s1 = getattr(ip, "user_ns", None) if ip is not None else None

    if require_date_range is not None:
        _REQUIRE_DATE_RANGE = bool(require_date_range)
    elif isinstance(ns_s1, dict) and "REQUIRE_DATE_RANGE" in ns_s1:
        _REQUIRE_DATE_RANGE = bool(ns_s1["REQUIRE_DATE_RANGE"])
    elif isinstance(ns_s1, dict) and "ALLOW_NO_DATE_RANGE" in ns_s1:
        _REQUIRE_DATE_RANGE = not bool(ns_s1["ALLOW_NO_DATE_RANGE"])
    else:
        _REQUIRE_DATE_RANGE = True

    d_from_auto, d_to_auto = get_project_date_range(ns_s1)
    _PROJECT_DATE_FROM = str(date_from).strip() if (date_from and str(date_from).strip()) else (d_from_auto or DEFAULT_DATE_FROM)
    _PROJECT_DATE_TO   = str(date_to).strip() if (date_to and str(date_to).strip()) else (d_to_auto or DEFAULT_DATE_TO)

    if ip is None:
        return

    # Gỡ sạch mọi hook Guard cũ (kể cả sau importlib.reload mà chưa Restart session)
    _GUARD_TAG = "ea_core_stage1_guard"
    _removed = 0
    for _ev in ("pre_run_cell", "post_run_cell"):
        _cbs = list(getattr(ip.events, "callbacks", {}).get(_ev, []))
        for _fn in _cbs:
            if getattr(_fn, "_ea_guard_tag", None) == _GUARD_TAG or getattr(_fn, "__name__", "") in ("_pre_check_cell", "_post_check_cell", "_check_cell"):
                try:
                    ip.events.unregister(_ev, _fn)
                    _removed += 1
                except Exception:
                    pass

    stage_re = re.compile(stage_pattern, re.IGNORECASE | re.MULTILINE)
    cell_clock = {"start_ts": datetime.now(timezone.utc).timestamp(), "df_ids": {}}

    def _pre_check_cell(info):
        cell_clock["start_ts"] = datetime.now(timezone.utc).timestamp()
        # Snapshot các DataFrame hiện có trong RAM để phát hiện mọi bảng lệnh mới tạo trong cell này
        cell_clock["df_ids"] = {
            k: id(v)
            for k, v in ip.user_ns.items()
            if not k.startswith("_") and isinstance(v, pd.DataFrame)
        }
        try:
            from . import ui as _eui
            _eui._RENDERED_TABLES_IN_CELL.clear()
            _eui._RENDERED_MQ5_IN_CELL = False
            _eui._MQ5_AUDIT_FAILURES_IN_CELL.clear()
            _eui._MQ5_SKELETONS_IN_CELL.clear()
        except Exception:
            pass
        if not enable_static_guard:
            return
        code = (getattr(info, "raw_cell", "") or "")
        stg_num, stg_label, cell_title = _extract_cell_stage_info(code, stage_re)
        eff_label = stg_label or cell_title or "Cell"
        proj_nb = ip.user_ns.get("PROJECT_NOTEBOOK")
        issues = scan_cell_antipatterns(
            code, project_notebook=proj_nb, stage_num=stg_num, known_ns=ip.user_ns, stage_label=eff_label
        )
        if issues:
            doc_txt = _pick_static_fix_docs(issues)
            li_html = "".join(f"<li style='margin:3px 0;'>{it}</li>" for it in issues)
            title_sub = (
                f"<div style='color:#d29922;font-size:11.5px;margin-top:2px;'>Block: {cell_title}</div>"
                if cell_title and cell_title.lower() != eff_label.lower() else ""
            )
            display(HTML(
                f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                f"border-radius:6px;color:#ffa198;font-size:12.5px;'>"
                f"<b style='color:#f85149;'>🛡️ VALIDATOR STATIC GUARD [{eff_label}] PHÁT HIỆN {len(issues)} LỖI CODE TRƯỚC KHI CHẠY:</b>"
                f"{title_sub}"
                f"<ul style='margin:6px 0 0 18px;padding:0;'>{li_html}</ul>"
                f"{_validator_doc_html(doc_txt)}"
                f"</div>"
            ))
            if strict:
                raise RuntimeError(
                    f"⛔ [VALIDATOR STATIC GUARD — {eff_label}] Chặn chạy cell ({cell_title or eff_label}) vì phát hiện lỗi hardcode/logic:\n"
                    + "\n".join(f"  - {it}" for it in issues)
                    + f"\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_txt}"
                )

        # Kiểm tra bắt buộc dùng GitHub ea_core.stage6 (chặn viết lại Stage 6 cục bộ 1,000 dòng!)
        if stg_num == 6 and "# skip stage6_core_guard" not in code:
            uses_core_s6 = ("run_stage6_standard" in code) or ("run_stage6_release" in code)
            writes_local_s6 = any(tok in code for tok in ("PdfPages(", "FancyBboxPatch(", "plt.figure(", "EA_Quant_Report.html"))
            if writes_local_s6 and not uses_core_s6:
                doc_s6 = (
                    "KHÔNG viết lại code vẽ chart / xuất HTML-PDF cục bộ ở Stage 6!\n"
                    "Hãy dùng hàm chuẩn duy nhất trên GitHub để đồng bộ mọi project:\n"
                    "  import ea_core.stage6 as s6\n"
                    "  res_s6 = s6.run_stage6_standard(globals(), chart_overlays=CHART_OVERLAYS)"
                )
                display(HTML(
                    f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                    f"border-radius:6px;color:#ffa198;font-size:12.5px;'>"
                    f"<b style='color:#f85149;'>⛔ [STAGE6_MUST_USE_GITHUB_CORE — {eff_label}]</b> "
                    f"Cell Stage 6 đang tự viết code vẽ chart/xuất báo cáo cục bộ thay vì gọi <code>ea_core.stage6.run_stage6_standard()</code>."
                    f"{_validator_doc_html(doc_s6)}</div>"
                ))
                if strict:
                    raise RuntimeError(f"⛔ [STAGE6_MUST_USE_GITHUB_CORE — {eff_label}] Phải dùng ea_core.stage6.run_stage6_standard()!\n\n{doc_s6}")

        # Kiểm tra CHART_OVERLAYS ngay trước khi chạy Stage 6 Release
        if stg_num == 6 and ("run_stage6_standard" in code or "run_stage6_release" in code):
            if "series_dict=" not in code and "chart_overlays=" not in code:
                validate_chart_overlays(ip.user_ns, strict=strict, stage_name=f"{eff_label} Release")

    def _post_check_cell(result):
        code = (getattr(result.info, "raw_cell", "") or "")
        if result.error_in_exec is not None or result.error_before_exec is not None:
            return
        stg_num, stg_label, cell_title = _extract_cell_stage_info(code, stage_re)
        eff_label = stg_label or cell_title or "Cell"

        # TẦNG 1 — UNIVERSAL CELL GUARD (chạy trên MỌI cell ngoài Stage 1, bất kể # @title đặt tên gì!):
        # Quét mọi bảng lệnh DataFrame mới được tạo/cập nhật trong cell để chặn lệnh mở ngoài phiên 01:05–23:55 / cuối tuần!
        if stg_num != 1 and "# skip session_guard" not in code:
            prev_ids = cell_clock.get("df_ids") or {}
            skip_prefixes = ("mt5_", "parity_", "diff_", "missed_", "extra_", "audit_")
            for _vn, _val in list(ip.user_ns.items()):
                if _vn.startswith("_") or _vn.lower().startswith(skip_prefixes):
                    continue
                if not isinstance(_val, pd.DataFrame) or len(_val) == 0:
                    continue
                if prev_ids.get(_vn) == id(_val):
                    continue
                if not any(c in _val.columns for c in ("Open_Time_UTC", "Open_Time", "Entry_Time", "OpenTime")):
                    continue

                # Chặn lệch cột schema (vd Open_Price=0.01 do gán nhầm Lot, hoặc Reason='CODE_3759')
                _schema_errs = []
                if "Open_Price" in _val.columns:
                    _op_med = float(pd.to_numeric(_val["Open_Price"], errors="coerce").median() or 0.0)
                    _bc_ref = ip.user_ns.get("bar_c") if ip.user_ns.get("bar_c") is not None else ip.user_ns.get("b_c")
                    if _bc_ref is not None and len(_bc_ref) > 0:
                        _bc_med = float(np.nanmedian(np.asarray(_bc_ref, dtype=np.float64)))
                        if _bc_med > 10.0 and (_op_med < _bc_med * 0.5 or _op_med > _bc_med * 1.5):
                            _schema_errs.append(f"`Open_Price` median={_op_med:.4f} lệch quá xa giá nến (~{_bc_med:.2f}) — nghi gán nhầm cột Lot!")
                if "Reason" in _val.columns:
                    _bad_code = _val["Reason"].astype(str).str.match(r"^CODE_\d{2,}$", na=False)
                    if bool(_bad_code.any()):
                        _ex = str(_val.loc[_bad_code, "Reason"].iloc[0])
                        _schema_errs.append(f"`Reason` chứa mã bất thường `{_ex}` — nghi lệch index tuple!")
                if _schema_errs:
                    _doc_sc = "Dùng `ea_core.exec_numba.sim_result_to_trades_df(res)` thay vì unpack tuple thủ công!"
                    display(HTML(
                        f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                        f"border-radius:6px;color:#ffa198;font-size:12.5px;'>"
                        f"<b style='color:#f85149;'>⛔ [STAGE6_CORRUPT_TRADE_SCHEMA — {eff_label} / {_vn}]</b><br>"
                        + "<br>".join(_schema_errs) + _validator_doc_html(_doc_sc) + "</div>"
                    ))
                    if strict:
                        raise RuntimeError(f"⛔ [STAGE6_CORRUPT_TRADE_SCHEMA — {eff_label} / {_vn}] " + " | ".join(_schema_errs))
                    break

                _cur_sym = str(ip.user_ns.get("SYMBOL") or ip.user_ns.get("symbol") or "").strip()
                ok_sess, det_sess = verify_trades_session_compliance(_val, df_name=_vn, stage_label=eff_label, symbol=_cur_sym)
                if not ok_sess:
                    doc_sess = _VALIDATOR_FIX_DOCS["CELL_TRADES_SESSION_VIOLATION"]
                    msg_sess = (
                        f"⛔ [CELL_TRADES_SESSION_VIOLATION — {eff_label}] {det_sess}\n\n"
                        f"📖 HƯỚNG DẪN SỬA NHANH:\n{doc_sess}"
                    )
                    display(HTML(
                        f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                        f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                        f"<b style='color:#f85149;'>⛔ LỆNH MỞ NGOÀI PHIÊN / CUỐI TUẦN ({eff_label} — {_vn})</b><br>"
                        f"{det_sess}"
                        f"{_validator_doc_html(doc_sess)}"
                        f"</div>"
                    ))
                    if strict:
                        raise RuntimeError(msg_sess)
                    break

            # TẦNG 1C — UNIVERSAL RF/PF ANOMALY SANITY WARNING (không chặn chạy, chỉ cảnh báo sớm Look-Ahead/Zero-Cost)
            for _vn, _val in list(ip.user_ns.items()):
                if _vn.startswith("_") or not isinstance(_val, pd.DataFrame) or len(_val) == 0:
                    continue
                if prev_ids.get(_vn) == id(_val):
                    continue
                _anom_ok, _anom_msg = check_rf_anomaly(_val, df_name=_vn, stage_label=eff_label)
                if not _anom_ok:
                    doc_an = _VALIDATOR_FIX_DOCS["SUSPICIOUS_RF_ANOMALY"]
                    display(HTML(
                        f"<div style='margin:10px 0;padding:10px 14px;background:#2d220a;border:1px solid #d29922;"
                        f"border-radius:6px;color:#f2cc60;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                        f"<b style='color:#d29922;'>⚠️ [SUSPICIOUS_RF_ANOMALY — {eff_label} / {_vn}] CẢNH BÁO HIỆU SUẤT CAO BẤT THƯỜNG:</b><br>"
                        f"{_anom_msg}"
                        f"{_validator_doc_html(doc_an)}"
                        f"</div>"
                    ))
                    break

            # TẦNG 1D — UNIVERSAL SET/MQ5 DOWNLOAD COLUMNS GUARD (chạy cho MỌI cell dù tiêu đề là Lab 4D, Stage 4 hay tên tùy ý!)
            if "# skip set_mq5_guard" not in code:
                try:
                    from . import ui as _eui_mq5
                    _ren_mq5_flag = bool(getattr(_eui_mq5, "_RENDERED_MQ5_IN_CELL", False))
                except Exception:
                    _ren_mq5_flag = False
                for _vn, _val in list(ip.user_ns.items()):
                    if _vn.startswith("_") or not isinstance(_val, pd.DataFrame) or len(_val) == 0:
                        continue
                    if prev_ids.get(_vn) == id(_val):
                        continue
                    _ok_u_mq5, _det_u_mq5 = verify_cell_df_has_mq5_with_set(
                        _val, df_name=_vn, rendered_mq5_in_cell=_ren_mq5_flag, stage_label=eff_label
                    )
                    if not _ok_u_mq5:
                        doc_sm = _VALIDATOR_FIX_DOCS["MISSING_SET_AND_MQ5_LINKS"]
                        msg_sm = (
                            f"⛔ [MISSING_SET_AND_MQ5_LINKS — {eff_label}] {_det_u_mq5}\n\n"
                            f"📖 HƯỚNG DẪN SỬA NHANH:\n{doc_sm}"
                        )
                        display(HTML(
                            f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                            f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                            f"<b style='color:#f85149;'>⛔ THIẾU CỘT DOWNLOAD .MQ5 ĐI KÈM .SET ({eff_label} — {_vn})</b><br>"
                            f"{_det_u_mq5}"
                            f"{_validator_doc_html(doc_sm)}"
                            f"</div>"
                        ))
                        if strict:
                            raise RuntimeError(msg_sm)
                        break

            # TẦNG 1D-2 — UNIVERSAL PER-ROW MQ5 AUDIT PASS & ZERO-SKELETON GATE (chặn cứng nếu BẤT KỲ dòng nào Audit Fail hoặc chỉ là skeleton!)
            if "# skip mq5_row_audit_guard" not in code:
                try:
                    from . import ui as _eui_aud
                    _mq5_fails = list(getattr(_eui_aud, "_MQ5_AUDIT_FAILURES_IN_CELL", []) or [])
                    _mq5_skels = list(getattr(_eui_aud, "_MQ5_SKELETONS_IN_CELL", []) or [])
                except Exception:
                    _mq5_fails, _mq5_skels = [], []

                if _mq5_fails:
                    _fail_preview = "\n".join(f"  - {x}" for x in _mq5_fails[:8])
                    _msg_af = (
                        f"⛔ [MQ5_ROW_AUDIT_FAILED — {eff_label}] Phát hiện {len(_mq5_fails)} dòng bị `⚠️ Audit Fail` khi sinh file `.mq5`! "
                        f"BẮT BUỘC sửa lỗi trong `ea_core/mq5_gen.py` cho mọi dòng PASS 10/10 luật Audit trước khi được qua:\n{_fail_preview}"
                    )
                    display(HTML(
                        f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                        f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                        f"<b style='color:#f85149;'>⛔ MQ5 ROW AUDIT FAILED ({eff_label} — {len(_mq5_fails)} dòng lỗi)</b><br>"
                        f"<pre style='margin:6px 0 0 0;white-space:pre-wrap;color:#ffdcd7;'>{_fail_preview}</pre>"
                        f"</div>"
                    ))
                    if strict:
                        raise RuntimeError(_msg_af)

                if _mq5_skels and "# skip skeleton_guard" not in code:
                    _skel_preview = "\n".join(f"  - {x}" for x in _mq5_skels[:8])
                    _msg_sk = (
                        f"⛔ [MQ5_SKELETON_FORBIDDEN — {eff_label}] Phát hiện {len(_mq5_skels)} dòng chỉ sinh ra `🧩 .mq5 (skeleton)` "
                        f"(chưa có preset 1:1 thực sự trong `ea_core/mq5_gen.py`)! "
                        f"Bảng vẫn hiển thị nhãn `.mq5 (skeleton)` để bạn kiểm tra, nhưng Validator CHẶN CỨNG không cho PASS cho tới khi bổ sung preset 1:1 hoàn chỉnh:\n{_skel_preview}"
                    )
                    display(HTML(
                        f"<div style='margin:10px 0;padding:10px 14px;background:#2b1d0b;border:1px solid #d29922;"
                        f"border-radius:6px;color:#f2cc60;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                        f"<b style='color:#d29922;'>⛔ PHÁT HIỆN .MQ5 SKELETON — CHẶN PASS ({eff_label} — {len(_mq5_skels)} dòng)</b><br>"
                        f"File <code>.mq5 (skeleton)</code> chưa có logic giao dịch thật. Bắt buộc bổ sung preset 1:1 vào <code>ea_core/mq5_gen.py</code> trước khi PASS:<br>"
                        f"<pre style='margin:6px 0 0 0;white-space:pre-wrap;color:#ffe69c;'>{_skel_preview}</pre>"
                        f"</div>"
                    ))
                    if strict:
                        raise RuntimeError(_msg_sk)

            # TẦNG 1E — UNIVERSAL REAL TIMESTAMP & GOVERNANCE GUARD (chặn cell né # @title Stage X để chạy backtest không timestamp/không Changelog!)
            if "# skip backtest_governance_guard" not in code:
                _ts_cols = {"open_time_utc", "open_time", "entry_time", "opentime", "close_time_utc", "close_time", "time", "timestamp"}
                _tick_idx_cols = {"starttick", "endtick", "tick_idx", "start_tick", "end_tick"}
                _bt_result_cols = {"cyclepnl", "balance", "equity", "net_profit", "net_usd", "pnl", "profit", "max_dd", "rf"}
                for _vn, _val in list(ip.user_ns.items()):
                    if _vn.startswith("_") or _vn.lower().startswith(skip_prefixes):
                        continue
                    if not isinstance(_val, pd.DataFrame) or len(_val) == 0:
                        continue
                    if prev_ids.get(_vn) == id(_val):
                        continue
                    _cols_l = {str(c).strip().lower() for c in _val.columns}
                    # 1E: Bảng lệnh/chu kỳ dùng StartTick/EndTick thay vì timestamp thật
                    if (_cols_l & _tick_idx_cols) and not (_cols_l & _ts_cols):
                        _doc_ts = (
                            "Bảng kết quả backtest BẮT BUỘC phải lưu cột thời gian thật `Open_Time_UTC` / `Close_Time_UTC` "
                            "từ `times_ms` của Stage 1 để Validator kiểm chứng Session Lock (01:05–23:55) & DATE_FROM..DATE_TO!"
                        )
                        display(HTML(
                            f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                            f"border-radius:6px;color:#ffa198;font-size:12.5px;'>"
                            f"<b style='color:#f85149;'>⛔ [MISSING_REAL_TIMESTAMPS — {eff_label} / {_vn}]</b><br>"
                            f"Bảng `{_vn}` chỉ chứa chỉ số tick (`StartTick`/`EndTick`) mà KHÔNG có cột timestamp thật (`Open_Time_UTC`/`Close_Time_UTC`)."
                            f"{_validator_doc_html(_doc_ts)}</div>"
                        ))
                        if strict:
                            raise RuntimeError(f"⛔ [MISSING_REAL_TIMESTAMPS — {eff_label} / {_vn}] {_doc_ts}")
                        break

                    # 1F: Cell đặt tiêu đề né `Stage X` nhưng vẫn sinh bảng kết quả backtest mà không dùng ui.render_table / append_stage_changelog
                    if stg_num is None and (_cols_l & _bt_result_cols) and len(_cols_l) >= 4:
                        try:
                            from . import ui as _eui_gov
                            _has_ui_tbl = bool(getattr(_eui_gov, "_RENDERED_TABLES_IN_CELL", []))
                            _last_cl = getattr(_eui_gov, "_LAST_CHANGELOG_RECORD", None) or {}
                            _has_cl = float(_last_cl.get("ts", 0.0) or 0.0) >= float(cell_clock.get("start_ts", 0.0))
                        except Exception:
                            _has_ui_tbl, _has_cl = False, False
                        if (not _has_ui_tbl) or (not _has_cl):
                            _doc_gov = (
                                "MỌI cell chạy mô phỏng / xuất bảng kết quả backtest (dù đặt `#@title Strategy:...` hay `Stage 2`) ĐỀU PHẢI:\n"
                                "  1) Lọc dữ liệu theo `DATE_FROM, DATE_TO = val.get_project_date_range(globals())`\n"
                                "  2) Hiển thị bảng bằng `h = ui.render_table(df, title=...)` (có cột `Set_File` -> tự sinh `MQ5_File`)\n"
                                "  3) Lưu log bằng `ui.append_stage_changelog(...)`"
                            )
                            display(HTML(
                                f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                                f"border-radius:6px;color:#ffa198;font-size:12.5px;'>"
                                f"<b style='color:#f85149;'>⛔ [BACKTEST_CELL_MISSING_GOVERNANCE — {eff_label} / {_vn}]</b><br>"
                                f"Cell sinh bảng kết quả backtest `{_vn}` nhưng né tiêu đề `Stage X` và thiếu `ui.render_table` ({_has_ui_tbl}) / `ui.append_stage_changelog` ({_has_cl})."
                                f"{_validator_doc_html(_doc_gov)}</div>"
                            ))
                            if strict:
                                raise RuntimeError(f"⛔ [BACKTEST_CELL_MISSING_GOVERNANCE — {eff_label} / {_vn}]\n{_doc_gov}")
                            break

        # TẦNG 2 — STAGE-SPECIFIC GUARDS (chỉ áp dụng cho các cell có # @title Stage 1..6)
        if stg_num is None and not stg_label:
            return

        # 1) Runtime Stage 2 Logic Audit Guard (bắt buộc chạy audit_stage2_trades có cột Audit & Chart)
        if (
            stg_num == 2
            and ("simulate_bar_signals" in code or "bar_sig" in code)
            and "# skip stage2_audit" not in code
        ):
            ok_aud, det_aud = verify_stage2_audit_ran(_LAST_STAGE2_AUDIT, ref_ts=cell_clock["start_ts"])
            if not ok_aud:
                doc_aud = _VALIDATOR_FIX_DOCS["MISSING_STAGE2_LOGIC_AUDIT"]
                msg_aud = f"⛔ [VALIDATOR AUDIT GUARD — {stg_label}] {det_aud}\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_aud}"
                display(HTML(
                    f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                    f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                    f"<b style='color:#f85149;'>⛔ {stg_label.upper()} THIẾU LOGIC AUDIT & CỘT CHART</b><br>"
                    f"{det_aud.replace(chr(10), '<br>')}"
                    f"{_validator_doc_html(doc_aud)}"
                    f"</div>"
                ))
                if strict:
                    raise RuntimeError(msg_aud)

        if "# skip append_stage_changelog" in code:
            return

        from . import ui as _eui
        last_w = getattr(_eui, "_LAST_CHANGELOG_WRITE", None)
        ren_ids = list(getattr(_eui, "_RENDERED_TABLES_IN_CELL", []) or [])
        proj_nb = ip.user_ns.get("PROJECT_NOTEBOOK")
        ok, detail = verify_changelog_written(
            last_w,
            ref_ts=cell_clock["start_ts"],
            stage_num=stg_num,
            project_notebook=proj_nb,
            rendered_tbl_ids=ren_ids,
            stage_label=stg_label,
        )
        if not ok:
            doc_txt = _VALIDATOR_FIX_DOCS["CHANGELOG_GUARD"]
            msg = f"⛔ [VALIDATOR CHANGELOG GUARD — {stg_label}] {detail}\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_txt}"
            display(HTML(
                f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                f"<b style='color:#f85149;'>⛔ THIẾU GHI CHANGELOG HTML ({stg_label})</b><br>"
                f"{detail.replace(chr(10), '<br>')}"
                f"{_validator_doc_html(doc_txt)}"
                f"</div>"
            ))
            if strict:
                raise RuntimeError(msg)

        # 3) Runtime Date-Range Enforcement: xác minh lệnh sinh ra thực sự nằm trong [date_from, date_to]
        if _REQUIRE_DATE_RANGE and stg_num is not None and stg_num >= 2 and "# skip date_range_guard" not in code:
            in_d = (last_w.get("inputs_dict") or {}) if isinstance(last_w, dict) else {}
            _d0 = next((str(in_d[k]).strip() for k in _DATE_FROM_NAMES if k in in_d and str(in_d[k] or "").strip()), "")
            _d1 = next((str(in_d[k]).strip() for k in _DATE_TO_NAMES if k in in_d and str(in_d[k] or "").strip()), "")
            if not _d0 or not _d1:
                _ns_d0, _ns_d1 = get_project_date_range(ip.user_ns)
                _d0 = _d0 or _ns_d0
                _d1 = _d1 or _ns_d1
            for _df_key in ("colab_trades_df", "trades_df", "trades_s6", "b1_oos_trades_df", "live_oos_trades_df"):
                if _df_key in code and isinstance(ip.user_ns.get(_df_key), pd.DataFrame) and len(ip.user_ns[_df_key]) > 0:
                    ok_dt, det_dt = verify_trades_within_date_range(
                        ip.user_ns[_df_key], _d0, _d1, stage_num=stg_num, df_name=_df_key, stage_label=stg_label
                    )
                    if not ok_dt:
                        doc_dt = _VALIDATOR_FIX_DOCS["TRADES_OUT_OF_DATE_RANGE"]
                        msg_dt = f"⛔ [VALIDATOR DATE-RANGE GUARD — {stg_label}] {det_dt}\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_dt}"
                        display(HTML(
                            f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                            f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                            f"<b style='color:#f85149;'>⛔ LỆNH NẰM NGOÀI KHOẢNG NGÀY KHAI BÁO ({stg_label})</b><br>"
                            f"{det_dt}"
                            f"{_validator_doc_html(doc_dt)}"
                            f"</div>"
                        ))
                        if strict:
                            raise RuntimeError(msg_dt)
                    break

        # 4) Runtime Registry DB Guard (Stage >= 2): bắt buộc EA hiện tại đã có bản ghi trong EA_Quant_Registry.db
        if stg_num is not None and stg_num >= 2 and "# skip registry_guard" not in code:
            if not _check_registry_db(ip.user_ns):
                reg_info = _registry_info(ip.user_ns)
                doc_reg = _VALIDATOR_FIX_DOCS["REGISTRY_DB_GUARD"]
                msg_reg = (
                    f"⛔ [VALIDATOR REGISTRY GUARD — {stg_label}] Chưa có bản ghi nào của EA hiện tại trong EA_Quant_Registry.db! "
                    f"({reg_info})\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_reg}"
                )
                display(HTML(
                    f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                    f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                    f"<b style='color:#f85149;'>⛔ THIẾU GHI REGISTRY DB ({stg_label})</b><br>"
                    f"{reg_info}"
                    f"{_validator_doc_html(doc_reg)}"
                    f"</div>"
                ))
                if strict:
                    raise RuntimeError(msg_reg)

        # 5) Stage 3 Global Champion Sync Guard (Option 2B):
        # Khi cell Stage 3/3B/3C... vừa promote Global Champion mới (cùng/dài khoảng ngày & RF cao hơn),
        # bắt buộc `colab_trades_df` trong RAM phải được cập nhật bằng `record_trades=True` của Champion đó!
        if stg_num == 3 and "# skip champion_sync_guard" not in code:
            champ_p = _LAST_PROMOTED_CHAMPION
            if isinstance(champ_p, dict) and float(champ_p.get("ts", 0.0)) >= cell_clock["start_ts"]:
                ok_sync, det_sync = verify_champion_trades_synced(ip.user_ns, champ_p)
                if not ok_sync:
                    doc_sync = _VALIDATOR_FIX_DOCS["STAGE3_CHAMPION_NOT_SYNCED"]
                    msg_sync = (
                        f"⛔ [STAGE3_CHAMPION_NOT_SYNCED — {stg_label}] {det_sync}\n\n"
                        f"📖 HƯỚNG DẪN SỬA NHANH:\n{doc_sync}"
                    )
                    display(HTML(
                        f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                        f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                        f"<b style='color:#f85149;'>⛔ CHAMPION MỚI CHƯA ĐƯỢC ĐỒNG BỘ VÀO colab_trades_df ({stg_label})</b><br>"
                        f"{det_sync}"
                        f"{_validator_doc_html(doc_sync)}"
                        f"</div>"
                    ))
                    if strict:
                        raise RuntimeError(msg_sync)

        # 6) Stage 2 & Stage 3 Set/MQ5 Download Columns Guard:
        # Mọi cell Stage 2 hoặc Stage 3 (3, 3B, 3C, 3E...) bắt buộc có ít nhất 1 bảng chứa cả link `.set` và `.mq5`!
        if stg_num in (2, 3) and "# skip set_mq5_guard" not in code:
            ok_sm, det_sm = verify_set_and_mq5_links(last_w, stage_label=stg_label)
            if not ok_sm:
                doc_sm = _VALIDATOR_FIX_DOCS["MISSING_SET_AND_MQ5_LINKS"]
                msg_sm = (
                    f"⛔ [MISSING_SET_AND_MQ5_LINKS — {stg_label}] {det_sm}\n\n"
                    f"📖 HƯỚNG DẪN SỬA NHANH:\n{doc_sm}"
                )
                display(HTML(
                    f"<div style='margin:10px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                    f"border-radius:6px;color:#ffa198;font-size:12.5px;font-family:Segoe UI,Arial,sans-serif;'>"
                    f"<b style='color:#f85149;'>⛔ THIẾU CỘT DOWNLOAD .SET / .MQ5 ({stg_label})</b><br>"
                    f"{det_sm}"
                    f"{_validator_doc_html(doc_sm)}"
                    f"</div>"
                ))
                if strict:
                    raise RuntimeError(msg_sm)

    _pre_check_cell._ea_guard_tag = _GUARD_TAG
    _post_check_cell._ea_guard_tag = _GUARD_TAG
    ip.events.register("pre_run_cell", _pre_check_cell)
    ip.events.register("post_run_cell", _post_check_cell)
    _CHANGELOG_GUARD_REGISTERED = True
    _swap_note = f" (hot-swapped {_removed} old hooks)" if _removed else ""
    print(
        f"✅ Stage 1 Guards đã bật{_swap_note}: AST Static Guard + Overlay Guard (ALLOW_NO_OVERLAYS={_ALLOW_NO_OVERLAYS}) "
        f"+ Stage 2 Modular & Logic Audit Guard (ALLOW_HARDCODED_STAGE2={_ALLOW_HARDCODED_STAGE2}) "
        f"+ GitHub Indicator Guard (ALLOW_CUSTOM_INDICATORS={_ALLOW_CUSTOM_INDICATORS}) "
        f"+ Date Range Guard (REQUIRE_DATE_RANGE={_REQUIRE_DATE_RANGE}, Range={_PROJECT_DATE_FROM}→{_PROJECT_DATE_TO}) "
        f"+ Runtime Changelog Guard (Stage 1→6)."
    )


enable_stage1_guards = enable_changelog_guard


# ---------------------------------------------------------------------------
# 1B. UNIFIED STAGE DATA GUARD (Kiểm soát phụ thuộc biến giữa các Stage)
# ---------------------------------------------------------------------------
def require_stage_data(
    ns: dict,
    *,
    required_all: Optional[List[str]] = None,
    required_any: Optional[List[str]] = None,
    stage_name: str = "Stage hiện tại",
    run_first: str = "Stage 1 → Stage 2 & 3",
    allow_empty_df: bool = False,
) -> None:
    """
    Kiểm tra tập trung các biến bắt buộc trong globals() trước khi chạy 1 Stage.
    Nếu thiếu (hoặc DataFrame rỗng), raise RuntimeError với thông báo chuẩn thống nhất.
    """
    req_all = list(required_all or [])
    req_any = list(required_any or [])

    def _ok(k: str) -> bool:
        if k not in ns or ns[k] is None:
            return False
        v = ns[k]
        if (not allow_empty_df) and isinstance(v, (pd.DataFrame, pd.Series)):
            return len(v) > 0
        if isinstance(v, str):
            return len(v.strip()) > 0
        return True

    missing_parts: List[str] = []
    missing_all = [k for k in req_all if not _ok(k)]
    if missing_all:
        missing_parts.append(", ".join(missing_all))

    if req_any and not any(_ok(k) for k in req_any):
        missing_parts.append(" hoặc ".join(req_any))

    if missing_parts:
        doc_txt = _VALIDATOR_FIX_DOCS["STAGE_DATA_GUARD"]
        msg = (
            f"[{stage_name}] Không tìm thấy dữ liệu bắt buộc: {' | '.join(missing_parts)}. "
            f"Hãy chạy lại {run_first} trước!\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_txt}"
        )
        try:
            display(HTML(
                f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
                f"border-radius:6px;color:#ffa198;font-size:13px;'>"
                f"<b style='color:#f85149;'>⛔ THIẾU STAGE TIÊN QUYẾT — {stage_name}</b><br>"
                f"Thiếu biến: <code>{' | '.join(missing_parts)}</code><br>"
                f"👉 Vui lòng chạy lại <b style='color:#ffd740;'>{run_first}</b> trước rồi chạy lại cell này."
                f"{_validator_doc_html(doc_txt)}"
                f"</div>"
            ))
        except Exception:
            pass
        raise RuntimeError(msg)


def ensure_stage_ready(
    ns: dict,
    *,
    stage_name: str = "Stage hiện tại",
    run_first: str = "Stage 1 → Stage 2 & 3",
    required_all: Optional[List[str]] = None,
    required_any: Optional[List[str]] = None,
    required_core_attrs: Optional[List[str]] = None,
    auto_refresh_core: bool = True,
    auto_load_stage1_ticks: bool = True,
    auto_runners: Optional[Dict[str, Callable[[], None]]] = None,
    git_ref: str = "main",
) -> None:
    """
    Chốt kiểm soát & tự phục hồi Stage tiên quyết:
      1. Kiểm tra API mới của `ea_core.validator` (`required_core_attrs`). Nếu thiếu -> thông báo
         cần Stage 1 và tự động `pip install --force-reinstall` + reload `ea_core` khi `auto_refresh_core=True`.
      2. Nếu thiếu Tick Data (`times_ms`, `bids`, `asks`) và `auto_load_stage1_ticks=True` -> thông báo
         và tự động chạy lại `bootstrap_stage1(...)` (Stage 1) để nạp vào `ns`.
      3. Nếu thiếu biến của Stage trước (`required_all` / `required_any`) và có `auto_runners` -> tự chạy
         runner tương ứng; nếu vẫn thiếu -> hiện khung đỏ báo rõ cần chạy Stage nào trước và dừng an toàn.
    """
    import importlib
    import subprocess
    import sys

    # 1. Kiểm tra phiên bản ea_core trên runtime (Stage 1 Core)
    req_attrs = list(required_core_attrs or ["assert_cross_table_consistency", "update_base_history"])
    missing_attrs = [a for a in req_attrs if not hasattr(sys.modules[__name__], a)]
    if missing_attrs:
        banner = (
            f"⚠️ [{stage_name}] Runtime đang dùng ea_core bản cũ (thiếu {', '.join(missing_attrs)} — "
            f"cần chạy lại Stage 1). "
            + ("Đang tự động nạp lại ea-quant-core từ GitHub..." if auto_refresh_core else "Hãy chạy lại Stage 1 trước!")
        )
        print(banner)
        if not auto_refresh_core:
            raise RuntimeError(banner)
        tok = ""
        try:
            from google.colab import userdata
            tok = (userdata.get("GH_TOKEN") or "").strip()
        except Exception:
            pass
        url = f"git+https://{tok + '@' if tok else ''}github.com/nguyentrict2021/ea-quant-core.git@{git_ref}"
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "--force-reinstall", "--no-cache-dir", "--no-deps", url,
        ])
        for mod_name in ("ea_core", "ea_core.colab_io", "ea_core.ui", "ea_core.validator", "ea_core.ai_lab", "ea_core.exec_numba", "ea_core.tick_parity"):
            if mod_name in sys.modules:
                importlib.reload(sys.modules[mod_name])
        print(f"✅ [{stage_name}] Đã tự động cập nhật & reload ea-quant-core@{git_ref}.")

    # 2. Tự động chạy lại bước nạp Tick Data (Stage 1) nếu bị thiếu trong RAM
    need_ticks = (
        auto_load_stage1_ticks
        and (
            ("times_ms" in (required_all or []))
            or (ns.get("times_ms") is None)
        )
    )
    if need_ticks and (ns.get("times_ms") is None or ns.get("bids") is None or ns.get("asks") is None):
        sym = str(ns.get("SYMBOL", "XAUUSD"))
        d0  = str(ns.get("START_DATE", "2024-01-01"))
        d1  = str(ns.get("END_DATE", "2026-12-31"))
        print(f"⚠️ [{stage_name}] Thiếu Tick Data trong RAM (chưa chạy Stage 1) → Tự động chạy lại Stage 1 ({sym} {d0}→{d1})...")
        from ea_core.colab_io import bootstrap_stage1
        t_ms, b_a, a_a = bootstrap_stage1(sym, d0, d1, False)
        ns["times_ms"], ns["bids"], ns["asks"] = t_ms, b_a, a_a

    # 3. Tự động chạy runner cho các biến còn thiếu (nếu notebook có đăng ký)
    if auto_runners:
        for var_name, runner_fn in auto_runners.items():
            v = ns.get(var_name)
            is_missing = (v is None) or (isinstance(v, (pd.DataFrame, pd.Series)) and len(v) == 0)
            if is_missing and callable(runner_fn):
                print(f"⚠️ [{stage_name}] Thiếu '{var_name}' → Đang tự động chạy lại bước tiên quyết...")
                runner_fn()

    # 4. Chốt kiểm tra cuối cùng qua require_stage_data (hiện khung đỏ + báo rõ Stage cần chạy trước)
    if required_all or required_any:
        require_stage_data(
            ns,
            required_all=required_all,
            required_any=required_any,
            stage_name=stage_name,
            run_first=run_first,
        )


# ---------------------------------------------------------------------------
# 2. QUẢN LÝ BASE & LỊCH SỬ CHUYỂN BASE (AUTO-PROMOTE CHAMPION)
# ---------------------------------------------------------------------------
def _base_hist_path(project_notebook: str, drive_root: str) -> str:
    proj_name = os.path.splitext(os.path.basename(project_notebook))[0]
    proj_dir = os.path.join(drive_root, proj_name)
    os.makedirs(proj_dir, exist_ok=True)
    return os.path.join(proj_dir, f"{proj_name}_base_history.json")


def update_base_history(
    project_notebook: str,
    candidate_row: dict,
    stage_label: str,
    baseline_fallback: Optional[dict] = None,
    min_trades_promote: int = 100,
    drive_root: str = "/content/drive/MyDrive/EA_Reports",
    force_reset: bool = False,
    fingerprint: Optional[str] = None,
    auto_reset_on_fingerprint_change: bool = False,
) -> Tuple[dict, bool, str]:
    """
    Quản lý Base hiện tại & tự động Promote khi ứng viên mới vượt đồng thời:
      Net_Profit ↑, RF ↑, Max_DD ↓ và Trades >= min_trades_promote.
    Hỗ trợ `fingerprint` để phát hiện Base cũ bị stale khi đổi logic/khung dữ liệu.
    """
    now_s = datetime.now(timezone.utc).strftime("%H:%M %d/%m/%Y")
    has_drive = os.path.exists("/content/drive/MyDrive")
    state_path = _base_hist_path(project_notebook, drive_root) if has_drive else None

    state = None
    fp_reset_note = ""
    if has_drive and (not force_reset) and state_path and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception:
            state = None

    if state and fingerprint is not None:
        saved_fp = state.get("fingerprint")
        if saved_fp != fingerprint:
            if auto_reset_on_fingerprint_change:
                fp_reset_note = f" (Auto-reset do đổi fingerprint: {saved_fp} → {fingerprint})"
                state = None
            else:
                state["fingerprint_mismatch"] = {"saved": saved_fp, "current": fingerprint}
        else:
            state.pop("fingerprint_mismatch", None)

    if not state or not state.get("current"):
        seed = baseline_fallback or candidate_row
        state = {
            "fingerprint": fingerprint,
            "current": {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in seed.items()},
            "history": [{
                "time": now_s,
                "stage": f"{stage_label} (Seed)",
                "from_plan": "NONE",
                "to_plan": str(seed["Plan"]),
                "net": float(seed["Net_Profit"]),
                "dd": float(seed["Max_DD"]),
                "rf": float(seed["RF"]),
                "trades": int(seed["Trades"]),
                "reason": "Khởi tạo Base đầu tiên cho project." + fp_reset_note,
            }],
        }
        if has_drive and state_path:
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)

    cur = state["current"]
    net_ok = float(candidate_row["Net_Profit"]) > float(cur["Net_Profit"])
    rf_ok  = float(candidate_row["RF"]) > float(cur["RF"])
    dd_ok  = float(candidate_row["Max_DD"]) < float(cur["Max_DD"])
    tr_ok  = int(candidate_row["Trades"]) >= int(min_trades_promote)

    if net_ok and rf_ok and dd_ok and tr_ok:
        d_net = float(candidate_row["Net_Profit"]) - float(cur["Net_Profit"])
        d_dd  = float(candidate_row["Max_DD"]) - float(cur["Max_DD"])
        d_rf  = float(candidate_row["RF"]) - float(cur["RF"])
        reason = (
            f"Vượt cả 3 tiêu chí: Net +{d_net:.2f}, Max_DD {d_dd:.2f}, "
            f"RF +{d_rf:.3f} (Trades={int(candidate_row['Trades'])})"
        )
        state["history"].insert(0, {
            "time": now_s,
            "stage": stage_label,
            "from_plan": str(cur["Plan"]),
            "to_plan": str(candidate_row["Plan"]),
            "net": float(candidate_row["Net_Profit"]),
            "dd": float(candidate_row["Max_DD"]),
            "rf": float(candidate_row["RF"]),
            "trades": int(candidate_row["Trades"]),
            "reason": reason,
        })
        state["current"] = {
            k: (float(v) if isinstance(v, (int, float, np.number)) else v)
            for k, v in candidate_row.items()
        }
        if fingerprint is not None:
            state["fingerprint"] = fingerprint
            state.pop("fingerprint_mismatch", None)
        if has_drive and state_path:
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        return state, True, reason

    return state, False, ""


def assert_cross_table_consistency(
    ab_df: Optional[pd.DataFrame] = None,
    base_state: Optional[dict] = None,
    summary_metrics: Optional[dict] = None,
    strict: bool = True,
    tol_float: float = 0.02,
    stage_label: str = "Stage",
) -> Tuple[bool, List[str], str]:
    """
    Cơ quan Kiểm soát đối chiếu chéo giữa các bảng trước khi Stage được PASS:
      1. Fingerprint Parity: phát hiện Base cũ bị stale do đổi logic/dữ liệu.
      2. Same-Plan Metric Parity: nếu Plan của Base hiện tại có mặt trong `ab_df`,
         Net_Profit / Max_DD / RF / Trades bắt buộc phải khớp nhau.
      3. Delta Math Parity: kiểm tra ΔNet_vs_A, ΔDD_vs_A, ΔRF_vs_A trong `ab_df`.
      4. Summary-to-Base Parity: kiểm tra `summary_metrics` khớp `base_state['current']`.
    Trả về (passed, issues, badge_html). Nếu strict=True và có lỗi sẽ raise RuntimeError.
    """
    issues: List[str] = []

    # 1. Fingerprint stale check
    if isinstance(base_state, dict) and base_state.get("fingerprint_mismatch"):
        fm = base_state["fingerprint_mismatch"]
        issues.append(
            f"[STALE_BASE_FINGERPRINT] Base cũ trên Drive thuộc fingerprint='{fm.get('saved')}' "
            f"khác lần chạy hiện tại='{fm.get('current')}'. Hãy bật FORCE_RESET_BASE=True hoặc xóa base_history.json cũ."
        )

    # 2. Same-Plan Metric Parity (ab_df vs base_state['current'])
    if isinstance(ab_df, pd.DataFrame) and len(ab_df) > 0 and isinstance(base_state, dict) and base_state.get("current"):
        cur = base_state["current"]
        cur_plan = str(cur.get("Plan", ""))
        if "Plan" in ab_df.columns and cur_plan:
            hit = ab_df[ab_df["Plan"].astype(str) == cur_plan]
            if len(hit) > 0:
                row = hit.iloc[0]
                for col, is_int in (("Net_Profit", False), ("Max_DD", False), ("RF", False), ("Trades", True)):
                    if col in row and col in cur:
                        v_tbl = float(row[col])
                        v_cur = float(cur[col])
                        diff = abs(v_tbl - v_cur)
                        if (is_int and int(round(diff)) != 0) or ((not is_int) and diff > tol_float):
                            issues.append(
                                f"[CROSS_TABLE_MISMATCH] Plan '{cur_plan}' lệch cột {col}: "
                                f"Bảng hiện tại={v_tbl} vs Lịch sử Base={v_cur} (Δ={v_tbl - v_cur:+.3f}). "
                                f"Base cũ đang bị stale — hãy bật FORCE_RESET_BASE=True."
                            )

    # 3. Delta Math Parity inside ab_df
    if isinstance(ab_df, pd.DataFrame) and len(ab_df) > 0 and "ΔNet_vs_A" in ab_df.columns:
        base_rows = ab_df[ab_df["Plan"].astype(str).str.startswith("A_Base")] if "Plan" in ab_df.columns else ab_df.iloc[:1]
        b_row = base_rows.iloc[0] if len(base_rows) > 0 else ab_df.iloc[0]
        for idx_r, r in ab_df.iterrows():
            for metric_c, delta_c in (("Net_Profit", "ΔNet_vs_A"), ("Max_DD", "ΔDD_vs_A"), ("RF", "ΔRF_vs_A")):
                if metric_c in ab_df.columns and delta_c in ab_df.columns:
                    exp_d = float(r[metric_c]) - float(b_row[metric_c])
                    got_d = float(r[delta_c])
                    if abs(exp_d - got_d) > tol_float:
                        issues.append(
                            f"[DELTA_MATH_ERROR] Dòng '{r.get('Plan', idx_r)}' cột {delta_c}={got_d} "
                            f"không khớp {metric_c} - Base ({exp_d:.3f})."
                        )

    # 4. Summary-to-Base Parity
    if isinstance(summary_metrics, dict) and isinstance(base_state, dict) and base_state.get("current"):
        cur = base_state["current"]
        pairs = (("Net_USD", "Net_Profit"), ("Net_Profit", "Net_Profit"), ("Max_DD", "Max_DD"), ("RF", "RF"), ("Trades", "Trades"))
        for sk, ck in pairs:
            if sk in summary_metrics and ck in cur:
                sv, cv = float(summary_metrics[sk]), float(cur[ck])
                if abs(sv - cv) > tol_float:
                    issues.append(
                        f"[SUMMARY_MISMATCH] summary_metrics['{sk}']={sv} khác Base['{ck}']={cv}."
                    )

    passed = (len(issues) == 0)
    if passed:
        badge_html = (
            f"<div style='margin:8px 0;padding:8px 12px;background:#0d1f14;border:1px solid #2ea043;"
            f"border-radius:6px;color:#3fb950;font-size:12.5px;font-weight:600;'>"
            f"✅ VALIDATOR CROSS-TABLE CONSISTENCY: PASS — Tất cả bảng, Lịch sử Base và Summary khớp 100% ({stage_label})."
            f"</div>"
        )
    else:
        doc_txt = _VALIDATOR_FIX_DOCS["CROSS_TABLE_GUARD"]
        li_html = "".join(f"<li style='margin:3px 0;'>{it}</li>" for it in issues)
        badge_html = (
            f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
            f"border-radius:6px;color:#ffa198;font-size:12.5px;'>"
            f"<b style='color:#f85149;'>⛔ VALIDATOR CROSS-TABLE CONSISTENCY: FAIL ({len(issues)} lỗi — {stage_label})</b>"
            f"<ul style='margin:6px 0 0 18px;padding:0;'>{li_html}</ul>"
            f"{_validator_doc_html(doc_txt)}"
            f"</div>"
        )
        if strict:
            try:
                display(HTML(badge_html))
            except Exception:
                pass
            raise RuntimeError(
                f"⛔ VALIDATOR BLOCKED STAGE PASS ({stage_label}) — phát hiện {len(issues)} lỗi lệch số liệu giữa các bảng:\n"
                + "\n".join(f"  - {it}" for it in issues)
                + f"\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_txt}"
            )

    return passed, issues, badge_html


def render_base_history_html(base_state: dict, min_trades_promote: int = 100) -> str:
    """Render bảng lịch sử chuyển Base chuẩn dark-mode."""
    rows_h = []
    for h in base_state.get("history", []):
        rows_h.append(
            f"<tr>"
            f"<td style='text-align:left;white-space:nowrap;color:#8b949e;'>{h['time']}</td>"
            f"<td style='text-align:left;white-space:nowrap;'>{h['stage']}</td>"
            f"<td style='text-align:left;white-space:nowrap;color:#f85149;'>{h['from_plan']}</td>"
            f"<td style='text-align:left;white-space:nowrap;color:#3fb950;font-weight:700;'>→ {h['to_plan']}</td>"
            f"<td style='text-align:right;white-space:nowrap;'>{h['net']:.2f}</td>"
            f"<td style='text-align:right;white-space:nowrap;'>{h['dd']:.2f}</td>"
            f"<td style='text-align:right;white-space:nowrap;'>{h['rf']:.3f}</td>"
            f"<td style='text-align:right;white-space:nowrap;'>{h['trades']}</td>"
            f"<td style='text-align:left;color:#ffd740;'>{h['reason']}</td>"
            f"</tr>"
        )
    return f"""
<div style="margin-top:10px;background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:10px 12px;">
  <div style="font-size:12.5px;font-weight:700;color:#ffd740;margin-bottom:6px;">
    🏆 LỊCH SỬ CHUYỂN BASE (Auto-Promote khi: Net ↑, RF ↑, Max_DD ↓ & Trades ≥ {min_trades_promote})
  </div>
  <div style="overflow-x:auto;">
    <table class="ea-ui-tbl" style="font-size:12px;">
      <thead>
        <tr>
          <th>Thời gian</th><th>Stage</th><th>Base cũ</th><th>Base mới</th>
          <th>Net</th><th>Max_DD</th><th>RF</th><th>Trades</th><th>Lý do chuyển mẫu</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_h)}</tbody>
    </table>
  </div>
</div>
"""


# ---------------------------------------------------------------------------
# 3. EXPERIMENT TRACKER (Hybrid Schema: Cột cố định + Params_JSON mở)
# ---------------------------------------------------------------------------
def log_experiment(
    ea_name: str,
    symbol: str,
    tf: str,
    exp_id: str,
    metrics: Dict[str, Any],
    *,
    category: str = "LAB",
    is_base: bool = False,
    params: Optional[Dict[str, Any]] = None,
    note: str = "",
    decision: str = "TEST",
    csv_path: Optional[str] = None,
) -> str:
    """Ghi hoặc cập nhật (upsert) 1 phương án A/B/C vào file CSV thí nghiệm dùng chung.
    Khóa chống trùng: (EA_Name, TF, Exp_ID).
    """
    path = get_experiments_csv_path(csv_path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    row = {
        "EA_Name": str(ea_name),
        "Symbol": str(symbol),
        "TF": str(tf),
        "Exp_ID": str(exp_id),
        "Category": str(category).upper(),
        "Is_Base": bool(is_base),
        "Net_Profit": round(float(metrics.get("Net_Profit", 0.0)), 2),
        "Max_DD": round(float(metrics.get("Max_DD", 0.0)), 2),
        "RF": round(float(metrics.get("RF", 0.0)), 3),
        "PF": round(float(metrics.get("PF", 0.0)), 3),
        "Trades": int(metrics.get("Trades", 0)),
        "Winrate": round(float(metrics.get("Winrate", 0.0)), 2),
        "Params_JSON": json.dumps(params or {}, ensure_ascii=False, sort_keys=True),
        "Note": str(note),
        "Decision": str(decision).upper(),
        "Updated_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }

    new_df = pd.DataFrame([row])
    if os.path.exists(path):
        old_df = pd.read_csv(path)
        mask = (
            (old_df["EA_Name"].astype(str) == row["EA_Name"])
            & (old_df["TF"].astype(str) == row["TF"])
            & (old_df["Exp_ID"].astype(str) == row["Exp_ID"])
        )
        if is_base:
            ea_tf_mask = (old_df["EA_Name"].astype(str) == row["EA_Name"]) & (old_df["TF"].astype(str) == row["TF"])
            old_df.loc[ea_tf_mask, "Is_Base"] = False
        merged = pd.concat([old_df[~mask], new_df], ignore_index=True)
    else:
        merged = new_df

    merged.to_csv(path, index=False, encoding="utf-8-sig")

    d_from, d_to, span_days = _extract_dates_from_params(params)
    rec = {
        "exp_id": str(exp_id),
        "ea_name": str(ea_name),
        "tf": str(tf),
        "category": str(category).upper(),
        "is_base": bool(is_base),
        "rf": row["RF"],
        "pf": row["PF"],
        "net_profit": row["Net_Profit"],
        "max_dd": row["Max_DD"],
        "trades": row["Trades"],
        "winrate": row["Winrate"],
        "date_from": d_from,
        "date_to": d_to,
        "span_days": int(span_days),
        "params": dict(params or {}),
        "note": str(note),
    }
    _STAGE3_REGISTRY[str(exp_id)] = rec

    # Auto-Promote Global Champion (Net_Profit > 0, Trades >= 30, RF cao hon;
    # KHONG BAO GIO cho phep ban ngan ngay hon ghi de ban dai ngay hon!)
    global _LAST_PROMOTED_CHAMPION
    if row["Net_Profit"] > 0.0 and row["Trades"] >= _MIN_CHAMPION_TRADES:
        ckey = f"{ea_name}|{tf}"
        prev = _GLOBAL_CHAMPION_BY_KEY.get(ckey)
        should_promote = False
        if prev is None:
            should_promote = True
        else:
            prev_span = int(prev.get("span_days", 0))
            prev_rf = float(prev.get("rf", -1e9))
            prev_net = float(prev.get("net_profit", -1e9))
            if span_days > prev_span:
                should_promote = True
            elif span_days == prev_span:
                if (row["RF"] > prev_rf) or (row["RF"] == prev_rf and row["Net_Profit"] > prev_net):
                    should_promote = True
            else:
                # span_days < prev_span -> TUYET DOI KHONG GHI DE Champion dai ngay hon!
                if row["RF"] > prev_rf:
                    print(
                        f"ℹ️ [SKIP PROMOTE] '{exp_id}' ({d_from}→{d_to}, {span_days} ngày, RF={row['RF']:.3f}) "
                        f"ngắn hơn Global Champion '{prev['exp_id']}' ({prev.get('date_from')}→{prev.get('date_to')}, "
                        f"{prev_span} ngày, RF={prev_rf:.3f}) — giữ nguyên Global Champion, chỉ lưu vào Registry cho Stage 4."
                    )

        if should_promote:
            promoted_rec = dict(rec)
            promoted_rec["ts"] = datetime.now(timezone.utc).timestamp()
            _GLOBAL_CHAMPION_BY_KEY[ckey] = promoted_rec
            _LAST_PROMOTED_CHAMPION = promoted_rec
            # Tự động đồng bộ vào *_base_history.json (nếu có)
            try:
                update_base_history(
                    project_notebook=f"{ea_name}.ipynb",
                    candidate_row={
                        "Plan": str(exp_id),
                        "RF": row["RF"],
                        "Net_Profit": row["Net_Profit"],
                        "Max_DD": row["Max_DD"],
                        "PF": row["PF"],
                        "Trades": row["Trades"],
                        "Winrate": row["Winrate"],
                    },
                    source_stage=str(category).upper(),
                    fingerprint=f"span{span_days}d|{d_from}|{d_to}|{ea_name}|{tf}",
                    min_trades=_MIN_CHAMPION_TRADES,
                )
            except Exception:
                pass

    return path


def verify_champion_trades_synced(
    ns: dict,
    champ: Optional[Dict[str, Any]],
    *,
    pnl_tol: float = 1.5,
) -> Tuple[bool, str]:
    """
    Xác minh `colab_trades_df` trong `ns` có khớp số lệnh & tổng PnL với Global Champion `champ` hay không.
    Dùng chung cho cả Stage 3 `_post_check_cell` và Stage 6 `run_stage6_standard`.
    """
    if not isinstance(champ, dict):
        return True, "OK"

    exp_id = str(champ.get("exp_id") or champ.get("Plan") or "Champion")
    exp_trades = int(champ.get("trades", champ.get("Trades", 0)) or 0)
    exp_net = float(champ.get("net_profit", champ.get("Net_Profit", 0.0)) or 0.0)
    exp_rf = float(champ.get("rf", champ.get("RF", 0.0)) or 0.0)

    df = ns.get("colab_trades_df")
    if not isinstance(df, pd.DataFrame) or len(df) == 0:
        return False, (
            f"Global Champion '{exp_id}' (RF={exp_rf:.3f}, Net=${exp_net:.2f}, {exp_trades} lệnh) "
            f"nhưng `colab_trades_df` trong RAM đang rỗng! Hãy chạy lại `record_trades=True` với `champ['params']`."
        )

    actual_trades = len(df)
    pnl_col = "PnL" if "PnL" in df.columns else ("Profit" if "Profit" in df.columns else None)
    actual_net = float(df[pnl_col].sum()) if pnl_col else 0.0

    trades_ok = (exp_trades <= 0) or (actual_trades == exp_trades)
    net_ok = (pnl_col is None) or (abs(actual_net - exp_net) <= pnl_tol)

    if not trades_ok or not net_ok:
        return False, (
            f"Global Champion mới là '{exp_id}' (RF={exp_rf:.3f}, Net=${exp_net:.2f}, {exp_trades} lệnh, "
            f"{champ.get('date_from','')}→{champ.get('date_to','')}), nhưng `colab_trades_df` trong RAM đang giữ "
            f"dữ liệu CŨ ({actual_trades} lệnh, Net=${actual_net:.2f})! "
            f"Hãy chạy lại 1 lần `record_trades=True` cho '{exp_id}' và gán vào `colab_trades_df`."
        )
    return True, f"Khớp Global Champion '{exp_id}' ({actual_trades} lệnh, Net=${actual_net:.2f})."


def verify_set_and_mq5_links(
    last_write: Optional[Dict[str, Any]],
    *,
    stage_label: str = "Stage 3",
) -> Tuple[bool, str]:
    """
    Xác minh cell Stage 2 / Stage 3 có ít nhất 1 bảng chứa cả link tải `.set` và `.mq5`
    (kiểm tra từ metadata `_LAST_CHANGELOG_WRITE` do `eui.append_stage_changelog` ghi nhận).
    """
    if not isinstance(last_write, dict):
        return False, f"{stage_label} chưa ghi Changelog HTML chứa bảng kết quả có cột .set và .mq5!"
    has_set = bool(last_write.get("has_set_link"))
    has_mq5 = bool(last_write.get("has_mq5_link"))
    missing = []
    if not has_set:
        missing.append("cột tải `.set` (`Set_File` / `Setting`)")
    if not has_mq5:
        missing.append("cột tải `.mq5` (`MQ5_File`)")
    if missing:
        return False, (
            f"Bảng kết quả {stage_label} đang thiếu {' và '.join(missing)}! "
            f"Hãy thêm cột `Set_File = eui.make_set_link(...)` vào bảng tổng hợp (khi có `Set_File`, "
            f"`eui.render_table(df)` sẽ tự động sinh thêm cột `MQ5_File` ngay bên cạnh)."
        )
    return True, f"{stage_label} đã có đủ cột tải `.set` và `.mq5`."


def load_experiments(
    ea_name: Optional[str] = None,
    tf: Optional[str] = None,
    csv_path: Optional[str] = None,
) -> pd.DataFrame:
    path = get_experiments_csv_path(csv_path)
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    if ea_name:
        df = df[df["EA_Name"].astype(str) == str(ea_name)]
    if tf:
        df = df[df["TF"].astype(str) == str(tf)]
    return df.reset_index(drop=True)


def plot_experiments_compare(
    ea_name: str,
    tf: Optional[str] = None,
    csv_path: Optional[str] = None,
    save_png: Optional[str] = None,
    show_table: bool = True,
) -> pd.DataFrame:
    """Vẽ 2 biểu đồ so sánh trực quan các phương án A/B/C so với BASE:
    1. Cột ngang ΔRF so với BASE.
    2. Scatter Max_DD (X) vs Net_Profit (Y).
    """
    df = load_experiments(ea_name=ea_name, tf=tf, csv_path=csv_path)
    if df.empty:
        print(f"ℹ️ [Experiments] Chưa có bản ghi nào cho [{ea_name}] trong {get_experiments_csv_path(csv_path)}")
        return df

    base_rows = df[df["Is_Base"].astype(str).str.lower() == "true"]
    base = base_rows.iloc[0] if not base_rows.empty else df.iloc[0]
    base_rf = float(base["RF"])
    base_net = float(base["Net_Profit"])
    base_dd = float(base["Max_DD"])

    df = df.copy()
    df["ΔRF_vs_Base"] = np.round(df["RF"].astype(float) - base_rf, 3)
    df["ΔNet_vs_Base"] = np.round(df["Net_Profit"].astype(float) - base_net, 2)
    df["ΔDD_vs_Base"] = np.round(df["Max_DD"].astype(float) - base_dd, 2)

    df_plot = df.sort_values("ΔRF_vs_Base", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, max(4.2, 0.55 * len(df_plot) + 2.2)), facecolor="#0d1117")
    ax1.set_facecolor("#161b22")
    ax2.set_facecolor("#161b22")

    colors = []
    for _, r in df_plot.iterrows():
        if str(r["Exp_ID"]) == str(base["Exp_ID"]):
            colors.append("#ffd740")
        elif r["ΔRF_vs_Base"] >= 0:
            colors.append("#00e676")
        else:
            colors.append("#ff5252")

    ax1.barh(df_plot["Exp_ID"].astype(str), df_plot["ΔRF_vs_Base"], color=colors, height=0.58)
    ax1.axvline(0.0, color="#8b949e", ls="--", lw=1.0)
    ax1.set_title(f"ΔRF so với BASE [{base['Exp_ID']}] (RF={base_rf:.3f})", color="#ffd740", fontsize=11, fontweight="bold")
    ax1.set_xlabel("ΔRF (lớn hơn 0 là tốt hơn Base)", color="#c9d1d9", fontsize=9)
    ax1.tick_params(colors="#e6edf3", labelsize=8.5)
    ax1.grid(axis="x", color="#30363d", alpha=0.5)
    for i, (_, r) in enumerate(df_plot.iterrows()):
        x_val = float(r["ΔRF_vs_Base"])
        ha = "left" if x_val >= 0 else "right"
        pad = 0.02 if x_val >= 0 else -0.02
        ax1.text(x_val + pad, i, f"{x_val:+.3f} (RF={r['RF']:.2f})", color="#e6edf3", va="center", ha=ha, fontsize=7.8)

    for _, r in df.iterrows():
        is_b = str(r["Exp_ID"]) == str(base["Exp_ID"])
        is_final = str(r["Decision"]).upper() == "FINAL_MQ5"
        c = "#ffd740" if is_b else ("#00e5ff" if is_final else ("#00e676" if float(r["RF"]) >= base_rf else "#ff5252"))
        sz = 160 if (is_b or is_final) else 95
        marker = "*" if is_final else "o"
        ax2.scatter(float(r["Max_DD"]), float(r["Net_Profit"]), s=sz, color=c, marker=marker, edgecolors="#e6edf3", linewidths=0.8, zorder=5)
        ax2.annotate(
            f"{r['Exp_ID']}\n(RF={r['RF']:.2f})",
            (float(r["Max_DD"]), float(r["Net_Profit"])),
            xytext=(6, 4),
            textcoords="offset points",
            color="#e6edf3",
            fontsize=7.6,
        )
    ax2.set_title("Max DD ($) vs Net Profit ($) — Góc trên-trái là tối ưu", color="#00e5ff", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Max Drawdown ($) — Càng nhỏ càng tốt", color="#c9d1d9", fontsize=9)
    ax2.set_ylabel("Net Profit ($) — Càng cao càng tốt", color="#c9d1d9", fontsize=9)
    ax2.tick_params(colors="#e6edf3", labelsize=8.5)
    ax2.grid(color="#30363d", alpha=0.5)

    fig.suptitle(f"SO SÁNH PHƯƠNG ÁN A/B/C — {ea_name}" + (f" ({tf})" if tf else ""), color="#e6edf3", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if save_png:
        os.makedirs(os.path.dirname(save_png) or ".", exist_ok=True)
        fig.savefig(save_png, dpi=125, facecolor="#0d1117")
    plt.show()
    plt.close(fig)

    best_row = df.sort_values("RF", ascending=False).iloc[0]
    finals = df[df["Decision"].astype(str).str.upper() == "FINAL_MQ5"]
    final_txt = (
        f" | Chốt MQ5: {finals.iloc[0]['Exp_ID']} (RF={finals.iloc[0]['RF']:.3f})"
        if not finals.empty else ""
    )
    print(f"🏆 Best RF: {best_row['Exp_ID']} (RF={best_row['RF']:.3f}, ΔRF={best_row['ΔRF_vs_Base']:+.3f} vs {base['Exp_ID']}){final_txt}")

    if show_table:
        show_cols = [c for c in ["Exp_ID", "Category", "Decision", "Net_Profit", "Max_DD", "RF", "PF", "Trades", "Winrate", "ΔNet_vs_Base", "ΔDD_vs_Base", "ΔRF_vs_Base", "Note"] if c in df.columns]
        try:
            from . import ui
            ui.render_table(
                df[show_cols].sort_values("RF", ascending=False),
                title=f"📊 EXPERIMENT TRACKER — {ea_name}",
                subtitle=f"File chung: {get_experiments_csv_path(csv_path)} | Base: {base['Exp_ID']}",
                left_cols=["Exp_ID", "Category", "Decision", "Note"],
                wrap_cols=["Note"],
            )
        except Exception:
            print(df[show_cols].sort_values("RF", ascending=False).to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# 4. CÁC HÀM KIỂM TRA PIPELINE & REGISTRY
# ---------------------------------------------------------------------------
def _check_drive_write(ns: dict) -> bool:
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
        counts[sub] = sum(1 for fn in os.listdir(d) if fn.lower().endswith(exts)) if os.path.isdir(d) else 0
    return ", ".join(f"{k}:{v}" for k, v in counts.items())


def _find_html_pdf(ns: dict):
    html_files, pdf_files = [], []
    res_s6 = ns.get("res_s6")
    if isinstance(res_s6, dict):
        hp, pp = res_s6.get("html_path"), res_s6.get("pdf_path")
        if hp and os.path.isfile(hp):
            html_files.append(hp)
        if pp and os.path.isfile(pp):
            pdf_files.append(pp)
    for k, target in [("html_path", html_files), ("pdf_path", pdf_files)]:
        p = ns.get(k)
        if p and os.path.isfile(p) and p not in target:
            target.append(p)
    pdir = ns.get("PROJECT_DIR")
    if pdir and os.path.isdir(pdir):
        rdir = os.path.join(pdir, "reports")
        if os.path.isdir(rdir):
            for fn in os.listdir(rdir):
                fp = os.path.join(rdir, fn)
                if os.path.isfile(fp):
                    low = fn.lower()
                    if low.endswith(".html") and fp not in html_files:
                        html_files.append(fp)
                    elif low.endswith(".pdf") and fp not in pdf_files:
                        pdf_files.append(fp)
    return html_files, pdf_files


def _check_html_pdf_ready(ns: dict) -> bool:
    h, p = _find_html_pdf(ns)
    return len(h) > 0 and len(p) > 0


def _html_pdf_info(ns: dict) -> str:
    h, p = _find_html_pdf(ns)
    return f"HTML: {len(h)} file | PDF: {len(p)} file"


def _check_registry_db(ns: dict) -> bool:
    try:
        from .colab_io import get_registry_db
        db_path = ns.get("REGISTRY_DB") or get_registry_db()
    except Exception:
        db_path = ns.get("REGISTRY_DB") or "/content/drive/MyDrive/EA_Reports/EA_Quant_Registry.db"
    if not db_path or not os.path.exists(db_path):
        return False
    try:
        with sqlite3.connect(db_path) as con:
            tbl = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='backtest_runs'").fetchone()
            if not tbl:
                return False
            ea = ns.get("EA_NAME") or ns.get("PROJECT_NAME")
            if ea:
                cnt = con.execute("SELECT COUNT(*) FROM backtest_runs WHERE ea_name = ?", (str(ea),)).fetchone()[0]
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
            ea_cnt = con.execute("SELECT COUNT(*) FROM backtest_runs WHERE ea_name = ?", (str(ea),)).fetchone()[0] if ea else total
        return f"DB OK | Tổng: {total} runs | {ea}: {ea_cnt} runs"
    except Exception as exc:
        return f"Lỗi đọc DB: {exc}"


def upsert_master_csv(ns: dict, status_df: pd.DataFrame) -> str:
    csv_path = _get_master_csv_path(ns)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    ea_name = str(ns.get("EA_NAME") or ns.get("PROJECT_NAME") or "Unknown_EA")
    res_s6 = ns.get("res_s6") if isinstance(ns.get("res_s6"), dict) else {}
    metrics = res_s6.get("metrics") or {}
    pass_cnt = int((status_df["Trạng thái"] == "✅ PASS").sum())
    miss_req = int((status_df["Trạng thái"] == "❌ MISSING").sum())
    missing_list = status_df.loc[status_df["Trạng thái"] == "❌ MISSING", "Stage"].tolist()
    row = {
        "EA_Name": ea_name, "Symbol": str(ns.get("SYMBOL", "")), "TF": str(ns.get("TARGET_TF", "")),
        "Passed": f"{pass_cnt}/{len(status_df)}",
        "Missing_Required": ", ".join(missing_list) if missing_list else "NONE",
        "Verdict": "PASS" if miss_req == 0 else "INCOMPLETE",
        "Net_Profit": metrics.get("Net_Profit", ""), "Max_DD": metrics.get("Max_DD", ""),
        "RF": metrics.get("RF", ""), "PF": metrics.get("PF", ""), "Trades": metrics.get("Trades", ""),
        "Updated_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    new_df = pd.DataFrame([row])
    if os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path)
        merged = pd.concat([old_df[old_df["EA_Name"] != ea_name], new_df], ignore_index=True)
    else:
        merged = new_df
    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return csv_path


PIPELINE_STAGES: List[Dict[str, Any]] = [
    {"stage": "Stage 1", "name": "Bootstrap & Tick Data", "required": True, "vars_any": [], "vars_all": ["times_ms", "bids", "asks", "PROJECT_DIR"], "hint": "Chạy bootstrap_stage1() để nạp tick & tạo thư mục project trên Drive."},
    {"stage": "Stage 2", "name": "Strategy Simulation", "required": True, "vars_any": ["colab_trades_df"], "vars_all": [], "hint": "Chạy mô phỏng chiến lược để tạo colab_trades_df."},
    {"stage": "Stage 3", "name": "A/B Lab & Filter Sweep", "required": True, "vars_any": ["ab_df", "ab_results_df", "lab_df", "summary"], "vars_all": [], "hint": "Chạy so sánh A/B hoặc tối ưu biến thể."},
    {"stage": "Stage 4 (AI)", "name": "Meta-Labeling Benchmark (LGBM/XGB/LogReg)", "required": True, "vars_any": ["res", "ab_s4_df", "ab_3m_df", "ab_lab_df"], "vars_all": [], "hint": "Chạy ea_core.ai_lab.run_meta_labeling_benchmark()."},
    {"stage": "Stage 4 (Parity)", "name": "MT5 Parity Audit", "required": False, "vars_any": ["mt5_parity_summary", "parity_df", "parity_report"], "vars_all": [], "hint": "Đối chiếu lệnh Colab với file HTML từ MT5 Strategy Tester."},
    {"stage": "Stage 5", "name": "WFO & Monte Carlo", "required": True, "vars_any": ["mc_stats", "mc_summary", "wfo_df", "wfo_results"], "vars_all": [], "hint": "Chạy Walk-Forward Optimization và 5,000 vòng Monte Carlo."},
    {"stage": "Stage 6", "name": "Release Report (HTML/PDF/.set)", "required": True, "vars_any": ["res_s6", "html_path", "pdf_path"], "vars_all": [], "hint": "Chạy ea_core.stage6.run_stage6_release() để xuất báo cáo chuẩn."},
    {"stage": "Check HTML/PDF", "name": "Kiểm tra đủ file HTML & PDF", "required": True, "vars_any": [], "vars_all": [], "check_fn": _check_html_pdf_ready, "info_fn": _html_pdf_info, "hint": "Chạy Stage 6 để xuất đủ ít nhất 1 file .html và 1 file .pdf."},
    {"stage": "Check Drive", "name": "Kiểm tra ghi file vào Drive", "required": True, "vars_any": [], "vars_all": ["PROJECT_DIR"], "check_fn": _check_drive_write, "info_fn": _count_project_files, "hint": "Kiểm tra lại Drive mount (ensure_drive_mounted) và quyền ghi vào PROJECT_DIR."},
    {"stage": "Check Registry", "name": "Kiểm tra ghi vào Registry DB", "required": True, "vars_any": [], "vars_all": [], "check_fn": _check_registry_db, "info_fn": _registry_info, "hint": "Chạy Stage 6 hoặc log_backtest_run() để ghi kết quả EA hiện tại vào EA_Quant_Registry.db."},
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
    write_master_csv: bool = True,
    show_experiments: bool = True,
    render_ui: bool = True,
) -> pd.DataFrame:
    """Kiểm tra toàn bộ notebook theo quy trình chuẩn PIPELINE_STAGES, ghi CSV tổng & vẽ biểu đồ A/B/C."""
    spec = list(stages if stages is not None else PIPELINE_STAGES)
    if custom_stages:
        spec.extend(custom_stages)

    rows = []
    pass_cnt = 0
    miss_req = 0
    for item in spec:
        v_all = item.get("vars_all") or []
        v_any = item.get("vars_any") or []
        check_fn = item.get("check_fn")
        info_fn = item.get("info_fn")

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
            "Stage": item["stage"], "Tên bước": item["name"],
            "Bắt buộc": "Có" if is_req else "Tùy chọn",
            "Trạng thái": status, "Chi tiết": detail_str,
            "Gợi ý": "Đủ" if passed else (f"Thiếu: {', '.join(missing_vars)} — {item.get('hint', '')}"),
        })

    df = pd.DataFrame(rows)
    if write_master_csv:
        try:
            csv_path = upsert_master_csv(ns, df)
            csv_ok = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0
            csv_row = {
                "Stage": "Check Master CSV", "Tên bước": "Ghi trạng thái vào CSV tổng",
                "Bắt buộc": "Có", "Trạng thái": "✅ PASS" if csv_ok else "❌ MISSING",
                "Chi tiết": csv_path, "Gợi ý": "Đủ" if csv_ok else "Không ghi được file CSV tổng.",
            }
            if csv_ok:
                pass_cnt += 1
            else:
                miss_req += 1
        except Exception as exc:
            csv_row = {
                "Stage": "Check Master CSV", "Tên bước": "Ghi trạng thái vào CSV tổng",
                "Bắt buộc": "Có", "Trạng thái": "❌ MISSING",
                "Chi tiết": f"Lỗi: {exc}", "Gợi ý": "Kiểm tra quyền ghi Google Drive hoặc MASTER_CSV_PATH.",
            }
            miss_req += 1
        df = pd.concat([df, pd.DataFrame([csv_row])], ignore_index=True)

    ea_name = str(ns.get("EA_NAME") or ns.get("PROJECT_NAME") or "Unknown_EA")
    total = len(df)
    verdict = f"✅ ĐẠT CHUẨN ({pass_cnt}/{total} mục)" if miss_req == 0 else f"❌ CHƯA ĐỦ ({pass_cnt}/{total} pass, thiếu {miss_req} mục bắt buộc)"

    if render_ui:
        try:
            from . import ui
            _val_tbl_html = ui.render_table(
                df,
                title=f"🔎 PIPELINE VALIDATOR — {ea_name}",
                subtitle=f"Kết luận: <b>{verdict}</b> | Chuẩn hiện hành: {total} mục (ea_core.validator)",
                left_cols=["Stage", "Tên bước", "Trạng thái", "Chi tiết", "Gợi ý"],
                center_cols=["Bắt buộc"],
                wrap_cols=["Chi tiết", "Gợi ý"],
            )
            df.attrs["table_html"] = _val_tbl_html or ""
        except Exception:
            print(f"=== PIPELINE VALIDATOR [{ea_name}]: {verdict} ===")
            print(df.to_string(index=False))

    if show_experiments:
        plot_experiments_compare(ea_name=ea_name, tf=ns.get("TARGET_TF"))

    return df


# ---------------------------------------------------------------------------
# 5. STAGE 2 LOGIC AUDIT (100% TRADES) + QUICK SAMPLE CHARTS + GEMINI VISION QA
# ---------------------------------------------------------------------------
def run_gemini_vision_qa(
    chart_items: List[Dict[str, Any]],
    strategy_desc: str,
    *,
    api_key: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
    max_images: int = 4,
    timeout_sec: int = 45,
) -> Dict[str, Any]:
    """
    Gửi tối đa `max_images` ảnh lệnh đại diện (base64 PNG) sang Google AI Studio (Free Tier)
    để AI Vision tự kiểm tra trực quan (chart có đủ chỉ báo không, Entry/SL/TP có đúng logic không).
    Đọc `GEMINI_API_KEY` tự động từ Colab Secrets hoặc biến môi trường.
    """
    import urllib.error
    import urllib.request

    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        try:
            from google.colab import userdata
            key = (userdata.get("GEMINI_API_KEY") or "").strip()
        except Exception:
            key = ""

    if not key:
        msg = (
            "ℹ️ Bỏ qua AI Vision QA: chưa tìm thấy <code>GEMINI_API_KEY</code> trong Colab Secrets "
            "(lấy key miễn phí tại <a style='color:#58a6ff' href='https://aistudio.google.com/apikey' target='_blank'>"
            "aistudio.google.com/apikey</a> rồi lưu vào Secrets tên <code>GEMINI_API_KEY</code>)."
        )
        html = (
            f"<div style='margin:8px 0;padding:8px 12px;background:#161b22;border:1px solid #30363d;"
            f"border-radius:6px;color:#8b949e;font-size:12px;'>{msg}</div>"
        )
        return {"status": "SKIPPED", "text": msg, "html": html}

    selected = [c for c in (chart_items or []) if c.get("b64")][: int(max_images)]
    if not selected:
        return {"status": "SKIPPED", "text": "Không có ảnh mẫu để kiểm tra Vision QA.", "html": ""}

    prompt = (
        f"Bạn là chuyên gia kiểm định chất lượng (Visual QA) cho hệ thống giao dịch tự động (EA).\n"
        f"Mô tả chiến lược gốc:\n{strategy_desc}\n\n"
        f"Hãy kiểm tra nhanh {len(selected)} ảnh biểu đồ lệnh đính kèm và trả lời ngắn gọn bằng tiếng Việt theo đúng 3 mục:\n"
        f"1. **KẾT LUẬN TỔNG:** PASS / WARN / FAIL\n"
        f"2. **KIỂM TRA CHỈ BÁO & HIỂN THỊ:** Các đường chỉ báo / khung phụ (VWAP, EMA, Volume...) có hiển thị đúng, liền mạch, không bị lệch nến không?\n"
        f"3. **NHẬN XÉT TỪNG ẢNH (1 dòng/ảnh):** Entry, SL, TP có khớp mô tả chiến lược không? Nếu thấy bất thường hãy chỉ rõ số Trade #."
    )

    parts: List[Dict[str, Any]] = [{"text": prompt}]
    for item in selected:
        parts.append({"text": f"[Ảnh Trade #{item['trade_no']} | {item['side']} | {item['reason']} | PnL={item['pnl']:+.2f}$ | {item.get('snap', '')}]"})
        parts.append({"inline_data": {"mime_type": "image/png", "data": item["b64"]}})

    payload = json.dumps({"contents": [{"parts": parts}]}).encode("utf-8")
    candidates_models = [model] + [
        m for m in ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.0-flash") if m != model
    ]
    msg = ""
    for mdl in candidates_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={key}"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            cands = body.get("candidates") or []
            text = ""
            if cands:
                p_list = (cands[0].get("content") or {}).get("parts") or []
                text = "\n".join(str(p.get("text", "")) for p in p_list if p.get("text")).strip()
            if not text:
                text = "Gemini không trả về nội dung nhận xét."
            upper_t = text.upper()
            status = "FAIL" if "FAIL" in upper_t else ("WARN" if "WARN" in upper_t else "PASS")
            border_c = "#f85149" if status == "FAIL" else ("#d29922" if status == "WARN" else "#2ea043")
            title_c = "#f85149" if status == "FAIL" else ("#ffd740" if status == "WARN" else "#3fb950")
            safe_html = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
            html = (
                f"<div style='margin:10px 0;padding:12px 14px;background:#0d1117;border:1px solid {border_c};"
                f"border-radius:8px;color:#e6edf3;font-size:12.5px;line-height:1.55;'>"
                f"<div style='color:{title_c};font-weight:700;margin-bottom:6px;'>"
                f"🤖 AI VISION QA ({mdl} — Google AI Studio Free): {status} ({len(selected)} ảnh mẫu)</div>"
                f"<div>{safe_html}</div></div>"
            )
            return {"status": status, "text": text, "html": html}
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")[:300]
            msg = f"⚠️ AI Vision QA HTTP {e.code} ({mdl}): {err_body}"
            if e.code == 404:
                continue
            break
        except Exception as e:
            msg = f"⚠️ AI Vision QA lỗi kết nối ({mdl}): {e}"
            break

    html = (
        f"<div style='margin:8px 0;padding:8px 12px;background:#3b2e00;border-left:4px solid #ffd740;"
        f"border-radius:6px;color:#ffd740;font-size:12px;'>{msg}</div>"
    )
    return {"status": "ERROR", "text": msg, "html": html}


def audit_stage2_trades(
    trades_df: pd.DataFrame,
    bar_t: np.ndarray,
    bar_o: np.ndarray,
    bar_h: np.ndarray,
    bar_l: np.ndarray,
    bar_c: np.ndarray,
    *,
    buy_rules: Optional[Dict[str, np.ndarray]] = None,
    sell_rules: Optional[Dict[str, np.ndarray]] = None,
    chart_overlays: Any = None,
    symbol: str = "XAUUSD",
    tf_name: str = "M5",
    lots: float = 0.01,
    tp_rr: float = 2.0,
    sess_start_min: int = 65,
    sess_end_min: int = 1435,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    max_sample_charts: int = 6,
    strict: bool = True,
    auto_vision_qa: bool = False,
    strategy_desc: str = "",
    gemini_model: str = "gemini-3.5-flash-lite",
    show_html: bool = True,
) -> Dict[str, Any]:
    """
    Bộ kiểm chứng toàn diện Stage 2 (chứng minh 100% lệnh khớp logic chiến lược gốc trước khi sang Stage 3-6):
      1. Lớp 2A — Rule & Logic Audit trên 100% số lệnh (<0.2s):
         - Zero Look-Ahead (sig_bar = open_bar - 1 < open_ms)
         - Session & Weekend Lock (T2-T6, sess_start_min <= min < sess_end_min)
         - SL/TP Geometry & RR Ratio
         - No Overlapping Trades (single-position)
         - 100% Strategy Condition Parity (`buy_rules` / `sell_rules` tại `sig_bar`)
      2. Ý tưởng 1 — Bảng chi tiết lệnh mẫu (6-8 lệnh đại diện + mọi lệnh vi phạm) kèm ảnh Chart
         nhúng inline (base64 `<details>🔍 Xem Chart</details>`) có đủ `CHART_OVERLAYS`.
      3. Ý tưởng 2B — Tùy chọn AI Vision QA qua Google AI Studio Free Tier (`auto_vision_qa=True`).
    """
    import base64
    import tempfile
    from . import stage6 as s6

    if trades_df is None or len(trades_df) == 0:
        raise RuntimeError("⛔ [STAGE 2 AUDIT] Không có lệnh nào để kiểm chứng!")

    df = trades_df.copy().reset_index(drop=True)
    pnl_col = "PnL" if "PnL" in df.columns else "Profit"
    df["PnL"] = df[pnl_col].astype(float)
    df["Open_Time_UTC"] = pd.to_datetime(df["Open_Time_UTC"]).dt.tz_localize(None)
    df["Close_Time_UTC"] = pd.to_datetime(df["Close_Time_UTC"]).dt.tz_localize(None)
    df["Type"] = df["Type"].astype(str).str.lower()
    df["Dir"] = np.where(df["Type"] == "buy", 1, -1)
    if "Reason" not in df.columns:
        df["Reason"] = "OTHER"

    bt = np.asarray(bar_t, dtype=np.int64)
    bo = np.asarray(bar_o, dtype=np.float64)
    bh = np.asarray(bar_h, dtype=np.float64)
    bl = np.asarray(bar_l, dtype=np.float64)
    bc = np.asarray(bar_c, dtype=np.float64)
    n_bars = len(bc)

    open_ms = (pd.to_datetime(df["Open_Time_UTC"], utc=True).astype("datetime64[ns, UTC]").astype("int64") // 1_000_000).to_numpy()
    close_ms = (pd.to_datetime(df["Close_Time_UTC"], utc=True).astype("datetime64[ns, UTC]").astype("int64") // 1_000_000).to_numpy()
    open_bars = np.clip(np.searchsorted(bt, open_ms, side="right") - 1, 0, max(0, n_bars - 1))
    sig_bars = np.maximum(0, open_bars - 1)
    close_bars = np.clip(np.searchsorted(bt, close_ms, side="right") - 1, 0, max(0, n_bars - 1))

    df["Trade_No"] = np.arange(1, len(df) + 1)
    df["Sig_Bar"] = sig_bars
    df["Open_Bar"] = open_bars
    df["Close_Bar"] = close_bars
    df["Risk_USD"] = (df["Open_Price"] - df["SL"]).abs() * (100.0 * lots)
    df["R_Mult"] = np.where(df["Risk_USD"] > 1e-6, df["PnL"] / df["Risk_USD"], 0.0)
    df["Streak_Before"] = 0

    violations: List[Dict[str, Any]] = []
    viol_indices: List[int] = []
    prev_close_ms = -1

    d0_ms = -1
    d1_ms = -1
    if date_from and str(date_from).strip():
        _ts0 = pd.to_datetime(str(date_from).strip(), utc=True, errors="coerce")
        if pd.notna(_ts0):
            d0_ms = int(_ts0.value // 1_000_000)
    if date_to and str(date_to).strip():
        _ts1 = pd.to_datetime(str(date_to).strip(), utc=True, errors="coerce")
        if pd.notna(_ts1):
            if _ts1.hour == 0 and _ts1.minute == 0 and _ts1.second == 0:
                _ts1 = _ts1 + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
            d1_ms = int(_ts1.value // 1_000_000)

    for i in range(len(df)):
        row_v: List[str] = []
        d = int(df.at[i, "Dir"])
        ep = float(df.at[i, "Open_Price"])
        sl = float(df.at[i, "SL"])
        tp = float(df.at[i, "TP"])
        sb = int(sig_bars[i])
        oms = int(open_ms[i])
        cms = int(close_ms[i])

        # 1. Zero Look-Ahead check
        if bt[sb] >= oms:
            row_v.append("LOOKAHEAD(bar_t[sig_bar] >= open_ms)")

        # 2. Session & Weekend check (bypassed for 24/7 *USDT crypto symbols)
        from .risk import is_crypto_24_7_symbol as _is_c247
        if (not _is_c247(symbol)) and not (int(sess_start_min) <= 0 and int(sess_end_min) >= 1440):
            day_i = oms // 86_400_000
            dow_i = (day_i + 3) % 7  # 0=Mon..4=Fri
            cmin = (oms // 60_000) % 1440
            if dow_i > 4 or cmin < int(sess_start_min) or cmin >= int(sess_end_min):
                row_v.append(f"SESSION(dow={dow_i}, min={cmin})")

        # 2B. Date Range check (khi truyền date_from / date_to)
        if (d0_ms > 0 and oms < d0_ms) or (d1_ms > 0 and oms > d1_ms):
            row_v.append(f"OUT_OF_DATE_RANGE({date_from or '...'}..{date_to or '...'})")

        # 3. SL/TP Geometry & RR check
        if d == 1:
            if sl > 0 and sl >= ep:
                row_v.append(f"BUY_SL>=ENTRY({sl:.2f}>={ep:.2f})")
            if tp > 0 and tp <= ep:
                row_v.append(f"BUY_TP<=ENTRY({tp:.2f}<={ep:.2f})")
        else:
            if sl > 0 and sl <= ep:
                row_v.append(f"SELL_SL<=ENTRY({sl:.2f}<={ep:.2f})")
            if tp > 0 and tp >= ep:
                row_v.append(f"SELL_TP>=ENTRY({tp:.2f}>={ep:.2f})")

        rsn_str = str(df.at[i, "Reason"]).upper() if "Reason" in df.columns else ""
        sl_moved_be = rsn_str in ("BE", "TRAIL_SL") or (d == 1 and sl >= ep) or (d == -1 and sl <= ep)
        if 0.0 < float(tp_rr) < 100.0 and (not sl_moved_be) and sl > 0 and tp > 0 and abs(ep - sl) > 1e-4:
            got_rr = abs(tp - ep) / abs(ep - sl)
            if abs(got_rr - float(tp_rr)) > 0.15:
                row_v.append(f"RR_MISMATCH({got_rr:.2f} vs {tp_rr:.2f})")

        # 4. Overlap check
        if prev_close_ms > 0 and oms < prev_close_ms:
            row_v.append("OVERLAP_TRADE")
        prev_close_ms = max(prev_close_ms, cms)

        # 5. Strategy Condition Parity at sig_bar
        rules_map = buy_rules if d == 1 else sell_rules
        if rules_map:
            for rname, rarr in rules_map.items():
                if sb < len(rarr) and not bool(rarr[sb]):
                    row_v.append(f"RULE_FAIL({rname})")

        if row_v:
            viol_indices.append(i)
            violations.append({"Trade_No": i + 1, "Open_Time": str(df.at[i, "Open_Time_UTC"]), "Type": df.at[i, "Type"], "Issues": "; ".join(row_v)})

    n_total = len(df)
    n_viol = len(violations)
    passed = (n_viol == 0)

    # Chọn 6-8 lệnh đại diện + tối đa 4 lệnh vi phạm để vẽ chart nhanh
    pick_idx: List[int] = []
    for vi in viol_indices[:4]:
        if vi not in pick_idx:
            pick_idx.append(vi)

    def _add_first(mask_ser):
        idxs = df.index[mask_ser].tolist()
        if idxs and idxs[0] not in pick_idx:
            pick_idx.append(idxs[0])

    _add_first((df["Dir"] == 1) & (df["PnL"] > 0))
    _add_first((df["Dir"] == 1) & (df["PnL"] <= 0))
    _add_first((df["Dir"] == -1) & (df["PnL"] > 0))
    _add_first((df["Dir"] == -1) & (df["PnL"] <= 0))
    _add_first(df["Reason"].astype(str).str.contains("BAR_CLOSE", case=False, na=False))
    _add_first(df["Reason"].astype(str).str.contains("HARD_CAP", case=False, na=False))
    if len(pick_idx) < max_sample_charts:
        for k in range(len(df)):
            if k not in pick_idx:
                pick_idx.append(k)
            if len(pick_idx) >= max_sample_charts:
                break
    pick_idx = pick_idx[: max(max_sample_charts, len(viol_indices[:4]))]

    norm_ovs = normalize_chart_overlays(chart_overlays)
    ctx = {
        "bo": bo, "bh": bh, "bl": bl, "bc": bc, "bt": bt,
        "bt_dt": pd.to_datetime(bt, unit="ms").tz_localize(None),
        "n_bars": n_bars, "lots": lots, "chart_overlays": norm_ovs,
    }

    chart_items: List[Dict[str, Any]] = []
    rows_html: List[str] = []
    viol_map = {v["Trade_No"]: v["Issues"] for v in violations}

    with tempfile.TemporaryDirectory() as td:
        for idx in pick_idx:
            r = df.iloc[idx]
            tno = int(r["Trade_No"])
            sb = int(r["Sig_Bar"])
            # Chụp giá trị các chỉ báo chính tại sig_bar
            snaps = [f"C={bc[sb]:.2f}"]
            for ov in norm_ovs[:4]:
                if ov.get("data") is not None and sb < len(ov["data"]):
                    val_f = float(ov["data"][sb])
                    if not np.isnan(val_f):
                        snaps.append(f"{ov['name']}={val_f:.2f}")
            snap_str = " | ".join(snaps)

            png_p = os.path.join(td, f"s2_t{tno}.png")
            b64_img = ""
            try:
                s6._render_trade_qa_chart(
                    ctx, r, png_p, symbol, tf_name, 50, 8, 95,
                    {"bt_max_streak": 0}, s6._default_overlays, s6._default_trade_cards,
                )
                with open(png_p, "rb") as _f:
                    b64_img = base64.b64encode(_f.read()).decode("ascii")
            except Exception as _e:
                snap_str += f" (chart err: {_e})"

            chart_items.append({
                "trade_no": tno, "side": str(r["Type"]).upper(), "reason": str(r["Reason"]),
                "pnl": float(r["PnL"]), "snap": snap_str, "b64": b64_img,
            })

            st_badge = f"<span style='color:#f85149;font-weight:700;'>❌ {viol_map[tno]}</span>" if tno in viol_map else "<span style='color:#3fb950;font-weight:700;'>✅ OK</span>"
            pnl_c = "#3fb950" if float(r["PnL"]) > 0 else "#f85149"
            img_cell = (
                f"<details><summary style='cursor:pointer;color:#00e5ff;font-weight:600;'>🔍 Xem Chart</summary>"
                f"<img src='data:image/png;base64,{b64_img}' style='max-width:920px;width:100%;margin-top:8px;border:1px solid #30363d;border-radius:6px;'/></details>"
                if b64_img else "-"
            )
            rows_html.append(
                f"<tr>"
                f"<td style='text-align:center;'>#{tno}</td>"
                f"<td style='text-align:left;white-space:nowrap;'>{r['Open_Time_UTC']}</td>"
                f"<td style='text-align:center;font-weight:700;color:{'#00e676' if r['Dir']==1 else '#ff5252'};'>{str(r['Type']).upper()}</td>"
                f"<td style='text-align:right;'>{float(r['Open_Price']):.2f}</td>"
                f"<td style='text-align:right;'>{float(r['SL']):.2f}</td>"
                f"<td style='text-align:right;'>{float(r['TP']):.2f}</td>"
                f"<td style='text-align:right;color:{pnl_c};font-weight:700;'>{float(r['PnL']):+.2f}</td>"
                f"<td style='text-align:center;'>{r['Reason']}</td>"
                f"<td style='text-align:left;font-size:11.5px;color:#c9d1d9;'>{snap_str}</td>"
                f"<td style='text-align:left;'>{st_badge}</td>"
                f"<td style='text-align:left;'>{img_cell}</td>"
                f"</tr>"
            )

    if passed:
        badge_html = (
            f"<div style='margin:8px 0;padding:8px 12px;background:#0d1f14;border:1px solid #2ea043;"
            f"border-radius:6px;color:#3fb950;font-size:12.5px;font-weight:700;'>"
            f"✅ STAGE 2 LOGIC AUDIT: PASS — {n_total}/{n_total} lệnh (100%) khớp tuyệt đối điều kiện chiến lược, Session, SL/TP & 0% Look-Ahead!"
            f"</div>"
        )
    else:
        doc_s2 = _VALIDATOR_FIX_DOCS["STAGE2_AUDIT_GUARD"]
        top_v = "".join(f"<li>Trade #{v['Trade_No']} ({v['Open_Time']} {v['Type']}): {v['Issues']}</li>" for v in violations[:8])
        badge_html = (
            f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
            f"border-radius:6px;color:#ffa198;font-size:12.5px;'>"
            f"<b style='color:#f85149;'>⛔ STAGE 2 LOGIC AUDIT: FAIL — Phát hiện {n_viol}/{n_total} lệnh sai logic chiến lược!</b>"
            f"<ul style='margin:6px 0 0 18px;'>{top_v}</ul>"
            f"{_validator_doc_html(doc_s2)}</div>"
        )

    qa_table_html = (
        f"<div style='margin:10px 0;background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:10px 12px;'>"
        f"<div style='color:#58a6ff;font-weight:700;font-size:13px;margin-bottom:6px;'>"
        f"🔎 CHI TIẾT LỆNH MẪU STAGE 2 & VISUAL QA ({len(pick_idx)} lệnh đại diện — bấm 🔍 Xem Chart để kiểm chứng trực tiếp)</div>"
        f"<div style='overflow-x:auto;'><table class='ea-ui-tbl' style='font-size:12px;'>"
        f"<thead><tr><th>#</th><th>Open_Time</th><th>Type</th><th>Entry</th><th>SL</th><th>TP</th>"
        f"<th>PnL ($)</th><th>Reason</th><th>Snapshot nến đóng (b-1)</th><th>Audit</th><th>Chart</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div></div>"
    )

    vision_res = {"status": "OFF", "text": "", "html": ""}
    if auto_vision_qa:
        desc = strategy_desc or f"EA {symbol} {tf_name} (RR={tp_rr}, overlays={[o.get('name') for o in norm_ovs]})"
        vision_res = run_gemini_vision_qa(chart_items, desc, model=gemini_model, max_images=4)

    full_html = badge_html + qa_table_html + vision_res["html"]
    if show_html:
        try:
            display(HTML(full_html))
        except Exception:
            pass

    global _LAST_STAGE2_AUDIT
    n_charts_ok = sum(1 for c in chart_items if c.get("b64"))
    _LAST_STAGE2_AUDIT = {
        "ts": datetime.now(timezone.utc).timestamp(),
        "n_total": int(n_total),
        "n_viol": int(n_viol),
        "n_charts": int(n_charts_ok),
        "passed": bool(passed),
    }

    if (not passed) and strict:
        raise RuntimeError(
            f"⛔ [STAGE 2 LOGIC AUDIT FAIL] {n_viol}/{n_total} lệnh vi phạm logic chiến lược. "
            f"Xem chi tiết & ảnh lệnh lỗi ngay phía trên!"
        )

    return {
        "passed": passed,
        "total_trades": n_total,
        "violations": violations,
        "chart_items": chart_items,
        "vision_qa": vision_res,
        "html": full_html,
    }


# ---------------------------------------------------------------------------
# 6. STAGE 4: COLAB <-> MT5 3-LAYER PARITY VALIDATOR
#    Tầng 1: Fuzzy Time-Window 1-1 Match Engine (MATCHED / MISSED / EXTRA)
#    Tầng 2: Execution Diff trên MATCHED (PRICE_ENTRY_SHIFT / VOLUME / EXIT / DURATION)
#    Tầng 3: Root-Cause Summary (Match Rate + Top Error Clusters + Top 5 Worst)
# ---------------------------------------------------------------------------
def _canonical_exit_group(reason: Any) -> str:
    s = str(reason or "").strip().lower()
    if not s or s == "nan":
        return "OTHER"
    if any(k in s for k in ("tp", "take profit", "target")):
        return "TP"
    if any(k in s for k in ("be", "breakeven", "break_even")):
        return "BE"
    if any(k in s for k in ("sl", "hard_cap", "hard_sl", "bar_close_sl", "stop", "so")):
        return "SL"
    if any(k in s for k in ("eod", "end of test", "fri", "session", "time", "close_day")):
        return "TIME_CLOSE"
    if "opposite" in s or "reverse" in s or "signal" in s:
        return "OPPOSITE"
    return "OTHER"


def _normalize_trades_for_parity(df: pd.DataFrame, label: str = "Colab") -> pd.DataFrame:
    cols = ["Open_Time_UTC", "Close_Time_UTC", "Type", "Volume", "Open_Price", "Close_Price", "Reason", "PnL"]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)
    src = df.copy()
    low = {c.lower().strip(): c for c in src.columns}

    def _pick(*names):
        for n in names:
            if n in low:
                return low[n]
        return None

    o_col  = _pick("open_time_utc", "open_time", "entry_time", "time")
    c_col  = _pick("close_time_utc", "close_time", "exit_time") or o_col
    t_col  = _pick("type", "side", "direction", "action")
    v_col  = _pick("volume", "lots", "lot", "vol")
    op_col = _pick("open_price", "entry_price", "price_open", "price")
    cp_col = _pick("close_price", "exit_price", "price_close") or op_col
    r_col  = _pick("reason", "exit_reason", "comment")
    p_col  = _pick("pnl", "profit", "net_profit", "pnl ($)")

    if not o_col or not t_col:
        raise ValueError(
            f"[{label}] Thiếu cột thời gian mở lệnh hoặc hướng lệnh (cần Open_Time_UTC & Type). "
            f"Cột hiện có: {list(src.columns)}"
        )

    def _to_naive_ts(ser: pd.Series) -> pd.Series:
        s_str = ser.astype(str).str.replace(r"^(\d{4})\.(\d{2})\.(\d{2})", r"\1-\2-\3", regex=True)
        dt = pd.to_datetime(s_str, errors="coerce")
        if getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
        return dt

    out = pd.DataFrame()
    out["Open_Time_UTC"]  = _to_naive_ts(src[o_col])
    out["Close_Time_UTC"] = _to_naive_ts(src[c_col]) if c_col else out["Open_Time_UTC"]
    out["Type"]           = src[t_col].astype(str).str.lower().str.strip()
    out["Volume"]         = pd.to_numeric(src[v_col], errors="coerce").fillna(0.0) if v_col else 0.0
    out["Open_Price"]     = pd.to_numeric(src[op_col], errors="coerce").fillna(0.0) if op_col else 0.0
    out["Close_Price"]    = pd.to_numeric(src[cp_col], errors="coerce").fillna(0.0) if cp_col else out["Open_Price"]
    out["Reason"]         = src[r_col].fillna("CLOSE").astype(str) if r_col else "CLOSE"
    out["PnL"]            = pd.to_numeric(src[p_col], errors="coerce").fillna(0.0) if p_col else 0.0
    out = out[out["Open_Time_UTC"].notna() & out["Type"].isin(["buy", "sell"])].copy()
    return out.sort_values("Open_Time_UTC").reset_index(drop=True)


def _greedy_fuzzy_match(
    c_sec: np.ndarray,
    c_dir: np.ndarray,
    m_sec: np.ndarray,
    m_dir: np.ndarray,
    tolerance_sec: float,
) -> List[Tuple[int, int, float]]:
    """
    Ghép cặp 1-1 tối ưu theo thời gian gần nhất trong cửa sổ `tolerance_sec` (cùng hướng).
    Trả về danh sách (colab_idx, mt5_idx, dt_sec = c_sec - m_sec).
    """
    if len(c_sec) == 0 or len(m_sec) == 0:
        return []
    tol = float(max(0.0, tolerance_sec))
    candidates: List[Tuple[float, int, int, float]] = []
    for side in ("buy", "sell"):
        ci = np.where(c_dir == side)[0]
        mi = np.where(m_dir == side)[0]
        if len(ci) == 0 or len(mi) == 0:
            continue
        m_times = m_sec[mi]
        # m_times đã sắp xếp tăng dần theo Open_Time_UTC
        lo_arr = np.searchsorted(m_times, c_sec[ci] - tol, side="left")
        hi_arr = np.searchsorted(m_times, c_sec[ci] + tol, side="right")
        for k in range(len(ci)):
            c_idx = int(ci[k])
            ct = float(c_sec[c_idx])
            for j in range(int(lo_arr[k]), int(hi_arr[k])):
                m_idx = int(mi[j])
                dt = ct - float(m_times[j])
                candidates.append((abs(dt), c_idx, m_idx, dt))

    candidates.sort(key=lambda x: x[0])
    used_c, used_m = set(), set()
    pairs: List[Tuple[int, int, float]] = []
    for _, c_idx, m_idx, dt in candidates:
        if c_idx in used_c or m_idx in used_m:
            continue
        used_c.add(c_idx)
        used_m.add(m_idx)
        pairs.append((c_idx, m_idx, dt))
    pairs.sort(key=lambda x: x[0])
    return pairs


def _norm_param_key(k: str) -> str:
    s = re.sub(r"[^a-z0-9]", "", str(k or "").strip().lower())
    if s.startswith("inp") and len(s) > 3:
        s = s[3:]
    return s


def _param_vals_equal(a: Any, b: Any, tol: float = 1e-6) -> bool:
    def _to_num_or_str(v):
        if isinstance(v, bool):
            return float(1.0 if v else 0.0)
        if isinstance(v, (int, float, np.number)):
            return float(v)
        sv = str(v or "").strip()
        sl = sv.lower()
        if sl == "true":
            return 1.0
        if sl == "false":
            return 0.0
        try:
            return float(sv)
        except Exception:
            return sl

    va, vb = _to_num_or_str(a), _to_num_or_str(b)
    if isinstance(va, float) and isinstance(vb, float):
        return abs(va - vb) <= tol
    return str(va) == str(vb)


def _find_matching_mt5_key(colab_key: str, mt5_norm_map: Dict[str, Tuple[str, Any]]) -> Optional[Tuple[str, Any]]:
    nk = _norm_param_key(colab_key)
    if not nk:
        return None
    if nk in mt5_norm_map:
        return mt5_norm_map[nk]
    # Fuzzy suffix match (vd bbw_squeeze_mult <-> InpSqueezeMult, bbw_squeeze_lb <-> InpSqueezeLB)
    for mk_norm, (mk_orig, mv) in mt5_norm_map.items():
        if len(mk_norm) >= 5 and len(nk) >= 5 and (nk.endswith(mk_norm) or mk_norm.endswith(nk)):
            return (mk_orig, mv)
    return None


def get_stage3_registry(
    ea_name: Optional[str] = None,
    tf: Optional[str] = None,
    csv_path: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Trả về bảng đăng ký cộng dồn toàn bộ biến thể đã thử qua MỌI nhánh Stage 3..3Z (`3, 3B, 3C, ..., 3G`).
    Gộp tự động cả bộ nhớ RAM (`_STAGE3_REGISTRY`) và file `EA_Quant_Experiments.csv` (nếu có).
    """
    reg: Dict[str, Dict[str, Any]] = {}
    try:
        df_exp = load_experiments(ea_name=ea_name, tf=tf, csv_path=csv_path)
        if isinstance(df_exp, pd.DataFrame) and len(df_exp) > 0:
            for _, r in df_exp.iterrows():
                eid = str(r.get("Exp_ID", "")).strip()
                if not eid:
                    continue
                try:
                    p_obj = json.loads(str(r.get("Params_JSON", "{}") or "{}"))
                except Exception:
                    p_obj = {}
                reg[eid] = {
                    "exp_id": eid,
                    "ea_name": str(r.get("EA_Name", "")),
                    "tf": str(r.get("TF", "")),
                    "category": str(r.get("Category", "")),
                    "is_base": bool(r.get("Is_Base", False)),
                    "rf": float(r.get("RF", 0.0) or 0.0),
                    "pf": float(r.get("PF", 0.0) or 0.0),
                    "net_profit": float(r.get("Net_Profit", 0.0) or 0.0),
                    "max_dd": float(r.get("Max_DD", 0.0) or 0.0),
                    "trades": int(r.get("Trades", 0) or 0),
                    "winrate": float(r.get("Winrate", 0.0) or 0.0),
                    "params": p_obj if isinstance(p_obj, dict) else {},
                    "note": str(r.get("Note", "")),
                }
                _d0, _d1, _sp = _extract_dates_from_params(reg[eid]["params"])
                reg[eid]["date_from"] = _d0
                reg[eid]["date_to"] = _d1
                reg[eid]["span_days"] = int(_sp)
    except Exception:
        pass

    for eid, item in _STAGE3_REGISTRY.items():
        if ea_name and item.get("ea_name") and str(item["ea_name"]) != str(ea_name):
            continue
        if tf and item.get("tf") and str(item["tf"]) != str(tf):
            continue
        it = dict(item)
        if "span_days" not in it:
            _d0, _d1, _sp = _extract_dates_from_params(it.get("params"))
            it["date_from"] = _d0
            it["date_to"] = _d1
            it["span_days"] = int(_sp)
        reg[eid] = it
    return reg


def get_stage3_champion(
    ea_name: Optional[str] = None,
    tf: Optional[str] = None,
    min_trades: int = _MIN_CHAMPION_TRADES,
    csv_path: Optional[str] = None,
    prefer_longest_span: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Trả về Global Champion tốt nhất trên TOÀN BỘ các nhánh Stage 3..3Z đã chạy:
      - Điều kiện tối thiểu: Net_Profit > 0 và Trades >= min_trades (mặc định 30).
      - Ưu tiên độ dài khoảng ngày (span_days) dài hơn trước, sau đó RF cao nhất, tie-break Net_Profit
        -> cấu hình chạy ngắn ngày hơn KHÔNG BAO GIỜ ghi đè cấu hình chạy dài ngày hơn!
    """
    reg = get_stage3_registry(ea_name=ea_name, tf=tf, csv_path=csv_path)
    if not reg:
        return None
    cands = [
        v for v in reg.values()
        if int(v.get("trades", 0)) >= int(min_trades) and float(v.get("net_profit", 0.0)) > 0.0
    ]
    if not cands:
        cands = [v for v in reg.values() if int(v.get("trades", 0)) >= 1]
    if not cands:
        cands = list(reg.values())

    if prefer_longest_span:
        cands.sort(
            key=lambda x: (
                int(x.get("span_days", 0)),
                float(x.get("rf", -1e9)),
                float(x.get("net_profit", -1e9)),
            ),
            reverse=True,
        )
    else:
        cands.sort(key=lambda x: (float(x.get("rf", -1e9)), float(x.get("net_profit", -1e9))), reverse=True)
    return cands[0]


def compare_colab_vs_mt5_inputs(
    colab_params: Optional[Dict[str, Any]],
    mt5_inputs: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    So sánh tham số Colab (`colab_params`) với bảng `Inputs:` (`Inp*`) đọc từ file MT5 HTML Report.
    Trả về danh sách các tham số bị lệch: `[{"Param", "Colab_Value", "MT5_Key", "MT5_Value"}, ...]`.
    """
    if not colab_params or not mt5_inputs:
        return []
    mt5_norm_map = {_norm_param_key(k): (k, v) for k, v in mt5_inputs.items() if _norm_param_key(k)}
    diffs: List[Dict[str, Any]] = []
    for ck, cv in colab_params.items():
        hit = _find_matching_mt5_key(ck, mt5_norm_map)
        if hit is None:
            continue
        mk_orig, mv = hit
        if not _param_vals_equal(cv, mv):
            diffs.append({
                "Param": str(ck),
                "Colab_Value": cv,
                "MT5_Key": str(mk_orig),
                "MT5_Value": mv,
            })
    return diffs


def match_mt5_inputs_to_stage3(
    mt5_inputs: Optional[Dict[str, Any]],
    *,
    registry: Optional[Dict[str, Dict[str, Any]]] = None,
    ea_name: Optional[str] = None,
    tf: Optional[str] = None,
    csv_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Tự động nhận diện file MT5 HTML Report vừa upload đang chạy cấu hình giống Variant nào nhất
    trong toàn bộ danh sách Stage 3..3G (`get_stage3_registry`).
    Trả về: `{"best_match", "match_pct", "matched_keys", "total_keys", "diffs", "champion"}`.
    """
    reg = registry if registry is not None else get_stage3_registry(ea_name=ea_name, tf=tf, csv_path=csv_path)
    champ = get_stage3_champion(ea_name=ea_name, tf=tf, csv_path=csv_path) if registry is None else (
        max(reg.values(), key=lambda x: (float(x.get("rf", -1e9)), float(x.get("net_profit", -1e9)))) if reg else None
    )
    if not mt5_inputs or not reg:
        return {"best_match": None, "match_pct": 0.0, "matched_keys": 0, "total_keys": 0, "diffs": [], "champion": champ}

    mt5_norm_map = {_norm_param_key(k): (k, v) for k, v in mt5_inputs.items() if _norm_param_key(k)}
    scored = []
    for eid, item in reg.items():
        p_dict = item.get("params") or {}
        if not p_dict:
            continue
        total_k, matched_k = 0, 0
        v_diffs = []
        for ck, cv in p_dict.items():
            hit = _find_matching_mt5_key(ck, mt5_norm_map)
            if hit is None:
                continue
            total_k += 1
            mk_orig, mv = hit
            if _param_vals_equal(cv, mv):
                matched_k += 1
            else:
                v_diffs.append({"Param": str(ck), "Colab_Value": cv, "MT5_Key": str(mk_orig), "MT5_Value": mv})
        if total_k > 0:
            pct = round(100.0 * matched_k / total_k, 2)
            scored.append((pct, matched_k, -len(v_diffs), float(item.get("rf", 0.0)), item, v_diffs, total_k))

    if not scored:
        return {"best_match": None, "match_pct": 0.0, "matched_keys": 0, "total_keys": 0, "diffs": [], "champion": champ}

    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    top = scored[0]
    return {
        "best_match": top[4],
        "match_pct": top[0],
        "matched_keys": top[1],
        "total_keys": top[6],
        "diffs": top[5],
        "champion": champ,
    }


def audit_mt5_parity(
    colab_trades_df: pd.DataFrame,
    mt5_source: Any,
    *,
    colab_params: Optional[Dict[str, Any]] = None,
    colab_variant: Optional[str] = None,
    ea_name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    auto_clip_to_mt5_range: bool = True,
    auto_clip_mt5_end_exclusive: bool = True,
    tolerance_sec: float = 5.0,
    spread_est: float = 0.25,
    bar_sec: float = 300.0,
    vol_tol: float = 1e-4,
    sl_on_bar_close: bool = True,
    hard_sl_cap_usd: float = 20.0,
    bar_close_tol_sec: float = 10.0,
    tz_offset_hours: Optional[float] = None,
    auto_tz_offset: bool = True,
    strict_inputs: bool = True,
    strict_champion: bool = False,
    min_match_rate: float = 95.0,
    top_n_worst: int = 5,
    strict: bool = False,
    show_html: bool = True,
) -> Dict[str, Any]:
    """
    Bộ đối chiếu Parity 3 tầng giữa Colab (`colab_trades_df`) và MT5 Strategy Tester HTML Report,
    tích hợp tự động nhận diện Setting `Inp*` từ file MT5 HTML & đối chiếu với Stage 3..3G Registry:

    - **Tầng 0 — Setting & Champion Guard (Chống tải nhầm `.set`):**
      - Tự đọc bảng `Inputs:` (`Inp*`) từ file MT5 HTML Report (`parse_mt5_html_meta`).
      - So khớp với `colab_params`: nếu lệch tham số nào → **CHẶN NGAY (`[MT5_INPUTS_MISMATCH]`)** kèm bảng Diff
        và chỉ rõ file MT5 thực chất khớp với Variant nào trong Stage 3..3G.
      - Đối chiếu với Global Champion của Stage 3..3G (`get_stage3_champion`): nếu đang đối chiếu biến thể phụ
        (cả Colab & MT5 khớp nhau) → **vẫn cho chạy Parity** kèm **Banner vàng nhắc nhở** (chỉ chặn nếu `strict_champion=True`).
    - **Tầng 1 — Match Engine (Fuzzy Time-Window 1-1 Matching):**
      Ghép 1-1 cùng hướng trong cửa sổ `|open_time_colab - open_time_mt5| <= tolerance_sec`
      (chống lệch dây chuyền), tự động dò lệch múi giờ Broker vs UTC (`auto_tz_offset=True`),
      tự động lọc chung khoảng ngày (`date_from`/`date_to` + `auto_clip_to_mt5_range=True`).
    - **Tầng 2 — Execution Diff (trên các lệnh `MATCHED`):**
      Gắn cờ `PASS` / `WARN` / `FAIL` cho 4 lỗi: `PRICE_ENTRY_SHIFT`, `VOLUME_MISMATCH`, `EXIT_REASON_DIFF`, `DURATION_DIFF`.
    - **Tầng 3 — Root-Cause Summary:**
      Xuất báo cáo HTML Dark-Mode (`ea-ui-tbl`): Tổng quan Parity, Top Error Clusters (chẩn đoán nguyên nhân gốc),
      và Top `top_n_worst` Worst Discrepancies theo `|pnl_diff|`.

    Trả về `dict`:
      `{"passed", "match_rate", "tz_offset_hours", "date_range", "mt5_meta", "mt5_detected_variant",
        "stage3_champion", "inputs_diff_df", "summary_df", "clusters_df", "worst5_df",
        "matched_df", "missed_in_colab_df", "extra_in_colab_df", "html"}`
    """
    from . import tick_parity as _tp
    from . import ui as _eui

    doc_txt = _VALIDATOR_FIX_DOCS["MT5_PARITY_GUARD"]

    # 0. Nạp & chuẩn hóa nguồn MT5 (file path / bytes / HTML string / DataFrame)
    mt5_raw_df = None
    mt5_meta: Dict[str, Any] = {"symbol": "", "timeframe": "", "date_from": "", "date_to": "", "inputs": {}}
    if isinstance(mt5_source, pd.DataFrame):
        mt5_raw_df = mt5_source.copy()
    elif isinstance(mt5_source, (bytes, bytearray)):
        raw_b = bytes(mt5_source)
        _, mt5_raw_df = _tp.parse_mt5_html_report(raw_b)
        mt5_meta = _tp.parse_mt5_html_meta(raw_b)
    elif isinstance(mt5_source, str):
        s_val = mt5_source.strip()
        if os.path.isfile(s_val):
            with open(s_val, "rb") as _f:
                raw_b = _f.read()
            _, mt5_raw_df = _tp.parse_mt5_html_report(raw_b)
            mt5_meta = _tp.parse_mt5_html_meta(raw_b)
        elif "<table" in s_val.lower() or "<html" in s_val.lower():
            raw_b = s_val.encode("utf-8", errors="ignore")
            _, mt5_raw_df = _tp.parse_mt5_html_report(raw_b)
            mt5_meta = _tp.parse_mt5_html_meta(raw_b)
        else:
            raise FileNotFoundError(
                f"⛔ [MT5_PARITY_GUARD] Không tìm thấy file MT5 HTML Report: `{s_val}`.\n\n"
                f"📖 HƯỚNG DẪN CÁCH GỌI ĐÚNG:\n{doc_txt}"
            )
    else:
        raise TypeError(
            f"⛔ [MT5_PARITY_GUARD] `mt5_source` phải là đường dẫn file .html, bytes hoặc DataFrame (nhận {type(mt5_source).__name__}).\n\n"
            f"📖 HƯỚNG DẪN CÁCH GỌI ĐÚNG:\n{doc_txt}"
        )

    # TẦNG 0: Tự nhận diện Variant từ MT5 HTML Inputs + Chặn lệch Inp* + Cảnh báo Non-Champion
    mt5_inputs = mt5_meta.get("inputs") or {}
    det_info = match_mt5_inputs_to_stage3(mt5_inputs, ea_name=ea_name)
    mt5_det_var = det_info.get("best_match")
    s3_champ = det_info.get("champion")
    inputs_diffs = compare_colab_vs_mt5_inputs(colab_params, mt5_inputs)
    inputs_diff_df = pd.DataFrame(inputs_diffs) if inputs_diffs else pd.DataFrame(columns=["Param", "Colab_Value", "MT5_Key", "MT5_Value"])

    inputs_alert_html = ""
    if inputs_diffs:
        det_hint = ""
        if mt5_det_var and det_info.get("match_pct", 0.0) >= 80.0:
            det_hint = (
                f" File MT5 HTML bạn upload khớp <b>{det_info['match_pct']:.0f}%</b> với biến thể "
                f"<b>{mt5_det_var['exp_id']}</b> (RF={mt5_det_var.get('rf', 0):.2f}) trong Stage 3!"
            )
        h_idiff = _eui.render_table(inputs_diff_df, title="⚠️ Bảng lệch tham số Inp* (Colab vs MT5 HTML)", pin_baseline=False, show_html=False)
        inputs_alert_html = (
            f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
            f"border-radius:8px;color:#ffa198;font-size:12.5px;'>"
            f"<b style='color:#f85149;'>⛔ [MT5_INPUTS_MISMATCH] Phát hiện {len(inputs_diffs)} tham số Inp* giữa Colab"
            f"{f' ({colab_variant})' if colab_variant else ''} và file MT5 HTML KHÔNG KHỚP NHAU!</b>{det_hint}<br>"
            f"So sánh 2 bộ setting khác nhau sẽ làm sai lệch Parity. Hãy kiểm tra lại file `.set` đã nạp trên MT5 hoặc chọn đúng Variant trên Colab."
            f"{_validator_doc_html(doc_txt)}</div>"
            + h_idiff
        )
        if strict_inputs:
            if show_html:
                try:
                    display(HTML(inputs_alert_html))
                except Exception:
                    pass
            det_short = (
                f" (MT5 khớp {det_info['match_pct']:.0f}% với {mt5_det_var['exp_id']})"
                if (mt5_det_var and det_info.get("match_pct", 0) >= 80) else ""
            )
            raise RuntimeError(
                f"⛔ [MT5_INPUTS_MISMATCH] Lệch {len(inputs_diffs)} tham số Inp* giữa Colab"
                f"{f' ({colab_variant})' if colab_variant else ''} và MT5 HTML{det_short}: "
                + ", ".join(f"{d['Param']}({d['Colab_Value']} vs MT5 {d['MT5_Key']}={d['MT5_Value']})" for d in inputs_diffs[:6])
                + f"\n\n📖 HƯỚNG DẪN CÁCH GỌI & SỬA NHANH:\n{doc_txt}"
            )

    champ_warn_html = ""
    active_var_name = str(
        colab_variant
        or (mt5_det_var["exp_id"] if (mt5_det_var and det_info.get("match_pct", 0.0) >= 80.0) else "")
    ).strip()
    if s3_champ and active_var_name and active_var_name.lower() != str(s3_champ["exp_id"]).lower():
        champ_msg = (
            f"⚠️ [STAGE4_NON_CHAMPION_INFO] Đang đối chiếu Parity cho biến thể <b>{active_var_name}</b>, "
            f"trong khi Global Champion của toàn Stage 3..3G là <b>{s3_champ['exp_id']}</b> "
            f"(RF={s3_champ.get('rf', 0):.2f}, Net={s3_champ.get('net_profit', 0):.2f}$). "
            f"Stage 4 vẫn tiếp tục chấm Parity 1:1 (nếu bạn lỡ tải nhầm `.set`, hãy tải lại `.set` của <b>{s3_champ['exp_id']}</b>)."
        )
        champ_warn_html = (
            f"<div style='margin:8px 0;padding:8px 12px;background:#3b2e00;border-left:4px solid #ffd740;"
            f"border-radius:6px;color:#ffd740;font-size:12.5px;'>{champ_msg}</div>"
        )
        if strict_champion:
            if show_html:
                try:
                    display(HTML(champ_warn_html + _validator_doc_html(doc_txt)))
                except Exception:
                    pass
            raise RuntimeError(
                f"⛔ [STAGE4_NON_CHAMPION_VARIANT] Stage 4 đang dùng `{active_var_name}` thay vì Global Champion `{s3_champ['exp_id']}` (RF={s3_champ.get('rf', 0):.2f}).\n\n"
                f"📖 HƯỚNG DẪN:\n{doc_txt}"
            )

    df_m = _normalize_trades_for_parity(_tp.mt5_deals_to_trades(mt5_raw_df), label="MT5")
    df_c = _normalize_trades_for_parity(colab_trades_df, label="Colab")

    c_sec = (df_c["Open_Time_UTC"].astype("datetime64[ns]").astype("int64") // 1_000_000_000).to_numpy(dtype=np.float64) if len(df_c) else np.array([], dtype=np.float64)
    c_dir = df_c["Type"].to_numpy(dtype=object) if len(df_c) else np.array([], dtype=object)
    m_sec_raw = (df_m["Open_Time_UTC"].astype("datetime64[ns]").astype("int64") // 1_000_000_000).to_numpy(dtype=np.float64) if len(df_m) else np.array([], dtype=np.float64)
    m_dir = df_m["Type"].to_numpy(dtype=object) if len(df_m) else np.array([], dtype=object)

    # Tự động dò lệch múi giờ Broker vs UTC nếu không chỉ định cứng
    used_tz = float(tz_offset_hours) if tz_offset_hours is not None else 0.0
    if tz_offset_hours is None and auto_tz_offset and len(c_sec) > 0 and len(m_sec_raw) > 0:
        best_tz = 0.0
        best_cnt = len(_greedy_fuzzy_match(c_sec, c_dir, m_sec_raw, m_dir, tolerance_sec))
        for off_h in range(-12, 13):
            if off_h == 0:
                continue
            cnt = len(_greedy_fuzzy_match(c_sec, c_dir, m_sec_raw - off_h * 3600.0, m_dir, tolerance_sec))
            if cnt > best_cnt:
                best_cnt = cnt
                best_tz = float(off_h)
        used_tz = best_tz

    if used_tz != 0.0 and len(df_m) > 0:
        df_m = df_m.copy()
        df_m["Open_Time_Aligned"] = df_m["Open_Time_UTC"] - pd.to_timedelta(used_tz, unit="h")
        df_m["Close_Time_Aligned"] = df_m["Close_Time_UTC"] - pd.to_timedelta(used_tz, unit="h")
    else:
        df_m = df_m.copy()
        df_m["Open_Time_Aligned"] = df_m["Open_Time_UTC"]
        df_m["Close_Time_Aligned"] = df_m["Close_Time_UTC"]

    # Lọc khoảng ngày (Từ ngày -> Đến ngày: ưu tiên tham số truyền vào -> mặc định Stage 1 2024-01-01->2026-12-31)
    proj_d0, proj_d1 = get_project_date_range()
    eff_d0 = str(date_from).strip() if (date_from and str(date_from).strip()) else proj_d0
    eff_d1 = str(date_to).strip() if (date_to and str(date_to).strip()) else proj_d1
    ts_d0 = pd.to_datetime(eff_d0, errors="coerce")
    ts_d1 = pd.to_datetime(eff_d1, errors="coerce")
    if pd.notna(ts_d1) and ts_d1.hour == 0 and ts_d1.minute == 0 and ts_d1.second == 0:
        ts_d1 = ts_d1 + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    if pd.notna(ts_d0):
        if len(df_c):
            df_c = df_c[df_c["Open_Time_UTC"] >= ts_d0].copy()
        if len(df_m):
            df_m = df_m[df_m["Open_Time_Aligned"] >= ts_d0].copy()
    if pd.notna(ts_d1):
        if len(df_c):
            df_c = df_c[df_c["Open_Time_UTC"] <= ts_d1].copy()
        if len(df_m):
            df_m = df_m[df_m["Open_Time_Aligned"] <= ts_d1].copy()

    # Phát hiện bẫy MT5 Strategy Tester nửa mở [From, To): chọn To=2026-11-30 sẽ dừng lúc 00:00 (bỏ ngày 30/11)
    end_excl_clipped = 0
    end_excl_warn_html = ""
    end_excl_diag = ""
    _end_day_ref = str(mt5_meta.get("date_to") or eff_d1 or "").strip()
    _ts_end_day = pd.to_datetime(_end_day_ref, errors="coerce")
    if pd.notna(_ts_end_day) and len(df_m) > 0 and len(df_c) > 0:
        _ts_end_00 = _ts_end_day.normalize()
        _ts_end_next = _ts_end_00 + pd.Timedelta(days=1)
        _m_max_t = df_m["Open_Time_Aligned"].max()
        _c_end_mask = (df_c["Open_Time_UTC"] >= _ts_end_00) & (df_c["Open_Time_UTC"] < _ts_end_next)
        _n_c_end = int(_c_end_mask.sum())
        if _m_max_t < _ts_end_00 and _n_c_end > 0:
            end_excl_clipped = _n_c_end
            _next_mt5_str = _ts_end_next.strftime("%Y.%m.%d")
            _end_str = _ts_end_00.strftime("%Y-%m-%d")
            _last_m_str = _m_max_t.strftime("%Y-%m-%d %H:%M")
            _action_note = (
                f"Validator đã <b>tự động cắt {_n_c_end} lệnh ngày {_end_str} của Colab</b> về <code>&lt; {_end_str} 00:00:00</code> để chấm Parity 1:1 công bằng."
                if auto_clip_mt5_end_exclusive
                else f"Colab đang dư <b>{_n_c_end} lệnh</b> trong ngày {_end_str} (tắt auto-clip)."
            )
            end_excl_diag = (
                f"MT5 Strategy Tester dùng khoảng nửa mở [From, To) — To={_end_str} dừng lúc 00:00 (lệnh cuối MT5: {_last_m_str}), "
                f"bỏ qua ngày {_end_str} trong khi Colab có {_n_c_end} lệnh. Muốn MT5 chạy hết ngày {_end_str}, đặt MT5 To = {_next_mt5_str}."
            )
            end_excl_warn_html = (
                f"<div style='margin:8px 0;padding:10px 14px;background:#3b2e00;border-left:4px solid #ffd740;"
                f"border-radius:6px;color:#ffd740;font-size:12.5px;'>"
                f"<b>⚠️ [MT5_END_DATE_EXCLUSIVE_TRAP] Lệch ngày cuối giữa MT5 và Colab ({_end_str}):</b><br>"
                f"MT5 dùng khoảng nửa mở <code>[From, To)</code> nên chọn <code>To = {_end_str}</code> sẽ dừng lúc <code>{_end_str} 00:00</code> "
                f"(lệnh cuối MT5: <code>{_last_m_str}</code>). {_action_note}<br>"
                f"👉 Muốn MT5 chạy đủ cả ngày <b>{_end_str}</b>, hãy chọn <b>To = {_next_mt5_str}</b> trên MT5 Strategy Tester!"
                f"</div>"
            )
            if auto_clip_mt5_end_exclusive:
                df_c = df_c[df_c["Open_Time_UTC"] < _ts_end_00].copy()

    # Tự động thu hẹp Colab theo khoảng ngày thực tế của MT5 nếu MT5 test kỳ ngắn hơn
    if auto_clip_to_mt5_range and len(df_m) > 0 and len(df_c) > 0:
        pad = pd.Timedelta(seconds=max(float(tolerance_sec), float(bar_sec)))
        m_min_t = df_m["Open_Time_Aligned"].min() - pad
        m_max_t = df_m["Open_Time_Aligned"].max() + pad
        df_c = df_c[(df_c["Open_Time_UTC"] >= m_min_t) & (df_c["Open_Time_UTC"] <= m_max_t)].copy()
        date_range_str = f"{df_m['Open_Time_Aligned'].min().strftime('%Y-%m-%d')} → {df_m['Open_Time_Aligned'].max().strftime('%Y-%m-%d')}"
    else:
        date_range_str = f"{eff_d0} → {eff_d1}"

    df_c = df_c.reset_index(drop=True)
    df_m = df_m.reset_index(drop=True)
    c_sec = (df_c["Open_Time_UTC"].astype("datetime64[ns]").astype("int64") // 1_000_000_000).to_numpy(dtype=np.float64) if len(df_c) else np.array([], dtype=np.float64)
    c_dir = df_c["Type"].to_numpy(dtype=object) if len(df_c) else np.array([], dtype=object)
    m_sec = (df_m["Open_Time_Aligned"].astype("datetime64[ns]").astype("int64") // 1_000_000_000).to_numpy(dtype=np.float64) if len(df_m) else np.array([], dtype=np.float64)
    m_dir = df_m["Type"].to_numpy(dtype=object) if len(df_m) else np.array([], dtype=object)

    # TẦNG 1: Fuzzy Time-Window 1-1 Matching
    pairs = _greedy_fuzzy_match(c_sec, c_dir, m_sec, m_dir, tolerance_sec)
    matched_c = {p[0] for p in pairs}
    matched_m = {p[1] for p in pairs}

    missed_in_colab_df = df_m.iloc[[i for i in range(len(df_m)) if i not in matched_m]].copy().reset_index(drop=True)
    extra_in_colab_df  = df_c.iloc[[i for i in range(len(df_c)) if i not in matched_c]].copy().reset_index(drop=True)

    # TẦNG 2: Execution Diff trên các lệnh MATCHED
    matched_rows = []
    shift_diffs_signed: List[float] = []
    shift_by_side = {"buy": [], "sell": []}
    err_counts = {
        "PRICE_ENTRY_SHIFT": 0,
        "VOLUME_MISMATCH": 0,
        "EXIT_REASON_DIFF": 0,
        "DURATION_DIFF": 0,
    }

    for c_idx, m_idx, dt_sec in pairs:
        rc = df_c.iloc[c_idx]
        rm = df_m.iloc[m_idx]

        px_diff = float(rc["Open_Price"]) - float(rm["Open_Price"])
        vol_diff = float(rc["Volume"]) - float(rm["Volume"])
        pnl_diff = float(rc["PnL"]) - float(rm["PnL"])

        dur_c = float((rc["Close_Time_UTC"] - rc["Open_Time_UTC"]).total_seconds()) if pd.notna(rc["Close_Time_UTC"]) else 0.0
        dur_m = float((rm["Close_Time_Aligned"] - rm["Open_Time_Aligned"]).total_seconds()) if pd.notna(rm["Close_Time_Aligned"]) else 0.0
        dur_diff = dur_c - dur_m

        grp_c = _canonical_exit_group(rc["Reason"])
        grp_m = _canonical_exit_group(rm["Reason"])

        flags: List[str] = []
        severity = "PASS"

        if abs(px_diff) > 1.0 * float(spread_est):
            flags.append("PRICE_ENTRY_SHIFT")
            err_counts["PRICE_ENTRY_SHIFT"] += 1
            shift_diffs_signed.append(px_diff)
            shift_by_side[str(rc["Type"])].append(px_diff)
            severity = "FAIL" if abs(px_diff) > 2.0 * float(spread_est) else ("WARN" if severity == "PASS" else severity)

        if abs(vol_diff) > float(vol_tol):
            flags.append("VOLUME_MISMATCH")
            err_counts["VOLUME_MISMATCH"] += 1
            severity = "FAIL"

        if grp_c != grp_m and grp_c != "OTHER" and grp_m != "OTHER":
            flags.append("EXIT_REASON_DIFF")
            err_counts["EXIT_REASON_DIFF"] += 1
            if {grp_c, grp_m} == {"SL", "TP"}:
                severity = "FAIL"
            elif severity == "PASS":
                severity = "WARN"

        if abs(dur_diff) > float(bar_sec):
            flags.append("DURATION_DIFF")
            err_counts["DURATION_DIFF"] += 1
            if abs(dur_diff) > 3.0 * float(bar_sec):
                severity = "FAIL"
            elif severity == "PASS":
                severity = "WARN"

        matched_rows.append({
            "Open_Time_Colab": str(rc["Open_Time_UTC"]),
            "Open_Time_MT5": str(rm["Open_Time_UTC"]),
            "Time_Diff_s": round(float(dt_sec), 2),
            "Type": str(rc["Type"]).upper(),
            "Vol_Colab": round(float(rc["Volume"]), 4),
            "Vol_MT5": round(float(rm["Volume"]), 4),
            "Open_Colab": round(float(rc["Open_Price"]), 2),
            "Open_MT5": round(float(rm["Open_Price"]), 2),
            "Entry_Diff": round(px_diff, 3),
            "Reason_Colab": str(rc["Reason"]),
            "Reason_MT5": str(rm["Reason"]),
            "Dur_Diff_s": round(dur_diff, 1),
            "PnL_Colab": round(float(rc["PnL"]), 2),
            "PnL_MT5": round(float(rm["PnL"]), 2),
            "PnL_Diff": round(pnl_diff, 2),
            "Abs_PnL_Diff": round(abs(pnl_diff), 2),
            "Flags": ", ".join(flags) if flags else "OK",
            "Status": severity,
        })

    matched_df = pd.DataFrame(matched_rows)
    n_c, n_m, n_match = len(df_c), len(df_m), len(matched_df)
    denom = max(n_c, n_m, 1)
    match_rate = round(100.0 * n_match / denom, 2)
    net_c = round(float(df_c["PnL"].sum()), 2) if n_c else 0.0
    net_m = round(float(df_m["PnL"].sum()), 2) if n_m else 0.0
    n_fail_rows = int((matched_df["Status"] == "FAIL").sum()) if n_match else 0
    n_warn_rows = int((matched_df["Status"] == "WARN").sum()) if n_match else 0
    passed = bool(match_rate >= float(min_match_rate) and n_match > 0)

    # TẦNG 3: Root-Cause Summary
    summary_df = pd.DataFrame([{
        "Date_Range": date_range_str,
        "Match_Rate_%": match_rate,
        "Matched": f"{n_match}/{denom}",
        "MT5_Trades": n_m,
        "Colab_Trades": n_c,
        "Missed_in_Colab": len(missed_in_colab_df),
        "Extra_in_Colab": len(extra_in_colab_df),
        "Matched_FAIL": n_fail_rows,
        "Matched_WARN": n_warn_rows,
        "TZ_Offset_H": f"{used_tz:+.0f}h",
        "Net_Colab": net_c,
        "Net_MT5": net_m,
        "Net_Diff": round(net_c - net_m, 2),
        "Verdict": "✅ PASS" if passed else "⛔ FAIL",
    }])

    cluster_rows = []
    if err_counts["PRICE_ENTRY_SHIFT"] > 0:
        med_sh = float(np.median(shift_diffs_signed))
        same_sign_ratio = max(
            sum(1 for x in shift_diffs_signed if x > 0),
            sum(1 for x in shift_diffs_signed if x < 0),
        ) / len(shift_diffs_signed)
        side_note = (
            f"BUY={len(shift_by_side['buy'])}, SELL={len(shift_by_side['sell'])}"
        )
        if same_sign_ratio >= 0.7:
            diag = (
                f"Khả năng cao thiếu bù Bid/Ask spread ({side_note}, median lệch {med_sh:+.2f}$). "
                f"Kiểm tra khớp BUY=Ask / SELL=Bid."
            )
        else:
            diag = f"Lệch giá vào lệnh 2 chiều ({side_note}, median {med_sh:+.2f}$) — nghi ngờ lệch tick hoặc slippage mở nến."
        cluster_rows.append({"Error_Cluster": "PRICE_ENTRY_SHIFT", "Count": err_counts["PRICE_ENTRY_SHIFT"], "Severity": "FAIL/WARN", "Root_Cause_Diagnosis": diag})

    if err_counts["VOLUME_MISMATCH"] > 0:
        cluster_rows.append({
            "Error_Cluster": "VOLUME_MISMATCH",
            "Count": err_counts["VOLUME_MISMATCH"],
            "Severity": "FAIL",
            "Root_Cause_Diagnosis": "Sai lệch khối lượng lot — kiểm tra công thức tính % risk, contract_size hoặc làm tròn floor(lot_step).",
        })

    if err_counts["EXIT_REASON_DIFF"] > 0:
        cluster_rows.append({
            "Error_Cluster": "EXIT_REASON_DIFF",
            "Count": err_counts["EXIT_REASON_DIFF"],
            "Severity": "FAIL/WARN",
            "Root_Cause_Diagnosis": "Khác lý do đóng lệnh (vd SL vs TP) — kiểm tra thứ tự quét giá trong cùng 1 nến/tick hoặc logic BE/Trailing.",
        })

    if err_counts["DURATION_DIFF"] > 0:
        cluster_rows.append({
            "Error_Cluster": "DURATION_DIFF",
            "Count": err_counts["DURATION_DIFF"],
            "Severity": "WARN/FAIL",
            "Root_Cause_Diagnosis": f"Thời gian giữ lệnh lệch > {int(bar_sec)}s — kiểm tra dời SL/TP (BE/Trailing) hoặc giờ đóng cuối ngày/cuối tuần.",
        })

    if len(missed_in_colab_df) > 0:
        cluster_rows.append({
            "Error_Cluster": "MISSED_IN_COLAB",
            "Count": len(missed_in_colab_df),
            "Severity": "WARN",
            "Root_Cause_Diagnosis": "MT5 có nhưng Colab không mở — thường do Colab lọc điều kiện quá chặt, lệch múi giờ phiên hoặc lệch warm-up chỉ báo.",
        })

    if len(extra_in_colab_df) > 0:
        cluster_rows.append({
            "Error_Cluster": "EXTRA_IN_COLAB",
            "Count": len(extra_in_colab_df),
            "Severity": "WARN",
            "Root_Cause_Diagnosis": "Colab có nhưng MT5 không mở — thường do MT5 từ chối (Invalid stops, Stops/Freeze Level, thiếu margin hoặc cooldown/daily pause).",
        })

    # TẦNG 2B: Behavioral Audit trực tiếp trên lệnh MT5 (bắt lỗi cắt SL giữa nến & vượt Hard Cap)
    intrabar_viol_rows = []
    hard_cap_exceed_cnt = 0
    if len(df_m) > 0 and float(bar_sec) > 0:
        for _mi, _rm in df_m.iterrows():
            _pnl_m = float(_rm["PnL"])
            _grp_m = _canonical_exit_group(_rm["Reason"])
            _ct_m = _rm["Close_Time_Aligned"]
            if float(hard_sl_cap_usd) > 0 and _pnl_m < -(float(hard_sl_cap_usd) * 1.25 + 1.0):
                hard_cap_exceed_cnt += 1
            if (
                sl_on_bar_close
                and float(hard_sl_cap_usd) > 0
                and _pnl_m < -0.50
                and _grp_m in ("SL", "OTHER")
                and pd.notna(_ct_m)
            ):
                _c_sec_val = float(_ct_m.value // 1_000_000_000)
                _mod_b = _c_sec_val % float(bar_sec)
                _dist_b = min(_mod_b, float(bar_sec) - _mod_b)
                if _dist_b > float(bar_close_tol_sec) and abs(_pnl_m) < float(hard_sl_cap_usd) * 0.85:
                    intrabar_viol_rows.append({
                        "MT5_Open_Time": str(_rm["Open_Time_UTC"]),
                        "MT5_Close_Time": str(_rm["Close_Time_UTC"]),
                        "Type": str(_rm["Type"]).upper(),
                        "Close_Price": round(float(_rm["Close_Price"]), 2),
                        "PnL ($)": round(_pnl_m, 2),
                        "Off_Bar_Sec": round(_dist_b, 1),
                        "Reason": str(_rm["Reason"]),
                    })

    intrabar_sl_df = pd.DataFrame(intrabar_viol_rows) if intrabar_viol_rows else pd.DataFrame(
        columns=["MT5_Open_Time", "MT5_Close_Time", "Type", "Close_Price", "PnL ($)", "Off_Bar_Sec", "Reason"]
    )
    intrabar_alert_html = ""
    if len(intrabar_sl_df) > 0:
        _ex0 = intrabar_sl_df.iloc[0]
        cluster_rows.append({
            "Error_Cluster": "MT5_INTRABAR_SL_VIOLATION",
            "Count": len(intrabar_sl_df),
            "Severity": "FAIL",
            "Root_Cause_Diagnosis": (
                f"MT5 cắt SL GIỮA NẾN khi lỗ nhỏ hơn Hard Cap ${hard_sl_cap_usd:.0f} "
                f"(vd đóng lúc {_ex0['MT5_Close_Time']}, lệch {_ex0['Off_Bar_Sec']}s, lỗ {_ex0['PnL ($)']}$)! "
                f"File `.mq5` đang gửi thẳng Virtual SL lên Broker thay vì Hard Cap ${hard_sl_cap_usd:.0f} + đóng Virtual SL ở OnNewBar."
            ),
        })
        intrabar_alert_html = (
            f"<div style='margin:8px 0;padding:10px 14px;background:#2b1111;border:1px solid #f85149;"
            f"border-radius:8px;color:#ffa198;font-size:12.5px;'>"
            f"<b style='color:#f85149;'>⛔ [MT5_INTRABAR_SL_VIOLATION] Phát hiện {len(intrabar_sl_df)} lệnh MT5 bị cắt SL GIỮA NẾN "
            f"(lỗ &lt; Hard Cap ${hard_sl_cap_usd:.0f})!</b><br>"
            f"Ví dụ: Mở <code>{_ex0['MT5_Open_Time']}</code> → Đóng <code>{_ex0['MT5_Close_Time']}</code> "
            f"(lệch mốc nến <b>{_ex0['Off_Bar_Sec']}s</b>, PnL=<b>{_ex0['PnL ($)']}$</b>). "
            f"Hãy sửa `.mq5` dùng <code>EAQ_CalcHardCapSL</code> (${hard_sl_cap_usd:.0f}) làm SL Broker và <code>EAQ_CheckBarCloseVirtSL</code> trong <code>OnNewBar</code>!"
            f"{_validator_doc_html(_VALIDATOR_FIX_DOCS['MQ5_AUDIT_GUARD'])}</div>"
        )

    if hard_cap_exceed_cnt > 0:
        cluster_rows.append({
            "Error_Cluster": "MT5_HARD_CAP_EXCEEDED",
            "Count": hard_cap_exceed_cnt,
            "Severity": "FAIL",
            "Root_Cause_Diagnosis": f"Có {hard_cap_exceed_cnt} lệnh MT5 lỗ vượt quá Hard Cap ${hard_sl_cap_usd:.0f} — kiểm tra lại công thức `EAQ_CalcHardCapSL` hoặc trượt giá rollover.",
        })

    if end_excl_clipped > 0:
        cluster_rows.append({
            "Error_Cluster": "MT5_END_DATE_EXCLUSIVE_TRAP",
            "Count": end_excl_clipped,
            "Severity": "WARN",
            "Root_Cause_Diagnosis": end_excl_diag,
        })

    if not cluster_rows:
        cluster_rows.append({
            "Error_Cluster": "NO_SYSTEMIC_ERRORS",
            "Count": 0,
            "Severity": "PASS",
            "Root_Cause_Diagnosis": "✅ Không phát hiện cụm lỗi hệ thống nào giữa Colab và MT5!",
        })
    clusters_df = pd.DataFrame(cluster_rows).sort_values("Count", ascending=False).reset_index(drop=True)

    worst_cols = [
        "Open_Time_Colab", "Open_Time_MT5", "Type", "Open_Colab", "Open_MT5",
        "Entry_Diff", "Reason_Colab", "Reason_MT5", "PnL_Colab", "PnL_MT5", "PnL_Diff", "Flags", "Status",
    ]
    if n_match > 0:
        worst5_df = (
            matched_df.sort_values("Abs_PnL_Diff", ascending=False)
            .head(int(top_n_worst))[worst_cols]
            .reset_index(drop=True)
        )
    else:
        worst5_df = pd.DataFrame(columns=worst_cols)

    # Render HTML Dark-Mode chuẩn ea-ui-tbl (tương thích Changelog Guard & Stage 6 parity_html)
    badge_bg = "#0d1f14" if passed else "#2b1111"
    badge_bd = "#2ea043" if passed else "#f85149"
    badge_cl = "#3fb950" if passed else "#f85149"
    badge_html = (
        f"<div style='margin:8px 0;padding:10px 14px;background:{badge_bg};border:1px solid {badge_bd};"
        f"border-radius:8px;color:{badge_cl};font-size:13px;font-weight:700;'>"
        f"{'✅' if passed else '⛔'} MT5 PARITY AUDIT (3-LAYER): {'PASS' if passed else 'FAIL'} — "
        f"Match Rate: {match_rate:.2f}% ({n_match}/{denom} lệnh) | "
        f"Missed in Colab: {len(missed_in_colab_df)} | Extra in Colab: {len(extra_in_colab_df)} | "
        f"TZ Offset: {used_tz:+.0f}h (tol={tolerance_sec}s)"
        f"</div>"
    )

    h_sum = _eui.render_table(summary_df, title="📊 Tầng 1 & 3 — Tổng quan Parity (Colab ↔ MT5)", pin_baseline=False, show_html=False)
    h_cls = _eui.render_table(clusters_df, title="🔍 Tầng 2 & 3 — Top Error Clusters & Chẩn đoán nguyên nhân gốc", pin_baseline=False, show_html=False)
    h_w5  = _eui.render_table(worst5_df, title=f"🎯 Tầng 3 — Top {int(top_n_worst)} Worst Discrepancies (Mở đúng giờ này trên MT5 Visual Mode)", pin_baseline=False, show_html=False)
    doc_block = _validator_doc_html(doc_txt) if not passed else ""
    full_html = inputs_alert_html + intrabar_alert_html + end_excl_warn_html + champ_warn_html + badge_html + h_sum + h_cls + h_w5 + doc_block

    if show_html:
        try:
            display(HTML(full_html))
        except Exception:
            pass

    if (not passed) and strict:
        raise RuntimeError(
            f"⛔ [MT5 PARITY FAIL] Match Rate = {match_rate:.2f}% < {min_match_rate:.1f}% "
            f"(Matched={n_match}/{denom}, Missed={len(missed_in_colab_df)}, Extra={len(extra_in_colab_df)}).\n\n"
            f"📖 HƯỚNG DẪN CÁCH GỌI & ĐỐI CHIẾU:\n{doc_txt}"
        )

    return {
        "passed": passed,
        "match_rate": match_rate,
        "tz_offset_hours": used_tz,
        "date_range": date_range_str,
        "mt5_meta": mt5_meta,
        "mt5_detected_variant": mt5_det_var,
        "stage3_champion": s3_champ,
        "inputs_diff_df": inputs_diff_df,
        "intrabar_sl_violations_df": intrabar_sl_df,
        "mt5_end_exclusive_clipped": int(end_excl_clipped),
        "summary_df": summary_df,
        "clusters_df": clusters_df,
        "worst5_df": worst5_df,
        "matched_df": matched_df,
        "missed_in_colab_df": missed_in_colab_df,
        "extra_in_colab_df": extra_in_colab_df,
        "html": full_html,
    }


# ---------------------------------------------------------------------------
# 7. MQL5 STATIC CODE AUDITOR (QUÉT FILE .mq5 TRƯỚC KHI BIÊN DỊCH / TEST MT5)
# ---------------------------------------------------------------------------
def audit_mq5_source(
    mq5_source: str,
    *,
    sl_on_bar_close: bool = True,
    hard_sl_cap_usd: float = 20.0,
    expect_wilder_adx: bool = False,
    expected_set_params: Optional[Dict[str, Any]] = None,
    strict: bool = False,
    show_html: bool = True,
) -> Dict[str, Any]:
    """
    Quét tĩnh file `.mq5` (đường dẫn file hoặc chuỗi code MQL5) để chặn 5 lỗi phổ biến gây lệch MT5 vs Colab:
      1. `MQ5_VIRT_SL_SENT_TO_BROKER`: Gửi thẳng Virtual SL lên Broker thay vì Hard Cap `$20` + đóng Virtual SL khi đóng nến (`OnNewBar`).
      2. `MQ5_LOOKAHEAD_BAR0`: Lấy tín hiệu từ bar `0` (nến đang chạy) thay vì bar `>= 1` (nến đã đóng).
      3. `MQ5_NO_SESSION_GUARD`: Thiếu `IsMarketTradeAllowed()` / `SymbolInfoSessionTrade` / Session Lock.
      4. `MQ5_INDICATOR_MISMATCH`: Gọi `iADX()` (MT5 dùng EMA) khi Colab dùng `calc_adx()` (Wilder — khớp `iADXWilder()`).
      5. `MQ5_NO_FRIDAY_CLOSE`: Thiếu logic đóng lệnh cuối tuần (`FriClose`).

    Trả về `dict`: `{"passed", "fail_count", "warn_count", "report_df", "issues", "html"}`.
    """
    from . import ui as _eui

    doc_txt = _VALIDATOR_FIX_DOCS["MQ5_AUDIT_GUARD"]
    src_label = "inline_mq5"
    if isinstance(mq5_source, str) and os.path.isfile(mq5_source.strip()):
        src_label = os.path.basename(mq5_source.strip())
        with open(mq5_source.strip(), "r", encoding="utf-8", errors="ignore") as _f:
            raw = _f.read()
    elif isinstance(mq5_source, str):
        raw = mq5_source
    else:
        raise TypeError(f"`mq5_source` phải là đường dẫn file .mq5 hoặc chuỗi code MQL5 (nhận {type(mq5_source).__name__}).")

    # Loại bỏ comment // và /* */ để quét code chính xác
    clean = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
    clean = re.sub(r"//[^\n]*", "", clean)

    checks: List[Dict[str, Any]] = []
    issues: List[str] = []

    # 1. Hard Cap SL ($20) vs Virtual Bar-Close SL
    if sl_on_bar_close:
        has_hardcap_calc = bool(
            re.search(r"\b(EAQ_CalcHardCapSL|hard_?sl|HardSL|hardCap|MaxSLUSD|InpMaxSL)\b", clean, re.IGNORECASE)
        )
        has_newbar_close = bool(
            re.search(r"\b(EAQ_CheckBarCloseVirtSL|PositionClose)\b", clean)
            and re.search(r"\b(isNewBar|lastBarTime|g_lastBar|iTime\s*\(|EAQ_CheckBarCloseVirtSL)\b", clean, re.IGNORECASE)
        )
        # Bắt lỗi truyền thẳng virtSL/swingSL/atrSL/sigSL vào trade.Buy/Sell(..., sl, tp)
        bad_order_sl = re.findall(
            r"\b(?:Buy|Sell)\s*\([^;]*?,\s*([A-Za-z0-9_]*(?:virt|swing|atr|sig|raw)[A-Za-z0-9_]*sl[A-Za-z0-9_]*)\s*,",
            clean, flags=re.IGNORECASE,
        )
        if bad_order_sl:
            msg = f"[MQ5_VIRT_SL_SENT_TO_BROKER] Phát hiện truyền trực tiếp `{bad_order_sl[0]}` vào `Buy/Sell` — sẽ bị MT5 cắt SL giữa nến! Phải truyền `hardSL` (${hard_sl_cap_usd:.0f}) từ `EAQ_CalcHardCapSL`."
            checks.append({"Rule": "MQ5_VIRT_SL_SENT_TO_BROKER", "Status": "❌ FAIL", "Detail": msg})
            issues.append(msg)
        elif not has_hardcap_calc or not has_newbar_close:
            miss = []
            if not has_hardcap_calc:
                miss.append(f"chưa thấy tính Hard Cap SL (${hard_sl_cap_usd:.0f})")
            if not has_newbar_close:
                miss.append("chưa thấy đóng Virtual SL theo nến đóng (`EAQ_CheckBarCloseVirtSL` / `PositionClose` trong `isNewBar`)")
            msg = f"[MQ5_VIRT_SL_SENT_TO_BROKER] Thiếu cơ chế Bar-Close SL + Hard Cap: {'; '.join(miss)}."
            checks.append({"Rule": "MQ5_VIRT_SL_SENT_TO_BROKER", "Status": "❌ FAIL", "Detail": msg})
            issues.append(msg)
        else:
            checks.append({"Rule": "MQ5_VIRT_SL_SENT_TO_BROKER", "Status": "✅ PASS", "Detail": f"Đã có Hard Cap SL (${hard_sl_cap_usd:.0f}) + đóng Virtual SL theo nến đóng."})

    # 2. Look-Ahead bar 0 check (CopyBuffer 3rd arg start_pos == 0, or iClose/iHigh/iLow/iOpen shift == 0)
    la_hits = re.findall(r"\b(CopyBuffer\s*\(\s*[^,]+,\s*[^,]+,\s*0\s*,|i(?:Close|High|Low|Open)\s*\([^;]+,\s*0\s*\))", clean)
    if la_hits:
        msg = f"[MQ5_LOOKAHEAD_BAR0] Phát hiện đọc giá/chỉ báo ở bar 0 (`{la_hits[0][:50]}`) — nguy cơ Look-Ahead! Hãy dùng shift >= 1 (nến đã đóng)."
        checks.append({"Rule": "MQ5_LOOKAHEAD_BAR0", "Status": "❌ FAIL", "Detail": msg})
        issues.append(msg)
    else:
        checks.append({"Rule": "MQ5_LOOKAHEAD_BAR0", "Status": "✅ PASS", "Detail": "Không phát hiện đọc tín hiệu từ bar 0."})

    # 3. Session & Market-Closed Guard
    has_sess = bool(
        re.search(r"\b(IsMarketTradeAllowed|EAQ_IsMarketTradeAllowed|SymbolInfoSessionTrade|SYMBOL_TRADE_MODE_FULL)\b", clean)
    )
    if not has_sess:
        msg = "[MQ5_NO_SESSION_GUARD] Thiếu kiểm tra `IsMarketTradeAllowed()` / `SymbolInfoSessionTrade` trước khi đặt/đóng/sửa lệnh!"
        checks.append({"Rule": "MQ5_NO_SESSION_GUARD", "Status": "❌ FAIL", "Detail": msg})
        issues.append(msg)
    else:
        checks.append({"Rule": "MQ5_NO_SESSION_GUARD", "Status": "✅ PASS", "Detail": "Đã có Market-Closed & Session Guard."})

    # 4. Indicator Parity (iADX vs iADXWilder)
    uses_iadx_ema = bool(re.search(r"\biADX\s*\(", clean))
    uses_iadx_wilder = bool(re.search(r"\biADXWilder\s*\(", clean))
    if uses_iadx_ema and not uses_iadx_wilder:
        st = "❌ FAIL" if expect_wilder_adx else "⚠️ WARN"
        msg = "[MQ5_INDICATOR_MISMATCH] File `.mq5` đang gọi `iADX()` (MT5 dùng EMA) trong khi `ea_core.indicators.calc_adx()` dùng Wilder (`iADXWilder()`). Đổi sang `iADXWilder()` để khớp 1:1 với Colab!"
        checks.append({"Rule": "MQ5_INDICATOR_MISMATCH", "Status": st, "Detail": msg})
        if expect_wilder_adx:
            issues.append(msg)
    else:
        checks.append({"Rule": "MQ5_INDICATOR_MISMATCH", "Status": "✅ PASS", "Detail": "Không phát hiện lệch hàm chỉ báo `iADX` vs `iADXWilder`."})

    # 5. Friday Close Guard
    has_fri = bool(re.search(r"\b(EAQ_IsFridayCutoff|FriClose|InpFriClose|day_of_week\s*==\s*5)\b", clean, re.IGNORECASE))
    if not has_fri:
        checks.append({"Rule": "MQ5_NO_FRIDAY_CLOSE", "Status": "⚠️ WARN", "Detail": "[MQ5_NO_FRIDAY_CLOSE] Chưa thấy logic đóng lệnh cuối tuần (`EAQ_IsFridayCutoff` / `InpFriCloseMin`)."})
    else:
        checks.append({"Rule": "MQ5_NO_FRIDAY_CLOSE", "Status": "✅ PASS", "Detail": "Đã có kiểm tra đóng lệnh cuối tuần (Friday Close)."})

    # 6. Enum Condition vs String .set Trap (MT5 parses string 'CROSS_DOWN' into enum as 0 = COND_OFF!)
    enum_cond_hits = re.findall(r"\binput\s+ENUM_[A-Za-z0-9_]+\s+(Inp[A-Za-z0-9_]*Cond[A-Za-z0-9_]*)\b", clean, re.IGNORECASE)
    if enum_cond_hits:
        msg = (
            f"[MQ5_ENUM_COND_SET_TRAP] Phát hiện khai báo `input ENUM_* {enum_cond_hits[0]}`! "
            f"Khi nạp file `.set` từ Colab (xuất dạng chuỗi `CROSS_UP`/`CROSS_DOWN`), MT5 sẽ ép chuỗi về `0 = COND_OFF` (luôn PASS)! "
            f"Hãy đổi sang `input string {enum_cond_hits[0]} = \"CROSS_UP\";` và dùng `EAQ_ParseCond(...)` trong `RiskGuard.mqh`."
        )
        checks.append({"Rule": "MQ5_ENUM_COND_SET_TRAP", "Status": "❌ FAIL", "Detail": msg})
        issues.append(msg)
    else:
        checks.append({"Rule": "MQ5_ENUM_COND_SET_TRAP", "Status": "✅ PASS", "Detail": "Không dính bẫy `input ENUM_* Inp*Cond` khi nạp file `.set` chuỗi từ Colab."})

    # 7. MQL5 Header API Contract Gate (prevents compile regressions against Dashboard.mqh & RiskGuard.mqh)
    def _split_top_args(src_str: str, open_paren_idx: int) -> Optional[List[str]]:
        depth = 0
        in_str = False
        esc = False
        args: List[str] = []
        cur: List[str] = []
        for idx in range(open_paren_idx + 1, len(src_str)):
            ch = src_str[idx]
            if in_str:
                cur.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
                cur.append(ch)
            elif ch == "(":
                depth += 1
                cur.append(ch)
            elif ch == ")":
                if depth == 0:
                    s_cur = "".join(cur).strip()
                    if s_cur or args:
                        args.append(s_cur)
                    return args
                depth -= 1
                cur.append(ch)
            elif ch == "," and depth == 0:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        return None

    api_errs: List[str] = []
    if re.search(r"\bEAQ_IsInSession\s*\(", clean):
        api_errs.append("Gọi hàm không tồn tại `EAQ_IsInSession(...)` — hàm đúng trong `RiskGuard.mqh` là `EAQ_IsMarketTradeAllowed(_Symbol, startMin, endMin)`.")
    if "CEAQProDashboard" in clean and re.search(r"\.\s*Deinit\s*\(", clean):
        api_errs.append("Gọi `.Deinit()` trên `CEAQProDashboard` — hàm đúng trong `Dashboard.mqh` là `.Destroy()`.")
    for m_oce in re.finditer(r"\bg_dash\s*\.\s*OnChartEvent\s*\(", clean):
        oce_args = _split_top_args(clean, m_oce.end() - 1)
        if oce_args is not None and len(oce_args) != 2:
            api_errs.append(f"`g_dash.OnChartEvent(...)` truyền {len(oce_args)} tham số, nhưng `Dashboard.mqh:642` yêu cầu đúng 2 tham số `(id, sparam)`.")
    for m_di in re.finditer(r"\bg_dash\s*\.\s*Init\s*\(", clean):
        di_args = _split_top_args(clean, m_di.end() - 1)
        if di_args is not None:
            if len(di_args) not in (2, 3):
                api_errs.append(f"`g_dash.Init(...)` truyền {len(di_args)} tham số, nhưng `Dashboard.mqh:626` yêu cầu `(prefix, title[, enabled])`.")
            elif re.fullmatch(r"\d+", di_args[1].strip()):
                api_errs.append(f"`g_dash.Init(...)` truyền số nguyên `{di_args[1]}` làm tham số thứ 2 — `Dashboard.mqh:626` yêu cầu `(prefix_str, title_str, enabled_bool)`.")
    for m_du in re.finditer(r"\bg_dash\s*\.\s*Update\s*\(", clean):
        du_args = _split_top_args(clean, m_du.end() - 1)
        if du_args is not None:
            if len(du_args) != 27:
                api_errs.append(f"`g_dash.Update(...)` truyền {len(du_args)} tham số, nhưng `Dashboard.mqh:673` yêu cầu đúng 27 tham số.")
            else:
                # Arg 25 (posStr) & Arg 26 (lastStr) must be strings (not bare numeric literal 0.0), Arg 27 (atrVal) must be double (not "")
                if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", du_args[24].strip()) or re.fullmatch(r"[-+]?\d+(?:\.\d+)?", du_args[25].strip()):
                    api_errs.append("`g_dash.Update(...)` truyền số cho tham số #25/#26 (`posStr`/`lastStr` phải là `string` theo `Dashboard.mqh:692-693`).")
                if du_args[26].strip().startswith('"'):
                    api_errs.append("`g_dash.Update(...)` truyền chuỗi cho tham số #27 (`atrVal` phải là `double` theo `Dashboard.mqh:694`).")
    for m_cg in re.finditer(r"\.\s*ConfigureGuard\s*\(", clean):
        cg_args = _split_top_args(clean, m_cg.end() - 1)
        if cg_args is not None and len(cg_args) >= 2:
            if re.search(r"StartMin|startMin", cg_args[0]):
                api_errs.append("`ConfigureGuard(...)` sai thứ tự tham số: tham số #1 phải là `maxSlUsd` (`double`), #2 là `slOnBarClose` (`bool`), #3 là `ENUM_TIMEFRAMES`.")

    if api_errs:
        msg = "[MQ5_HEADER_API_CONTRACT] Lỗi sai chữ ký hàm `Dashboard.mqh` / `RiskGuard.mqh`: " + " | ".join(api_errs)
        checks.append({"Rule": "MQ5_HEADER_API_CONTRACT", "Status": "❌ FAIL", "Detail": msg})
        issues.append(msg)
    else:
        checks.append({"Rule": "MQ5_HEADER_API_CONTRACT", "Status": "✅ PASS", "Detail": "Chữ ký hàm `CEAQProDashboard` & `CEAQTrade` khớp 100% với `Dashboard.mqh` / `RiskGuard.mqh`."})

    # 8. MQL5 Syntax Sanity (balanced braces/parens, no leaked Python True/False/None or unformatted {placeholder})
    no_str = re.sub(r'"(?:\\.|[^"\\])*"', '""', clean)
    syn_errs: List[str] = []
    if no_str.count("{") != no_str.count("}"):
        syn_errs.append(f"Lệch ngoặc nhọn `{{}}`: {{={no_str.count('{')} vs }}={no_str.count('}')}.")
    if no_str.count("(") != no_str.count(")"):
        syn_errs.append(f"Lệch ngoặc tròn `()`: (={no_str.count('(')} vs )={no_str.count(')')}.")
    if re.search(r"=\s*(?:True|False|None)\s*;", no_str):
        syn_errs.append("Phát hiện giá trị Python `True`/`False`/`None` lọt vào mã MQL5 (phải là `true`/`false`/`NULL`).")
    leaked_ph = re.findall(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}", no_str)
    if leaked_ph:
        syn_errs.append(f"Phát hiện biến template Python chưa thay thế: {', '.join(leaked_ph[:4])}.")
    if syn_errs:
        msg = "[MQ5_SYNTAX_SANITY] Lỗi cú pháp MQL5 cơ bản: " + " | ".join(syn_errs)
        checks.append({"Rule": "MQ5_SYNTAX_SANITY", "Status": "❌ FAIL", "Detail": msg})
        issues.append(msg)
    else:
        checks.append({"Rule": "MQ5_SYNTAX_SANITY", "Status": "✅ PASS", "Detail": "Cân bằng ngoặc `{}`/`()`, không lọt biến Python vào mã MQL5."})

    # 9. .set ↔ .mq5 Input Parameter Parity (every Inp* in .set must be declared in .mq5)
    if isinstance(expected_set_params, dict) and expected_set_params:
        _ignore_inp = {"InpSymbol", "InpComment", "InpPreset", "InpVariantName", "InpEA"}
        declared_inps = set(re.findall(r"\binput\s+[A-Za-z0-9_]+\s+(Inp[A-Za-z0-9_]+)\b", clean))
        missing_inps = [
            str(k) for k in expected_set_params.keys()
            if isinstance(k, str) and k.startswith("Inp") and k not in _ignore_inp and k not in declared_inps
        ]
        # Only fail when a significant fraction or explicit preset params are missing? No — check strictly,
        # while allowing known cross-preset alias keys if the MQ5 declares the canonical equivalent.
        _alias_equiv = {
            "InpTP_RR": "InpTPRR", "InpTPRR": "InpTP_RR",
            "InpLotSize": "InpFixedLot", "InpFixedLot": "InpLotSize",
            "InpSessStart": "InpStartMin", "InpSessEnd": "InpEndMin",
            "InpStartMin": "InpSessStart", "InpEndMin": "InpSessEnd",
        }
        truly_missing = [
            k for k in missing_inps
            if _alias_equiv.get(k, "") not in declared_inps
        ]
        if truly_missing and len(declared_inps) > 0:
            msg = (
                f"[MQ5_SET_PARAM_PARITY] File `.set` truyền {len(truly_missing)} tham số không tồn tại trong `.mq5`: "
                f"{', '.join(truly_missing[:6])}. Cần đồng bộ khai báo `input` trong `ea_core/mq5_gen.py`!"
            )
            checks.append({"Rule": "MQ5_SET_PARAM_PARITY", "Status": "⚠️ WARN", "Detail": msg})
        else:
            checks.append({"Rule": "MQ5_SET_PARAM_PARITY", "Status": "✅ PASS", "Detail": f"Khớp tham số `.set` ↔ `.mq5` ({len(declared_inps)} inputs)."})

    report_df = pd.DataFrame(checks)
    fail_cnt = int((report_df["Status"] == "❌ FAIL").sum())
    warn_cnt = int((report_df["Status"] == "⚠️ WARN").sum())
    passed = (fail_cnt == 0)

    badge_bg = "#0d1f14" if passed else "#2b1111"
    badge_bd = "#2ea043" if passed else "#f85149"
    badge_cl = "#3fb950" if passed else "#f85149"
    badge_html = (
        f"<div style='margin:8px 0;padding:10px 14px;background:{badge_bg};border:1px solid {badge_bd};"
        f"border-radius:8px;color:{badge_cl};font-size:13px;font-weight:700;'>"
        f"{'✅' if passed else '⛔'} MQL5 STATIC AUDIT ({src_label}): {'PASS' if passed else 'FAIL'} "
        f"— FAIL: {fail_cnt} | WARN: {warn_cnt}</div>"
    )
    tbl_html = _eui.render_table(report_df, title=f"🛡️ MQL5 Code Audit — {src_label}", pin_baseline=False, show_html=False)
    doc_html = _validator_doc_html(doc_txt) if not passed else ""
    full_html = badge_html + tbl_html + doc_html

    if show_html:
        try:
            display(HTML(full_html))
        except Exception:
            pass

    if (not passed) and strict:
        raise RuntimeError(
            f"⛔ [MQ5 AUDIT FAIL — {src_label}] Phát hiện {fail_cnt} lỗi nghiêm trọng:\n"
            + "\n".join(f"  - {it}" for it in issues)
            + f"\n\n📖 HƯỚNG DẪN SỬA NHANH:\n{doc_txt}"
        )

    return {
        "passed": passed,
        "fail_count": fail_cnt,
        "warn_count": warn_cnt,
        "report_df": report_df,
        "issues": issues,
        "html": full_html,
    }



