from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from IPython.display import HTML, display
except ImportError:
    def HTML(x): return x
    def display(x): print(x)

from . import ui as eui


# ==============================================================================
# 1. TIỆN ÍCH CÀI ĐẶT THƯ VIỆN & TÍNH METRICS
# ==============================================================================
def _ensure_ml_packages() -> None:
    """Đảm bảo các thư viện ML & ONNX có sẵn trên Google Colab."""
    pkgs = (
        ("lightgbm", "lightgbm"),
        ("xgboost", "xgboost"),
        ("sklearn", "scikit-learn"),
        ("onnxmltools", "onnxmltools"),
        ("skl2onnx", "skl2onnx"),
        ("onnxruntime", "onnxruntime"),
    )
    for mod_name, pip_name in pkgs:
        try:
            __import__(mod_name)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])


def calc_trade_metrics(pnls: np.ndarray) -> dict:
    """Tính nhanh bộ chỉ số hiệu suất từ mảng PnL."""
    n = len(pnls)
    if n == 0:
        return dict(Net_Profit=0.0, Max_DD=0.0, RF=0.0, PF=0.0, Trades=0, WR=0.0, Max_Loss=0.0)
    net = float(np.sum(pnls))
    eq = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = float(np.max(peak - eq)) if len(eq) else 0.0
    gp = float(np.sum(pnls[pnls > 0]))
    gl = float(-np.sum(pnls[pnls < 0]))
    rf = (net / dd) if dd > 0 else 0.0
    pf = (gp / gl) if gl > 0 else (9.99 if gp > 0 else 0.0)
    wr = float(np.mean(pnls > 0) * 100.0)
    max_loss = float(abs(np.min(pnls))) if np.min(pnls) < 0 else 0.0
    return dict(Net_Profit=net, Max_DD=dd, RF=rf, PF=pf, Trades=n, WR=wr, Max_Loss=max_loss)


# ==============================================================================
# 2. TRÍCH XUẤT FEATURES MẶC ĐỊNH (KHÔNG LOOK-AHEAD)
# ==============================================================================
def build_default_meta_features(
    trades_df: pd.DataFrame,
    bar_t: np.ndarray,
    bar_o: np.ndarray,
    bar_h: np.ndarray,
    bar_l: np.ndarray,
    bar_c: np.ndarray,
    bar_v: np.ndarray,
    vwap: np.ndarray,
    ema50: np.ndarray,
    atr: np.ndarray,
    vol_sma: np.ndarray,
    pnl_col: str = "PnL",
    time_col: str = "Open_Time_UTC",
    type_col: str = "Type",
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.Series, List[str]]:
    """
    Trích xuất 10 đặc trưng chuẩn hóa theo ATR tại nến ĐÓNG CỬA ngay trước thời điểm mở lệnh.
    Tự động hỗ trợ cả cột 'PnL' hoặc 'Profit'.
    """
    df = trades_df.copy().sort_values(time_col, kind="mergesort").reset_index(drop=True)
    if pnl_col not in df.columns and "Profit" in df.columns:
        pnl_col = "Profit"

    open_ms = (pd.to_datetime(df[time_col], utc=True).astype("int64") // 1_000_000).to_numpy()
    bar_idx = np.clip(np.searchsorted(bar_t, open_ms, side="right") - 1, 5, len(bar_t) - 1)

    eps = 1e-9
    atr_b     = np.maximum(atr[bar_idx], eps)
    vol_sma_b = np.maximum(vol_sma[bar_idx], eps)
    c_b, o_b, h_b, l_b = bar_c[bar_idx], bar_o[bar_idx], bar_h[bar_idx], bar_l[bar_idx]
    vwap_b, ema50_b = vwap[bar_idx], ema50[bar_idx]
    ema50_p5 = ema50[np.maximum(bar_idx - 5, 0)]

    dt_ser = pd.to_datetime(df[time_col])
    feat_df = pd.DataFrame({
        "dir_flag":         np.where(df[type_col].astype(str).str.lower() == "buy", 1.0, -1.0),
        "dist_vwap_atr":    (c_b - vwap_b) / atr_b,
        "dist_ema50_atr":   (c_b - ema50_b) / atr_b,
        "spread_vw_em_atr": (vwap_b - ema50_b) / atr_b,
        "ema50_slope5_atr": (ema50_b - ema50_p5) / atr_b,
        "vol_ratio":        bar_v[bar_idx] / vol_sma_b,
        "bar_range_atr":    (h_b - l_b) / atr_b,
        "bar_body_ratio":   (c_b - o_b) / np.maximum(h_b - l_b, eps),
        "hour_utc":         dt_ser.dt.hour.to_numpy(dtype=np.float32),
        "dow":              dt_ser.dt.dayofweek.to_numpy(dtype=np.float32),
    }).astype(np.float32)

    X = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    pnl = df[pnl_col].to_numpy(dtype=np.float64)
    y = (pnl > 0.0).astype(np.int32)
    return df, X, y, pnl, dt_ser, list(feat_df.columns)


# ==============================================================================
# 3. XÂY DỰNG MÔ HÌNH & CHẠY WALK-FORWARD (WFO)
# ==============================================================================
def _build_classifier(model_key: str, y_tr: np.ndarray, balanced: bool = True, random_state: int = 42):
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    key = model_key.upper()
    pos = max(int(np.sum(y_tr == 1)), 1)
    neg = max(int(np.sum(y_tr == 0)), 1)
    spw = (neg / pos) if balanced else 1.0

    if key == "LGBM":
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight=("balanced" if balanced else None),
            random_state=random_state,
            verbose=-1,
        )
    if key == "XGB":
        return xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            random_state=random_state,
            n_jobs=-1,
        )
    if key == "LOGREG":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.5,
                max_iter=500,
                class_weight=("balanced" if balanced else None),
                random_state=random_state,
            )),
        ])
    raise ValueError(f"Unsupported model_key='{model_key}'. Choose from: LGBM, XGB, LOGREG.")


def _run_wfo(
    model_key: str,
    X: np.ndarray,
    y: np.ndarray,
    pnl: np.ndarray,
    ts: pd.Series,
    is_months: int = 6,
    oos_months: int = 3,
    quantile_keep: float = 0.40,
    balanced: bool = True,
    min_train_samples: int = 40,
):
    t_min, t_max = ts.min(), ts.max()
    oos_pnls, oos_masks = [], []
    cur_end = t_min + pd.DateOffset(months=int(is_months))
    last_model = None
    windows = 0

    while cur_end < t_max:
        tr_start = cur_end - pd.DateOffset(months=int(is_months))
        te_end   = cur_end + pd.DateOffset(months=int(oos_months))
        tr_idx = np.where((ts >= tr_start) & (ts < cur_end))[0]
        te_idx = np.where((ts >= cur_end) & (ts < te_end))[0]

        if len(tr_idx) >= min_train_samples and len(te_idx) >= 1 and len(np.unique(y[tr_idx])) > 1:
            mdl = _build_classifier(model_key, y[tr_idx], balanced=balanced)
            mdl.fit(X[tr_idx], y[tr_idx])
            p_tr = mdl.predict_proba(X[tr_idx])[:, 1]
            p_te = mdl.predict_proba(X[te_idx])[:, 1]
            q_cut = float(np.quantile(p_tr, 1.0 - float(quantile_keep)))

            oos_pnls.append(pnl[te_idx])
            oos_masks.append(p_te >= q_cut)
            last_model = mdl
            windows += 1

        cur_end = te_end

    if not oos_pnls:
        return np.array([]), np.array([], dtype=bool), None, 0
    return np.concatenate(oos_pnls), np.concatenate(oos_masks), last_model, windows


# ==============================================================================
# 4. QUẢN LÝ BASE & LỊCH SỬ CHUYỂN BASE (AUTO-PROMOTE)
# ==============================================================================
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
) -> Tuple[dict, bool, str]:
    """
    Quản lý Base hiện tại & tự động Promote khi ứng viên mới vượt đồng thời:
      Net_Profit ↑, RF ↑, Max_DD ↓ và Trades >= min_trades_promote.
    """
    now_s = datetime.datetime.now().strftime("%H:%M %d/%m/%Y")
    has_drive = os.path.exists("/content/drive/MyDrive")
    state_path = _base_hist_path(project_notebook, drive_root) if has_drive else None

    state = None
    if has_drive and (not force_reset) and state_path and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception:
            state = None

    if not state or not state.get("current"):
        seed = baseline_fallback or candidate_row
        state = {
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
                "reason": "Khởi tạo Base đầu tiên cho project.",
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
        if has_drive and state_path:
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        return state, True, reason

    return state, False, ""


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


# ==============================================================================
# 5. EXPORT MODEL -> ONNX & VERIFY PARITY
# ==============================================================================
def export_model_to_onnx(
    model_obj,
    model_key: str,
    n_features: int,
    sample_x: np.ndarray,
    output_path: str,
) -> Tuple[str, float]:
    """Xuất LightGBM / XGBoost / LogReg sang .onnx và kiểm tra chênh lệch xác suất."""
    import onnxmltools
    from onnxmltools.convert.common.data_types import FloatTensorType as OnnxmlFTT
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType as SklFTT
    import onnxruntime as ort

    key = model_key.upper()
    if key == "LGBM":
        init_t = [("float_input", OnnxmlFTT([None, n_features]))]
        try:
            onnx_model = onnxmltools.convert_lightgbm(model_obj, initial_types=init_t, zipmap=False)
        except TypeError:
            onnx_model = onnxmltools.convert_lightgbm(model_obj, initial_types=init_t)
    elif key == "XGB":
        init_t = [("float_input", OnnxmlFTT([None, n_features]))]
        onnx_model = onnxmltools.convert_xgboost(model_obj, initial_types=init_t)
    else:
        init_t = [("float_input", SklFTT([None, n_features]))]
        onnx_model = convert_sklearn(
            model_obj,
            initial_types=init_t,
            options={id(model_obj.named_steps["clf"]): {"zipmap": False}},
        )

    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    sess = ort.InferenceSession(output_path)
    inp_name = sess.get_inputs()[0].name
    sx = sample_x[:5].astype(np.float32)
    ort_out = sess.run(None, {inp_name: sx})
    if len(ort_out) > 1 and isinstance(ort_out[1], list) and isinstance(ort_out[1][0], dict):
        ort_prob = np.array([d[1] for d in ort_out[1]], dtype=np.float32)
    else:
        ort_prob = ort_out[1][:, 1] if len(ort_out) > 1 else ort_out[0][:, 1]
    py_prob = model_obj.predict_proba(sx)[:, 1]
    max_diff = float(np.max(np.abs(ort_prob - py_prob)))
    return output_path, max_diff


# ==============================================================================
# 6. HÀM CHÍNH 1-CALL DÙNG CHUNG CHO MỌI PROJECT
# ==============================================================================
def run_meta_labeling_benchmark(
    trades_df: pd.DataFrame,
    bar_data: Dict[str, np.ndarray],
    models: Sequence[str] = ("LGBM", "XGB", "LOGREG"),
    wfo_is_months: int = 6,
    wfo_oos_months: int = 3,
    quantile_keep: float = 0.40,
    balanced: bool = True,
    min_trades_promote: int = 100,
    export_onnx: bool = True,
    onnx_filename: str = "ea_meta_filter_champion.onnx",
    project_notebook: Optional[str] = None,
    stage_num: int = 4,
    stage_title: Optional[str] = None,
    extra_inputs: Optional[dict] = None,
    force_reset_base: bool = False,
    drive_root: str = "/content/drive/MyDrive/EA_Reports",
    show_html: bool = True,
) -> dict:
    """
    Chạy trọn gói benchmark Meta-Labeling chuẩn hóa cho mọi project EA:
    1. Trích xuất features (không look-ahead) từ trades_df + bar_data.
    2. Chạy mặc định đủ 3 mô hình (LGBM, XGB, LOGREG) trên cùng khung WFO.
    3. So sánh A/B với Baseline NoAI (Baseline luôn khóa ở hàng 1, sắp xếp RF ↓).
    4. Auto-Promote Base & ghi lịch sử chuyển mẫu nếu Net↑, RF↑, Max_DD↓.
    5. Export mô hình thắng cuộc sang .onnx & ghi nối tiếp vào Changelog HTML.
    """
    _ensure_ml_packages()
    t0 = time.time()

    if not project_notebook:
        project_notebook = eui.get_colab_notebook_name()
    proj_name = os.path.splitext(os.path.basename(project_notebook))[0]
    title = stage_title or f"Stage {stage_num} [{proj_name}]: Meta-Labeling Benchmark ({'/'.join(models)}) — WFO {wfo_is_months}M/{wfo_oos_months}M"

    # Hỗ trợ linh hoạt tên key trong bar_data
    def _pick(*keys):
        for k in keys:
            if k in bar_data:
                return np.asarray(bar_data[k])
        raise KeyError(f"bar_data missing one of keys: {keys}")

    _, X, y, pnl, ts, feat_cols = build_default_meta_features(
        trades_df=trades_df,
        bar_t=_pick("bar_open_ms", "bar_t", "b_ms"),
        bar_o=_pick("bar_open", "bar_o", "b_open"),
        bar_h=_pick("bar_high", "bar_h", "b_high"),
        bar_l=_pick("bar_low", "bar_l", "b_low"),
        bar_c=_pick("bar_close", "bar_c", "b_close"),
        bar_v=_pick("bar_vol", "bar_v", "b_vol"),
        vwap=_pick("vwap", "vwap_a"),
        ema50=_pick("ema50", "ema50_a", "trend_ema"),
        atr=_pick("atr", "atr_a"),
        vol_sma=_pick("vol_sma", "vol_sma_a"),
    )

    # Baseline WFO (không lọc AI)
    all_oos_pnls, _, _, n_win = _run_wfo(
        "LOGREG", X, y, pnl, ts,
        is_months=wfo_is_months, oos_months=wfo_oos_months,
        quantile_keep=quantile_keep, balanced=balanced,
    )
    if len(all_oos_pnls) == 0:
        raise RuntimeError("Không đủ dữ liệu để tạo cửa sổ WFO. Hãy giảm wfo_is_months hoặc tăng số lệnh đầu vào.")

    base_m = calc_trade_metrics(all_oos_pnls)
    rows = [{
        "Plan": "A_Base_WFO_NoAI",
        "Mô_tả": f"Baseline WFO ({n_win} cửa sổ, không AI, {base_m['Trades']} lệnh)",
        "Net_Profit": round(base_m["Net_Profit"], 2),
        "Max_DD": round(base_m["Max_DD"], 2),
        "RF": round(base_m["RF"], 3),
        "PF": round(base_m["PF"], 3),
        "Trades": int(base_m["Trades"]),
        "WR_%": round(base_m["WR"], 2),
        "Max_Loss_$": round(base_m["Max_Loss"], 2),
        "Giữ_%": 100.0,
    }]

    label_map = {"LGBM": "LightGBM", "XGB": "XGBoost", "LOGREG": "LogisticRegression"}
    models_cache: Dict[str, Tuple[str, object]] = {}

    for idx, mkey in enumerate(models, start=1):
        mk = mkey.upper()
        op, om, last_m, _ = _run_wfo(
            mk, X, y, pnl, ts,
            is_months=wfo_is_months, oos_months=wfo_oos_months,
            quantile_keep=quantile_keep, balanced=balanced,
        )
        m = calc_trade_metrics(op[om])
        keep_pct = (m["Trades"] / len(op) * 100.0) if len(op) else 0.0
        pname = f"B{idx}_{label_map.get(mk, mk)}"
        rows.append({
            "Plan": pname,
            "Mô_tả": f"{label_map.get(mk, mk)} (WFO + Bal={balanced} + Top {int(quantile_keep*100)}%)",
            "Net_Profit": round(m["Net_Profit"], 2),
            "Max_DD": round(m["Max_DD"], 2),
            "RF": round(m["RF"], 3),
            "PF": round(m["PF"], 3),
            "Trades": int(m["Trades"]),
            "WR_%": round(m["WR"], 2),
            "Max_Loss_$": round(m["Max_Loss"], 2),
            "Giữ_%": round(keep_pct, 1),
        })
        models_cache[pname] = (mk, last_m)

    ab_df = eui.add_ab_deltas(pd.DataFrame(rows), baseline_idx=0)
    best_row = ab_df.iloc[1].to_dict() if len(ab_df) > 1 else ab_df.iloc[0].to_dict()
    best_plan = str(best_row["Plan"])

    # Auto-Promote Base & lịch sử chuyển mẫu
    base_state, promoted, promo_reason = update_base_history(
        project_notebook=project_notebook,
        candidate_row=best_row,
        stage_label=title,
        baseline_fallback=rows[0],
        min_trades_promote=min_trades_promote,
        drive_root=drive_root,
        force_reset=force_reset_base,
    )

    # Export ONNX cho mô hình tốt nhất
    onnx_path, max_diff = None, None
    if export_onnx and best_plan in models_cache:
        b_mkey, b_mdl = models_cache[best_plan]
        if os.path.exists("/content/drive/MyDrive"):
            out_dir = os.path.join(drive_root, proj_name)
            os.makedirs(out_dir, exist_ok=True)
            out_p = os.path.join(out_dir, onnx_filename)
        else:
            out_p = onnx_filename
        onnx_path, max_diff = export_model_to_onnx(b_mdl, b_mkey, len(feat_cols), X, out_p)

    # Render bảng A/B + lịch sử chuyển Base
    promo_badge = (
        f"<b style='color:#3fb950'>🎉 PROMOTED: {best_plan}</b> ({promo_reason})"
        if promoted else f"<b style='color:#ffd740'>Base hiện tại: {base_state['current']['Plan']}</b>"
    )
    onnx_info = f" | ONNX: <b style='color:#3fb950'>{os.path.basename(onnx_path)}</b> (diff={max_diff:.2e})" if onnx_path else ""
    subtitle_html = f"Mẫu={len(X)} | WFO={n_win} cửa sổ | Top={best_plan} (RF={best_row['RF']:.3f}) | {promo_badge}{onnx_info}"

    table_html = eui.render_table(
        ab_df,
        title=f"⚔️ {title} ({time.time() - t0:.1f}s)",
        subtitle=subtitle_html,
        show_html=show_html,
    )
    hist_html = render_base_history_html(base_state, min_trades_promote=min_trades_promote)
    if show_html:
        display(HTML(hist_html))

    inputs_meta = {
        "TOTAL_TRADES": len(X),
        "MODELS": ", ".join(models),
        "WFO_WINDOW": f"{wfo_is_months}M IS / {wfo_oos_months}M OOS ({n_win} windows)",
        "QUANTILE_KEEP": f"Top {int(quantile_keep*100)}%",
        "USE_BALANCED": balanced,
        "BEST_PLAN": f"{best_plan} (RF={best_row['RF']:.3f})",
        "PROMOTED": promoted,
        "ONNX_FILE": onnx_path or "N/A",
        **(extra_inputs or {}),
    }
    summary_metrics = {
        "Net_USD": round(float(best_row["Net_Profit"]), 2),
        "Max_DD": round(float(best_row["Max_DD"]), 2),
        "RF": round(float(best_row["RF"]), 3),
        "PF": round(float(best_row["PF"]), 3),
        "WR_%": round(float(best_row["WR_%"]), 2),
        "Trades": int(best_row["Trades"]),
        "Max_Loss_$": round(float(best_row["Max_Loss_$"]), 2),
    }

    eui.append_stage_changelog(
        project_notebook=project_notebook,
        stage_num=stage_num,
        stage_title=title,
        inputs_dict=inputs_meta,
        result_table_html=table_html + hist_html,
        summary_metrics=summary_metrics,
        drive_root=drive_root,
    )

    return {
        "ab_df": ab_df,
        "best_plan": best_plan,
        "best_row": best_row,
        "base_state": base_state,
        "promoted": promoted,
        "onnx_path": onnx_path,
        "max_diff": max_diff,
        "feature_cols": feat_cols,
    }
