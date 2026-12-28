# ea-quant-core (v2.4.0)

Thư viện chỉ báo định lượng **Single Source of Truth** dùng chung cho:
- **Python (Google Colab Numba `@njit`, Daily Strategy Factory, Pyodide):** `ea_core/indicators.py`
- **TypeScript / Browser (Strategy Factory Web, Cloudflare Workers):** `ts/indicators.ts` — đã kiểm chứng đối chiếu tự động **Python ↔ TypeScript sai số `< 1e-10`**.

## Bộ chỉ báo chuẩn MQL5 / TradingView
- **Moving Averages:** `calc_sma` / `calcSma`, `calc_ema` / `calcEma`, `calc_wma` / `calcWma`, `calc_smma` / `calcSmma`, `calc_hma` / `calcHma`
- **Trend:** `calc_macd` / `calcMacd`, `calc_adx` / `calcAdx`, `calc_psar`, `calc_ichimoku`, `calc_supertrend` / `calcSupertrend`
- **Volatility & Channels:** `calc_true_range` / `calcTrueRange`, `calc_sma_atr` / `calcSmaAtr` (MT5 `iATR`), `calc_wilder_atr` / `calcWilderAtr` (TV `ta.atr`), `calc_bbands` / `calcBbands`, `calc_keltner` / `calcKeltner`, `calc_donchian` / `calcDonchian`, `calc_fractals`
- **Oscillators:** `calc_rsi` / `calcRsi`, `calc_stochastic` / `calcStochastic`, `calc_cci` / `calcCci`, `calc_wpr` / `calcWpr`, `calc_momentum` / `calcMomentum`, `calc_rci` / `calcRci`
- **Volume:** `calc_daily_vwap` / `calcDailyVwap`, `calc_obv` / `calcObv`, `calc_mfi` / `calcMfi`
- **Tick & Source:** `aggregate_ticks_to_bars_ohlcv`, `aggregate_ticks_to_bars`, `calc_tv_source`
- **Session & Risk (`ea_core/risk.py`):** `is_in_session`, `is_friday_cutoff`, `apply_sl_cap`

## Cài đặt trực tiếp từ GitHub
- **Python (Colab / Local):**
  ```bash
  pip install --no-deps "ea-quant-core @ git+https://github.com/nguyentrict2021/ea-quant-core.git"
  ```
- **TypeScript / Web (`package.json`):**
  ```json
  "ea-quant-core": "github:nguyentrict2021/ea-quant-core"
  ```
- **Chạy kiểm thử đối chiếu Python ↔ TypeScript (`< 1e-10`):**
  ```bash
  node tests/test_ts_py_parity.mjs
  ```

## 3 Lớp Validator
1. **`ea_core/ui.py`:** Validator về giao diện
2. **`ea_core/ai_lab.py`:** Validator về Meta-Labeling & ONNX
3. **`ea_core/validator.py`:** Cơ quan Kiểm soát & Tracking duy nhất

## Quy chuẩn 6 Stage Pipeline

| Stage | Tên chuẩn | Nhiệm vụ duy nhất | Quy tắc |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Bootstrap & Data | Nạp `ea-quant-core` từ GitHub, tải tick, tạo thư mục & bật Guards | Không chứa logic chiến lược |
| **Stage 2** | BASE | Chạy logic gốc đúng mô tả ban đầu, xuất 3 bảng + `audit_stage2_trades(..., strict=True)` | Cố định `be_trigger_r=0.0`, dùng làm mốc `A_Base` |
| **Stage 3** | A/B Lab | Thử mọi cải tiến so với `A_Base`: B1 (đổi RR/SL), B2 (thêm BE/Trailing), B3 (thêm bộ lọc phiên/EMA/ADX/volume...), B4 (grid tham số) | Log mọi kết quả vào `EA_Quant_Experiments.csv` kèm link `.set` từng dòng |
| **Stage 4** | Parity / ML (tuỳ dự án) | Đối chiếu Colab–MT5 hoặc thử Meta-Labeling (LightGBM/ONNX) | Chỉ chạy cho ứng viên đã thắng ở Stage 3; đối chiếu MT5 dùng `val.audit_mt5_parity(...)` |
| **Stage 5** | WFO & Monte Carlo | Kiểm định độ bền (IS/OOS, block MC 5,000 lần) | Chốt cấu hình `FINAL_MQ5` |
| **Stage 6** | Release | Xuất HTML/PDF/MT5 `.set` & đồng bộ Drive/SQLite | Dùng `ea_core.stage6.run_stage6_release(...)` |
