# Changelog — ea-quant-core

## [2.4.2] - 2026-12-20
### Fixed
- **Colab Drive Mount Self-Healing (`ea_core/colab_io.py`):** Thêm `is_drive_mounted()` (`os.path.ismount` + kiểm tra `os.listdir`) và `ensure_drive_mounted()` tự động dọn thư mục giả `/content/drive` (do lần mount lỗi trước đó để lại) rồi gọi `drive.mount("/content/drive", force_remount=True)`.
- **Chặn bẫy tạo thư mục rỗng `/content/drive/MyDrive/...`:** Tuyệt đối không `os.makedirs` dưới `/content/drive/MyDrive` khi Drive chưa mount thật.
- **R2 Local SSD Fallback (12 luồng song song):** Khi Drive không thể mount (ví dụ đóng trình duyệt) nhưng có Colab Secrets `R2_*` (hỗ trợ cả `R2_ACCOUNT_ID` lẫn `R2_ENDPOINT`), tự động fallback tải song song 12 luồng về `/content/r2_cache/{symbol}`; nếu không có cả hai thì báo `RuntimeError` rõ ràng.
- Cập nhật `REGISTRY_DB` động qua `get_registry_db()` sau khi mount Drive thành công.

## [2.4.1] - 2026-12-20
### Added
- Pre-built browser IIFE bundle `dist/ea-quant-core.browser.js` (`window.EAQuantCore`, 17.8 KB) để các trang HTML/JS tĩnh như `NguyenTrader Live Hub` (`sf-integration.js`) dùng trực tiếp từ GitHub/cache mà không cần bundler hay code chỉ báo cục bộ.

## [2.4.0] - 2026-12-20
### Added
- Bản TypeScript chính thức `ts/indicators.ts` + `ts/index.ts` + `package.json` để các dự án Web (`Strategy_Factory_Web`) cài trực tiếp từ `github:nguyentrict2021/ea-quant-core` và bundle vào Browser Cache.
- Bài test đối chiếu tự động xuyên ngôn ngữ `tests/test_ts_py_parity.mjs`: xác thực 35 chuỗi đầu ra giữa Python `ea_core/indicators.py` và TypeScript `ts/indicators.ts` khớp 1:1 với sai số `< 1e-10`.

## [2.3.0] - 2026-12-20
### Added
- `calc_rci(close, period=10)` trong `ea_core/indicators.py`: Rank Correlation Index (Spearman rank vs time, `[-100, +100]`, xử lý tie bằng average rank, zero-allocation, tương thích 100% Numba `@njit` và Pyodide).
- `calc_true_range(high, low, close)` trong `ea_core/indicators.py` (tách dùng chung cho `calc_sma_atr` và `calc_wilder_atr`).
- Unit tests cho `calc_rci` và `calc_true_range` trong `tests/test_parity.py`.

## [2.2.0] - Previous
- Bộ 28 chỉ báo chuẩn MT5/TradingView + `aggregate_ticks_to_bars_ohlcv`, `is_in_session`, `is_friday_cutoff`, `apply_sl_cap`.
