# Changelog — ea-quant-core

## [2.3.0] - 2026-12-20
### Added
- `calc_rci(close, period=10)` trong `ea_core/indicators.py`: Rank Correlation Index (Spearman rank vs time, `[-100, +100]`, xử lý tie bằng average rank, zero-allocation, tương thích 100% Numba `@njit` và Pyodide).
- `calc_true_range(high, low, close)` trong `ea_core/indicators.py` (tách dùng chung cho `calc_sma_atr` và `calc_wilder_atr`).
- Unit tests cho `calc_rci` và `calc_true_range` trong `tests/test_parity.py`.

## [2.2.0] - Previous
- Bộ 28 chỉ báo chuẩn MT5/TradingView + `aggregate_ticks_to_bars_ohlcv`, `is_in_session`, `is_friday_cutoff`, `apply_sl_cap`.
