# ea-quant-core (v2.3.0)

Thư viện Python lõi dùng chung cho **Google Colab (Numba `@njit`)**, **Daily Strategy Factory (Python local)** và **Web Browser (Pyodide / `micropip`)**.

## Bộ chỉ báo chuẩn MQL5 / TradingView (`ea_core/indicators.py`)
- **Moving Averages:** `calc_sma`, `calc_ema`, `calc_wma`, `calc_smma`, `calc_hma`
- **Trend:** `calc_macd`, `calc_adx`, `calc_psar`, `calc_ichimoku`, `calc_supertrend`
- **Volatility & Channels:** `calc_true_range`, `calc_sma_atr` (MT5 `iATR`), `calc_wilder_atr` (TV `ta.atr`), `calc_bbands`, `calc_keltner`, `calc_donchian`, `calc_fractals`
- **Oscillators:** `calc_rsi`, `calc_stochastic`, `calc_cci`, `calc_wpr`, `calc_momentum`, `calc_rci`
- **Volume:** `calc_daily_vwap`, `calc_obv`, `calc_mfi`
- **Tick & Source:** `aggregate_ticks_to_bars_ohlcv`, `aggregate_ticks_to_bars`, `calc_tv_source`
- **Session & Risk (`ea_core/risk.py`):** `is_in_session`, `is_friday_cutoff`, `apply_sl_cap`

## Cài đặt trực tiếp từ GitHub
```bash
pip install "ea-quant-core @ git+https://github.com/nguyentrict2021/ea-quant-core.git"
```
