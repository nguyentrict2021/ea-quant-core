# ea-quant-core

Thư viện Python lõi dùng chung cho **Google Colab (Numba `@njit`)** và **Web Browser (Pyodide / `micropip`)**.

## 1. Cấu trúc
- `ea_core/compat.py`: Decorator `@jit_optional` (tự chạy Numba trên Colab, tự tắt chạy thuần NumPy trên trình duyệt).
- `ea_core/indicators.py`: `aggregate_ticks_to_bars_ohlcv`, `calc_tv_source`, `calc_sma`, `calc_ema`, `calc_wma`, `calc_smma`, `calc_sma_atr` (MT5 `iATR`), `calc_wilder_atr` (TV `ta.atr`), `calc_daily_vwap`, `calc_rsi`, `calc_bbands`.
- `ea_core/risk.py`: `is_in_session`, `is_friday_cutoff`, `apply_sl_cap` (`OFF / SKIP / CLAMP_BOTH / CLAMP_SL_ONLY`).
- `ea_core/colab_io.py`: Chỉ dùng trên Colab (3-tier MT5T `.bin.gz` loader, R2 sync, Block MC, SQLite Registry).

## 2. Dùng trên Google Colab (Stage 1)
```python
!pip install -q --upgrade "git+https://github.com/nguyentrict2021/ea-quant-core.git@main"
from ea_core import calc_sma_atr, calc_ema, calc_daily_vwap
from ea_core.colab_io import load_stage1_ticks, preflight_check
```

## 3. Dùng trên Web Browser (Pyodide)
```javascript
await pyodide.loadPackage(["numpy", "micropip"]);
const micropip = pyodide.pyimport("micropip");
await micropip.install("https://<your-r2-public-domain>/wheels/ea_quant_core-2.1.0-py3-none-any.whl");
```
