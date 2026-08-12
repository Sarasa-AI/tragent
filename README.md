# Retinopasy — Multi-Market Trading Platform

## Setup

```bash
cd /Users/sarasa/Documents/retinopasy
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Phase 1: Data Layer

### Run anchor pipeline (BTC/USDT 4h)

```bash
python scripts/run_anchor_pipeline.py
```

### Tests

```bash
# Unit tests only (no network)
pytest tests/test_data_layer.py -m "not integration" -v

# All tests including integration fetch
pytest tests/test_data_layer.py -v
```

## Phase 2: Indicator & Signal Engine

Pure vectorized indicators and composable signals — single source of truth for backtest, paper, and live runners.

### Quick start

```python
from data.storage.parquet_store import ParquetStore
from engine.config import RSIParams, MACrossParams
from engine.indicators.rsi import rsi
from engine.signals.primitives import compute_signals, compute_signals_incremental, ma_cross
from engine.signals.window import RollingWindow

df = ParquetStore("data/parquet").load("BTC/USDT", "4h")
rsi_series = rsi(df, RSIParams(period=14))  # NaN during warm-up

params = MACrossParams(fast_period=10, slow_period=30)
signals = compute_signals(df, ma_cross, params)

# Live incremental (bounded memory)
window = RollingWindow.from_params(params)
for _, bar in df.iterrows():
    view = window.append(bar)
    live_signals = compute_signals_incremental(view, ma_cross, params)
```

### Warm-up / `min_bars_required`

| Indicator | `min_bars_required` | First valid bar (0-indexed) |
|-----------|--------------------:|----------------------------|
| SMA / WMA | `period` | `period - 1` |
| EMA | `period` | `period - 1` |
| RSI | `period + 1` | `period` |
| ATR | `period + 1` | `period` |
| Bollinger | `period` | `period - 1` |
| +DI / -DI | `period + 1` | `period` |
| ADX | `2 * period` | `2 * period - 1` |

### NaN policy

- Indicators never forward-fill warm-up bars; they remain `NaN`.
- NaN in inputs propagates through all calculations.
- Constant-price RSI: both averages zero → `NaN`; one-sided → `0` or `100`.
- `pct_b` is `NaN` when Bollinger bandwidth is zero.

### Rolling window memory cap

`RollingWindow.from_params(params)` enforces `required_window_size(params)` — memory is O(max_bars), constant over session length. See `engine/signals/window.py`.

### Tests

```bash
# All engine tests with coverage gate (>90%)
pytest tests/indicators tests/signals --cov=engine --cov-fail-under=90 -v

# Optional TA-Lib parity (dev dependency)
pip install TA-Lib
```

### Benchmark

```bash
python scripts/bench_indicators.py
```

Target: full indicator suite on 1M bars < 2 seconds on Apple Silicon.
# tragent
