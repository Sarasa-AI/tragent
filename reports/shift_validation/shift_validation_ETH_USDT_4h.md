# Shift-Validation Report — Look-Ahead / Feature-Leakage Probe

Every derived model input delayed by **1 candle** (ATR, ADX, Donchian bands, EMA-200 direction, ATR volatility percentile, and the regime mask derived from them). Raw OHLCV is not shifted — price is the observation, not a feature.

`Original` is the paired baseline re-run (`feature_shift=0`) on the identical bars, grid, folds, and costs as the shifted arm. The stored production artifact is shown separately as a reproducibility check.

## Arm c — c) Donchian ATR + Regime + Chandelier

Symbol `ETH/USDT` · timeframe `4h` · 17956 bars

| Metric                 |     Original |      Shifted |        Abs Δ |       % Δ |
|------------------------|--------------|--------------|--------------|-----------|
| Profit Factor (OOS)    |       2.8096 |       2.6508 |      -0.1588 |     -5.7% |
| Win Rate (OOS)         |       0.5667 |       0.5484 |      -0.0183 |     -3.2% |
| Total Return %         |      25.1460 |      23.6360 |      -1.5100 |     -6.0% |
| Max Drawdown %         |       7.7900 |       5.4319 |      -2.3581 |    -30.3% |
| Trade Count (OOS)      |      30.0000 |      31.0000 |       1.0000 |     +3.3% |
| Sharpe Ratio           |       1.1073 |       1.0343 |      -0.0730 |     -6.6% |
| Expectancy R (OOS)     |       0.7768 |       0.7108 |      -0.0660 |     -8.5% |
| WFO Efficiency         |       2.2273 |       4.7068 |       2.4795 |   +111.3% |
| Stability Frac         |       0.8000 |       0.8000 |       0.0000 |     +0.0% |
| Profit Factor (IS)     |       1.6493 |       1.1996 |      -0.4497 |    -27.3% |
| Expectancy R (IS)      |       0.3488 |       0.1510 |      -0.1977 |    -56.7% |

Stored production artifact (cross-check, not the baseline):

- `profit_factor` = `2.3229776619662146`
- `win_rate` = `0.4857142857142857`
- `expectancy_r` = `0.813540800074361`
- `max_drawdown_pct` = `10.324889889096776`
- `total_trades` = `35`
- `wfo_efficiency` = `1.7735869815443857`
- `leakage_flag` = `LEAKAGE_SUSPECT`
- `source` = `reports/wfo_comparative_summary_ETH_USDT_4h.csv`

Baseline params: `{'donchian_period': 20, 'atr_period': 10, 'atr_mult_sl': 1.5, 'rr': 1.5, 'side': 'long_only', 'adx_threshold': 30.0, 'vol_percentile_min': 0.3, 'exit_mode': 'chandelier', 'atr_mult_trail': 3.0}`
Shifted params: `{'donchian_period': 20, 'atr_period': 14, 'atr_mult_sl': 1.5, 'rr': 1.5, 'side': 'long_only', 'adx_threshold': 25.0, 'vol_percentile_min': 0.5, 'exit_mode': 'chandelier', 'atr_mult_trail': 3.0}`

**Verdict: `NO_CLEAR_LEAKAGE`** — metrics held up under a one-bar feature delay (PF 2.8096 → 2.6508, win rate 0.5667 → 0.5484)

## Arm d — d) Donchian ATR + Regime + Partial TP

Symbol `ETH/USDT` · timeframe `4h` · 17956 bars

| Metric                 |     Original |      Shifted |        Abs Δ |       % Δ |
|------------------------|--------------|--------------|--------------|-----------|
| Profit Factor (OOS)    |       2.4785 |       2.5990 |       0.1205 |     +4.9% |
| Win Rate (OOS)         |       0.6562 |       0.7188 |       0.0625 |     +9.5% |
| Total Return %         |      14.3147 |      14.6727 |       0.3580 |     +2.5% |
| Max Drawdown %         |       3.6985 |       3.1761 |      -0.5224 |    -14.1% |
| Trade Count (OOS)      |      32.0000 |      32.0000 |       0.0000 |     +0.0% |
| Sharpe Ratio           |       1.1450 |       1.2432 |       0.0981 |     +8.6% |
| Expectancy R (OOS)     |       0.4188 |       0.4336 |       0.0148 |     +3.5% |
| WFO Efficiency         |       1.9930 |       2.7937 |       0.8007 |    +40.2% |
| Stability Frac         |       0.8000 |       0.8000 |       0.0000 |     +0.0% |
| Profit Factor (IS)     |       1.5922 |       1.3992 |      -0.1930 |    -12.1% |
| Expectancy R (IS)      |       0.2102 |       0.1552 |      -0.0549 |    -26.1% |

Stored production artifact (cross-check, not the baseline):

- `profit_factor` = `2.6518301024222444`
- `win_rate` = `0.625`
- `expectancy_r` = `0.4144938437842868`
- `max_drawdown_pct` = `4.010811982593177`
- `total_trades` = `32`
- `wfo_efficiency` = `1.8453078609431663`
- `leakage_flag` = `LEAKAGE_SUSPECT`
- `source` = `reports/wfo_comparative_summary_ETH_USDT_4h.csv`

Baseline params: `{'donchian_period': 10, 'atr_period': 10, 'atr_mult_sl': 2.0, 'rr': 2.0, 'side': 'long_only', 'adx_threshold': 30.0, 'vol_percentile_min': 0.5, 'exit_mode': 'partial_tp', 'atr_mult_trail': 3.0}`
Shifted params: `{'donchian_period': 30, 'atr_period': 10, 'atr_mult_sl': 2.5, 'rr': 2.0, 'side': 'long_only', 'adx_threshold': 25.0, 'vol_percentile_min': 0.5, 'exit_mode': 'partial_tp', 'atr_mult_trail': 3.0}`

**Verdict: `NO_CLEAR_LEAKAGE`** — metrics held up under a one-bar feature delay (PF 2.4785 → 2.5990, win rate 0.6562 → 0.7188)

## Summary

| Arm  | Architecture                             | Verdict            |
|------|------------------------------------------|--------------------|
| c    | c) Donchian ATR + Regime + Chandelier    | NO_CLEAR_LEAKAGE   |
| d    | d) Donchian ATR + Regime + Partial TP    | NO_CLEAR_LEAKAGE   |

