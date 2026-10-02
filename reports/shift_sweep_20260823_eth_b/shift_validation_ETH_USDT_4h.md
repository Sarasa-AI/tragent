# Shift-Validation Report — Look-Ahead / Feature-Leakage Probe

Every derived model input delayed by **1 candle** (ATR, ADX, Donchian bands, EMA-200 direction, ATR volatility percentile, and the regime mask derived from them). Raw OHLCV is not shifted — price is the observation, not a feature.

Two probes per architecture:

1. **Fixed parameters (decisive).** One validated parameter set evaluated across the OOS folds at `feature_shift=0` and `feature_shift=1`. Nothing is re-selected, so the delay is the only variable and any change is attributable to feature timing.
2. **Re-optimized (methodology check).** Full `walk_forward_optimize` run per shift, each arm free to select its own parameters. Weaker as a leakage test — re-optimization can find a different set that works and mask a leak in the original one.

In the re-optimized table `Original` is the paired baseline re-run (`feature_shift=0`) on identical bars, grid, folds, and costs. The stored production artifact is shown separately as a reproducibility cross-check.

## Arm b — b) Donchian ATR + Regime (fixed_rr)

Symbol `ETH/USDT` · timeframe `4h` · 17956 bars

### Probe 1 — fixed parameters (decisive)

Parameter source: validated WFO artifact

`{'donchian_period': 40, 'atr_period': 10, 'atr_mult_sl': 2.0, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 30.0, 'vol_percentile_min': 0.5, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`

| Metric                 |     Original |      Shifted |        Abs Δ |       % Δ |
|------------------------|--------------|--------------|--------------|-----------|
| Profit Factor (OOS)    |       2.3131 |       2.0902 |      -0.2230 |     -9.6% |
| Win Rate (OOS)         |       0.4839 |       0.4667 |      -0.0172 |     -3.6% |
| Total Return %         |      22.8798 |      19.3175 |      -3.5624 |    -15.6% |
| Max Drawdown %         |       6.3470 |       4.4734 |      -1.8736 |    -29.5% |
| Trade Count (OOS)      |      31.0000 |      30.0000 |      -1.0000 |     -3.2% |
| Sharpe Ratio           |       1.2137 |       1.0657 |      -0.1480 |    -12.2% |
| Expectancy R (OOS)     |       0.6815 |       0.6053 |      -0.0762 |    -11.2% |

Probe 1 verdict: `NO_CLEAR_LEAKAGE` — metrics held up under a one-bar feature delay (PF 2.3131 → 2.0902, win rate 0.4839 → 0.4667)

### Probe 2 — re-optimized per arm (methodology check)

| Metric                 |     Original |      Shifted |        Abs Δ |       % Δ |
|------------------------|--------------|--------------|--------------|-----------|
| Profit Factor (OOS)    |       2.3131 |       2.5853 |       0.2722 |    +11.8% |
| Win Rate (OOS)         |       0.4839 |       0.5135 |       0.0296 |     +6.1% |
| Total Return %         |      22.8798 |      32.3672 |       9.4873 |    +41.5% |
| Max Drawdown %         |       6.3470 |       6.7512 |       0.4043 |     +6.4% |
| Trade Count (OOS)      |      31.0000 |      37.0000 |       6.0000 |    +19.4% |
| Sharpe Ratio           |       1.2137 |       1.4631 |       0.2494 |    +20.6% |
| Expectancy R (OOS)     |       0.6815 |       0.7755 |       0.0939 |    +13.8% |
| WFO Efficiency         |       1.2753 |       2.0274 |       0.7522 |    +59.0% |
| Stability Frac         |       0.8000 |       0.8000 |       0.0000 |     +0.0% |
| Profit Factor (IS)     |       2.0097 |       1.6419 |      -0.3678 |    -18.3% |
| Expectancy R (IS)      |       0.5344 |       0.3825 |      -0.1519 |    -28.4% |

Baseline params: `{'donchian_period': 40, 'atr_period': 10, 'atr_mult_sl': 2.0, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 30.0, 'vol_percentile_min': 0.5, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`
Shifted params: `{'donchian_period': 30, 'atr_period': 20, 'atr_mult_sl': 2.0, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 30.0, 'vol_percentile_min': 0.3, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`

Probe 2 verdict: `NO_CLEAR_LEAKAGE` — metrics held up under a one-bar feature delay (PF 2.3131 → 2.5853, win rate 0.4839 → 0.5135)

### Selection-on-the-test-set diagnostic

The winning candidate's OOS expectancy is the maximum over 10 shortlisted candidates, all of which were ranked *by that same OOS metric*:

- best `0.6815` R · median `0.5803` R · worst `0.5024` R
- best − median = `0.1013` R — the optimistic bias the reported OOS figure carries independently of any feature leakage

**Final verdict: `NO_CLEAR_LEAKAGE`** — fixed-parameter probe (decisive) — metrics held up under a one-bar feature delay (PF 2.3131 → 2.0902, win rate 0.4839 → 0.4667) (re-optimized probe: NO_CLEAR_LEAKAGE — metrics held up under a one-bar feature delay (PF 2.3131 → 2.5853, win rate 0.4839 → 0.5135))

## Summary

| Arm  | Architecture                             | Probe 1 (fixed)    | Probe 2 (re-opt)   | Final              |
|------|------------------------------------------|--------------------|--------------------|--------------------|
| b    | b) Donchian ATR + Regime (fixed_rr)      | NO_CLEAR_LEAKAGE   | NO_CLEAR_LEAKAGE   | NO_CLEAR_LEAKAGE   |

