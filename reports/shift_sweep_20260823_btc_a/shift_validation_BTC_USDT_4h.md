# Shift-Validation Report — Look-Ahead / Feature-Leakage Probe

Every derived model input delayed by **1 candle** (ATR, ADX, Donchian bands, EMA-200 direction, ATR volatility percentile, and the regime mask derived from them). Raw OHLCV is not shifted — price is the observation, not a feature.

Two probes per architecture:

1. **Fixed parameters (decisive).** One validated parameter set evaluated across the OOS folds at `feature_shift=0` and `feature_shift=1`. Nothing is re-selected, so the delay is the only variable and any change is attributable to feature timing.
2. **Re-optimized (methodology check).** Full `walk_forward_optimize` run per shift, each arm free to select its own parameters. Weaker as a leakage test — re-optimization can find a different set that works and mask a leak in the original one.

In the re-optimized table `Original` is the paired baseline re-run (`feature_shift=0`) on identical bars, grid, folds, and costs. The stored production artifact is shown separately as a reproducibility cross-check.

## Arm a — a) Baseline Donchian ATR (no regime, fixed_rr)

Symbol `BTC/USDT` · timeframe `4h` · 17950 bars

### Probe 1 — fixed parameters (decisive)

Parameter source: baseline re-run best candidate (no artifact params)

`{'donchian_period': 40, 'atr_period': 20, 'atr_mult_sl': 2.5, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 20.0, 'vol_percentile_min': 0.3, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`

| Metric                 |     Original |      Shifted |        Abs Δ |       % Δ |
|------------------------|--------------|--------------|--------------|-----------|
| Profit Factor (OOS)    |       1.4184 |       1.2234 |      -0.1950 |    -13.7% |
| Win Rate (OOS)         |       0.3827 |       0.3444 |      -0.0383 |    -10.0% |
| Total Return %         |      22.8880 |      13.3417 |      -9.5463 |    -41.7% |
| Max Drawdown %         |       6.3633 |      11.0508 |       4.6875 |    +73.7% |
| Trade Count (OOS)      |      81.0000 |      90.0000 |       9.0000 |    +11.1% |
| Sharpe Ratio           |       0.8686 |       0.5336 |      -0.3349 |    -38.6% |
| Expectancy R (OOS)     |       0.2682 |       0.1524 |      -0.1158 |    -43.2% |

Probe 1 verdict: `NO_CLEAR_LEAKAGE` — metrics held up under a one-bar feature delay (PF 1.4184 → 1.2234, win rate 0.3827 → 0.3444)

### Probe 2 — re-optimized per arm (methodology check)

| Metric                 |     Original |      Shifted |        Abs Δ |       % Δ |
|------------------------|--------------|--------------|--------------|-----------|
| Profit Factor (OOS)    |       1.4184 |       1.4036 |      -0.0148 |     -1.0% |
| Win Rate (OOS)         |       0.3827 |       0.3737 |      -0.0090 |     -2.3% |
| Total Return %         |      22.8880 |      28.3617 |       5.4737 |    +23.9% |
| Max Drawdown %         |       6.3633 |      12.9501 |       6.5868 |   +103.5% |
| Trade Count (OOS)      |      81.0000 |      99.0000 |      18.0000 |    +22.2% |
| Sharpe Ratio           |       0.8686 |       0.8729 |       0.0043 |     +0.5% |
| Expectancy R (OOS)     |       0.2682 |       0.2664 |      -0.0018 |     -0.7% |
| WFO Efficiency         |       0.7386 |       0.9143 |       0.1757 |    +23.8% |
| Stability Frac         |       0.8000 |       0.8000 |       0.0000 |     +0.0% |
| Profit Factor (IS)     |       1.5962 |       1.4317 |      -0.1646 |    -10.3% |
| Expectancy R (IS)      |       0.3632 |       0.2914 |      -0.0718 |    -19.8% |

Baseline params: `{'donchian_period': 40, 'atr_period': 20, 'atr_mult_sl': 2.5, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 20.0, 'vol_percentile_min': 0.3, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`
Shifted params: `{'donchian_period': 40, 'atr_period': 14, 'atr_mult_sl': 2.0, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 20.0, 'vol_percentile_min': 0.3, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`

Probe 2 verdict: `NO_CLEAR_LEAKAGE` — metrics held up under a one-bar feature delay (PF 1.4184 → 1.4036, win rate 0.3827 → 0.3737)

### Selection-on-the-test-set diagnostic

The winning candidate's OOS expectancy is the maximum over 10 shortlisted candidates, all of which were ranked *by that same OOS metric*:

- best `0.2682` R · median `0.2682` R · worst `0.2578` R
- best − median = `0.0000` R — the optimistic bias the reported OOS figure carries independently of any feature leakage

**Final verdict: `NO_CLEAR_LEAKAGE`** — fixed-parameter probe (decisive) — metrics held up under a one-bar feature delay (PF 1.4184 → 1.2234, win rate 0.3827 → 0.3444) (re-optimized probe: NO_CLEAR_LEAKAGE — metrics held up under a one-bar feature delay (PF 1.4184 → 1.4036, win rate 0.3827 → 0.3737))

## Summary

| Arm  | Architecture                             | Probe 1 (fixed)    | Probe 2 (re-opt)   | Final              |
|------|------------------------------------------|--------------------|--------------------|--------------------|
| a    | a) Baseline Donchian ATR (no regime, fixed_rr) | NO_CLEAR_LEAKAGE   | NO_CLEAR_LEAKAGE   | NO_CLEAR_LEAKAGE   |

