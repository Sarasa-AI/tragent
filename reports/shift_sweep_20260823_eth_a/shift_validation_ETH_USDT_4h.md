# Shift-Validation Report — Look-Ahead / Feature-Leakage Probe

Every derived model input delayed by **1 candle** (ATR, ADX, Donchian bands, EMA-200 direction, ATR volatility percentile, and the regime mask derived from them). Raw OHLCV is not shifted — price is the observation, not a feature.

Two probes per architecture:

1. **Fixed parameters (decisive).** One validated parameter set evaluated across the OOS folds at `feature_shift=0` and `feature_shift=1`. Nothing is re-selected, so the delay is the only variable and any change is attributable to feature timing.
2. **Re-optimized (methodology check).** Full `walk_forward_optimize` run per shift, each arm free to select its own parameters. Weaker as a leakage test — re-optimization can find a different set that works and mask a leak in the original one.

In the re-optimized table `Original` is the paired baseline re-run (`feature_shift=0`) on identical bars, grid, folds, and costs. The stored production artifact is shown separately as a reproducibility cross-check.

## Arm a — a) Baseline Donchian ATR (no regime, fixed_rr)

Symbol `ETH/USDT` · timeframe `4h` · 17956 bars

### Probe 1 — fixed parameters (decisive)

Parameter source: baseline re-run best candidate (no artifact params)

`{'donchian_period': 40, 'atr_period': 14, 'atr_mult_sl': 2.0, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 20.0, 'vol_percentile_min': 0.3, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`

| Metric                 |     Original |      Shifted |        Abs Δ |       % Δ |
|------------------------|--------------|--------------|--------------|-----------|
| Profit Factor (OOS)    |       1.3188 |       1.4190 |       0.1002 |     +7.6% |
| Win Rate (OOS)         |       0.3571 |       0.3796 |       0.0225 |     +6.3% |
| Total Return %         |      22.2361 |      33.5192 |      11.2832 |    +50.7% |
| Max Drawdown %         |       8.7768 |      12.1066 |       3.3298 |    +37.9% |
| Trade Count (OOS)      |      98.0000 |     108.0000 |      10.0000 |    +10.2% |
| Sharpe Ratio           |       0.7729 |       1.0546 |       0.2817 |    +36.4% |
| Expectancy R (OOS)     |       0.2189 |       0.2822 |       0.0634 |    +28.9% |

Probe 1 verdict: `NO_CLEAR_LEAKAGE` — metrics held up under a one-bar feature delay (PF 1.3188 → 1.4190, win rate 0.3571 → 0.3796)

### Probe 2 — re-optimized per arm (methodology check)

| Metric                 |     Original |      Shifted |        Abs Δ |       % Δ |
|------------------------|--------------|--------------|--------------|-----------|
| Profit Factor (OOS)    |       1.3188 |       1.4190 |       0.1002 |     +7.6% |
| Win Rate (OOS)         |       0.3571 |       0.3796 |       0.0225 |     +6.3% |
| Total Return %         |      22.2361 |      33.5192 |      11.2832 |    +50.7% |
| Max Drawdown %         |       8.7768 |      12.1066 |       3.3298 |    +37.9% |
| Trade Count (OOS)      |      98.0000 |     108.0000 |      10.0000 |    +10.2% |
| Sharpe Ratio           |       0.7729 |       1.0546 |       0.2817 |    +36.4% |
| Expectancy R (OOS)     |       0.2189 |       0.2822 |       0.0634 |    +28.9% |
| WFO Efficiency         |       0.6185 |       0.8281 |       0.2096 |    +33.9% |
| Stability Frac         |       0.8000 |       0.8000 |       0.0000 |     +0.0% |
| Profit Factor (IS)     |       1.5279 |       1.4794 |      -0.0485 |     -3.2% |
| Expectancy R (IS)      |       0.3539 |       0.3408 |      -0.0130 |     -3.7% |

Baseline params: `{'donchian_period': 40, 'atr_period': 14, 'atr_mult_sl': 2.0, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 20.0, 'vol_percentile_min': 0.3, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`
Shifted params: `{'donchian_period': 40, 'atr_period': 14, 'atr_mult_sl': 2.0, 'rr': 2.5, 'side': 'long_only', 'adx_threshold': 20.0, 'vol_percentile_min': 0.3, 'exit_mode': 'fixed_rr', 'atr_mult_trail': 2.0}`

Probe 2 verdict: `NO_CLEAR_LEAKAGE` — metrics held up under a one-bar feature delay (PF 1.3188 → 1.4190, win rate 0.3571 → 0.3796)

### Selection-on-the-test-set diagnostic

The winning candidate's OOS expectancy is the maximum over 10 shortlisted candidates, all of which were ranked *by that same OOS metric*:

- best `0.2189` R · median `0.2189` R · worst `0.1904` R
- best − median = `0.0000` R — the optimistic bias the reported OOS figure carries independently of any feature leakage

**Final verdict: `NO_CLEAR_LEAKAGE`** — fixed-parameter probe (decisive) — metrics held up under a one-bar feature delay (PF 1.3188 → 1.4190, win rate 0.3571 → 0.3796) (re-optimized probe: NO_CLEAR_LEAKAGE — metrics held up under a one-bar feature delay (PF 1.3188 → 1.4190, win rate 0.3571 → 0.3796))

## Summary

| Arm  | Architecture                             | Probe 1 (fixed)    | Probe 2 (re-opt)   | Final              |
|------|------------------------------------------|--------------------|--------------------|--------------------|
| a    | a) Baseline Donchian ATR (no regime, fixed_rr) | NO_CLEAR_LEAKAGE   | NO_CLEAR_LEAKAGE   | NO_CLEAR_LEAKAGE   |

