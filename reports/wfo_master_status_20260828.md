# WFO Master Status

**Generated:** 2026-08-28  
**Timeframe:** `4h`  
**Gate policy:** unchanged

## Gate Thresholds

- Minimum OOS trades: `30`
- OOS expectancy: `> 0.0R`
- Maximum OOS drawdown: `25.0%`
- Minimum OOS stability fraction: `0.6`
- WFO-efficiency leakage heuristic: `> 1.0`
- Feature-shift probe: `1` bar

## Status Table

| Strategy | Architecture | Prior status | Final status | Evidence |
|---|---|---:|---:|---|
| BTC-A | `baseline_no_regime_fixed_rr` | NEEDS_REVIEW | QUARANTINED | Historical gate passed, but exact original parameters were not retained. The later probe used a baseline re-run winner and its baseline metrics do not match the retained BTC-A gate row. |
| BTC-B | `regime_fixed_rr` | REJECTED | REJECTED | Historical OOS trade count was `25`, below the unchanged minimum of `30`. |
| BTC-C | `regime_chandelier` | NEEDS_REVIEW | NEEDS_REVIEW | Existing artifact remains unresolved: clean fixed probe, but WFO-efficiency remains `LEAKAGE_SUSPECT`. |
| BTC-D | `regime_partial_tp` | VALIDATED | VALIDATED | Existing artifact remains validated. |
| ETH-A | `baseline_no_regime_fixed_rr` | NEEDS_REVIEW | VALIDATED | Deterministic re-run recovered parameters whose baseline metrics exactly match the retained historical ETH-A gate row; fixed-parameter shift probe is `NO_CLEAR_LEAKAGE`. |
| ETH-B | `regime_fixed_rr` | VALIDATED | VALIDATED | Exact retained WFO row plus exact fixed-parameter shift probe; artifact added at `artifacts/wfo/eth_arch_b.json`. |
| ETH-C | `regime_chandelier` | QUARANTINED | QUARANTINED | Decisive fixed-parameter shift probe remains `LEAKAGE_SUSPECT`. |
| ETH-D | `regime_partial_tp` | VALIDATED | VALIDATED | Existing artifact remains validated. |

## BTC-A Decision

`reports/wfo_arch_compare_multisymbol_summary.json` retained a BTC-A gate-pass
row (`n=70`, `E[R]=0.149357`, max drawdown `6.362719%`,
WFO efficiency `0.364915`) but did not retain the winning parameters.

`reports/shift_sweep_20260823_btc_a/shift_validation_run.log` explicitly states
that validated BTC-A parameters were "NOT RECORDED in the original export" and
that the fixed probe used the baseline re-run winner. That re-run has
`n=81`, `E[R]=0.2682185627806587`, and PF `1.4183816395971909`, which does not
match the retained historical BTC-A gate row. Under the missing-parameter rule,
BTC-A is `QUARANTINED`.

## ETH-A Decision

`reports/wfo_arch_compare_multisymbol_summary.json` retained an ETH-A gate-pass
row (`n=98`, win rate `0.3571428571428571`,
`E[R]=0.2188853433461613`, max drawdown `8.776799454004557%`,
stability `0.8`, WFO efficiency `0.6185344318553`).

The ETH-A shift sweep recovered parameters
`donchian_period=40`, `atr_period=14`, `atr_mult_sl=2.0`, `rr=2.5`,
`side=long_only`, `adx_threshold=20.0`, `vol_percentile_min=0.3`,
`exit_mode=fixed_rr`, `atr_mult_trail=2.0`. Its baseline metrics match the
retained historical gate row exactly, and the fixed-parameter probe is
`NO_CLEAR_LEAKAGE` (`PF 1.3188195798444229 -> 1.4190085076417764`).
ETH-A is `VALIDATED`.

## ETH-B Portfolio Result

ETH-B was added to the portfolio analysis through
`artifacts/wfo/eth_arch_b.json`. The updated portfolio report is
`reports/portfolio_validation_summary_20260828_152803_eth_b.json`.

- PnL-series correlation: ETH-B vs BTC-D `0.262`; ETH-B vs ETH-D `0.750` (`> 0.7`)
- Trade-level return correlation: ETH-B vs BTC-D `0.943` (`> 0.7`); ETH-B vs ETH-D `0.513`
- BTC-D + ETH-D: return `22.91%`, max drawdown `3.95%`, Sharpe `1.175`, PF `1.210`
- BTC-D + ETH-B + ETH-D: return `50.33%`, max drawdown `9.24%`, Sharpe `1.295`, PF `1.232`

## Remaining Blockers

- BTC-C remains `NEEDS_REVIEW`; see `reports/backlog.md`.
- BTC-A is quarantined because exact original parameters cannot be proven.
