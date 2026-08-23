# ETH/USDT Architecture C Leakage Investigation

**Date:** 2026-08-23  
**Architecture:** `regime_chandelier` (arm C)  
**Symbol/timeframe:** `ETH/USDT`, `4h`  
**Final status:** **QUARANTINED / UNVALIDATED**

## Trigger

The batch WFO result passed the ordinary WFO gate, but the WFO-efficiency
heuristic was `LEAKAGE_SUSPECT` (`WFO Eff 1.8563`). The decisive fixed-parameter
`feature_shift=1` probe then reduced profit factor from `2.7131` to `2.1393`
(`-21.1%`). The re-optimized probe reported `NO_CLEAR_LEAKAGE`, but it changed
the selected parameter set and therefore cannot overrule the fixed-parameter
probe.

No WFO gate, leakage threshold, or shift sensitivity was changed.

## Causal audit

The following paths were inspected against Architecture D and the shared WFO
code:

- **Donchian breakout:** `engine/strategies/donchian_atr.py` computes rolling
  highs/lows and applies `.shift(1)` (plus the requested probe delay). The
  current signal bar is excluded from the channel; fills occur at the next
  bar's open.
- **Regime filter:** `engine/regime_filter.py` uses trailing ADX, EMA direction,
  and a trailing ATR percentile. No centered windows or negative shifts are
  present. `engine/regime.py` updates hysteresis state in forward order only.
- **ATR and exits:** `engine/backtest/atr_engine.py` delays ATR for the probe and
  uses the prior closed ATR for trail math. `engine/backtest/exits.py` updates
  the path-dependent chandelier stop sequentially; it does not read future
  bars.
- **WFO fold boundaries:** `engine/optimize.py` and
  `engine/validation/leakage.py` construct train/test slices per fold. Regime
  caches are built from each slice, not from a full-frame mask crossing the
  boundary.
- **Timing tests:** `tests/test_regime_wfo_lookahead.py` checks that truncating
  all future bars leaves each feature unchanged, and the feature-shift tests
  verify exact one-bar alignment for regime components, Donchian bands, and
  ATR.

The Architecture C and D paths share the causal regime implementation. The
only material architectural difference is the exit accounting (chandelier vs
partial take-profit); the chandelier code also uses prior-bar ATR and contains
no future-bar indexing.

## Decision

This audit did **not** find a provable coding lookahead defect. That is not
evidence that the result is clean: the independent fixed-parameter probe is a
confirmed leakage signal under the project's stated policy. Architecture C is
therefore quarantined and excluded from the default portfolio candidate list.

The WFO artifact is marked `deployment_status: QUARANTINED`; the runtime loader
refuses to construct a strategy from it before any exchange session or order
path is created. A future clean, from-scratch WFO plus shift-validation result
must replace this status. The original WFO and shift reports are retained.

## Evidence retained

- `reports/wfo_batch_summary_20260822_161902.json`
- `reports/shift_validation/shift_validation_ETH_USDT_4h.json`
- `reports/shift_validation_audit/shift_validation_audit_ETH_USDT_4h.json`
- `artifacts/wfo/eth_arch_c.json` (now explicitly marked quarantined)

