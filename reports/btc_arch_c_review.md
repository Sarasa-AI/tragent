# BTC/USDT Architecture C Investigation & Review

**Date:** 2026-09-23  
**Architecture:** `regime_chandelier` (arm C)  
**Symbol/timeframe:** `BTC/USDT`, `4h`  
**Final status:** **REMAINS NEEDS_REVIEW**

## 1. Trigger & Context

BTC/USDT Architecture C passed the ordinary WFO gate (Profit Factor 1.3468, 55 OOS trades, Max Drawdown 7.73%, Stability Frac 0.6) and its decisive fixed-parameter `feature_shift=1` shift probe came back **`NO_CLEAR_LEAKAGE`** (Profit Factor held up from 1.3468 to 1.2079, a mild 10.3% drop well within acceptable tolerance). However, the independent WFO-efficiency heuristic flagged it as `LEAKAGE_SUSPECT` (`WFO Eff 1.0743` or ratio-based threshold flagging). 

Unlike ETH/USDT Architecture C (which suffered a confirmed 21.1% PF collapse under the shift probe and is permanently quarantined), BTC/USDT Architecture C's shift probe is clean. Under project rules, an unresolved ambiguity cannot be rounded up to VALIDATED, nor can it be quarantined without causal evidence of leakage.

## 2. Causal Code Audit

Following the audit methodology established in `reports/eth_arch_c_leakage_investigation.md`, code paths across `engine/strategies/donchian_atr.py`, `engine/regime_filter.py`, `engine/backtest/atr_engine.py`, `engine/backtest/exits.py`, and `engine/optimize.py` were inspected:
- **Donchian Breakout & Regime Filters:** All features enforce strict one-bar lag (`.shift(1)`), excluding current-bar information from entry/exit decision logic.
- **Chandelier Exit Implementation:** Updates path-dependent stop levels using prior-bar ATR and price extremes without forward-looking indexing.
- **WFO Fold Boundaries:** Train and test splits in `engine/optimize.py` construct regime caches and indicators independently per fold slice, preventing cross-boundary leakage.

**Audit Finding:** No provable coding lookahead or causal leakage defect was identified in BTC/USDT Architecture C.

## 3. Heuristic vs. Shift-Probe Divergence Analysis

Why is the WFO-efficiency heuristic flagged while the fixed-parameter shift probe is clean?
1. **Nature of the Heuristic:** The WFO-efficiency heuristic is a heuristic ratio comparing in-sample vs. out-of-sample performance metrics. It is sensitive to statistical variance, sample size (55 trades across 5 folds), and parameter optimization luck rather than structural lookahead.
2. **Trade Count & Variance:** BTC-C has 55 trades across folds with a stability fraction of 0.6 (compared to BTC-D's 33 trades and 0.8 stability fraction). Variability across fold boundaries can easily trigger ratio-based heuristics without any data leakage.
3. **Decisive Authority:** Under project design principles, the fixed-parameter shift probe (`feature_shift=1`) is the decisive test for structural leakage because it explicitly simulates execution delay. A heuristic flag in the presence of a clean shift probe represents a statistical/efficiency ambiguity, not a confirmed leak.

## 4. Policy & Decision Rationale

- **Non-Negotiable Rule:** WFO gate criteria, shift-validation thresholds, and leakage-detection sensitivity must never be loosened to force a pass or resolve an ambiguity.
- **Default Action:** When genuinely uncertain after a thorough investigation, the correct default is to leave a result in **`NEEDS_REVIEW` / unvalidated**, never to round it up to `VALIDATED`.

Therefore, BTC/USDT Architecture C **REMAINS NEEDS_REVIEW**. It is not quarantined (since its shift probe is clean and no causal leak was found), but it cannot be admitted to the active deployment-eligible portfolio set while the efficiency heuristic ambiguity persists without further investigation.

## 5. Evidence Retained

- `reports/wfo_batch_summary_20260822_161902.json`
- `reports/shift_validation/shift_validation_BTC_USDT_4h.json`
- `artifacts/wfo/btc_arch_c.json`
