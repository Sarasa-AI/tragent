# Shift-Validation Audit Report

**Symbol:** ETH/USDT  |  **Timeframe:** 4h  |  **Bars:** 17956
**Window:** 2018-05-18 20:00:00+00:00 to 2026-07-29 20:00:00+00:00
**WFO Config:** split=0.6, folds=5, stage_top=200, top=10
**Probe Shift:** 1 bar(s)
**Null Test:** Disabled
**Runtime:** 979.7s

## Summary

| Arm | Architecture | Verdict | Critical Violations |
|-----|--------------|---------|---------------------|
| c | c) Donchian ATR + Regime + Chandelier | **LEAKAGE_SUSPECT** | 0 |
| d | d) Donchian ATR + Regime + Partial TP | **LEAKAGE_SUSPECT** | 0 |

## Detailed Results

### c: c) Donchian ATR + Regime + Chandelier — **LEAKAGE_SUSPECT**

**Paired WFO:** LEAKAGE_SUSPECT
- Rationale: fixed-parameter probe (decisive) — material but not total degradation: profit factor -24.6% (2.8096 → 2.1185); win rate -17.6% (0.5667 → 0.4667) (re-optimized probe: NO_CLEAR_LEAKAGE — metrics held up under a one-bar feature delay (PF 2.8096 → 2.6508, win rate 0.5667 → 0.5484))
- Selection spread: best=0.7768, median=0.7334, spread=0.0434

**Rolling Window Check:** PASS

**Train/Test Split Check:** PASS

**Feature Timing Check:** PASS

### d: d) Donchian ATR + Regime + Partial TP — **LEAKAGE_SUSPECT**

**Paired WFO:** LEAKAGE_SUSPECT
- Rationale: fixed-parameter probe (decisive) — material but not total degradation: profit factor -22.9% (2.4785 → 1.9117) (re-optimized probe: NO_CLEAR_LEAKAGE — metrics held up under a one-bar feature delay (PF 2.4785 → 2.5990, win rate 0.6562 → 0.7188))
- Selection spread: best=0.4188, median=0.3739, spread=0.0450

**Rolling Window Check:** PASS

**Train/Test Split Check:** PASS

**Feature Timing Check:** PASS

