# Retroactive Shift-Validation Sweep

**Run date:** 2026-08-23  
**Timeframe:** `4h` only  
**Probe:** paired WFO with `feature_shift=1`; fixed-parameter result is
decisive. No gate or leakage threshold was changed.

The project history contains the following ordinary-WFO `PASSED` cells. The
new batch output already covered BTC/ETH C and D; the remaining historical
passed cells were run separately into timestamped directories. Original
reports were not overwritten.

| Symbol | Architecture | Original gate result | Shift verdict | Recommended status |
|---|---|---:|---|---|
| BTC/USDT | A: baseline Donchian ATR + fixed RR | PASS | `NO_CLEAR_LEAKAGE` (PF 1.4184 -> 1.2234) | NEEDS_REVIEW |
| BTC/USDT | C: regime + Chandelier | PASS | `NO_CLEAR_LEAKAGE` (WFO-efficiency heuristic still flagged) | NEEDS_REVIEW |
| BTC/USDT | D: regime + Partial TP | PASS | `NO_CLEAR_LEAKAGE` | VALIDATED |
| ETH/USDT | A: baseline Donchian ATR + fixed RR | PASS | `NO_CLEAR_LEAKAGE` (PF 1.3188 -> 1.4190) | NEEDS_REVIEW |
| ETH/USDT | B: regime + fixed RR | PASS | `NO_CLEAR_LEAKAGE` (PF 2.3131 -> 2.0902) | VALIDATED |
| ETH/USDT | C: regime + Chandelier | PASS | `LEAKAGE_SUSPECT` (fixed PF 2.7131 -> 2.1393, -21.1%) | QUARANTINED |
| ETH/USDT | D: regime + Partial TP | PASS | `NO_CLEAR_LEAKAGE` | VALIDATED |

## Evidence

- BTC-A probe: `reports/shift_sweep_20260823_btc_a/shift_validation_BTC_USDT_4h.json`
- ETH-A probe: `reports/shift_sweep_20260823_eth_a/shift_validation_ETH_USDT_4h.json`
- ETH-B probe: `reports/shift_sweep_20260823_eth_b/shift_validation_ETH_USDT_4h.json`
- BTC/ETH C/D batch probe: `reports/phase_zero_eth_c_20260823_0325/wfo_batch_summary_20260823_032749.json` and the prior batch summary for BTC
- Historical gate source: `reports/wfo_arch_compare_multisymbol_summary.json`

## Status rationale

BTC-C/D and ETH-B/D have a clean exact-parameter or batch fixed probe and
remain eligible. ETH-C is quarantined because its decisive fixed-parameter
probe is materially degraded despite the re-optimized arm surviving. BTC-A
and ETH-A were not retained in the original export with their exact historical
parameter sets; their probes used the baseline re-run winner, so they require a
fresh artifact-specific WFO before deployment status can be upgraded.

SOL/USDT had no ordinary-WFO `PASS` cell in the retained history; its rejected
results remain rejected and were not promoted by this sweep.
