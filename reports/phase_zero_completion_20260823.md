# Phase Zero Completion Report

**Date:** 2026-08-23  
**Validated timeframe:** `4h` only  
**Gate policy:** unchanged

## Task 1 — timeframe blocker

Complete. Live/paper entry points load symbol and timeframe from a strategy
config and validate them against the WFO artifact before constructing exchange
sessions or engines. The batch runner is also locked to `4h`.

The unlabelled legacy `trades.csv` was moved to
`data/untested_15m_run/trades.csv` with a quarantine README. Existing 4h-labelled
trade exports and `data/paper_state.json` were retained.

Guard logic: `load_validated_strategy` loads the config and artifact, compares
timeframe first, and raises `TimeframeMismatchError` on any textual mismatch.
It then checks deployment status, symbol, architecture, and every WFO-critical
parameter. `QuarantinedStrategyError` prevents an ambiguous strategy from
starting even when its timeframe matches.

## Task 2 — TLS blocker

Complete. Git history shows the bypass was introduced for a local
VPN/PacketTunnel SOCKS proxy whose TLS-interception certificate was rejected by
Python's trust store even when system curl trusted it. The bypass has been
removed. Both direct and proxied sessions now receive a verifying SSL context
(`CERT_REQUIRED`, hostname checking enabled).

The supported root-cause fix is an explicit trusted CA bundle via
`TLS_CA_BUNDLE` (then `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE`, certifi, or system
defaults). A stale false `SOCKS5_SSL_VERIFY` value is a startup error. The
dependency-free `scripts/check_tls_verification.py` scans executable project
code and fails on TLS-disable keywords.

## Task 3 — ETH Architecture C

Complete by quarantine, not by forced validation. A causal audit found no
future-bar access, centered rolling window, negative shift, or cross-fold regime
cache. A fresh full batch WFO repeated the decisive result:

- ordinary WFO gate: `PASS`
- WFO efficiency: `1.8563` (`LEAKAGE_SUSPECT`)
- fixed `feature_shift=1` probe: PF `2.7131 -> 2.1393` (`-21.1%`,
  `LEAKAGE_SUSPECT`)
- re-optimized probe: `NO_CLEAR_LEAKAGE`, not decisive because parameters
  changed

`artifacts/wfo/eth_arch_c.json` is marked `QUARANTINED`, the default portfolio
excludes it, and explicit startup with its config fails before runtime
construction. Full investigation: `reports/eth_arch_c_leakage_investigation.md`.

## Task 4 — retroactive sweep

Complete. Consolidated result:
`reports/shift_validation_sweep_20260823_0345.md`.

Fully validated C/D deployment set after the sweep:

- BTC/USDT Architecture D
- ETH/USDT Architecture D

BTC-C remains `NEEDS_REVIEW` because its shift probe is clean but the independent
WFO-efficiency heuristic remains flagged. ETH-C is quarantined. Historical
BTC-A and ETH-A need review because their original fixed parameter sets were not
retained; ETH-B passed an exact fixed-parameter probe but is outside the current
C/D deployment set.

## Task 5 — Phase One scaffolding

Complete for the current validated set. `scripts/run_wfo_batch.py` defaults to
BTC/ETH and rejects any timeframe other than `4h`. Additional symbols require
an explicit `--symbols` request and their own WFO/shift outcome.

`scripts/analyze_strategy_correlation.py` recomputes strategy equity-curve
returns on the WFO OOS folds, aligns the common 4h period, and excludes failed,
quarantined, shift-suspect, or provisional combinations. Latest portfolio
report: `reports/portfolio_validation_summary_20260823_041954.md`.

BTC-D vs ETH-D return correlation is `0.274` across 7,191 overlapping OOS bars;
no pair exceeds the `0.7` redundancy threshold.

## Verification

- `python3 -m pytest -q -m 'not integration'`: **720 passed, 40 skipped, 1 deselected**
- focused blocker suites: **141 passed**
- TLS static check: passed
- bytecode compilation: passed
- default portfolio dry-run: passed (ETH-D, 4h)
- explicit ETH-C dry-run: failed as required with `STRATEGY QUARANTINED`
- full-suite network-only exception: Binance Vision integration fetch cannot
  resolve external DNS in the sandbox; it is already marked `integration`

## Implementation and report files

Core runtime/security:

- `.env.example`
- `engine/main.py`
- `engine/proxy.py`
- `engine/strategy_config.py`
- `engine/orchestration/engine.py`
- `engine/orchestration/orchestrator.py`
- `engine/orchestration/__init__.py`
- `engine/optimizer.py`
- `scripts/run_portfolio.py`
- `scripts/run_wfo_batch.py`
- `scripts/check_tls_verification.py`
- `scripts/analyze_strategy_correlation.py`

Configs/artifacts/data:

- `configs/eth_arch_c.yaml`
- `configs/eth_arch_d.yaml`
- `artifacts/wfo/eth_arch_c.json`
- `artifacts/wfo/eth_arch_d.json`
- `artifacts/wfo/btc_arch_c.json`
- `artifacts/wfo/btc_arch_d.json`
- `data/untested_15m_run/README.md`
- `data/untested_15m_run/trades.csv`

Tests:

- `tests/test_strategy_config.py`
- `tests/test_engine_timeframe_contract.py`
- `tests/test_tls_security.py`
- `tests/test_notifier.py`
- `tests/test_strategy_correlation.py`
- `tests/test_regime_wfo_lookahead.py`

New evidence is retained under:

- `reports/phase_zero_eth_c_20260823_0325/`
- `reports/shift_sweep_20260823_btc_a/`
- `reports/shift_sweep_20260823_eth_a/`
- `reports/shift_sweep_20260823_eth_b/`
- `reports/eth_arch_c_leakage_investigation.md`
- `reports/shift_validation_sweep_20260823_0345.md`
- `reports/portfolio_validation_summary_20260823_041954.{md,json}`
