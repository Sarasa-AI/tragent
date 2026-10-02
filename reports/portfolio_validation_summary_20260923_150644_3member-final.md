# Portfolio Validation Summary

Timeframe: `4h` only. Correlations use overlapping WFO OOS strategy 
returns, not raw price returns. PnL-series returns are per-bar OOS 
PnL changes; trade-level returns are sparse exit-bar R multiples 
scaled by 1.0% risk per trade.

Batch source: `reports/wfo_batch_summary_20260822_161902.json`  
Extra artifacts: `/Users/sarasa/Documents/retinopasy/artifacts/wfo/eth_arch_b.json`, `/Users/sarasa/Documents/retinopasy/artifacts/wfo/eth_arch_b.json`  
WFO-efficiency flag policy: `arm_c_only`  
Overlapping OOS bars: 7191

## Correlation-eligible combinations

- `BTC/USDT::regime_partial_tp`: PF=1.672638095961283, E[R]=0.24889871039136666, MDD=2.842122999435037%, trades=33
- `ETH/USDT::regime_partial_tp`: PF=2.4784554038352686, E[R]=0.4188403606224707, MDD=3.69846407530946%, trades=32, wfo_eff_flag=LEAKAGE_SUSPECT
- `ETH/USDT::regime_fixed_rr`: PF=2.3131320286504433, E[R]=0.6815236995318631, MDD=6.346976294906059%, trades=31, wfo_eff_flag=LEAKAGE_SUSPECT

## PnL-Series Correlation

| strategy | BTC/USDT::regime_partial_tp | ETH/USDT::regime_partial_tp | ETH/USDT::regime_fixed_rr |
|---|---:|---:|---:|
| BTC/USDT::regime_partial_tp | 1.000 | 0.275 | 0.262 |
| ETH/USDT::regime_partial_tp | 0.275 | 1.000 | 0.750 |
| ETH/USDT::regime_fixed_rr | 0.262 | 0.750 | 1.000 |


## Trade-Level Return Correlation

| strategy | BTC/USDT::regime_partial_tp | ETH/USDT::regime_partial_tp | ETH/USDT::regime_fixed_rr |
|---|---:|---:|---:|
| BTC/USDT::regime_partial_tp | 1.000 | 0.565 | 0.943 |
| ETH/USDT::regime_partial_tp | 0.565 | 1.000 | 0.513 |
| ETH/USDT::regime_fixed_rr | 0.943 | 0.513 | 1.000 |

## ETH-B vs D Arms

### pnl series

- `ETH/USDT::regime_fixed_rr` vs `BTC/USDT::regime_partial_tp`: 0.262
- `ETH/USDT::regime_fixed_rr` vs `ETH/USDT::regime_partial_tp`: 0.750 > 0.7

### trade level returns

- `ETH/USDT::regime_fixed_rr` vs `BTC/USDT::regime_partial_tp`: 0.943 > 0.7
- `ETH/USDT::regime_fixed_rr` vs `ETH/USDT::regime_partial_tp`: 0.513

## Portfolio Metrics

- `all_candidates`: return=50.33%, MDD=9.24%, Sharpe=1.295, PF=1.232, strategies=3
- `btc_d_eth_d`: return=22.91%, MDD=3.95%, Sharpe=1.175, PF=1.210, strategies=2
- `btc_d_eth_b_eth_d`: return=50.33%, MDD=9.24%, Sharpe=1.295, PF=1.232, strategies=3

## Redundant pairs (> 0.7)

- PnL-series `ETH/USDT::regime_partial_tp` vs `ETH/USDT::regime_fixed_rr`: 0.750
- Trade-level `BTC/USDT::regime_partial_tp` vs `ETH/USDT::regime_fixed_rr`: 0.943

## Excluded from the correlation matrix

| symbol | arm | reason |
|---|---|---|
| BTC/USDT | c | WFO-efficiency heuristic flagged LEAKAGE_SUSPECT (policy=arm_c_only) |
| ETH/USDT | c | fixed-parameter shift probe not clean: LEAKAGE_SUSPECT |
