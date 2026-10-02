# Portfolio Validation Summary

Timeframe: `4h` only. Correlations use overlapping WFO OOS strategy 
equity-curve returns, not raw price returns.

## Validated combinations

- `BTC/USDT::regime_partial_tp`: PF=1.672638095961283, E[R]=0.24889871039136666, MDD=2.842122999435037%, trades=33
- `ETH/USDT::regime_partial_tp`: PF=2.4784554038352686, E[R]=0.4188403606224707, MDD=3.69846407530946%, trades=32

## Pairwise correlation

| strategy | BTC/USDT::regime_partial_tp | ETH/USDT::regime_partial_tp |
|---|---:|---:|
| BTC/USDT::regime_partial_tp | 1.000 | 0.274 |
| ETH/USDT::regime_partial_tp | 0.274 | 1.000 |

## Redundant pairs (> 0.7)

None.
