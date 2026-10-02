"""Transaction-cost and slippage model for the 15m architecture.

Why this is its own module rather than two float constants
----------------------------------------------------------
The 4h system charges a flat ``fee_pct=0.00075`` plus ``slippage_pct=0.0005``.
Reusing those numbers at 15m would understate cost in two compounding ways:

1. **Frequency.** Cost is paid per round trip, and a 15m breakout system takes
   many times more round trips than a 4h one over the same calendar span. The
   per-trade edge therefore has to be much larger in *relative* terms to
   survive. Nothing in the model changes for this — it falls out of the trade
   count — but it is the reason the cost hurdle below exists as an explicit
   entry filter rather than being left to the optimizer to discover.

2. **Fill quality.** A 15m breakout is a market order into the thinner
   liquidity of a single 15-minute bar, frequently during the volatility burst
   that produced the breakout. A flat 5 bps does not describe that. Slippage
   here is therefore ``base + atr_frac x (ATR/price)``: a floor plus a term
   that scales with the volatility actually present at the fill.

Both legs of a round trip pay fee and slippage. Costs are charged inside the
backtest, so every reported expectancy, profit factor, and drawdown is already
net — there is no separate "gross" figure anywhere in this package.

Conservative by construction: where a modelling choice was ambiguous, the more
expensive option was taken. The sensitivity sweep in
``scripts/run_wfo_batch_15m.py`` re-runs the whole gate at multiplied slippage
so the cost assumption's influence on the verdict is measured, not asserted.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel15m:
    """Round-trip cost model for 15m spot execution."""

    #: Taker fee per leg. Binance spot taker with the BNB discount; identical
    #: to the 4h configuration because the venue and instrument are the same.
    fee_pct: float = 0.00075

    #: Slippage floor per leg. Raised from the 4h 0.0005 to 0.0008 because a
    #: 15m breakout fills inside one 15-minute bar rather than one 4-hour bar,
    #: with correspondingly less resting depth to absorb the order.
    base_slippage_pct: float = 0.0008

    #: Volatility-proportional slippage per leg: this fraction of the current
    #: ATR/price is added to the floor. 0.05 means a bar whose ATR is 1% of
    #: price contributes 5 bps on top of the floor.
    slippage_atr_frac: float = 0.05

    #: Multiplier applied to the whole slippage term. 1.0 is the base case;
    #: the sensitivity sweep re-runs at 2.0 and 3.0.
    slippage_multiplier: float = 1.0

    def slippage_frac(self, atr_pct: float) -> float:
        """Per-leg slippage as a fraction of price, given ATR/price."""
        volatility_term = self.slippage_atr_frac * max(atr_pct, 0.0)
        return (self.base_slippage_pct + volatility_term) * self.slippage_multiplier

    def leg_cost_frac(self, atr_pct: float) -> float:
        """Total per-leg cost (fee + slippage) as a fraction of price."""
        return self.fee_pct + self.slippage_frac(atr_pct)

    def round_trip_cost_frac(self, atr_pct: float) -> float:
        """Total round-trip cost as a fraction of price."""
        return 2.0 * self.leg_cost_frac(atr_pct)

    def with_multiplier(self, multiplier: float) -> CostModel15m:
        """Return a copy with the slippage multiplier replaced."""
        return CostModel15m(
            fee_pct=self.fee_pct,
            base_slippage_pct=self.base_slippage_pct,
            slippage_atr_frac=self.slippage_atr_frac,
            slippage_multiplier=multiplier,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "fee_pct": self.fee_pct,
            "base_slippage_pct": self.base_slippage_pct,
            "slippage_atr_frac": self.slippage_atr_frac,
            "slippage_multiplier": self.slippage_multiplier,
        }


DEFAULT_COSTS = CostModel15m()

#: Slippage multipliers used by the mandatory sensitivity sweep. The base case
#: is not enough on its own: a 15m result that only survives at 1.0x is a
#: cost-fragile result, and the report has to say so.
SENSITIVITY_MULTIPLIERS = (1.0, 2.0, 3.0)

__all__ = ["DEFAULT_COSTS", "SENSITIVITY_MULTIPLIERS", "CostModel15m"]
