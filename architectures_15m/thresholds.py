"""Gate and leakage thresholds for the 15m architecture.

This is a **separate object from the 4h thresholds**, never the same loaded
config instance. The numeric starting point is deliberately copied from the 4h
system so the two tracks share a methodology; where a value differs from 4h it
is only ever *tighter*, and the reason is stated inline.

Policy, restated because it is the thing most likely to be quietly violated:
nothing in this file may be relaxed to make a strategy pass. A rejection is a
valid, meaningful outcome. If a 15m strategy only clears the gate after a
threshold is loosened, the correct report is "rejected", not a new threshold.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateThresholds15m:
    """Out-of-sample acceptance criteria for a 15m WFO candidate."""

    #: Copied from 4h (MIN_OOS_TRADES = 30). Retained as the floor.
    min_oos_trades: int = 30

    #: 15m-specific *tightening*, not a new axis. A 15m frame carries ~16x the
    #: bars of the 4h frame, so 30 OOS trades is a far weaker statistical
    #: statement here than it is at 4h. Requiring 100 keeps the evidential
    #: strength comparable. This can only reject candidates the 4h floor would
    #: have accepted.
    min_oos_trades_15m: int = 100

    #: Copied from 4h (MAX_OOS_DRAWDOWN_PCT = 25.0), unchanged.
    max_oos_drawdown_pct: float = 25.0

    #: Copied from 4h (MIN_STABILITY_FRAC = 0.6), unchanged: the fraction of
    #: OOS folds that must be individually profitable.
    min_stability_frac: float = 0.6

    #: Copied from 4h: expectancy in R must be strictly positive, measured
    #: net of the 15m cost model.
    min_expectancy_r: float = 0.0

    #: Copied from 4h: WFO efficiency above this is flagged LEAKAGE_SUSPECT by
    #: the heuristic. Independent of the shift probe; both must be clean.
    wfo_efficiency_leakage_threshold: float = 1.0

    @property
    def effective_min_oos_trades(self) -> int:
        """The binding trade-count floor (the stricter of the two)."""
        return max(self.min_oos_trades, self.min_oos_trades_15m)


@dataclass(frozen=True)
class LeakageThresholds15m:
    """Cut points for the 15m shift-validation verdict.

    Values are copied verbatim from the 4h ``LeakageThresholds`` so the two
    tracks classify leakage identically. Held as a separate frozen object so a
    future 15m change cannot reach the 4h system, and vice versa.
    """

    #: Shifted PF at/below this ⇒ the edge is gone.
    pf_collapse_to: float = 1.05
    #: Baseline PF must exceed this for a collapse to be meaningful.
    pf_baseline_floor: float = 1.30
    #: Relative PF loss (fraction) that alone constitutes confirmation.
    pf_drop_confirm: float = 0.50
    #: Relative PF loss (fraction) that raises suspicion.
    pf_drop_suspect: float = 0.20
    #: Relative win-rate loss (fraction) that raises suspicion.
    win_rate_drop_suspect: float = 0.15
    #: Shifted expectancy at/below this ⇒ the edge is gone.
    expectancy_floor: float = 0.0


#: Walk-forward geometry. Copied from the 4h defaults (wf_split 0.6, 5 folds)
#: so fold construction is methodologically identical across tracks.
DEFAULT_WF_SPLIT = 0.6
DEFAULT_N_FOLDS = 5

#: Stage-1 shortlist size for the two-stage grid screen. Copied from 4h.
DEFAULT_STAGE_TOP = 200

#: Minimum in-sample trades for a parameter set to be rankable at all.
MIN_TRAIN_TRADES = 60

GATE = GateThresholds15m()
LEAKAGE = LeakageThresholds15m()

LEAKAGE_CONFIRMED = "LEAKAGE_CONFIRMED"
LEAKAGE_SUSPECT = "LEAKAGE_SUSPECT"
NO_CLEAR_LEAKAGE = "NO_CLEAR_LEAKAGE"

__all__ = [
    "DEFAULT_N_FOLDS",
    "DEFAULT_STAGE_TOP",
    "DEFAULT_WF_SPLIT",
    "GATE",
    "LEAKAGE",
    "LEAKAGE_CONFIRMED",
    "LEAKAGE_SUSPECT",
    "MIN_TRAIN_TRADES",
    "NO_CLEAR_LEAKAGE",
    "GateThresholds15m",
    "LeakageThresholds15m",
]
