"""Parameter space for the 15m architecture.

Every value here was chosen from 15m properties, not carried over from the 4h
grid with a new label. The 4h grid searches 10-40 bar breakouts (40-160 hours)
with 10-20 bar ATRs (40-80 hours); mechanically rescaling those to 15m would
give 160-640 bar breakouts, which describes a multi-day swing system running on
15m bars rather than a 15m system. The lookbacks below are instead derived from
what a 15m intraday momentum trade is trying to capture, and three parameters
have no 4h counterpart at all:

``session_filter``
    Intraday liquidity seasonality is invisible to a 4h bar that spans several
    sessions, and dominant at 15m.

``max_hold_bars``
    A hard time stop. Without it a 15m entry drifts into a multi-day hold and
    the system stops being a 15m system.

``cost_hurdle_mult``
    Refuses entries whose risk unit is too small relative to round-trip cost.
    At 4h the R unit is large enough relative to cost that this is slack; at 15m
    it is the difference between an edge and a fee-collection scheme.

``vol_rank_min`` / ``vol_rank_max`` widen the 4h volatility *floor* into a
*band*: at 15m, volatility above the top decile mostly runs stops.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterator

from architectures_15m import BARS_PER_DAY, BARS_PER_HOUR

# Exit architectures. Run as separate arms, the way the 4h track runs C and D.
EXIT_TRAIL = "m15_trail"
EXIT_PARTIAL_TP = "m15_partial_tp"

ARCHITECTURES: dict[str, str] = {
    EXIT_TRAIL: "M15-1) Volatility-banded breakout + ATR chandelier trail",
    EXIT_PARTIAL_TP: "M15-2) Volatility-banded breakout + 1R partial TP + trail",
}

ARCHITECTURE_ARM: dict[str, str] = {
    EXIT_TRAIL: "m15-1",
    EXIT_PARTIAL_TP: "m15-2",
}

# Session filters, in UTC hours. Binance is 24/7, but 15m depth is not.
SESSION_ALL = "all"
SESSION_ACTIVE = "active"

SESSION_HOURS: dict[str, tuple[int, ...]] = {
    SESSION_ALL: tuple(range(24)),
    # 07:00-21:59 UTC: London open through the US afternoon. Excludes the
    # thin post-US / pre-Asia window where breakouts are least likely to follow
    # through and slippage is worst.
    SESSION_ACTIVE: tuple(range(7, 22)),
}


@dataclass(frozen=True)
class ParamSet15m:
    """One fully specified 15m strategy configuration."""

    # --- entry signal ----------------------------------------------------
    #: Prior-bar breakout channel length, in 15m bars. 16=4h, 32=8h, 64=16h,
    #: 96=24h. Anything longer stops being an intraday signal.
    breakout_lookback: int
    #: ATR length in 15m bars. 48=12h, 96=24h. Short ATRs (the 4h grid's 10-20)
    #: are too twitchy at 15m to size a stop that survives normal noise.
    atr_lookback: int

    # --- trend context (computed from 15m bars only, never a 4h feed) -----
    #: EMA length used as the trend filter. 192=48h, 384=96h.
    trend_ema_bars: int
    #: The trend EMA must be higher than it was this many bars ago. 96=24h.
    trend_slope_bars: int

    # --- volatility band --------------------------------------------------
    #: Trailing window for the ATR%-of-price percentile rank. 2880=30 days.
    vol_rank_window: int
    #: Entries require the ATR% rank inside [min, max].
    vol_rank_min: float
    vol_rank_max: float

    # --- risk / exits -----------------------------------------------------
    atr_mult_sl: float
    atr_mult_trail: float
    #: Hard time stop in bars. 96=24h, 192=48h.
    max_hold_bars: int
    exit_mode: str

    # --- 15m-specific gating ----------------------------------------------
    #: Risk unit (stop distance) must be at least this multiple of round-trip
    #: cost, or the entry is skipped.
    cost_hurdle_mult: float
    #: Regime must have held for this many consecutive bars before an entry is
    #: allowed. Hysteresis against single-bar noise flips.
    regime_confirm_bars: int
    session_filter: str

    side: str = "long_only"

    def __post_init__(self) -> None:
        if self.exit_mode not in ARCHITECTURES:
            raise ValueError(f"unknown exit_mode: {self.exit_mode!r}")
        if self.session_filter not in SESSION_HOURS:
            raise ValueError(f"unknown session_filter: {self.session_filter!r}")
        if not 0.0 <= self.vol_rank_min < self.vol_rank_max <= 1.0:
            raise ValueError(
                "need 0 <= vol_rank_min < vol_rank_max <= 1, got "
                f"{self.vol_rank_min} / {self.vol_rank_max}"
            )
        if self.side != "long_only":
            raise ValueError("only long_only is supported (spot, no borrow)")

    @property
    def feature_key(self) -> tuple[int, int, int, int, int]:
        """Identity of the feature arrays this parameter set needs.

        Feature computation is shared across every parameter set with the same
        lookbacks; only the scalar thresholds vary per set. This is what keeps
        a five-figure grid cheap.
        """
        return (
            self.breakout_lookback,
            self.atr_lookback,
            self.trend_ema_bars,
            self.trend_slope_bars,
            self.vol_rank_window,
        )

    def fingerprint(self) -> str:
        """Identity for de-duplication.

        ``atr_mult_trail`` is inactive under neither mode (both trail), so it is
        always part of the identity — unlike the 4h ``fixed_rr`` case.
        """
        return repr(tuple(sorted(asdict(self).items())))

    def with_(self, **changes: Any) -> ParamSet15m:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def session_hours(self) -> tuple[int, ...]:
        return SESSION_HOURS[self.session_filter]


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

PARAM_GRID_15M: dict[str, list[Any]] = {
    "breakout_lookback": [4 * BARS_PER_HOUR, 8 * BARS_PER_HOUR,
                          16 * BARS_PER_HOUR, BARS_PER_DAY],      # 16, 32, 64, 96
    "atr_lookback": [12 * BARS_PER_HOUR, BARS_PER_DAY],           # 48, 96
    "trend_ema_bars": [2 * BARS_PER_DAY, 4 * BARS_PER_DAY],       # 192, 384
    "trend_slope_bars": [BARS_PER_DAY],                           # 96
    "vol_rank_window": [30 * BARS_PER_DAY],                       # 2880 (30d)
    "vol_band": [(0.30, 1.00), (0.40, 0.95), (0.50, 0.90)],
    "atr_mult_sl": [2.0, 3.0, 4.0],
    "atr_mult_trail": [2.0, 3.0, 4.0],
    "max_hold_bars": [BARS_PER_DAY, 2 * BARS_PER_DAY],            # 96, 192
    "cost_hurdle_mult": [3.0, 5.0, 8.0],
    "regime_confirm_bars": [1, BARS_PER_HOUR],                    # 1 bar, 1 hour
    "session_filter": [SESSION_ALL, SESSION_ACTIVE],
}


def iter_param_sets(
    exit_mode: str,
    grid: dict[str, list[Any]] | None = None,
) -> Iterator[ParamSet15m]:
    """Enumerate every de-duplicated parameter set for one exit architecture."""
    if exit_mode not in ARCHITECTURES:
        raise ValueError(f"unknown exit_mode: {exit_mode!r}")
    source = dict(PARAM_GRID_15M if grid is None else grid)
    keys = [
        "breakout_lookback",
        "atr_lookback",
        "trend_ema_bars",
        "trend_slope_bars",
        "vol_rank_window",
        "vol_band",
        "atr_mult_sl",
        "atr_mult_trail",
        "max_hold_bars",
        "cost_hurdle_mult",
        "regime_confirm_bars",
        "session_filter",
    ]
    seen: set[str] = set()
    for combo in itertools.product(*(source[key] for key in keys)):
        values = dict(zip(keys, combo, strict=True))
        vol_min, vol_max = values.pop("vol_band")
        candidate = ParamSet15m(
            vol_rank_min=float(vol_min),
            vol_rank_max=float(vol_max),
            exit_mode=exit_mode,
            **{
                "breakout_lookback": int(values["breakout_lookback"]),
                "atr_lookback": int(values["atr_lookback"]),
                "trend_ema_bars": int(values["trend_ema_bars"]),
                "trend_slope_bars": int(values["trend_slope_bars"]),
                "vol_rank_window": int(values["vol_rank_window"]),
                "atr_mult_sl": float(values["atr_mult_sl"]),
                "atr_mult_trail": float(values["atr_mult_trail"]),
                "max_hold_bars": int(values["max_hold_bars"]),
                "cost_hurdle_mult": float(values["cost_hurdle_mult"]),
                "regime_confirm_bars": int(values["regime_confirm_bars"]),
                "session_filter": str(values["session_filter"]),
            },
        )
        key = candidate.fingerprint()
        if key in seen:
            continue
        seen.add(key)
        yield candidate


def grid_size(exit_mode: str, grid: dict[str, list[Any]] | None = None) -> int:
    return sum(1 for _ in iter_param_sets(exit_mode, grid))


def max_warmup_bars(grid: dict[str, list[Any]] | None = None) -> int:
    """Longest lookback in the grid — the unusable warm-up prefix."""
    source = dict(PARAM_GRID_15M if grid is None else grid)
    return max(
        max(source["breakout_lookback"]),
        max(source["atr_lookback"]),
        max(source["trend_ema_bars"]) + max(source["trend_slope_bars"]),
        max(source["vol_rank_window"]),
    )


__all__ = [
    "ARCHITECTURES",
    "ARCHITECTURE_ARM",
    "EXIT_PARTIAL_TP",
    "EXIT_TRAIL",
    "PARAM_GRID_15M",
    "SESSION_ACTIVE",
    "SESSION_ALL",
    "SESSION_HOURS",
    "ParamSet15m",
    "grid_size",
    "iter_param_sets",
    "max_warmup_bars",
]
