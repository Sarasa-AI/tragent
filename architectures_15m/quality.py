"""Data quality checks for 15m OHLCV frames.

Why this is not ``data.quality_checks``
---------------------------------------
The 4h checker is correct but iterates: ``detect_gaps`` walks timestamps in a
Python loop, ``detect_volume_anomalies`` indexes with ``.iloc`` per bar, and
``check_price_sanity`` uses ``iterrows()``. At ~18k bars that is a second or two.
A 15m frame over the same span holds ~290k bars and this pilot uses ~140k, where
``iterrows()`` alone costs minutes per symbol per call — and it would allocate one
dataclass per failing bar, which on a genuinely broken frame means hundreds of
thousands of objects.

So the checks here are vectorized and record-capped: counts are always exact,
but only the worst :data:`MAX_RECORDS` individual offenders are retained for the
report. The *semantics* of every check match the 4h version, and the hard-fail
conditions are the same two the 4h batch script uses (price-sanity failures, and
any gap beyond :data:`MAX_ACCEPTABLE_GAP_HOURS`).

One additional hard-fail condition is defined here, with no 4h counterpart:
:data:`MAX_MISSING_BAR_FRAC`. At 4h a 48-hour maintenance gap is 12 missing bars;
at 15m the same wall-clock gap is 192. Keeping only the wall-clock ceiling would
therefore be *more* permissive in bar terms on the timeframe that can least
afford it, so total coverage is checked as well. The value is set a priori at 2%
and is not to be relaxed against observed data — if a symbol fails it, the symbol
fails.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from architectures_15m import BARS_PER_DAY

#: Nominal bar spacing.
BAR_MINUTES = 15
BAR_NS = BAR_MINUTES * 60 * 1_000_000_000

#: Per-check cap on retained individual records. Counts remain exact.
MAX_RECORDS = 50

#: Hard fail: any single gap longer than this. Same value the 4h batch script
#: uses, for the same reason — historical exchange maintenance windows are a
#: wall-clock phenomenon, not a bar-count one.
MAX_ACCEPTABLE_GAP_HOURS = 48.0

#: Hard fail: fraction of expected bars that may be missing across the whole
#: span. 15m-specific; see the module docstring.
MAX_MISSING_BAR_FRAC = 0.02

#: Volume-anomaly parameters, matching the 4h defaults. Flag-only — a volume
#: spike is a fact about the market, not a defect in the data.
VOLUME_WINDOW = 20
VOLUME_MULTIPLIER = 10.0


@dataclass(frozen=True)
class GapRecord15m:
    prev_timestamp: pd.Timestamp
    next_timestamp: pd.Timestamp
    gap_hours: float
    missing_bars: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "prev_timestamp": str(self.prev_timestamp),
            "next_timestamp": str(self.next_timestamp),
            "gap_hours": self.gap_hours,
            "missing_bars": self.missing_bars,
        }


@dataclass(frozen=True)
class PriceSanityRecord15m:
    index: int
    timestamp: pd.Timestamp
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": str(self.timestamp),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class QualityReport15m:
    """Outcome of all checks over one frame."""

    n_bars: int
    first_timestamp: pd.Timestamp | None
    last_timestamp: pd.Timestamp | None
    expected_bars: int
    missing_bars: int
    missing_frac: float
    n_gaps: int
    max_gap_hours: float
    gaps: list[GapRecord15m]
    n_duplicate_timestamps: int
    duplicate_examples: list[str]
    n_misaligned_steps: int
    n_volume_anomalies: int
    n_price_sanity_failures: int
    price_sanity_failures: list[PriceSanityRecord15m]
    n_nonfinite_bars: int
    hard_fail_reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.hard_fail_reasons

    def details(self) -> str:
        """One-line human summary, in the shape the 4h batch log uses."""
        parts: list[str] = []
        if self.n_gaps:
            parts.append(
                f"gaps={self.n_gaps} (max {self.max_gap_hours:.1f}h, "
                f"{self.missing_bars} bars missing = {self.missing_frac * 100:.3f}%)"
            )
        if self.n_duplicate_timestamps:
            parts.append(f"duplicates={self.n_duplicate_timestamps}")
        if self.n_misaligned_steps:
            parts.append(f"misaligned_steps={self.n_misaligned_steps}")
        if self.n_volume_anomalies:
            parts.append(f"volume_anomalies={self.n_volume_anomalies}")
        if self.n_price_sanity_failures:
            parts.append(f"price_sanity_failures={self.n_price_sanity_failures}")
        if self.n_nonfinite_bars:
            parts.append(f"nonfinite_bars={self.n_nonfinite_bars}")
        return "; ".join(parts) if parts else "clean"

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_bars": self.n_bars,
            "first_timestamp": str(self.first_timestamp) if self.first_timestamp else None,
            "last_timestamp": str(self.last_timestamp) if self.last_timestamp else None,
            "expected_bars": self.expected_bars,
            "missing_bars": self.missing_bars,
            "missing_frac": self.missing_frac,
            "n_gaps": self.n_gaps,
            "max_gap_hours": self.max_gap_hours,
            "gaps": [gap.as_dict() for gap in self.gaps],
            "n_duplicate_timestamps": self.n_duplicate_timestamps,
            "duplicate_examples": list(self.duplicate_examples),
            "n_misaligned_steps": self.n_misaligned_steps,
            "n_volume_anomalies": self.n_volume_anomalies,
            "n_price_sanity_failures": self.n_price_sanity_failures,
            "price_sanity_failures": [
                record.as_dict() for record in self.price_sanity_failures
            ],
            "n_nonfinite_bars": self.n_nonfinite_bars,
            "hard_fail_reasons": list(self.hard_fail_reasons),
            "passed": self.passed,
            "thresholds": {
                "max_acceptable_gap_hours": MAX_ACCEPTABLE_GAP_HOURS,
                "max_missing_bar_frac": MAX_MISSING_BAR_FRAC,
                "volume_window": VOLUME_WINDOW,
                "volume_multiplier": VOLUME_MULTIPLIER,
            },
        }


_EMPTY_REPORT_FIELDS: dict[str, Any] = {
    "expected_bars": 0,
    "missing_bars": 0,
    "missing_frac": 0.0,
    "n_gaps": 0,
    "max_gap_hours": 0.0,
    "gaps": [],
    "n_duplicate_timestamps": 0,
    "duplicate_examples": [],
    "n_misaligned_steps": 0,
    "n_volume_anomalies": 0,
    "n_price_sanity_failures": 0,
    "price_sanity_failures": [],
    "n_nonfinite_bars": 0,
}


def _price_sanity_reason(
    row_open: float, row_high: float, row_low: float, row_close: float, volume: float
) -> str:
    reasons: list[str] = []
    if row_high < row_low:
        reasons.append(f"high ({row_high}) < low ({row_low})")
    if not (row_low <= row_close <= row_high):
        reasons.append(f"close ({row_close}) not in [low={row_low}, high={row_high}]")
    if not (row_low <= row_open <= row_high):
        reasons.append(f"open ({row_open}) not in [low={row_low}, high={row_high}]")
    if row_open <= 0 or row_close <= 0:
        reasons.append("non-positive open or close")
    if volume < 0:
        reasons.append(f"negative volume ({volume})")
    return "; ".join(reasons) if reasons else "unspecified"


def _stamp(value: int | np.integer) -> pd.Timestamp:
    """Rebuild a UTC timestamp from integer nanoseconds since the epoch."""
    return pd.Timestamp(int(value), unit="ns", tz="UTC")


def run_all_checks_15m(df: pd.DataFrame) -> QualityReport15m:
    """Run every check over a 15m frame and return one report.

    ``df`` must carry ``timestamp`` (UTC close time), ``open``, ``high``, ``low``,
    ``close`` and ``volume``. Timestamps are expected to be sorted; the check
    sorts a copy of the timestamp column rather than assuming it, so an unsorted
    frame is measured correctly instead of silently producing negative gaps.
    """
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"missing required columns: {sorted(missing_cols)}")

    n = len(df)
    if n == 0:
        return QualityReport15m(
            n_bars=0,
            first_timestamp=None,
            last_timestamp=None,
            hard_fail_reasons=["frame is empty"],
            **_EMPTY_REPORT_FIELDS,
        )

    # Everything below works in integer UTC nanoseconds. Two traps are being
    # avoided at once, and both are silent:
    #
    #   * Converting a tz-aware column to numpy `datetime64` drops the timezone
    #     and warns once per call — pure log noise at 140k bars.
    #   * `.astype("int64")` returns the column's *own* unit, not nanoseconds.
    #     pandas 3 infers `datetime64[us, UTC]` for stamps that carry only
    #     millisecond precision (which every Binance close time does), so the
    #     unit cast has to be explicit or every step reads as misaligned against
    #     `BAR_NS`.
    #
    # Timestamps for the report are rebuilt from the integers rather than kept in
    # a parallel datetime array, so there is only one representation to keep sorted.
    ns_all = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    ns_all = ns_all.astype("int64").to_numpy()
    order = np.argsort(ns_all, kind="mergesort")
    ns = ns_all[order]

    # --- timestamp structure -------------------------------------------------
    steps = np.diff(ns)
    n_duplicate_timestamps = int((steps == 0).sum())
    duplicate_examples = [
        str(_stamp(value)) for value in ns[1:][steps == 0][:MAX_RECORDS]
    ]

    # A step that is not a whole multiple of the bar interval means the frame
    # mixes timeframes or carries a shifted timestamp convention. Reported
    # separately from gaps, because it is a different kind of defect.
    positive = steps > 0
    n_misaligned_steps = int((positive & (steps % BAR_NS != 0)).sum())

    gap_positions = np.flatnonzero(positive & (steps > BAR_NS))
    gap_steps = steps[gap_positions]
    # Integer division floors, which under-counts a misaligned gap by less than
    # one bar — acceptable, since misalignment is reported on its own.
    gap_missing = (gap_steps // BAR_NS) - 1
    missing_bars = int(gap_missing.sum())
    gap_hours = gap_steps / 3.6e12

    n_gaps = int(gap_positions.size)
    max_gap_hours = float(gap_hours.max()) if n_gaps else 0.0

    worst = np.argsort(-gap_hours, kind="mergesort")[:MAX_RECORDS] if n_gaps else []
    gaps = [
        GapRecord15m(
            prev_timestamp=_stamp(ns[gap_positions[k]]),
            next_timestamp=_stamp(ns[gap_positions[k] + 1]),
            gap_hours=float(gap_hours[k]),
            missing_bars=int(gap_missing[k]),
        )
        for k in worst
    ]

    span_ns = int(ns[-1] - ns[0])
    expected_bars = int(span_ns // BAR_NS) + 1
    missing_frac = missing_bars / expected_bars if expected_bars > 0 else 0.0

    # --- price sanity --------------------------------------------------------
    open_ = df["open"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    volume = df["volume"].to_numpy(dtype=np.float64)

    finite = (
        np.isfinite(open_)
        & np.isfinite(high)
        & np.isfinite(low)
        & np.isfinite(close)
        & np.isfinite(volume)
    )
    n_nonfinite_bars = int((~finite).sum())

    # NaN comparisons are all False, so a non-finite bar would slip past the
    # range tests below; it is folded into the failure mask explicitly.
    bad = (
        ~finite
        | (high < low)
        | (close < low)
        | (close > high)
        | (open_ < low)
        | (open_ > high)
        | (open_ <= 0.0)
        | (close <= 0.0)
        | (volume < 0.0)
    )
    bad_idx = np.flatnonzero(bad)
    n_price_sanity_failures = int(bad_idx.size)
    price_sanity_failures = [
        PriceSanityRecord15m(
            index=int(i),
            timestamp=_stamp(ns_all[i]),
            reason=_price_sanity_reason(
                float(open_[i]), float(high[i]), float(low[i]), float(close[i]),
                float(volume[i]),
            ),
        )
        for i in bad_idx[:MAX_RECORDS]
    ]

    # --- volume anomalies (flag only) ---------------------------------------
    n_volume_anomalies = 0
    if n >= VOLUME_WINDOW:
        rolling_median = (
            df["volume"]
            .rolling(window=VOLUME_WINDOW, min_periods=VOLUME_WINDOW)
            .median()
            .to_numpy(dtype=np.float64)
        )
        threshold = rolling_median * VOLUME_MULTIPLIER
        with np.errstate(invalid="ignore"):
            n_volume_anomalies = int(
                (np.isfinite(threshold) & (volume > threshold)).sum()
            )

    # --- hard fails ----------------------------------------------------------
    reasons: list[str] = []
    if n_price_sanity_failures:
        reasons.append(f"{n_price_sanity_failures} bars failed OHLC sanity")
    if max_gap_hours > MAX_ACCEPTABLE_GAP_HOURS:
        reasons.append(
            f"largest gap {max_gap_hours:.1f}h exceeds {MAX_ACCEPTABLE_GAP_HOURS}h"
        )
    if missing_frac > MAX_MISSING_BAR_FRAC:
        reasons.append(
            f"{missing_bars} missing bars = {missing_frac * 100:.3f}% of the "
            f"{expected_bars}-bar span, above {MAX_MISSING_BAR_FRAC * 100:.1f}%"
        )
    if n_duplicate_timestamps:
        reasons.append(f"{n_duplicate_timestamps} duplicate timestamps")
    if n_misaligned_steps:
        reasons.append(
            f"{n_misaligned_steps} steps are not whole multiples of {BAR_MINUTES}m "
            f"— frame may not be a pure 15m series"
        )

    return QualityReport15m(
        n_bars=n,
        first_timestamp=_stamp(ns[0]),
        last_timestamp=_stamp(ns[-1]),
        expected_bars=expected_bars,
        missing_bars=missing_bars,
        missing_frac=missing_frac,
        n_gaps=n_gaps,
        max_gap_hours=max_gap_hours,
        gaps=gaps,
        n_duplicate_timestamps=n_duplicate_timestamps,
        duplicate_examples=duplicate_examples,
        n_misaligned_steps=n_misaligned_steps,
        n_volume_anomalies=n_volume_anomalies,
        n_price_sanity_failures=n_price_sanity_failures,
        price_sanity_failures=price_sanity_failures,
        n_nonfinite_bars=n_nonfinite_bars,
        hard_fail_reasons=reasons,
    )


def describe_span(report: QualityReport15m) -> str:
    """Short bars/date-range line for logs."""
    if report.n_bars == 0:
        return "0 bars"
    days = report.n_bars / BARS_PER_DAY
    return (
        f"{report.n_bars} bars (~{days:.0f}d) "
        f"[{report.first_timestamp} .. {report.last_timestamp}]"
    )


__all__ = [
    "BAR_MINUTES",
    "MAX_ACCEPTABLE_GAP_HOURS",
    "MAX_MISSING_BAR_FRAC",
    "MAX_RECORDS",
    "GapRecord15m",
    "PriceSanityRecord15m",
    "QualityReport15m",
    "describe_span",
    "run_all_checks_15m",
]
