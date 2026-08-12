"""Data quality checks for OHLCV time series."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from data.schema import timeframe_to_timedelta


@dataclass
class GapRecord:
    prev_timestamp: pd.Timestamp
    next_timestamp: pd.Timestamp
    gap_hours: float


@dataclass
class DuplicateRecord:
    timestamp: pd.Timestamp
    count: int


@dataclass
class VolumeAnomalyRecord:
    timestamp: pd.Timestamp
    volume: float
    threshold: float


@dataclass
class PriceSanityRecord:
    timestamp: pd.Timestamp
    reason: str


@dataclass
class QualityReport:
    gaps: list[GapRecord] = field(default_factory=list)
    duplicates: list[DuplicateRecord] = field(default_factory=list)
    volume_anomalies: list[VolumeAnomalyRecord] = field(default_factory=list)
    price_sanity_failures: list[PriceSanityRecord] = field(default_factory=list)

    @property
    def has_price_sanity_failures(self) -> bool:
        return len(self.price_sanity_failures) > 0

    def summary(self) -> str:
        lines = [
            "=== Quality Report ===",
            f"Gaps:              {len(self.gaps)}",
            f"Duplicates:        {len(self.duplicates)}",
            f"Volume anomalies:  {len(self.volume_anomalies)} (flagged for manual review)",
            f"Price sanity fail: {len(self.price_sanity_failures)}",
        ]
        if self.gaps:
            lines.append(f"  First gap: {self.gaps[0].prev_timestamp} -> "
                         f"{self.gaps[0].next_timestamp} ({self.gaps[0].gap_hours:.1f}h)")
        if self.duplicates:
            lines.append(f"  First duplicate: {self.duplicates[0].timestamp} "
                         f"(count={self.duplicates[0].count})")
        if self.volume_anomalies:
            lines.append(f"  First anomaly: {self.volume_anomalies[0].timestamp} "
                         f"vol={self.volume_anomalies[0].volume:.2f}")
        if self.price_sanity_failures:
            lines.append(f"  First sanity fail: {self.price_sanity_failures[0].timestamp} "
                         f"— {self.price_sanity_failures[0].reason}")
        return "\n".join(lines)


def detect_gaps(df: pd.DataFrame, timeframe: str) -> list[GapRecord]:
    """Detect missing candles where time diff exceeds expected interval."""
    if len(df) < 2:
        return []

    expected = timeframe_to_timedelta(timeframe)
    gaps: list[GapRecord] = []
    timestamps = df["timestamp"].sort_values()

    for i in range(1, len(timestamps)):
        diff = timestamps.iloc[i] - timestamps.iloc[i - 1]
        if diff > expected:
            gaps.append(
                GapRecord(
                    prev_timestamp=timestamps.iloc[i - 1],
                    next_timestamp=timestamps.iloc[i],
                    gap_hours=diff.total_seconds() / 3600,
                )
            )
    return gaps


def detect_duplicates(df: pd.DataFrame) -> list[DuplicateRecord]:
    """Detect duplicate timestamps."""
    counts = df["timestamp"].value_counts()
    duplicates = counts[counts > 1]
    return [
        DuplicateRecord(timestamp=ts, count=int(cnt))
        for ts, cnt in duplicates.items()
    ]


def detect_volume_anomalies(
    df: pd.DataFrame,
    window: int = 20,
    multiplier: float = 10.0,
) -> list[VolumeAnomalyRecord]:
    """
    Flag volume spikes above rolling_median * multiplier.

    Flags only — does not remove data.
    """
    if len(df) < window:
        return []

    rolling_median = df["volume"].rolling(window=window, min_periods=window).median()
    threshold = rolling_median * multiplier

    anomalies: list[VolumeAnomalyRecord] = []
    for idx in range(window - 1, len(df)):
        vol = df["volume"].iloc[idx]
        thresh = threshold.iloc[idx]
        if pd.notna(thresh) and vol > thresh:
            anomalies.append(
                VolumeAnomalyRecord(
                    timestamp=df["timestamp"].iloc[idx],
                    volume=float(vol),
                    threshold=float(thresh),
                )
            )
    return anomalies


def check_price_sanity(df: pd.DataFrame) -> list[PriceSanityRecord]:
    """Check OHLC price constraints."""
    failures: list[PriceSanityRecord] = []

    for _, row in df.iterrows():
        ts = row["timestamp"]
        reasons: list[str] = []

        if row["high"] < row["low"]:
            reasons.append(f"high ({row['high']}) < low ({row['low']})")
        if not (row["low"] <= row["close"] <= row["high"]):
            reasons.append(
                f"close ({row['close']}) not in [low={row['low']}, high={row['high']}]"
            )
        if not (row["low"] <= row["open"] <= row["high"]):
            reasons.append(
                f"open ({row['open']}) not in [low={row['low']}, high={row['high']}]"
            )
        if row["open"] <= 0 or row["close"] <= 0:
            reasons.append("non-positive open or close")
        if row["volume"] < 0:
            reasons.append(f"negative volume ({row['volume']})")

        if reasons:
            failures.append(PriceSanityRecord(timestamp=ts, reason="; ".join(reasons)))

    return failures


def run_all_checks(df: pd.DataFrame, timeframe: str) -> QualityReport:
    """Run all quality checks and return a combined report."""
    return QualityReport(
        gaps=detect_gaps(df, timeframe),
        duplicates=detect_duplicates(df),
        volume_anomalies=detect_volume_anomalies(df),
        price_sanity_failures=check_price_sanity(df),
    )
