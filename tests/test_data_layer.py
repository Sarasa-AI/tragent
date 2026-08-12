"""Tests for Phase 1 data layer."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from data.fetchers.binance_vision_fetcher import BinanceVisionFetcher
from data.quality_checks import run_all_checks
from data.schema import STANDARD_COLUMNS, TIMESTAMP_SEMANTICS, normalize_ohlcv
from data.storage.parquet_store import ParquetStore


def _make_candle(
    ts: str,
    o: float = 100.0,
    h: float = 110.0,
    l: float = 90.0,
    c: float = 105.0,
    v: float = 1000.0,
) -> dict:
    return {
        "timestamp": pd.Timestamp(ts, tz="UTC"),
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
        "symbol": "BTC/USDT",
        "market_type": "crypto",
        "timeframe": "4h",
    }


class TestQualityChecksSynthetic:
    def test_detects_gap_and_duplicate(self):
        base = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        rows = []
        for i in range(3):
            rows.append(_make_candle(str(base + pd.Timedelta(hours=4 * i))))
        # Gap: skip one 4h candle (8h jump from 12:00 to 20:00)
        gap_ts = base + pd.Timedelta(hours=16)
        rows.append(_make_candle(str(gap_ts)))
        # Duplicate timestamp
        rows.append(_make_candle(str(gap_ts)))
        df = pd.DataFrame(rows)

        report = run_all_checks(df, "4h")

        assert len(report.gaps) >= 1
        assert len(report.duplicates) >= 1
        assert report.gaps[0].gap_hours == pytest.approx(8.0, abs=0.1)

    def test_detects_volume_anomaly(self):
        rows = []
        base = pd.Timestamp("2024-06-01 00:00:00", tz="UTC")
        for i in range(25):
            vol = 100.0 if i < 24 else 50000.0
            rows.append(_make_candle(str(base + pd.Timedelta(hours=4 * i)), v=vol))
        df = pd.DataFrame(rows)

        report = run_all_checks(df, "4h")
        assert len(report.volume_anomalies) >= 1

    def test_detects_price_sanity_failure(self):
        rows = [
            _make_candle("2024-01-01 04:00:00", h=80.0, l=90.0),  # high < low
        ]
        df = pd.DataFrame(rows)
        report = run_all_checks(df, "4h")
        assert len(report.price_sanity_failures) >= 1


class TestParquetRoundtrip:
    def test_save_load_identity(self, tmp_path: Path):
        rows = [_make_candle(f"2024-01-0{i + 1} 04:00:00") for i in range(3)]
        df = pd.DataFrame(rows)

        store = ParquetStore(tmp_path)
        store.save(df, "BTC/USDT", "4h")
        loaded = store.load("BTC/USDT", "4h")

        pd.testing.assert_frame_equal(
            df.reset_index(drop=True),
            loaded.reset_index(drop=True),
            check_dtype=False,
        )


class TestSchema:
    def test_timestamp_semantics_is_close(self):
        assert TIMESTAMP_SEMANTICS == "close"

    def test_normalize_dedupes(self):
        raw = pd.DataFrame(
            {
                "timestamp": [
                    pd.Timestamp("2024-01-01 04:00:00", tz="UTC"),
                    pd.Timestamp("2024-01-01 04:00:00", tz="UTC"),
                    pd.Timestamp("2024-01-01 08:00:00", tz="UTC"),
                ],
                "open": [1.0, 2.0, 3.0],
                "high": [2.0, 3.0, 4.0],
                "low": [0.5, 1.5, 2.5],
                "close": [1.5, 2.5, 3.5],
                "volume": [100.0, 200.0, 300.0],
            }
        )
        result = normalize_ohlcv(raw, "BTC/USDT", "crypto", "4h")
        assert len(result) == 2
        assert result.iloc[0]["close"] == 2.5  # kept last duplicate


@pytest.mark.integration
class TestBinanceFetchSchema:
    def test_fetch_recent_btc_4h_schema(self):
        end = date.today()
        start = end - timedelta(days=3)
        fetcher = BinanceVisionFetcher()
        df = fetcher.fetch("BTC/USDT", "4h", start, end)

        assert not df.empty
        assert list(df.columns) == STANDARD_COLUMNS
        assert df["timestamp"].dt.tz is not None
        assert str(df["timestamp"].dt.tz) in ("UTC", "datetime.timezone.utc")
        assert df["symbol"].iloc[0] == "BTC/USDT"
        assert df["market_type"].iloc[0] == "crypto"
        assert df["timeframe"].iloc[0] == "4h"

        # Close-time semantics: 4h candle close should be on 4h boundary
        for ts in df["timestamp"]:
            assert ts.minute == 59 or ts.hour % 4 == 3 or ts.hour % 4 == 0

        report = run_all_checks(df, "4h")
        assert not report.has_price_sanity_failures
