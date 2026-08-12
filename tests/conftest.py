"""Shared test fixtures for engine tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def make_ohlcv(
    n: int = 100,
    *,
    seed: int = 42,
    start_price: float = 100.0,
    symbol: str = "BTC/USDT",
    timeframe: str = "4h",
    constant: bool = False,
    monotonic_up: bool = False,
) -> pd.DataFrame:
    """Generate synthetic OHLCV DataFrame matching Phase 1 schema."""
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")

    if constant:
        closes = np.full(n, start_price)
    elif monotonic_up:
        closes = start_price + np.arange(n, dtype=float)
    else:
        returns = rng.normal(0, 0.02, n)
        closes = start_price * np.cumprod(1 + returns)

    timestamps = [base + pd.Timedelta(hours=4 * i) for i in range(n)]
    noise = rng.uniform(0.5, 2.0, n) if not constant and not monotonic_up else np.zeros(n)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": closes - noise * 0.3,
            "high": closes + noise,
            "low": closes - noise,
            "close": closes,
            "volume": rng.uniform(1000, 5000, n) if not constant else np.full(n, 1000.0),
            "symbol": symbol,
            "market_type": "crypto",
            "timeframe": timeframe,
        }
    )
    return df


def load_fixture(name: str) -> pd.DataFrame:
    path = FIXTURES_DIR / name
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


@pytest.fixture
def ohlcv_100() -> pd.DataFrame:
    return make_ohlcv(100)


@pytest.fixture
def ohlcv_reference() -> pd.DataFrame:
    return load_fixture("ohlcv_reference.csv")


def talib_available() -> bool:
    try:
        import talib  # noqa: F401

        return True
    except ImportError:
        return False


def assert_no_lookahead_series(
    compute_fn,
    df: pd.DataFrame,
    params,
    truncate_n: int = 20,
) -> None:
    """Verify truncating future bars does not change earlier indicator values."""
    full = compute_fn(df, params)
    truncated = compute_fn(df.iloc[:-truncate_n].reset_index(drop=True), params)
    if isinstance(full, pd.DataFrame):
        pd.testing.assert_frame_equal(
            full.iloc[:-truncate_n].reset_index(drop=True),
            truncated.reset_index(drop=True),
            check_names=False,
            rtol=1e-10,
            atol=1e-10,
        )
    else:
        pd.testing.assert_series_equal(
            full.iloc[:-truncate_n].reset_index(drop=True),
            truncated.reset_index(drop=True),
            check_names=False,
            rtol=1e-10,
            atol=1e-10,
        )
