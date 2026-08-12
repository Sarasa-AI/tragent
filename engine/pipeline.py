"""End-to-end backtest pipeline: validate → signals → execute."""

from __future__ import annotations

import pandas as pd

from data.quality_checks import run_all_checks
from data.schema import STANDARD_COLUMNS
from engine.backtest.engine import run_backtest
from engine.backtest.types import BacktestResult
from engine.config import BacktestConfig, StrategyConfig
from engine.strategy import generate_strategy_signals


def validate_ohlcv(df: pd.DataFrame) -> None:
    """Validate OHLCV using Phase 1 schema and quality checks.

    Hard-fails on missing/empty data, mixed timeframes, or price sanity failures.
    Gaps, duplicates, and volume anomalies are non-blocking (same as the anchor
    data pipeline).
    """
    if df is None or len(df) == 0:
        raise ValueError("DataFrame is empty")

    missing = [c for c in STANDARD_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")

    timeframes = df["timeframe"].unique()
    if len(timeframes) != 1:
        raise ValueError(
            f"DataFrame must have a single timeframe, got {list(timeframes)!r}"
        )
    timeframe = str(timeframes[0])

    report = run_all_checks(df, timeframe)
    if report.has_price_sanity_failures:
        first = report.price_sanity_failures[0]
        raise ValueError(
            f"Price sanity check failed at {first.timestamp}: {first.reason}"
        )


def run_pipeline(
    df: pd.DataFrame,
    strategy_config: StrategyConfig,
    backtest_config: BacktestConfig,
) -> BacktestResult:
    """Validate data, generate strategy signals, and run a backtest."""
    validate_ohlcv(df)
    signals = generate_strategy_signals(df, strategy_config)
    return run_backtest(df, signals, backtest_config)
