"""Integration tests for the Phase 5 end-to-end pipeline and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from engine.backtest.types import BacktestResult
from engine.config import BacktestConfig, StrategyConfig
from engine.pipeline import run_pipeline, validate_ohlcv
from engine.reporting import export_summary_json, generate_markdown_report
from tests.conftest import make_ohlcv

EXPECTED_METRICS = {
    "total_return",
    "sharpe_ratio",
    "max_drawdown",
    "win_rate",
    "profit_factor",
    "n_trades",
}


class TestValidateOhlcv:
    def test_empty_raises(self) -> None:
        df = make_ohlcv(0)
        with pytest.raises(ValueError, match="empty"):
            validate_ohlcv(df)

    def test_missing_columns_raises(self) -> None:
        df = make_ohlcv(50).drop(columns=["volume"])
        with pytest.raises(ValueError, match="missing required columns"):
            validate_ohlcv(df)

    def test_mixed_timeframe_raises(self) -> None:
        df = make_ohlcv(50)
        df.loc[0, "timeframe"] = "1h"
        with pytest.raises(ValueError, match="single timeframe"):
            validate_ohlcv(df)

    def test_price_sanity_failure_raises(self) -> None:
        df = make_ohlcv(50)
        df.loc[10, "high"] = 1.0
        df.loc[10, "low"] = 10.0
        with pytest.raises(ValueError, match="Price sanity"):
            validate_ohlcv(df)


class TestRunPipeline:
    def test_end_to_end_returns_backtest_result(self) -> None:
        df = make_ohlcv(400, seed=7)
        result = run_pipeline(df, StrategyConfig(), BacktestConfig())
        assert isinstance(result, BacktestResult)
        assert set(result.metrics.keys()) == EXPECTED_METRICS
        assert len(result.equity_curve) == len(df)
        assert isinstance(result.trades, list)

    def test_rejects_invalid_data(self) -> None:
        df = make_ohlcv(100)
        df.loc[5, "close"] = -1.0
        with pytest.raises(ValueError, match="Price sanity"):
            run_pipeline(df, StrategyConfig(), BacktestConfig())


class TestReporting:
    def test_markdown_contains_metrics_and_sections(self) -> None:
        df = make_ohlcv(400, seed=11)
        result = run_pipeline(df, StrategyConfig(), BacktestConfig())
        report = generate_markdown_report(result)
        assert "# Backtest Performance Report" in report
        assert "## Metrics" in report
        assert "## Top Trades" in report
        assert "## Worst Trades" in report
        assert "## Drawdowns" in report
        for key in EXPECTED_METRICS:
            assert key in report

    def test_export_summary_json_roundtrip(self, tmp_path: Path) -> None:
        df = make_ohlcv(400, seed=13)
        result = run_pipeline(df, StrategyConfig(), BacktestConfig())
        path = tmp_path / "summary.json"
        export_summary_json(result, str(path))
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert set(payload["metrics"].keys()) == EXPECTED_METRICS
        assert payload["n_trades"] == len(result.trades)
        assert "equity_start" in payload
        assert "equity_end" in payload
        assert isinstance(payload["trades"], list)
        if payload["trades"]:
            trade = payload["trades"][0]
            assert "entry_time" in trade
            assert "net_pnl" in trade
            assert "direction" in trade

    def test_export_empty_equity(self, tmp_path: Path) -> None:
        result = BacktestResult(trades=[], equity_curve=pd.Series(dtype=float), metrics={})
        path = tmp_path / "empty.json"
        export_summary_json(result, str(path))
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["equity_start"] is None
        assert payload["n_trades"] == 0

    def test_json_safe_inf_nan_and_empty_markdown(self, tmp_path: Path) -> None:
        result = BacktestResult(
            trades=[],
            equity_curve=pd.Series(dtype=float),
            metrics={
                "total_return": float("nan"),
                "profit_factor": float("inf"),
                "max_drawdown": float("-inf"),
                "sharpe_ratio": 0.0,
                "win_rate": 0.0,
                "n_trades": 0.0,
            },
        )
        path = tmp_path / "special.json"
        export_summary_json(result, str(path))
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["metrics"]["total_return"] is None
        assert payload["metrics"]["profit_factor"] == "inf"
        assert payload["metrics"]["max_drawdown"] == "-inf"

        report = generate_markdown_report(result)
        assert "_No trades._" in report
        assert "No drawdown episodes" in report

    def test_drawdown_episodes_in_markdown(self) -> None:
        idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
        equity = pd.Series([100.0, 110.0, 90.0, 95.0, 120.0], index=idx)
        result = BacktestResult(
            trades=[],
            equity_curve=equity,
            metrics={"max_drawdown": -0.181818},
        )
        report = generate_markdown_report(result)
        assert "Drawdowns" in report
        assert "depth=" in report
