"""Tests for Phase 5 grid search optimizer."""

from __future__ import annotations

import pytest

from engine.config import BacktestConfig, MACrossParams, StrategyConfig
from engine.optimizer import grid_search
from tests.conftest import make_ohlcv


def _metric_values(
    ranked: list[tuple[StrategyConfig, object]], metric: str
) -> list[float]:
    return [float(result.metrics[metric]) for _, result in ranked]  # type: ignore[attr-defined]


class TestGridSearch:
    def test_grid_size_and_sorted_sequential(self) -> None:
        df = make_ohlcv(350, seed=21)
        param_grid = {
            "regime.trend_threshold": [20.0, 30.0],
            "ma_cross.fast_period": [5, 8],
        }
        ranked = grid_search(
            df,
            param_grid,
            BacktestConfig(),
            metric="sharpe_ratio",
            n_jobs=1,
        )
        assert len(ranked) == 4
        values = _metric_values(ranked, "sharpe_ratio")
        assert values == sorted(values, reverse=True)
        for cfg, result in ranked:
            assert isinstance(cfg, StrategyConfig)
            assert "sharpe_ratio" in result.metrics  # type: ignore[attr-defined]

    def test_parallel_matches_sequential_ranking(self) -> None:
        df = make_ohlcv(350, seed=21)
        param_grid = {
            "regime.trend_threshold": [20.0, 30.0],
            "ma_cross.fast_period": [5, 8],
        }
        bt = BacktestConfig()
        seq = grid_search(df, param_grid, bt, metric="total_return", n_jobs=1)
        par = grid_search(df, param_grid, bt, metric="total_return", n_jobs=2)

        assert len(seq) == len(par) == 4
        seq_metrics = _metric_values(seq, "total_return")
        par_metrics = _metric_values(par, "total_return")
        assert seq_metrics == par_metrics

        for (cfg_a, _), (cfg_b, _) in zip(seq, par, strict=True):
            assert cfg_a.regime.trend_threshold == cfg_b.regime.trend_threshold
            assert cfg_a.ma_cross.fast_period == cfg_b.ma_cross.fast_period

    def test_invalid_metric_raises(self) -> None:
        df = make_ohlcv(100, seed=3)
        with pytest.raises(ValueError, match="metric must be one of"):
            grid_search(
                df,
                {"ma_cross.fast_period": [5]},
                BacktestConfig(),
                metric="not_a_metric",
                n_jobs=1,
            )

    def test_invalid_param_combo_raises(self) -> None:
        df = make_ohlcv(100, seed=3)
        with pytest.raises(ValueError, match="fast_period"):
            grid_search(
                df,
                {
                    "ma_cross.fast_period": [30],
                    "ma_cross.slow_period": [10],
                },
                BacktestConfig(),
                n_jobs=1,
            )

    def test_empty_param_grid_raises(self) -> None:
        df = make_ohlcv(50)
        with pytest.raises(ValueError, match="param_grid must not be empty"):
            grid_search(df, {}, BacktestConfig(), n_jobs=1)

    def test_unknown_section_raises(self) -> None:
        df = make_ohlcv(50)
        with pytest.raises(ValueError, match="Unknown StrategyConfig section"):
            grid_search(
                df,
                {"not_a_section.foo": [1]},
                BacktestConfig(),
                n_jobs=1,
            )

    def test_builds_nested_params(self) -> None:
        df = make_ohlcv(300, seed=9)
        ranked = grid_search(
            df,
            {
                "ma_cross.fast_period": [5],
                "ma_cross.slow_period": [15],
                "regime.trend_threshold": [22.0],
            },
            BacktestConfig(),
            metric="n_trades",
            n_jobs=1,
        )
        assert len(ranked) == 1
        cfg, _ = ranked[0]
        assert cfg.ma_cross == MACrossParams(fast_period=5, slow_period=15)
        assert cfg.regime.trend_threshold == 22.0

    def test_invalid_key_shapes_and_n_jobs(self) -> None:
        df = make_ohlcv(50)
        with pytest.raises(ValueError, match="dotted"):
            grid_search(df, {"fast_period": [5]}, BacktestConfig(), n_jobs=1)
        with pytest.raises(ValueError, match="exactly one dot"):
            grid_search(
                df,
                {"ma_cross.fast.period": [5]},
                BacktestConfig(),
                n_jobs=1,
            )
        with pytest.raises(ValueError, match="at least one value"):
            grid_search(df, {"ma_cross.fast_period": []}, BacktestConfig(), n_jobs=1)
        with pytest.raises(ValueError, match="must be iterable"):
            grid_search(
                df,
                {"ma_cross.fast_period": 5},  # type: ignore[dict-item]
                BacktestConfig(),
                n_jobs=1,
            )
        with pytest.raises(ValueError, match="n_jobs"):
            grid_search(
                df,
                {"ma_cross.fast_period": [5]},
                BacktestConfig(),
                n_jobs=0,
            )
        with pytest.raises(ValueError, match="Invalid fields"):
            grid_search(
                df,
                {"ma_cross.not_a_field": [1]},
                BacktestConfig(),
                n_jobs=1,
            )
