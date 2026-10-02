"""Parameter grid search over StrategyConfig for backtest optimization."""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from typing import Any

import pandas as pd

from engine.backtest.engine import run_backtest
from engine.backtest.types import BacktestResult
from engine.config import BacktestConfig, StrategyConfig
from engine.pipeline import validate_ohlcv
from engine.strategy import generate_strategy_signals

_ALLOWED_METRICS: frozenset[str] = frozenset(
    {
        "total_return",
        "sharpe_ratio",
        "max_drawdown",
        "win_rate",
        "profit_factor",
        "n_trades",
    }
)

_STRATEGY_NESTED = {f.name for f in fields(StrategyConfig)}


def _parse_param_grid(param_grid: dict[str, Any]) -> list[tuple[str, list[Any]]]:
    """Validate dotted keys and return ``(key, values)`` pairs."""
    if not param_grid:
        raise ValueError("param_grid must not be empty")

    parsed: list[tuple[str, list[Any]]] = []
    for key, values in param_grid.items():
        if not isinstance(key, str) or "." not in key:
            raise ValueError(
                f"param_grid keys must be dotted 'section.field' strings, got {key!r}"
            )
        section, _, field_name = key.partition(".")
        if "." in field_name:
            raise ValueError(f"param_grid key must have exactly one dot, got {key!r}")
        if section not in _STRATEGY_NESTED:
            raise ValueError(
                f"Unknown StrategyConfig section {section!r}; "
                f"expected one of {sorted(_STRATEGY_NESTED)}"
            )
        try:
            values_list = list(values)
        except TypeError as exc:
            raise ValueError(f"param_grid[{key!r}] values must be iterable") from exc
        if not values_list:
            raise ValueError(f"param_grid[{key!r}] must contain at least one value")
        parsed.append((key, values_list))
    return parsed


def _build_strategy_config(overrides: dict[str, Any]) -> StrategyConfig:
    """Build StrategyConfig from dotted-key overrides applied to defaults."""
    by_section: dict[str, dict[str, Any]] = {}
    for key, value in overrides.items():
        section, _, field_name = key.partition(".")
        by_section.setdefault(section, {})[field_name] = value

    config = StrategyConfig()
    replacements: dict[str, Any] = {}
    for section, field_overrides in by_section.items():
        nested = getattr(config, section)
        try:
            replacements[section] = replace(nested, **field_overrides)
        except TypeError as exc:
            raise ValueError(
                f"Invalid fields for StrategyConfig.{section}: {field_overrides}"
            ) from exc
    return replace(config, **replacements)


def _config_fingerprint(overrides: dict[str, Any]) -> str:
    return repr(tuple(sorted(overrides.items())))


def _run_one(
    df: pd.DataFrame,
    strategy_config: StrategyConfig,
    backtest_config: BacktestConfig,
) -> BacktestResult:
    """Picklable worker: signals + backtest (data already validated)."""
    signals = generate_strategy_signals(df, strategy_config)
    return run_backtest(df, signals, backtest_config)


def _sort_key(
    item: tuple[StrategyConfig, BacktestResult, str],
    metric: str,
) -> tuple[float, float, str]:
    _, result, fingerprint = item
    metric_val = float(result.metrics.get(metric, float("-inf")))
    total_ret = float(result.metrics.get("total_return", float("-inf")))
    # Descending numeric metrics via negation; fingerprint ascending for stability.
    return (-metric_val, -total_ret, fingerprint)


def grid_search(
    df: pd.DataFrame,
    param_grid: dict[str, Any],
    backtest_config: BacktestConfig,
    metric: str = "sharpe_ratio",
    n_jobs: int = -1,
) -> list[tuple[StrategyConfig, BacktestResult]]:
    """Exhaustive grid search over StrategyConfig parameters.

    ``param_grid`` uses dotted keys into nested StrategyConfig fields, e.g.
    ``{"regime.trend_threshold": [20.0, 25.0], "ma_cross.fast_period": [5, 10]}``.

    Results are sorted by ``metric`` descending, then ``total_return``, then a
    deterministic config fingerprint so parallel runs produce stable rankings.
    """
    if metric not in _ALLOWED_METRICS:
        raise ValueError(
            f"metric must be one of {sorted(_ALLOWED_METRICS)}, got {metric!r}"
        )

    validate_ohlcv(df)

    parsed = _parse_param_grid(param_grid)
    keys = [k for k, _ in parsed]
    value_lists = [vals for _, vals in parsed]

    combinations: list[dict[str, Any]] = []
    configs: list[StrategyConfig] = []
    fingerprints: list[str] = []
    for combo in itertools.product(*value_lists):
        overrides = dict(zip(keys, combo, strict=True))
        combinations.append(overrides)
        configs.append(_build_strategy_config(overrides))
        fingerprints.append(_config_fingerprint(overrides))

    if n_jobs == -1:
        workers = os.cpu_count() or 1
    elif n_jobs >= 1:
        workers = n_jobs
    else:
        raise ValueError(f"n_jobs must be -1 or >= 1, got {n_jobs}")

    results: list[BacktestResult]
    if workers == 1 or len(configs) == 1:
        results = [_run_one(df, cfg, backtest_config) for cfg in configs]
    else:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(_run_one, df, cfg, backtest_config) for cfg in configs
                ]
                results = [f.result() for f in futures]
        except (OSError, PermissionError, NotImplementedError):
            # Restricted containers may disallow POSIX semaphores. Preserve
            # deterministic correctness by falling back to the sequential path.
            results = [_run_one(df, cfg, backtest_config) for cfg in configs]

    ranked = list(zip(configs, results, fingerprints, strict=True))
    ranked.sort(key=lambda item: _sort_key(item, metric))
    return [(cfg, result) for cfg, result, _ in ranked]
