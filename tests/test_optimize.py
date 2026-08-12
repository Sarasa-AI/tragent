"""Tests for walk-forward optimization (engine.optimize)."""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import pytest

from engine.optimize import (
    DONCHIAN_ATR_WFO_GRID,
    FLAG_OK,
    FLAG_OVERFIT,
    FLAG_REJECTED,
    FLAG_ROBUST,
    DonchianAtrParamSet,
    ParamSet,
    WindowMetrics,
    WfoCandidate,
    aggregate_window_metrics,
    export_wfo_artifacts,
    export_wfo_candidates,
    format_comparative_report,
    format_wfo_report,
    iter_anchored_windows,
    iter_param_grid,
    iter_wfo_windows,
    neighbor_score,
    oos_stability_frac,
    overfit_flag,
    parameter_stability_score,
    passes_oos_robustness,
    rank_in_sample,
    split_walk_forward,
    summarize_exit_modes,
    walk_forward_optimize,
    wfo_efficiency_ratio,
)
from tests.conftest import make_ohlcv


def _params(
    *,
    tp: float = 2.0,
    sl: float = 1.5,
    ema_fast: int = 8,
    ema_slow: int = 21,
    rsi_period: int = 14,
    rsi_entry: float = 50.0,
) -> ParamSet:
    return ParamSet(
        tp_atr_mult=tp,
        sl_atr_mult=sl,
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        rsi_period=rsi_period,
        rsi_entry_threshold=rsi_entry,
    )


def _metrics(*, n: int = 20, er: float = 0.5, mdd: float = 10.0) -> WindowMetrics:
    return WindowMetrics(
        n_trades=n,
        win_rate=0.5,
        expectancy_r=er,
        max_drawdown_pct=mdd,
        profit_factor=1.2,
    )


class TestSplitWalkForward:
    def test_split_lengths_60_40(self) -> None:
        df = make_ohlcv(100, seed=1)
        train, test = split_walk_forward(df, train_frac=0.6)
        assert len(train) == 60
        assert len(test) == 40
        assert train["timestamp"].iloc[-1] < test["timestamp"].iloc[0]

    def test_invalid_frac_raises(self) -> None:
        df = make_ohlcv(20)
        with pytest.raises(ValueError, match="train_frac"):
            split_walk_forward(df, train_frac=0.0)
        with pytest.raises(ValueError, match="train_frac"):
            split_walk_forward(df, train_frac=1.0)


class TestAnchoredWindows:
    def test_single_fold_matches_classic_split(self) -> None:
        windows = iter_anchored_windows(100, n_folds=1, train_frac=0.6)
        assert len(windows) == 1
        w = windows[0]
        assert w.train_start == 0
        assert w.train_end == 60
        assert w.test_start == 60
        assert w.test_end == 100

    def test_five_folds_cover_oos_region(self) -> None:
        windows = iter_anchored_windows(100, n_folds=5, train_frac=0.6)
        assert len(windows) == 5
        assert windows[0].train_end == 60
        assert windows[0].test_start == 60
        assert windows[-1].test_end == 100
        # Expanding train: each subsequent fold trains through prior OOS start.
        for i in range(1, 5):
            assert windows[i].train_end == windows[i - 1].test_end
            assert windows[i].test_start == windows[i - 1].test_end

    def test_insufficient_oos_raises(self) -> None:
        with pytest.raises(ValueError, match="not enough OOS"):
            iter_anchored_windows(10, n_folds=5, train_frac=0.9)

    def test_iter_wfo_windows_returns_dataframes(self) -> None:
        df = make_ohlcv(100, seed=2)
        pairs = iter_wfo_windows(df, n_folds=5, train_frac=0.6)
        assert len(pairs) == 5
        for train, test in pairs:
            assert len(train) > 0 and len(test) > 0
            assert train["timestamp"].iloc[-1] < test["timestamp"].iloc[0]
        # Expanding train ends.
        assert len(pairs[0][0]) < len(pairs[-1][0])
        # Non-overlapping OOS segments cover the post-split region.
        oos_rows = sum(len(t) for _, t in pairs)
        assert oos_rows == 40


class TestNeighborScore:
    def test_plateau_vs_spike(self) -> None:
        # Tiny 1-D grid along rsi_entry_threshold; other axes fixed.
        grid = {
            "tp_atr_mult": [2.0],
            "sl_atr_mult": [1.5],
            "ema_fast": [8],
            "ema_slow": [21],
            "rsi_period": [14],
            "rsi_entry_threshold": [45, 50, 55],
        }
        p45 = _params(rsi_entry=45.0)
        p50 = _params(rsi_entry=50.0)
        p55 = _params(rsi_entry=55.0)

        # Plateau: all positive.
        plateau_er = {p45: 0.3, p50: 0.4, p55: 0.2}
        assert neighbor_score(p50, plateau_er, grid=grid) == pytest.approx(1.0)

        # Spike: center positive, neighbors negative.
        spike_er = {p45: -0.2, p50: 1.0, p55: -0.1}
        assert neighbor_score(p50, spike_er, grid=grid) == pytest.approx(0.0)


class TestRankInSample:
    def test_filters_low_trade_count(self) -> None:
        results = [
            (_params(tp=1.5), _metrics(n=10, er=2.0)),
            (_params(tp=2.0), _metrics(n=20, er=0.5)),
        ]
        ranked = rank_in_sample(results, min_trades=15, grid={
            "tp_atr_mult": [1.5, 2.0],
            "sl_atr_mult": [1.5],
            "ema_fast": [8],
            "ema_slow": [21],
            "rsi_period": [14],
            "rsi_entry_threshold": [50],
        })
        assert len(ranked) == 1
        assert ranked[0][0].tp_atr_mult == 2.0

    def test_higher_er_wins(self) -> None:
        a = _params(tp=1.5)
        b = _params(tp=2.0)
        results = [
            (a, _metrics(n=20, er=0.2)),
            (b, _metrics(n=20, er=0.9)),
        ]
        ranked = rank_in_sample(
            results,
            neighbor_scores={a: 1.0, b: 0.0},
            min_trades=15,
        )
        assert ranked[0][0] == b

    def test_neighbor_breaks_er_tie(self) -> None:
        a = _params(tp=1.5)
        b = _params(tp=2.0)
        results = [
            (a, _metrics(n=20, er=0.5)),
            (b, _metrics(n=20, er=0.5)),
        ]
        ranked = rank_in_sample(
            results,
            neighbor_scores={a: 0.2, b: 0.9},
            min_trades=15,
        )
        assert ranked[0][0] == b

    def test_stability_breaks_er_tie(self) -> None:
        a = _params(tp=1.5)
        b = _params(tp=2.0)
        results = [
            (a, _metrics(n=20, er=0.5)),
            (b, _metrics(n=20, er=0.5)),
        ]
        ranked = rank_in_sample(
            results,
            neighbor_scores={a: 0.5, b: 0.5},
            stability_scores={a: 0.2, b: 0.9},
            min_trades=15,
        )
        assert ranked[0][0] == b


class TestOverfitFlag:
    def test_degraded_oos_is_suspect(self) -> None:
        ratio, flag = overfit_flag(1.0, 0.4)
        assert ratio == pytest.approx(0.4)
        assert flag == FLAG_OVERFIT

    def test_robust_oos_is_ok(self) -> None:
        ratio, flag = overfit_flag(1.0, 0.6)
        assert ratio == pytest.approx(0.6)
        assert flag == FLAG_OK

    def test_non_positive_train_is_suspect(self) -> None:
        ratio, flag = overfit_flag(0.0, 0.5)
        assert math.isnan(ratio)
        assert flag == FLAG_OVERFIT


class TestRobustnessHelpers:
    def test_aggregate_trade_weighted(self) -> None:
        agg = aggregate_window_metrics(
            [
                _metrics(n=10, er=0.2, mdd=5.0),
                _metrics(n=30, er=0.6, mdd=12.0),
            ]
        )
        assert agg.n_trades == 40
        assert agg.expectancy_r == pytest.approx((10 * 0.2 + 30 * 0.6) / 40)
        assert agg.max_drawdown_pct == pytest.approx(12.0)

    def test_stability_prefers_consistent_positive(self) -> None:
        spike = parameter_stability_score([1.0, -0.5, -0.4, 0.1, -0.2])
        plate = parameter_stability_score([0.3, 0.25, 0.4, 0.2, 0.35])
        assert plate > spike

    def test_passes_oos_robustness_gates(self) -> None:
        assert passes_oos_robustness(_metrics(n=30, er=0.1, mdd=20.0), stability_frac=0.8)
        assert not passes_oos_robustness(_metrics(n=29, er=0.1, mdd=20.0), stability_frac=1.0)
        assert not passes_oos_robustness(_metrics(n=30, er=0.0, mdd=20.0), stability_frac=1.0)
        assert not passes_oos_robustness(_metrics(n=30, er=0.1, mdd=25.1), stability_frac=1.0)
        assert not passes_oos_robustness(
            _metrics(n=30, er=0.1, mdd=20.0), stability_frac=0.4
        )

    def test_oos_stability_frac(self) -> None:
        folds = [
            _metrics(n=5, er=0.2),
            _metrics(n=5, er=-0.1),
            _metrics(n=5, er=0.3),
            _metrics(n=5, er=0.1),
            _metrics(n=5, er=-0.2),
        ]
        assert oos_stability_frac(folds) == pytest.approx(0.6)

    def test_wfo_efficiency_ratio(self) -> None:
        assert wfo_efficiency_ratio(1.0, 0.5) == pytest.approx(0.5)
        assert math.isnan(wfo_efficiency_ratio(0.0, 0.5))


class TestWalkForwardOptimizeSmoke:
    def test_tiny_grid_end_to_end(self) -> None:
        df = make_ohlcv(400, seed=11)
        grid = {
            "tp_atr_mult": [2.0, 3.0],
            "sl_atr_mult": [1.5],
            "ema_fast": [8],
            "ema_slow": [21],
            "rsi_period": [14],
            "rsi_entry_threshold": [50],
        }
        candidates = walk_forward_optimize(
            df,
            strategy="ema_rsi",
            wf_split=0.6,
            n_folds=1,
            top=2,
            grid=grid,
            n_jobs=1,
            use_regime_filter=False,
            min_trades=1,
            apply_robustness_filter=False,
        )
        assert 0 < len(candidates) <= 2
        for c in candidates:
            assert c.test is not None
            assert c.train.n_trades >= 1
            assert c.flag in {FLAG_OK, FLAG_OVERFIT, FLAG_ROBUST, FLAG_REJECTED}

    def test_multi_fold_aggregates_oos(self) -> None:
        df = make_ohlcv(600, seed=22)
        grid = {
            "tp_atr_mult": [2.0],
            "sl_atr_mult": [1.5],
            "ema_fast": [8],
            "ema_slow": [21],
            "rsi_period": [14],
            "rsi_entry_threshold": [50],
        }
        candidates = walk_forward_optimize(
            df,
            strategy="ema_rsi",
            wf_split=0.5,
            n_folds=3,
            top=1,
            grid=grid,
            n_jobs=1,
            stage_top=10,
            use_regime_filter=False,
            min_trades=1,
            apply_robustness_filter=False,
            min_oos_trades=1,
        )
        assert len(candidates) == 1
        c = candidates[0]
        assert c.test is not None
        assert len(c.fold_oos) == 3
        assert c.test.n_trades == sum(m.n_trades for m in c.fold_oos)

    def test_unsupported_strategy_raises(self) -> None:
        df = make_ohlcv(50)
        with pytest.raises(ValueError, match="unsupported strategy"):
            walk_forward_optimize(df, strategy="other")


class TestFormatReport:
    def test_report_contains_headers_and_flag(self) -> None:
        c = WfoCandidate(
            params=_params(),
            train=_metrics(n=20, er=1.0),
            neighbor_score=0.75,
            test=_metrics(n=10, er=0.6),
            overfit_ratio=0.6,
            flag=FLAG_OK,
            stability_score=0.8,
            wfo_efficiency=0.6,
        )
        text = format_wfo_report(
            [c],
            symbol="BTC/USDT",
            timeframe="4h",
            days=180,
            wf_split=0.6,
            n_folds=5,
        )
        assert "Walk-Forward Optimization" in text
        assert "BTC/USDT" in text
        assert "OOS_ER" in text
        assert "n_folds=5" in text
        assert FLAG_OK in text


class TestExport:
    def test_export_json_csv(self, tmp_path: Any) -> None:
        c = WfoCandidate(
            params=DonchianAtrParamSet(
                donchian_period=20,
                atr_period=14,
                atr_mult_sl=2.0,
                rr=2.0,
                exit_mode="chandelier",
                atr_mult_trail=2.5,
            ),
            train=_metrics(n=40, er=0.4),
            neighbor_score=0.5,
            test=_metrics(n=35, er=0.25, mdd=15.0),
            overfit_ratio=0.625,
            flag=FLAG_ROBUST,
            stability_score=0.7,
            wfo_efficiency=0.625,
            architecture="regime_chandelier",
        )
        json_path, csv_path = export_wfo_artifacts([c], out_dir=tmp_path)
        assert json_path.name == "wfo_top10.json"
        assert csv_path.name == "wfo_top10.csv"
        assert json_path.exists()
        assert csv_path.exists()
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload[0]["exit_mode"] == "chandelier"
        assert payload[0]["oos_n_trades"] == 35
        assert "stability_frac" in payload[0]
        df = pd.read_csv(csv_path)
        assert len(df) == 1

    def test_format_comparative_report(self) -> None:
        summary = pd.DataFrame(
            [
                {
                    "architecture": "a) Baseline",
                    "n_candidates": 1,
                    "win_rate": 0.4,
                    "expectancy_r": 0.1,
                    "max_drawdown_pct": 10.0,
                    "total_trades": 40,
                    "profit_factor": 1.2,
                    "wfo_efficiency": 0.5,
                }
            ]
        )
        text = format_comparative_report(summary)
        assert "Architecture Comparison" in text
        assert "Baseline" in text


class TestCliWfoOptimize:
    def test_optimize_ema_rsi_invokes_wfo(
        self,
        tmp_path: Any,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from engine.cli import main
        from pathlib import Path

        called: dict[str, Any] = {}

        def fake_load(args: Any) -> pd.DataFrame:
            called["days"] = getattr(args, "days", None)
            return make_ohlcv(120, seed=3)

        def fake_wfo(df: pd.DataFrame, **kwargs: Any) -> list[WfoCandidate]:
            called["wf_split"] = kwargs.get("wf_split")
            called["top"] = kwargs.get("top")
            called["n_folds"] = kwargs.get("n_folds")
            called["n_rows"] = len(df)
            return [
                WfoCandidate(
                    params=_params(),
                    train=_metrics(n=20, er=0.8),
                    neighbor_score=0.5,
                    test=_metrics(n=8, er=0.5),
                    overfit_ratio=0.625,
                    flag=FLAG_OK,
                    stability_score=0.6,
                    wfo_efficiency=0.625,
                )
            ]

        monkeypatch.setattr("engine.cli._load_ohlcv_for_atr_backtest", fake_load)
        monkeypatch.setattr("engine.optimize.walk_forward_optimize", fake_wfo)

        code = main(
            [
                "optimize",
                "--strategy",
                "ema_rsi",
                "--symbol",
                "BTC/USDT",
                "--timeframe",
                "4h",
                "--days",
                "180",
                "--wf-split",
                "0.6",
                "--n-folds",
                "3",
                "--report-dir",
                str(Path(tmp_path)),
                "--parquet-dir",
                str(Path(tmp_path)),
            ]
        )
        assert code == 0
        assert called["days"] == 180
        assert called["wf_split"] == pytest.approx(0.6)
        assert called["top"] == 10
        assert called["n_folds"] == 3
        out = capsys.readouterr().out
        assert "Walk-Forward Optimization" in out
        assert "OK" in out
        assert (Path(tmp_path) / "wfo_top10.json").exists()
        assert (Path(tmp_path) / "wfo_top_BTC_USDT_4h.json").exists()


class TestDonchianExitModeParams:
    def test_iter_param_grid_parses_exit_mode_and_trail(self) -> None:
        grid = {
            "donchian_period": [20],
            "atr_period": [14],
            "atr_mult_sl": [2.0],
            "rr": [2.0],
            "side": ["long_only"],
            "adx_threshold": [25],
            "vol_percentile_min": [0.5],
            "exit_mode": ["chandelier", "partial_tp"],
            "atr_mult_trail": [1.5, 2.5],
        }
        params = iter_param_grid(grid, strategy="donchian_atr")
        assert len(params) == 4
        assert all(isinstance(p, DonchianAtrParamSet) for p in params)
        modes = {p.exit_mode for p in params}  # type: ignore[union-attr]
        trails = {p.atr_mult_trail for p in params}  # type: ignore[union-attr]
        assert modes == {"chandelier", "partial_tp"}
        assert trails == {1.5, 2.5}

    def test_fixed_rr_deduplicates_inactive_trail(self) -> None:
        grid = {
            "donchian_period": [20],
            "atr_period": [14],
            "atr_mult_sl": [2.0],
            "rr": [2.0],
            "side": ["long_only"],
            "adx_threshold": [25],
            "vol_percentile_min": [0.5],
            "exit_mode": ["fixed_rr", "chandelier"],
            "atr_mult_trail": [1.5, 2.0, 2.5, 3.0],
        }
        params = iter_param_grid(grid, strategy="donchian_atr")
        # fixed_rr → 1 (deduped), chandelier → 4
        assert len(params) == 5
        fixed = [
            p
            for p in params
            if isinstance(p, DonchianAtrParamSet) and p.exit_mode == "fixed_rr"
        ]
        assert len(fixed) == 1
        assert fixed[0].atr_mult_trail == pytest.approx(2.0)

    def test_partial_tp_deduplicates_inactive_rr(self) -> None:
        grid = {
            "donchian_period": [20],
            "atr_period": [14],
            "atr_mult_sl": [2.0],
            "rr": [1.5, 2.0, 2.5],
            "side": ["long_only"],
            "adx_threshold": [25],
            "vol_percentile_min": [0.5],
            "exit_mode": ["partial_tp"],
            "atr_mult_trail": [1.5, 2.5],
        }
        params = iter_param_grid(grid, strategy="donchian_atr")
        # rr inactive → 1×2 trails (not 3×2)
        assert len(params) == 2
        assert all(
            isinstance(p, DonchianAtrParamSet) and p.rr == pytest.approx(2.0)
            for p in params
        )

    def test_default_donchian_grid_is_6156(self) -> None:
        # fixed_rr 972 + chandelier 3888 + partial_tp 1296 (rr-deduped)
        params = iter_param_grid(DONCHIAN_ATR_WFO_GRID, strategy="donchian_atr")
        assert len(params) == 6156

    def test_resolve_workers_caps_at_max(self) -> None:
        from engine.optimize import MAX_OPTIMIZE_WORKERS, _resolve_workers

        assert _resolve_workers(1) == 1
        assert _resolve_workers(MAX_OPTIMIZE_WORKERS) == MAX_OPTIMIZE_WORKERS
        assert _resolve_workers(MAX_OPTIMIZE_WORKERS + 10) == MAX_OPTIMIZE_WORKERS
        assert _resolve_workers(-1) <= MAX_OPTIMIZE_WORKERS
        with pytest.raises(ValueError, match="n_jobs"):
            _resolve_workers(0)

    def test_iter_param_grid_defaults_missing_exit_keys(self) -> None:
        grid = {
            "donchian_period": [10],
            "atr_period": [14],
            "atr_mult_sl": [1.5],
            "rr": [2.0],
            "side": ["long_only"],
            "adx_threshold": [20],
            "vol_percentile_min": [0.3],
        }
        params = iter_param_grid(grid, strategy="donchian_atr")
        assert len(params) == 1
        p = params[0]
        assert isinstance(p, DonchianAtrParamSet)
        assert p.exit_mode == "fixed_rr"
        assert p.atr_mult_trail == pytest.approx(2.0)

    def test_summarize_exit_modes_groups_oos_metrics(self) -> None:
        c1 = WfoCandidate(
            params=DonchianAtrParamSet(
                donchian_period=20,
                atr_period=14,
                atr_mult_sl=2.0,
                rr=2.0,
                exit_mode="chandelier",
                atr_mult_trail=2.0,
            ),
            train=_metrics(n=20, er=0.5),
            neighbor_score=0.5,
            test=WindowMetrics(
                n_trades=10,
                win_rate=0.4,
                expectancy_r=0.3,
                max_drawdown_pct=12.0,
                profit_factor=1.1,
            ),
            overfit_ratio=0.6,
            flag=FLAG_OK,
            wfo_efficiency=0.6,
        )
        c2 = WfoCandidate(
            params=DonchianAtrParamSet(
                donchian_period=20,
                atr_period=14,
                atr_mult_sl=2.0,
                rr=2.0,
                exit_mode="partial_tp",
                atr_mult_trail=2.5,
            ),
            train=_metrics(n=18, er=0.4),
            neighbor_score=0.4,
            test=WindowMetrics(
                n_trades=8,
                win_rate=0.5,
                expectancy_r=0.6,
                max_drawdown_pct=8.0,
                profit_factor=1.4,
            ),
            overfit_ratio=1.5,
            flag=FLAG_OK,
            wfo_efficiency=1.5,
        )
        summary = summarize_exit_modes([c1, c2])
        assert set(summary["exit_mode"]) == {"chandelier", "partial_tp"}
        chandelier = summary.loc[summary["exit_mode"] == "chandelier"].iloc[0]
        assert chandelier["win_rate"] == pytest.approx(0.4)
        assert chandelier["total_trades"] == 10
        assert "wfo_efficiency" in summary.columns
        partial = summary.loc[summary["exit_mode"] == "partial_tp"].iloc[0]
        assert partial["expectancy_r"] == pytest.approx(0.6)
