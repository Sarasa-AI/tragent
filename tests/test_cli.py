"""CLI command wiring for backtest, optimize, paper, and status."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from engine.backtest.types import BacktestResult
from engine.cli import _LivePollNextBarFeed, build_parser, main
from engine.config import StrategyConfig
from tests.conftest import make_ohlcv


def _empty_result() -> BacktestResult:
    return BacktestResult(
        trades=[],
        equity_curve=pd.Series(dtype=float),
        metrics={
            "total_return": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "n_trades": 0.0,
        },
    )


class TestCliBacktest:
    def test_backtest_invokes_pipeline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        df = make_ohlcv(50, seed=1)
        called: dict[str, Any] = {}

        class _Store:
            def __init__(self, base_path: str) -> None:
                called["parquet_dir"] = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                called["symbol"] = symbol
                called["timeframe"] = timeframe
                return df

        def fake_pipeline(
            data: pd.DataFrame,
            strategy_config: StrategyConfig,
            backtest_config: Any,
        ) -> BacktestResult:
            called["n_rows"] = len(data)
            called["strategy"] = strategy_config
            _ = backtest_config
            return _empty_result()

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.cli.run_pipeline", fake_pipeline)

        code = main(
            [
                "backtest",
                "--symbol",
                "ETH/USDT",
                "--timeframe",
                "1h",
                "--parquet-dir",
                str(tmp_path),
            ]
        )
        assert code == 0
        assert called["symbol"] == "ETH/USDT"
        assert called["timeframe"] == "1h"
        assert called["n_rows"] == 50
        out = capsys.readouterr().out
        assert "metrics:" in out


class TestCliOptimize:
    def test_optimize_invokes_grid_search(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        df = make_ohlcv(40, seed=2)
        called: dict[str, Any] = {}

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return df

        def fake_grid(
            data: pd.DataFrame,
            param_grid: dict[str, Any],
            backtest_config: Any,
            metric: str = "sharpe_ratio",
            n_jobs: int = -1,
        ) -> list[tuple[StrategyConfig, BacktestResult]]:
            called["param_grid"] = param_grid
            called["metric"] = metric
            called["n_jobs"] = n_jobs
            _ = data, backtest_config
            return [(StrategyConfig(), _empty_result())]

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.cli.grid_search", fake_grid)

        code = main(
            [
                "optimize",
                "--param",
                "ma_cross.fast_period=5,10",
                "--metric",
                "total_return",
                "--n-jobs",
                "1",
                "--parquet-dir",
                str(tmp_path),
            ]
        )
        assert code == 0
        assert called["param_grid"] == {"ma_cross.fast_period": [5, 10]}
        assert called["metric"] == "total_return"
        assert called["n_jobs"] == 1
        assert "ranked 1 configs" in capsys.readouterr().out


class TestCliStatus:
    def test_status_reads_state_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "paper_state.json"
        path.write_text(
            json.dumps(
                {
                    "cash": 1234.5,
                    "symbol": "BTC/USDT",
                    "timeframe": "4h",
                    "position": None,
                    "pending": None,
                    "trades": [],
                    "updated_at": "2024-01-01T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        code = main(["status", "--state-file", str(path)])
        assert code == 0
        out = capsys.readouterr().out
        assert "cash: 1234.5" in out
        assert "n_trades: 0" in out

    def test_status_missing_file(self, tmp_path: Path) -> None:
        code = main(["status", "--state-file", str(tmp_path / "missing.json")])
        assert code == 1


class TestCliPaper:
    def test_paper_wires_runner(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called: dict[str, Any] = {}

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                called["history_symbol"] = symbol
                return make_ohlcv(10, seed=3)

        class _Feed:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                called["feed_kwargs"] = kwargs
                called["feed_args"] = args

            def poll(self) -> list[dict[str, Any]]:
                return []

            def close(self) -> None:
                return None

        def fake_run(*args: Any, **kwargs: Any) -> Any:
            called["run_args"] = args
            called["run_kwargs"] = kwargs
            return kwargs["broker"]

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.cli.CcxtCandleFeed", _Feed)
        monkeypatch.setattr("engine.cli.run_paper_trading", fake_run)

        state = tmp_path / "state.json"
        # Create a valid strategy config for testing
        import yaml
        config = {
            "strategy_id": "Architecture-D-ETH",
            "architecture": "regime_partial_tp",
            "arm": "d",
            "symbol": "BTC/USDT",
            "timeframe": "4h",
            "wfo_artifact": "artifacts/wfo/eth_arch_d.json",
            "indicators": {
                "donchian_period": 10,
                "atr_period": 10,
                "adx_period": 14,
                "ema_period": 200,
                "vol_lookback": 100,
            },
            "entry": {
                "adx_threshold": 30.0,
                "vol_percentile_min": 0.5,
                "side": "long_only",
            },
            "exits": {
                "exit_mode": "partial_tp",
                "atr_mult_sl": 2.0,
                "rr": 2.0,
                "atr_mult_trail": 3.0,
                "partial_tp_fraction": 0.5,
            },
            "risk": {"risk_pct": 0.01, "allocation_pct": 0.6},
            "execution": {"poll_interval_s": 30.0},
        }
        configs_dir = tmp_path / "configs"
        artifacts_dir = tmp_path / "artifacts" / "wfo"
        configs_dir.mkdir(parents=True)
        artifacts_dir.mkdir(parents=True)
        config_path = configs_dir / "test.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        
        artifact = {
            "schema_version": 1,
            "strategy_id": "Architecture-D-ETH",
            "architecture": "regime_partial_tp",
            "arm": "d",
            "symbol": "BTC/USDT",
            "timeframe": "4h",
            "params": {
                "donchian_period": 10,
                "atr_period": 10,
                "atr_mult_sl": 2.0,
                "rr": 2.0,
                "side": "long_only",
                "adx_threshold": 30.0,
                "vol_percentile_min": 0.5,
                "exit_mode": "partial_tp",
                "atr_mult_trail": 3.0,
            },
            "oos_metrics": {"profit_factor": 2.32, "win_rate": 0.486},
        }
        artifact_path = artifacts_dir / "eth_arch_d.json"
        artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
        
        code = main(
            [
                "paper",
                "--config",
                str(config_path),
                "--state-file",
                str(state),
                "--parquet-dir",
                str(tmp_path),
                "--max-bars",
                "1",
                "--exchange",
                "binance",
            ]
        )
        assert code == 0
        assert called["run_args"][0] == "BTC/USDT"
        assert called["run_kwargs"]["max_bars"] == 1
        assert called["feed_args"][0] == "BTC/USDT"

    def test_live_feed_flag_parsing(self) -> None:
        parser = build_parser()
        default = parser.parse_args(["paper"])
        assert default.live_feed is False
        assert default.exchange == "binance"
        assert default.fallback_exchange is None
        assert default.poll_interval == 5.0
        assert default.proxy is None

        enabled = parser.parse_args(
            [
                "paper",
                "--live-feed",
                "--exchange",
                "bybit",
                "--fallback-exchange",
                "kucoin",
                "--poll-interval",
                "2.5",
                "--proxy",
                "http://127.0.0.1:7890",
            ]
        )
        assert enabled.live_feed is True
        assert enabled.exchange == "bybit"
        assert enabled.fallback_exchange == "kucoin"
        assert enabled.poll_interval == 2.5
        assert enabled.proxy == "http://127.0.0.1:7890"

    def test_live_poll_adapter_maps_open_to_close_time(self) -> None:
        class _Inner:
            def __init__(self) -> None:
                self.calls = 0

            def poll_next_bar(self) -> dict[str, Any] | None:
                self.calls += 1
                if self.calls == 1:
                    return {
                        "timestamp": pd.Timestamp("2024-01-01T00:00:00Z"),
                        "open": 100.0,
                        "high": 110.0,
                        "low": 90.0,
                        "close": 105.0,
                        "volume": 1.5,
                    }
                return None

        inner = _Inner()
        feed = _LivePollNextBarFeed(
            inner, symbol="BTC/USDT", timeframe="4h", poll_interval_sec=1.0
        )
        batch = feed.poll()
        assert len(batch) == 1
        # 4h open → close-time is open + 4h - 1ms
        assert batch[0]["timestamp"] == pd.Timestamp("2024-01-01T03:59:59.999Z")
        assert batch[0]["symbol"] == "BTC/USDT"
        assert feed.poll() == []
        feed.close()

    def test_paper_live_feed_wires_and_handles_interrupt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        called: dict[str, Any] = {}

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return make_ohlcv(5, seed=7)

        class _LiveFeed:
            def __init__(self, **kwargs: Any) -> None:
                called["live_kwargs"] = kwargs
                self._n = 0

            def poll_next_bar(self) -> dict[str, Any] | None:
                self._n += 1
                if self._n <= 2:
                    return {
                        "timestamp": pd.Timestamp("2024-01-01T00:00:00Z")
                        + pd.Timedelta(hours=4 * (self._n - 1)),
                        "open": 100.0,
                        "high": 110.0,
                        "low": 90.0,
                        "close": 105.0,
                        "volume": 1.0,
                    }
                raise KeyboardInterrupt

        def fake_run(*args: Any, **kwargs: Any) -> Any:
            called["run_args"] = args
            called["run_kwargs"] = kwargs
            feed = kwargs["feed"]
            # Drive adapter: two bars then KeyboardInterrupt from poll_next_bar path.
            assert feed.poll()  # first bar
            assert feed.poll()  # second bar
            raise KeyboardInterrupt

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.feed.CcxtCandleFeed", _LiveFeed)
        monkeypatch.setattr("engine.cli.run_paper_trading", fake_run)
        monkeypatch.delenv("HTTPS_PROXY", raising=False)
        monkeypatch.delenv("HTTP_PROXY", raising=False)

        state = tmp_path / "live_state.json"
        # Create a valid strategy config for testing
        import yaml
        config = {
            "strategy_id": "Architecture-C-ETH",
            "architecture": "regime_chandelier",
            "arm": "c",
            "symbol": "ETH/USDT",
            "timeframe": "1h",  # Test with 1h
            "wfo_artifact": "artifacts/wfo/eth_arch_c.json",
            "indicators": {
                "donchian_period": 30,
                "atr_period": 10,
                "adx_period": 14,
                "ema_period": 200,
                "vol_lookback": 100,
            },
            "entry": {
                "adx_threshold": 25.0,
                "vol_percentile_min": 0.3,
                "side": "long_only",
            },
            "exits": {
                "exit_mode": "chandelier",
                "atr_mult_sl": 1.5,
                "rr": 1.5,
                "atr_mult_trail": 3.0,
                "partial_tp_fraction": 0.5,
            },
            "risk": {"risk_pct": 0.01, "allocation_pct": 0.4},
            "execution": {"poll_interval_s": 30.0},
        }
        configs_dir = tmp_path / "configs"
        artifacts_dir = tmp_path / "artifacts" / "wfo"
        configs_dir.mkdir(parents=True)
        artifacts_dir.mkdir(parents=True)
        config_path = configs_dir / "test.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        
        artifact = {
            "schema_version": 1,
            "strategy_id": "Architecture-C-ETH",
            "architecture": "regime_chandelier",
            "arm": "c",
            "symbol": "ETH/USDT",
            "timeframe": "1h",
            "params": {
                "donchian_period": 30,
                "atr_period": 10,
                "atr_mult_sl": 1.5,
                "rr": 1.5,
                "side": "long_only",
                "adx_threshold": 25.0,
                "vol_percentile_min": 0.3,
                "exit_mode": "chandelier",
                "atr_mult_trail": 3.0,
            },
            "oos_metrics": {"profit_factor": 2.32, "win_rate": 0.486},
        }
        artifact_path = artifacts_dir / "eth_arch_c.json"
        artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
        
        code = main(
            [
                "paper",
                "--live-feed",
                "--config",
                str(config_path),
                "--state-file",
                str(state),
                "--parquet-dir",
                str(tmp_path),
                "--exchange",
                "kucoin",
                "--poll-interval",
                "1.0",
                "--max-bars",
                "2",
            ]
        )
        assert code == 0
        assert called["live_kwargs"] == {
            "exchange_id": "kucoin",
            "symbol": "ETH/USDT",
            "timeframe": "1h",
            "proxy": None,
            "fallback_exchange_id": None,
        }
        assert called["run_args"][0] == "ETH/USDT"
        assert called["run_kwargs"]["max_bars"] == 2
        assert called["run_kwargs"]["poll_interval_sec"] == 1.0
        assert isinstance(called["run_kwargs"]["feed"], _LivePollNextBarFeed)
        out = capsys.readouterr().out
        assert "KeyboardInterrupt" in out

    def test_paper_live_feed_proxy_cli_and_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called: dict[str, Any] = {}

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return make_ohlcv(5, seed=7)

        class _LiveFeed:
            def __init__(self, **kwargs: Any) -> None:
                called["live_kwargs"] = kwargs

            def poll_next_bar(self) -> dict[str, Any] | None:
                return None

        def fake_run(*args: Any, **kwargs: Any) -> Any:
            _ = args, kwargs
            return None

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.feed.CcxtCandleFeed", _LiveFeed)
        monkeypatch.setattr("engine.cli.run_paper_trading", fake_run)
        monkeypatch.delenv("HTTPS_PROXY", raising=False)
        monkeypatch.delenv("HTTP_PROXY", raising=False)

        state = tmp_path / "proxy_state.json"
        # Create a valid strategy config for testing
        import yaml
        config = {
            "strategy_id": "Architecture-C-ETH",
            "architecture": "regime_chandelier",
            "arm": "c",
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "wfo_artifact": "artifacts/wfo/eth_arch_c.json",
            "indicators": {
                "donchian_period": 30,
                "atr_period": 10,
                "adx_period": 14,
                "ema_period": 200,
                "vol_lookback": 100,
            },
            "entry": {
                "adx_threshold": 25.0,
                "vol_percentile_min": 0.3,
                "side": "long_only",
            },
            "exits": {
                "exit_mode": "chandelier",
                "atr_mult_sl": 1.5,
                "rr": 1.5,
                "atr_mult_trail": 3.0,
                "partial_tp_fraction": 0.5,
            },
            "risk": {"risk_pct": 0.01, "allocation_pct": 0.4},
            "execution": {"poll_interval_s": 30.0},
        }
        configs_dir = tmp_path / "configs"
        artifacts_dir = tmp_path / "artifacts" / "wfo"
        configs_dir.mkdir(parents=True)
        artifacts_dir.mkdir(parents=True)
        config_path = configs_dir / "test.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        
        artifact = {
            "schema_version": 1,
            "strategy_id": "Architecture-C-ETH",
            "architecture": "regime_chandelier",
            "arm": "c",
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "params": {
                "donchian_period": 30,
                "atr_period": 10,
                "atr_mult_sl": 1.5,
                "rr": 1.5,
                "side": "long_only",
                "adx_threshold": 25.0,
                "vol_percentile_min": 0.3,
                "exit_mode": "chandelier",
                "atr_mult_trail": 3.0,
            },
            "oos_metrics": {"profit_factor": 2.32, "win_rate": 0.486},
        }
        artifact_path = artifacts_dir / "eth_arch_c.json"
        artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
        
        common = [
            "paper",
            "--live-feed",
            "--config",
            str(config_path),
            "--state-file",
            str(state),
            "--parquet-dir",
            str(tmp_path),
            "--max-bars",
            "1",
        ]

        code = main([*common, "--proxy", "http://cli-proxy:8080"])
        assert code == 0
        assert called["live_kwargs"]["proxy"] == "http://cli-proxy:8080"

        monkeypatch.setenv("HTTPS_PROXY", "http://https-env:8080")
        monkeypatch.setenv("HTTP_PROXY", "http://http-env:8080")
        code = main(common)
        assert code == 0
        assert called["live_kwargs"]["proxy"] == "http://https-env:8080"

        monkeypatch.delenv("HTTPS_PROXY", raising=False)
        code = main(common)
        assert code == 0
        assert called["live_kwargs"]["proxy"] == "http://http-env:8080"

        monkeypatch.setenv("HTTPS_PROXY", "http://https-env:8080")
        code = main([*common, "--proxy", "http://cli-wins:8080"])
        assert code == 0
        assert called["live_kwargs"]["proxy"] == "http://cli-wins:8080"

        code = main([*common, "--fallback-exchange", "bybit"])
        assert code == 0
        assert called["live_kwargs"]["fallback_exchange_id"] == "bybit"


class TestCliBacktestExtras:
    def test_backtest_report_and_json_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        df = make_ohlcv(30, seed=4)
        out_json = tmp_path / "summary.json"

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return df

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.cli.run_pipeline", lambda *a, **k: _empty_result())
        monkeypatch.setattr(
            "engine.cli.generate_markdown_report",
            lambda result: "# report",
        )

        written: dict[str, str] = {}

        def fake_export(result: BacktestResult, filepath: str) -> None:
            written["path"] = filepath
            Path(filepath).write_text("{}", encoding="utf-8")

        monkeypatch.setattr("engine.cli.export_summary_json", fake_export)

        code = main(
            [
                "backtest",
                "--parquet-dir",
                str(tmp_path),
                "--report",
                "--json-out",
                str(out_json),
            ]
        )
        assert code == 0
        assert written["path"] == str(out_json)
        assert "# report" in capsys.readouterr().out


class TestCliOptimizeErrors:
    def test_optimize_requires_param(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit):
            main(["optimize", "--parquet-dir", str(tmp_path)])

    def test_backtest_empty_data_exits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return pd.DataFrame()

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        with pytest.raises(SystemExit, match="No OHLCV"):
            main(["backtest", "--parquet-dir", str(tmp_path)])


class TestCliParamParsing:
    def test_invalid_param_shapes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return make_ohlcv(20, seed=5)

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        with pytest.raises(SystemExit, match="expected section.field"):
            main(["optimize", "--param", "bad", "--parquet-dir", str(tmp_path)])
        with pytest.raises(SystemExit, match="dotted"):
            main(["optimize", "--param", "nodot=1,2", "--parquet-dir", str(tmp_path)])
        with pytest.raises(SystemExit, match="no values"):
            main(["optimize", "--param", "ma_cross.fast_period=", "--parquet-dir", str(tmp_path)])


class TestCliTelegramFlags:
    def test_paper_telegram_flag_parsed(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["paper", "--telegram", "--telegram-token", "t", "--telegram-chat-id", "1"]
        )
        assert args.telegram is True
        assert args.telegram_token == "t"
        assert args.telegram_chat_id == "1"

    def test_paper_telegram_flag_defaults_false(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["paper"])
        assert args.telegram is False
        assert args.telegram_token is None
        assert args.telegram_chat_id is None


class TestCliAtrBacktest:
    def test_strategy_flag_runs_atr_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        df = make_ohlcv(120, seed=9)
        monkeypatch.setattr("engine.cli._load_ohlcv_for_atr_backtest", lambda args: df)

        code = main(
            [
                "backtest",
                "--strategy",
                "ema_rsi",
                "--days",
                "90",
                "--no-regime-filter",
                "--seed",
                "9",
                "--export-csv",
                str(tmp_path / "trades.csv"),
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "ATR backtest summary:" in out
        assert "total_trades" in out
        assert (tmp_path / "trades.csv").exists()

    def test_days_warning_when_below_60(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        df = make_ohlcv(80, seed=2)
        monkeypatch.setattr("engine.cli._load_ohlcv_for_atr_backtest", lambda args: df)
        code = main(["backtest", "--strategy", "ema_rsi", "--days", "30", "--no-regime-filter"])
        assert code == 0
        err = capsys.readouterr().err
        assert "statistically weak" in err

    def test_synthetic_fallback_when_fetch_fails(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return pd.DataFrame()

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr(
            "engine.cli._fetch_ohlcv_ccxt",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")),
        )
        from engine.cli import _load_ohlcv_for_atr_backtest, build_parser

        args = build_parser().parse_args(
            ["backtest", "--strategy", "ema_rsi", "--days", "90", "--seed", "7"]
        )
        df = _load_ohlcv_for_atr_backtest(args)
        assert len(df) >= 50
        assert "warning: historical fetch failed" in capsys.readouterr().err
