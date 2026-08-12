"""Unit tests for the notification layer (fully offline)."""

from __future__ import annotations

import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from engine.backtest.types import Trade
from engine.config import BacktestConfig, StrategyConfig
from engine.runner.broker import PaperBroker
from engine.runner.feed import MockCandleFeed
from engine.runner.notifier import (
    BaseNotifier,
    CompositeNotifier,
    TelegramNotifier,
    format_status_message,
    format_trade_message,
)
from engine.runner.runner import run_paper_trading
from engine.signals.types import Direction, Signal
from tests.conftest import make_ohlcv


def _trade(
    *,
    direction: Direction = Direction.LONG,
    entry: float = 100.0,
    exit_: float = 110.0,
    size: float = 1.0,
    pnl: float = 10.0,
    net_pnl: float = 9.0,
    fee: float = 1.0,
) -> Trade:
    return Trade(
        entry_time=pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
        exit_time=pd.Timestamp("2024-01-02 00:00:00", tz="UTC"),
        symbol="BTC/USDT",
        direction=direction,
        entry_price=entry,
        exit_price=exit_,
        size=size,
        pnl=pnl,
        net_pnl=net_pnl,
        fee=fee,
        reason="test",
    )


def _sig(ts: pd.Timestamp, direction: Direction) -> Signal:
    return Signal(
        timestamp=ts,
        symbol="BTC/USDT",
        timeframe="4h",
        direction=direction,
        strength=1.0 if direction is not Direction.FLAT else 0.0,
        reason="test",
        indicator_snapshot={},
    )


class _RecordingNotifier(BaseNotifier):
    def __init__(self, *, fail: bool = False) -> None:
        self.trades: list[tuple[Trade, str]] = []
        self.statuses: list[tuple[dict[str, Any], str]] = []
        self.messages: list[str] = []
        self.fail = fail

    def notify_trade(self, trade: Trade, symbol: str) -> None:
        if self.fail:
            raise RuntimeError("boom")
        self.trades.append((trade, symbol))

    def notify_status_report(self, status_data: dict[str, Any], symbol: str) -> None:
        if self.fail:
            raise RuntimeError("boom")
        self.statuses.append((status_data, symbol))

    def notify_message(self, message: str) -> None:
        if self.fail:
            raise RuntimeError("boom")
        self.messages.append(message)


class TestFormatHelpers:
    def test_format_trade_long_win(self) -> None:
        text = format_trade_message(_trade(), "BTC/USDT")
        assert "Trade Closed" in text
        assert "BTC/USDT" in text
        assert "LONG" in text
        assert "Entry:" in text
        assert "Exit:" in text
        assert "110.0000" in text
        assert "Net PnL: `9.0000`" in text
        assert "✅" in text

    def test_format_trade_short_loss(self) -> None:
        trade = _trade(
            direction=Direction.SHORT,
            entry=100.0,
            exit_=105.0,
            pnl=-5.0,
            net_pnl=-6.0,
            fee=1.0,
        )
        text = format_trade_message(trade, "ETH/USDT")
        assert "SHORT" in text
        assert "❌" in text
        assert "Net PnL: `-6.0000`" in text
        assert "ETH/USDT" in text

    def test_format_status_with_position(self) -> None:
        data = {
            "cash": 5000.0,
            "equity": 5200.0,
            "n_trades": 2,
            "unrealized_pnl": 12.5,
            "position": {
                "direction": "long",
                "entry_price": 100.0,
                "size": 0.5,
            },
            "equity_curve": [10.0, 20.0, 5200.0],
        }
        text = format_status_message(data, "BTC/USDT")
        assert "Status Report" in text
        assert "Cash: `5000.0`" in text
        assert "Equity: `5200.0`" in text
        assert "Total Trades: `2`" in text
        assert "Open Position: `long`" in text
        assert "Unrealized PnL: `12.5000`" in text
        assert "Equity Curve:" in text
        assert "5200.00" in text

    def test_format_status_flat_no_mark(self) -> None:
        data = {
            "cash": 10_000.0,
            "equity": 10_000.0,
            "n_trades": 0,
            "unrealized_pnl": None,
            "position": None,
            "equity_curve": [],
        }
        text = format_status_message(data, "BTC/USDT")
        assert "Open Position: `None`" in text
        assert "Unrealized PnL: `N/A`" in text
        assert "Equity Curve: `[]`" in text


class TestTelegramNotifier:
    def test_send_posts_markdown_payload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        class _Resp:
            def read(self) -> bytes:
                return b'{"ok":true}'

            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        def fake_urlopen(request: Any, timeout: float = 0) -> _Resp:
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            captured["body"] = urllib.parse.parse_qs(request.data.decode("utf-8"))
            return _Resp()

        monkeypatch.setattr(
            "engine.runner.notifier.urllib.request.urlopen", fake_urlopen
        )
        notifier = TelegramNotifier("tok123", "chat999", timeout_sec=3.0)
        notifier.notify_trade(_trade(), "BTC/USDT")

        assert "tok123" in captured["url"]
        assert captured["timeout"] == 3.0
        assert captured["body"]["chat_id"] == ["chat999"]
        assert captured["body"]["parse_mode"] == ["Markdown"]
        assert "Trade Closed" in captured["body"]["text"][0]

    def test_notify_status_and_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        texts: list[str] = []

        class _Resp:
            def read(self) -> bytes:
                return b"{}"

            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        def fake_urlopen(request: Any, timeout: float = 0) -> _Resp:
            body = urllib.parse.parse_qs(request.data.decode("utf-8"))
            texts.append(body["text"][0])
            return _Resp()

        monkeypatch.setattr(
            "engine.runner.notifier.urllib.request.urlopen", fake_urlopen
        )
        notifier = TelegramNotifier("t", "c")
        notifier.notify_status_report(
            {
                "cash": 1.0,
                "equity": 1.0,
                "n_trades": 0,
                "unrealized_pnl": None,
                "position": None,
                "equity_curve": [],
            },
            "BTC/USDT",
        )
        notifier.notify_message("hello")
        assert "Status Report" in texts[0]
        assert texts[1] == "hello"

    def test_urlerror_is_swallowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*args: Any, **kwargs: Any) -> Any:
            raise urllib.error.URLError("offline")

        monkeypatch.setattr("engine.runner.notifier.urllib.request.urlopen", boom)
        notifier = TelegramNotifier("t", "c")
        notifier.notify_trade(_trade(), "BTC/USDT")
        notifier.notify_message("x")

    def test_timeout_is_swallowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*args: Any, **kwargs: Any) -> Any:
            raise TimeoutError("slow")

        monkeypatch.setattr("engine.runner.notifier.urllib.request.urlopen", boom)
        TelegramNotifier("t", "c").notify_status_report(
            {"cash": 1, "equity": 1, "n_trades": 0, "position": None},
            "BTC/USDT",
        )

    def test_unexpected_exception_is_swallowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("weird")

        monkeypatch.setattr("engine.runner.notifier.urllib.request.urlopen", boom)
        TelegramNotifier("t", "c").notify_message("still ok")


class TestCompositeNotifier:
    def test_fans_out_all_methods(self) -> None:
        a = _RecordingNotifier()
        b = _RecordingNotifier()
        composite = CompositeNotifier([a, b])
        trade = _trade()
        status = {"cash": 1.0}
        composite.notify_trade(trade, "BTC/USDT")
        composite.notify_status_report(status, "BTC/USDT")
        composite.notify_message("hi")
        assert a.trades == [(trade, "BTC/USDT")]
        assert b.trades == [(trade, "BTC/USDT")]
        assert a.statuses == [(status, "BTC/USDT")]
        assert b.statuses == [(status, "BTC/USDT")]
        assert a.messages == ["hi"]
        assert b.messages == ["hi"]

    def test_child_failure_does_not_block_siblings(self) -> None:
        bad = _RecordingNotifier(fail=True)
        good = _RecordingNotifier()
        composite = CompositeNotifier([bad, good])
        trade = _trade()
        composite.notify_trade(trade, "BTC/USDT")
        composite.notify_status_report({"cash": 1}, "BTC/USDT")
        composite.notify_message("m")
        assert good.trades and good.statuses and good.messages


class TestBrokerNotifierHooks:
    def test_notify_trade_on_close(self, tmp_path: Path) -> None:
        recorder = _RecordingNotifier()
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        broker = PaperBroker(
            cfg, tmp_path / "state.json", load_existing=False, notifier=recorder
        )
        t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        t1 = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        broker.queue_signal(_sig(t0, Direction.LONG))
        broker.on_bar_open("BTC/USDT", 100.0, t0)
        assert recorder.trades == []
        broker.queue_signal(_sig(t0, Direction.FLAT))
        closed = broker.on_bar_open("BTC/USDT", 110.0, t1)
        assert len(closed) == 1
        assert len(recorder.trades) == 1
        assert recorder.trades[0][0] is closed[0]
        assert recorder.trades[0][1] == "BTC/USDT"

    def test_notify_entry_on_open(self, tmp_path: Path) -> None:
        recorder = _RecordingNotifier()
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        broker = PaperBroker(
            cfg, tmp_path / "entry.json", load_existing=False, notifier=recorder
        )
        t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        broker.queue_signal(_sig(t0, Direction.LONG))
        broker.on_bar_open("BTC/USDT", 100.0, t0)
        assert len(recorder.messages) == 1
        msg = recorder.messages[0]
        assert msg.startswith("🟢 Trade Opened | Symbol: BTC/USDT | Side: LONG | ")
        assert "Entry Price: 100.0" in msg
        assert "Size:" in msg
        assert broker.position is not None
        assert f"Size: {broker.position.size}" in msg

    def test_notify_entry_failure_does_not_raise(self, tmp_path: Path) -> None:
        recorder = _RecordingNotifier(fail=True)
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        broker = PaperBroker(
            cfg, tmp_path / "entry_fail.json", load_existing=False, notifier=recorder
        )
        t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        broker.queue_signal(_sig(t0, Direction.SHORT))
        broker.on_bar_open("ETH/USDT", 50.0, t0)
        assert broker.position is not None
        assert broker.position.direction is Direction.SHORT

    def test_notify_trade_failure_does_not_raise(self, tmp_path: Path) -> None:
        recorder = _RecordingNotifier(fail=True)
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        broker = PaperBroker(
            cfg, tmp_path / "x.json", load_existing=False, notifier=recorder
        )
        t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        t1 = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        broker.queue_signal(_sig(t0, Direction.LONG))
        broker.on_bar_open("BTC/USDT", 100.0, t0)
        broker.queue_signal(_sig(t0, Direction.FLAT))
        closed = broker.on_bar_open("BTC/USDT", 110.0, t1)
        assert len(closed) == 1

    def test_send_status_report_with_mark(self, tmp_path: Path) -> None:
        recorder = _RecordingNotifier()
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        broker = PaperBroker(
            cfg, tmp_path / "s.json", load_existing=False, notifier=recorder
        )
        t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        broker.queue_signal(_sig(t0, Direction.LONG))
        broker.on_bar_open("BTC/USDT", 100.0, t0)
        data = broker.send_status_report(mark_price=105.0)
        assert data["unrealized_pnl"] == pytest.approx(5.0 * broker.position.size)  # type: ignore[union-attr]
        assert data["equity"] > data["cash"]
        assert data["equity_curve"]
        assert len(recorder.statuses) == 1
        assert recorder.statuses[0][1] == "BTC/USDT"

    def test_send_status_report_after_closed_trade(self, tmp_path: Path) -> None:
        recorder = _RecordingNotifier(fail=True)
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        broker = PaperBroker(
            cfg, tmp_path / "closed.json", load_existing=False, notifier=recorder
        )
        t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        t1 = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        broker.queue_signal(_sig(t0, Direction.LONG))
        broker.on_bar_open("BTC/USDT", 100.0, t0)
        broker.queue_signal(_sig(t0, Direction.FLAT))
        broker.on_bar_open("BTC/USDT", 110.0, t1)
        # Notifier fails on status; still returns curve from closed trades.
        data = broker.send_status_report()
        assert data["n_trades"] == 1
        assert len(data["equity_curve"]) == 1
        assert data["unrealized_pnl"] is None

    def test_send_status_report_without_notifier(self, tmp_path: Path) -> None:
        broker = PaperBroker(
            BacktestConfig(), tmp_path / "n.json", load_existing=False
        )
        data = broker.send_status_report()
        assert data["unrealized_pnl"] is None
        assert data["equity"] == pytest.approx(broker.cash)
        assert data["equity_curve"] == [broker.cash]


class TestRunnerStatusCadence:
    def test_status_every_n_bars(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = _RecordingNotifier()
        df = make_ohlcv(6, seed=9)
        feed = MockCandleFeed(df, bars_per_poll=1)
        broker = PaperBroker(
            BacktestConfig(),
            tmp_path / "r.json",
            load_existing=False,
            notifier=recorder,
        )

        def fake_signals(window_df: pd.DataFrame, config: StrategyConfig) -> list[Signal]:
            _ = config
            ts = pd.Timestamp(window_df["timestamp"].iloc[-1])
            return [_sig(ts, Direction.FLAT)]

        monkeypatch.setattr(
            "engine.runner.runner.generate_strategy_signals", fake_signals
        )
        run_paper_trading(
            "BTC/USDT",
            "4h",
            StrategyConfig(),
            BacktestConfig(),
            feed=feed,
            broker=broker,
            max_bars=5,
            sleep_fn=lambda _s: None,
            status_report_every_n_bars=2,
        )
        # Bars 2 and 4 (and not 5) → 2 reports; bar 5 not multiple of 2.
        assert len(recorder.statuses) == 2
        for status, symbol in recorder.statuses:
            assert symbol == "BTC/USDT"
            assert status["mark_price"] is not None


class TestCliTelegramWiring:
    def test_status_pushes_when_credentials_present(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from engine.cli import main

        path = tmp_path / "paper_state.json"
        # Minimal state PaperBroker.load can restore.
        path.write_text(
            '{"cash": 1234.5, "symbol": "BTC/USDT", "timeframe": "4h", '
            '"position": null, "pending": null, "trades": [], '
            '"updated_at": "2024-01-01T00:00:00+00:00"}',
            encoding="utf-8",
        )
        sent: list[str] = []

        class _FakeTG(TelegramNotifier):
            def __init__(self, token: str, chat_id: str, **kwargs: Any) -> None:
                super().__init__(token, chat_id, **kwargs)

            def _send(self, text: str) -> None:
                sent.append(text)

        monkeypatch.setattr("engine.cli.TelegramNotifier", _FakeTG)
        code = main(
            [
                "status",
                "--state-file",
                str(path),
                "--telegram-token",
                "tok",
                "--telegram-chat-id",
                "42",
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "cash: 1234.5" in out
        assert "status report sent to Telegram" in out
        assert sent and "Status Report" in sent[0]

    def test_status_env_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engine.cli import main

        path = tmp_path / "paper_state.json"
        path.write_text(
            '{"cash": 1.0, "symbol": "BTC/USDT", "timeframe": "4h", '
            '"position": null, "pending": null, "trades": [], '
            '"updated_at": "2024-01-01T00:00:00+00:00"}',
            encoding="utf-8",
        )
        sent: list[str] = []

        class _FakeTG(TelegramNotifier):
            def _send(self, text: str) -> None:
                sent.append(text)

        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "env-tok")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "env-chat")
        monkeypatch.setattr("engine.cli.TelegramNotifier", _FakeTG)
        code = main(["status", "--state-file", str(path)])
        assert code == 0
        assert sent

    def test_paper_passes_notifier_and_cadence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engine.cli import main

        called: dict[str, Any] = {}

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return make_ohlcv(5, seed=1)

        class _Feed:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                _ = args, kwargs

            def poll(self) -> list[dict[str, Any]]:
                return []

            def close(self) -> None:
                return None

        def fake_run(*args: Any, **kwargs: Any) -> Any:
            called["kwargs"] = kwargs
            return kwargs["broker"]

        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.cli.CcxtCandleFeed", _Feed)
        monkeypatch.setattr("engine.cli.run_paper_trading", fake_run)

        state = tmp_path / "state.json"
        code = main(
            [
                "paper",
                "--state-file",
                str(state),
                "--parquet-dir",
                str(tmp_path),
                "--max-bars",
                "1",
                "--telegram-token",
                "tok",
                "--telegram-chat-id",
                "99",
                "--status-every-bars",
                "6",
            ]
        )
        assert code == 0
        assert called["kwargs"]["status_report_every_n_bars"] == 6
        assert called["kwargs"]["broker"].notifier is not None
        assert isinstance(called["kwargs"]["broker"].notifier, TelegramNotifier)

    def test_paper_telegram_flag_sends_lifecycle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engine.cli import main

        sent: list[str] = []

        class _FakeTG(TelegramNotifier):
            def _send(self, text: str) -> None:
                sent.append(text)

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return make_ohlcv(5, seed=1)

        class _Feed:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                _ = args, kwargs

            def poll(self) -> list[dict[str, Any]]:
                return []

            def close(self) -> None:
                return None

        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "env-tok")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "env-chat")
        monkeypatch.setattr("engine.cli.TelegramNotifier", _FakeTG)
        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.cli.CcxtCandleFeed", _Feed)
        monkeypatch.setattr("engine.cli.run_paper_trading", lambda *a, **k: None)

        state = tmp_path / "state.json"
        code = main(
            [
                "paper",
                "--telegram",
                "--risk",
                "--state-file",
                str(state),
                "--parquet-dir",
                str(tmp_path),
                "--max-bars",
                "1",
                "--symbol",
                "ETH/USDT",
                "--timeframe",
                "1h",
            ]
        )
        assert code == 0
        assert len(sent) == 2
        assert sent[0] == (
            "🚀 Retinopasy Live Paper Trading Started | "
            "Symbol: ETH/USDT | Timeframe: 1h | Risk: on"
        )
        assert sent[1] == "🛑 Retinopasy Paper Trading Stopped safely."

    def test_paper_telegram_flag_shutdown_on_interrupt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engine.cli import main

        sent: list[str] = []

        class _FakeTG(TelegramNotifier):
            def _send(self, text: str) -> None:
                sent.append(text)

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return make_ohlcv(5, seed=2)

        class _Feed:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                _ = args, kwargs

            def poll(self) -> list[dict[str, Any]]:
                return []

            def close(self) -> None:
                return None

        def boom(*args: Any, **kwargs: Any) -> None:
            _ = args, kwargs
            raise KeyboardInterrupt

        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
        monkeypatch.setattr("engine.cli.TelegramNotifier", _FakeTG)
        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.cli.CcxtCandleFeed", _Feed)
        monkeypatch.setattr("engine.cli.run_paper_trading", boom)

        code = main(
            [
                "paper",
                "--telegram",
                "--state-file",
                str(tmp_path / "s.json"),
                "--parquet-dir",
                str(tmp_path),
            ]
        )
        assert code == 0
        assert any("Started" in m for m in sent)
        assert any("Stopped safely" in m for m in sent)
        assert "Risk: off" in sent[0]

    def test_paper_env_token_auto_enables_without_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engine.cli import main

        called: dict[str, Any] = {}

        class _Store:
            def __init__(self, base_path: str) -> None:
                _ = base_path

            def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
                _ = symbol, timeframe
                return make_ohlcv(3, seed=3)

        class _Feed:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                _ = args, kwargs

            def poll(self) -> list[dict[str, Any]]:
                return []

            def close(self) -> None:
                return None

        def fake_run(*args: Any, **kwargs: Any) -> Any:
            called["broker"] = kwargs["broker"]
            return None

        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "auto-tok")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "auto-chat")
        monkeypatch.setattr("engine.cli.ParquetStore", _Store)
        monkeypatch.setattr("engine.cli.CcxtCandleFeed", _Feed)
        monkeypatch.setattr("engine.cli.run_paper_trading", fake_run)
        # Avoid real HTTP on lifecycle messages.
        monkeypatch.setattr(
            "engine.cli.TelegramNotifier._send", lambda self, text: None
        )

        code = main(
            [
                "paper",
                "--state-file",
                str(tmp_path / "a.json"),
                "--parquet-dir",
                str(tmp_path),
                "--max-bars",
                "1",
            ]
        )
        assert code == 0
        assert called["broker"].notifier is not None
        assert isinstance(called["broker"].notifier, TelegramNotifier)
