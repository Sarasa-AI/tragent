"""Paper runner: feed, broker fills/persistence, and event loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from engine.config import BacktestConfig, StrategyConfig
from engine.runner.broker import PaperBroker
from engine.runner.feed import (
    CcxtCandleFeed,
    MockCandleFeed,
    iter_closed_bars,
    open_time_to_close_time,
)
from engine.runner.runner import bootstrap_history_from_feed, run_paper_trading
from engine.signals.types import Direction, Signal
from tests.conftest import make_ohlcv


def _sig(
    ts: pd.Timestamp,
    direction: Direction,
    *,
    strength: float = 1.0,
    reason: str = "test",
) -> Signal:
    return Signal(
        timestamp=ts,
        symbol="BTC/USDT",
        timeframe="4h",
        direction=direction,
        strength=strength,
        reason=reason,
        indicator_snapshot={},
    )


def _bars(
    opens: list[float],
    closes: list[float] | None = None,
    *,
    symbol: str = "BTC/USDT",
) -> pd.DataFrame:
    closes = closes if closes is not None else opens
    n = len(opens)
    base = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=4 * i) for i in range(n)],
            "open": opens,
            "high": [max(o, c) for o, c in zip(opens, closes, strict=True)],
            "low": [min(o, c) for o, c in zip(opens, closes, strict=True)],
            "close": closes,
            "volume": [1000.0] * n,
            "symbol": symbol,
            "market_type": "crypto",
            "timeframe": "4h",
        }
    )


class TestMockCandleFeed:
    def test_emits_one_bar_per_poll(self) -> None:
        df = make_ohlcv(3, seed=1)
        feed = MockCandleFeed(df)
        first = feed.poll()
        assert len(first) == 1
        assert first[0]["timestamp"] == df["timestamp"].iloc[0]
        second = feed.poll()
        assert len(second) == 1
        assert second[0]["timestamp"] == df["timestamp"].iloc[1]
        feed.poll()
        assert feed.poll() == []

    def test_close_time_utc(self) -> None:
        df = make_ohlcv(1, seed=2)
        bar = MockCandleFeed(df).poll()[0]
        ts = pd.Timestamp(bar["timestamp"])
        assert ts.tzinfo is not None
        assert ts.utcoffset() == pd.Timedelta(0)

    def test_no_duplicate_closes(self) -> None:
        df = make_ohlcv(2, seed=3)
        feed = MockCandleFeed(df, bars_per_poll=2)
        batch = feed.poll()
        assert len(batch) == 2
        assert batch[0]["timestamp"] < batch[1]["timestamp"]

    def test_remaining_and_close(self) -> None:
        df = make_ohlcv(2, seed=4)
        feed = MockCandleFeed(df)
        assert feed.remaining == 2
        feed.poll()
        assert feed.remaining == 1
        feed.close()


class TestCcxtCandleFeed:
    def test_open_to_close_mapping(self) -> None:
        open_ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        close_ts = open_time_to_close_time(open_ts, "4h")
        assert close_ts == open_ts + pd.Timedelta(hours=4) - pd.Timedelta(milliseconds=1)

    def test_emits_only_closed_once(self) -> None:
        open0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        open1 = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        open2 = pd.Timestamp("2024-01-01 08:00:00", tz="UTC")  # still forming

        class _FakeExchange:
            def fetch_ohlcv(self, symbol: str, timeframe: str = "4h", limit: int = 50) -> list[list[Any]]:
                assert symbol == "BTC/USDT"
                assert timeframe == "4h"
                return [
                    [int(open0.timestamp() * 1000), 100.0, 110.0, 90.0, 105.0, 1.0],
                    [int(open1.timestamp() * 1000), 105.0, 115.0, 100.0, 110.0, 2.0],
                    [int(open2.timestamp() * 1000), 110.0, 120.0, 105.0, 112.0, 3.0],
                ]

        now = open_time_to_close_time(open1, "4h") + pd.Timedelta(seconds=1)
        feed = CcxtCandleFeed(
            "BTC/USDT",
            "4h",
            exchange=_FakeExchange(),
            now_fn=lambda: now,
        )
        first = feed.poll()
        assert len(first) == 2
        assert first[0]["timestamp"] == open_time_to_close_time(open0, "4h")
        assert first[1]["timestamp"] == open_time_to_close_time(open1, "4h")
        # Forming candle excluded; already-emitted not repeated.
        assert feed.poll() == []
        feed.close()


class TestPaperBrokerFills:
    def test_signal_fills_on_next_open_not_close(self, tmp_path: Path) -> None:
        cfg = BacktestConfig(
            initial_capital=10_000.0,
            fee_rate=0.0,
            slippage=0.0,
            position_size_pct=1.0,
        )
        broker = PaperBroker(cfg, tmp_path / "state.json", load_existing=False)
        df = _bars(opens=[100.0, 200.0, 210.0], closes=[50.0, 205.0, 215.0])
        ts0, ts1 = df["timestamp"].iloc[0], df["timestamp"].iloc[1]

        broker.queue_signal(_sig(ts0, Direction.LONG, reason="enter"))
        closed = broker.on_bar_open("BTC/USDT", float(df["open"].iloc[1]), ts1)
        assert closed == []
        assert broker.position is not None
        assert broker.position.entry_price == pytest.approx(200.0)
        assert broker.position.entry_price != pytest.approx(50.0)
        assert broker.position.entry_time == ts1

    def test_fees_and_slippage_round_trip(self, tmp_path: Path) -> None:
        cfg = BacktestConfig(
            initial_capital=10_000.0,
            fee_rate=0.001,
            slippage=0.001,
            position_size_pct=1.0,
        )
        broker = PaperBroker(cfg, tmp_path / "state.json", load_existing=False)
        df = _bars(opens=[100.0, 100.0, 110.0], closes=[100.0, 105.0, 110.0])
        ts0, ts1, ts2 = (df["timestamp"].iloc[i] for i in range(3))

        broker.queue_signal(_sig(ts0, Direction.LONG, reason="enter"))
        broker.on_bar_open("BTC/USDT", 100.0, ts1)
        broker.queue_signal(_sig(ts1, Direction.FLAT, reason="exit"))
        closed = broker.on_bar_open("BTC/USDT", 110.0, ts2)

        assert len(closed) == 1
        trade = closed[0]
        entry = 100.0 * (1.0 + 0.001)
        exit_px = 110.0 * (1.0 - 0.001)
        size = 10_000.0 / (entry * (1.0 + 0.001))
        entry_fee = entry * size * 0.001
        exit_fee = exit_px * size * 0.001
        pnl = (exit_px - entry) * size
        net = pnl - entry_fee - exit_fee

        assert trade.entry_price == pytest.approx(entry)
        assert trade.exit_price == pytest.approx(exit_px)
        assert trade.size == pytest.approx(size)
        assert trade.pnl == pytest.approx(pnl)
        assert trade.fee == pytest.approx(entry_fee + exit_fee)
        assert trade.net_pnl == pytest.approx(net)

    def test_persistence_and_recovery(self, tmp_path: Path) -> None:
        path = tmp_path / "paper.json"
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        broker = PaperBroker(cfg, path, load_existing=False)
        ts = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        pending_ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")

        broker.queue_signal(_sig(pending_ts, Direction.LONG, reason="enter"))
        broker.on_bar_open("BTC/USDT", 100.0, ts)
        broker.queue_signal(_sig(ts, Direction.FLAT, reason="exit"))
        broker.symbol = "BTC/USDT"
        broker.timeframe = "4h"
        broker.save()

        restored = PaperBroker(cfg, path, load_existing=True)
        assert restored.cash == pytest.approx(broker.cash)
        assert restored.position is not None
        assert restored.position.direction is Direction.LONG
        assert restored.position.entry_price == pytest.approx(100.0)
        assert restored.pending is not None
        assert restored.pending.direction is Direction.FLAT
        assert restored.symbol == "BTC/USDT"

    def test_status_dict(self, tmp_path: Path) -> None:
        broker = PaperBroker(BacktestConfig(), tmp_path / "s.json", load_existing=False)
        status = broker.status()
        assert status["cash"] == pytest.approx(10_000.0)
        assert status["position"] is None
        assert status["n_trades"] == 0

    def test_flip_closes_then_opens(self, tmp_path: Path) -> None:
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0, initial_capital=10_000.0)
        broker = PaperBroker(cfg, tmp_path / "flip.json", load_existing=False)
        ts0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        ts1 = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        ts2 = pd.Timestamp("2024-01-01 08:00:00", tz="UTC")

        broker.queue_signal(_sig(ts0, Direction.LONG, reason="enter"))
        broker.on_bar_open("BTC/USDT", 100.0, ts1)
        assert broker.position is not None
        assert broker.position.direction is Direction.LONG

        broker.queue_signal(_sig(ts1, Direction.SHORT, reason="flip"))
        closed = broker.on_bar_open("BTC/USDT", 110.0, ts2)
        assert len(closed) == 1
        assert closed[0].direction is Direction.LONG
        assert broker.position is not None
        assert broker.position.direction is Direction.SHORT
        assert broker.position.entry_price == pytest.approx(110.0)

    def test_short_round_trip(self, tmp_path: Path) -> None:
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0, initial_capital=10_000.0)
        broker = PaperBroker(cfg, tmp_path / "short.json", load_existing=False)
        ts0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        ts1 = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        ts2 = pd.Timestamp("2024-01-01 08:00:00", tz="UTC")
        broker.queue_signal(_sig(ts0, Direction.SHORT, reason="enter"))
        broker.on_bar_open("BTC/USDT", 100.0, ts1)
        broker.queue_signal(_sig(ts1, Direction.FLAT, reason="exit"))
        closed = broker.on_bar_open("BTC/USDT", 90.0, ts2)
        assert len(closed) == 1
        assert closed[0].direction is Direction.SHORT
        assert closed[0].pnl == pytest.approx(1000.0)

    def test_normalize_naive_and_series_bars(self) -> None:
        from engine.runner.feed import normalize_bar

        open_naive = pd.Timestamp("2024-01-01 00:00:00")
        close_ts = open_time_to_close_time(open_naive, "1h")
        assert close_ts.tzinfo is not None
        series = pd.Series(
            {
                "timestamp": pd.Timestamp("2024-01-01 04:00:00"),
                "open": 1.0,
                "high": 2.0,
                "low": 0.5,
                "close": 1.5,
                "volume": 10.0,
            }
        )
        bar = normalize_bar(series, symbol="BTC/USDT", timeframe="4h")
        assert bar["timestamp"].tzinfo is not None
        feed = MockCandleFeed([bar])
        assert len(feed.poll()) == 1


class TestRunPaperTrading:
    def test_mock_stream_with_injected_signals(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        df = _bars(opens=[100.0, 100.0, 110.0], closes=[100.0, 105.0, 110.0])
        ts0, ts1 = df["timestamp"].iloc[0], df["timestamp"].iloc[1]

        def fake_signals(window_df: pd.DataFrame, config: StrategyConfig) -> list[Signal]:
            _ = config
            last = pd.Timestamp(window_df["timestamp"].iloc[-1])
            if last == ts0:
                return [_sig(ts0, Direction.LONG, reason="enter")]
            if last == ts1:
                return [_sig(ts1, Direction.FLAT, reason="exit")]
            return []

        monkeypatch.setattr("engine.runner.runner.generate_strategy_signals", fake_signals)

        broker = PaperBroker(
            BacktestConfig(fee_rate=0.0, slippage=0.0),
            tmp_path / "run.json",
            load_existing=False,
        )
        feed = MockCandleFeed(df)
        run_paper_trading(
            "BTC/USDT",
            "4h",
            StrategyConfig(),
            BacktestConfig(fee_rate=0.0, slippage=0.0),
            feed=feed,
            broker=broker,
            max_bars=3,
            sleep_fn=lambda _s: None,
        )

        assert len(broker.trades) == 1
        assert broker.trades[0].entry_price == pytest.approx(100.0)
        assert broker.trades[0].exit_price == pytest.approx(110.0)
        assert broker.position is None

    def test_seed_history_then_live_bars(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        history = make_ohlcv(30, seed=9)
        live = make_ohlcv(5, seed=10)
        # Shift live timestamps after history so window stays chronological.
        delta = (
            history["timestamp"].iloc[-1]
            - live["timestamp"].iloc[0]
            + pd.Timedelta(hours=4)
        )
        live = live.copy()
        live["timestamp"] = live["timestamp"] + delta

        monkeypatch.setattr(
            "engine.runner.runner.generate_strategy_signals",
            lambda df, config: [],
        )

        broker = PaperBroker(BacktestConfig(), tmp_path / "h.json", load_existing=False)
        run_paper_trading(
            "BTC/USDT",
            "4h",
            StrategyConfig(),
            BacktestConfig(),
            feed=MockCandleFeed(live),
            broker=broker,
            history=history,
            max_bars=5,
            sleep_fn=lambda _s: None,
        )
        assert len(broker.trades) == 0
        assert broker.status()["n_trades"] == 0

    def test_hold_same_direction(self, tmp_path: Path) -> None:
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        broker = PaperBroker(cfg, tmp_path / "hold.json", load_existing=False)
        ts0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        ts1 = pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        ts2 = pd.Timestamp("2024-01-01 08:00:00", tz="UTC")
        broker.queue_signal(_sig(ts0, Direction.LONG))
        broker.on_bar_open("BTC/USDT", 100.0, ts1)
        broker.queue_signal(_sig(ts1, Direction.LONG, reason="hold"))
        closed = broker.on_bar_open("BTC/USDT", 105.0, ts2)
        assert closed == []
        assert broker.position is not None
        assert broker.position.entry_price == pytest.approx(100.0)

    def test_iter_and_bootstrap(self) -> None:
        df = make_ohlcv(3, seed=11)
        feed = MockCandleFeed(df)
        bars = list(iter_closed_bars(feed))
        assert len(bars) == 3
        feed2 = MockCandleFeed(df)
        hist = bootstrap_history_from_feed(feed2, max_bars=2)
        assert len(hist) == 1 or len(hist) <= 2
        # Mock emits one per poll; bootstrap takes a single poll.
        assert len(hist) == 1

    def test_empty_feed_stops_when_max_bars_set(self, tmp_path: Path) -> None:
        class _Empty:
            poll_interval_sec = 0.0

            def poll(self) -> list[dict[str, Any]]:
                return []

            def close(self) -> None:
                return None

        broker = PaperBroker(BacktestConfig(), tmp_path / "e.json", load_existing=False)
        run_paper_trading(
            "BTC/USDT",
            "4h",
            StrategyConfig(),
            BacktestConfig(),
            feed=_Empty(),  # type: ignore[arg-type]
            broker=broker,
            max_bars=3,
            sleep_fn=lambda _s: None,
        )
        assert len(broker.trades) == 0
