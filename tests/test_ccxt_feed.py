"""Unit tests for engine.feed.CcxtCandleFeed (mocked CCXT, no network)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import ccxt
import pandas as pd
import pytest

from engine.feed import CcxtCandleFeed
from engine.feed.ccxt_feed import _DEFAULT_USER_AGENT


def _ohlcv_row(
    open_ms: int,
    open_: float = 100.0,
    high: float = 110.0,
    low: float = 90.0,
    close: float = 105.0,
    volume: float = 1.0,
) -> list[Any]:
    return [open_ms, open_, high, low, close, volume]


_TS0 = int(pd.Timestamp("2024-01-01 00:00:00", tz="UTC").timestamp() * 1000)
_TS1 = int(pd.Timestamp("2024-01-01 00:01:00", tz="UTC").timestamp() * 1000)
_TS2 = int(pd.Timestamp("2024-01-01 00:02:00", tz="UTC").timestamp() * 1000)


def _sample_ohlcv() -> list[list[Any]]:
    """Three candles: two closed + one forming."""
    return [
        _ohlcv_row(_TS0, 100.0, 110.0, 90.0, 105.0, 1.0),
        _ohlcv_row(_TS1, 105.0, 115.0, 100.0, 110.0, 2.0),
        _ohlcv_row(_TS2, 110.0, 120.0, 105.0, 112.0, 3.0),  # forming
    ]


def _feed_with_mock_exchange(
    *,
    exchange_config: dict[str, Any] | None = None,
    proxy: str | None = None,
) -> tuple[CcxtCandleFeed, MagicMock, dict[str, Any]]:
    mock_exchange = MagicMock()
    mock_cls = MagicMock(return_value=mock_exchange)
    with patch("engine.feed.ccxt_feed.ccxt") as mock_ccxt:
        mock_ccxt.binance = mock_cls
        mock_ccxt.NetworkError = ccxt.NetworkError
        mock_ccxt.ExchangeError = ccxt.ExchangeError
        feed = CcxtCandleFeed(
            exchange_id="binance",
            symbol="BTC/USDT",
            timeframe="1m",
            limit=100,
            exchange_config=exchange_config,
            proxy=proxy,
        )
    config = mock_cls.call_args.args[0]
    return feed, mock_exchange, config


def test_ccxt_feed_invalid_exchange() -> None:
    with pytest.raises(ValueError, match="Unsupported CCXT exchange"):
        CcxtCandleFeed(exchange_id="not_a_real_exchange_xyz")


def test_ccxt_feed_poll_only_closed_bars() -> None:
    feed, mock_exchange, _config = _feed_with_mock_exchange()
    mock_exchange.fetch_ohlcv.return_value = _sample_ohlcv()

    bar = feed.poll_next_bar()
    assert bar is not None
    # Latest closed is the second candle (forming ignored).
    assert bar["timestamp"] == pd.Timestamp("2024-01-01 00:01:00", tz="UTC")
    assert bar["open"] == pytest.approx(105.0)
    assert bar["high"] == pytest.approx(115.0)
    assert bar["low"] == pytest.approx(100.0)
    assert bar["close"] == pytest.approx(110.0)
    assert bar["volume"] == pytest.approx(2.0)
    assert feed.last_processed_ts == _TS1


def test_ccxt_feed_deduplication() -> None:
    feed, mock_exchange, _config = _feed_with_mock_exchange()
    mock_exchange.fetch_ohlcv.return_value = _sample_ohlcv()

    first = feed.poll_next_bar()
    assert first is not None
    second = feed.poll_next_bar()
    assert second is None


def test_ccxt_feed_network_error_handling() -> None:
    feed, mock_exchange, _config = _feed_with_mock_exchange()

    mock_exchange.fetch_ohlcv.side_effect = ccxt.NetworkError("timeout")
    assert feed.poll_next_bar() is None
    df_net = feed.fetch_ohlcv_dataframe()
    assert df_net.empty
    assert list(df_net.columns) == ["timestamp", "open", "high", "low", "close", "volume"]

    mock_exchange.fetch_ohlcv.side_effect = ccxt.ExchangeError("bad request")
    assert feed.poll_next_bar() is None
    df_ex = feed.fetch_ohlcv_dataframe()
    assert df_ex.empty
    assert list(df_ex.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_fetch_ohlcv_dataframe() -> None:
    feed, mock_exchange, _config = _feed_with_mock_exchange()
    mock_exchange.fetch_ohlcv.return_value = _sample_ohlcv()

    df = feed.fetch_ohlcv_dataframe()
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert len(df) == 3
    assert df["timestamp"].dt.tz is not None
    assert str(df["timestamp"].dt.tz) == "UTC"
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    assert df["close"].iloc[1] == pytest.approx(110.0)


def test_ccxt_feed_exchange_config_merge() -> None:
    feed, _mock, config = _feed_with_mock_exchange(
        exchange_config={"timeout": 5000, "sandbox": True}
    )
    assert feed.exchange is not None
    assert config["timeout"] == 5000
    assert config["sandbox"] is True


def test_ccxt_feed_user_agent_and_proxy() -> None:
    _feed, _mock, config = _feed_with_mock_exchange()
    assert config["headers"]["User-Agent"] == _DEFAULT_USER_AGENT
    assert "proxies" not in config

    proxy_url = "http://proxy.example:8080"
    _feed2, _mock2, config_with_proxy = _feed_with_mock_exchange(proxy=proxy_url)
    assert config_with_proxy["headers"]["User-Agent"] == _DEFAULT_USER_AGENT
    assert config_with_proxy["proxies"] == {"http": proxy_url, "https": proxy_url}


def test_ccxt_feed_insufficient_candles() -> None:
    feed, mock_exchange, _config = _feed_with_mock_exchange()
    mock_exchange.fetch_ohlcv.return_value = [
        _ohlcv_row(_TS0),  # only forming / single bar
    ]
    assert feed.poll_next_bar() is None

    mock_exchange.fetch_ohlcv.return_value = []
    assert feed.poll_next_bar() is None
    df = feed.fetch_ohlcv_dataframe()
    assert df.empty
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_ccxt_feed_fallback_after_three_errors(caplog: pytest.LogCaptureFixture) -> None:
    mock_primary = MagicMock()
    mock_fallback = MagicMock()
    mock_primary_cls = MagicMock(return_value=mock_primary)
    mock_fallback_cls = MagicMock(return_value=mock_fallback)

    with patch("engine.feed.ccxt_feed.ccxt") as mock_ccxt:
        mock_ccxt.binance = mock_primary_cls
        mock_ccxt.kucoin = mock_fallback_cls
        mock_ccxt.NetworkError = ccxt.NetworkError
        mock_ccxt.ExchangeError = ccxt.ExchangeError
        feed = CcxtCandleFeed(
            exchange_id="binance",
            symbol="BTC/USDT",
            timeframe="1m",
            fallback_exchange_id="kucoin",
        )
        mock_primary.fetch_ohlcv.side_effect = ccxt.NetworkError("403 Forbidden")

        with caplog.at_level("WARNING", logger="engine.feed.ccxt_feed"):
            assert feed.poll_next_bar() is None
            assert feed.poll_next_bar() is None
            assert feed.exchange_id == "binance"
            assert feed.poll_next_bar() is None

        assert feed.exchange_id == "kucoin"
        assert feed.exchange is mock_fallback
        assert feed.fallback_exchange_id is None
        assert feed.consecutive_errors == 0
        assert (
            "Primary exchange 'binance' failed 3 times. Falling back to 'kucoin'"
            in caplog.text
        )

        mock_fallback.fetch_ohlcv.return_value = _sample_ohlcv()
        bar = feed.poll_next_bar()
        assert bar is not None
        assert bar["close"] == pytest.approx(110.0)
        mock_fallback.fetch_ohlcv.assert_called()
