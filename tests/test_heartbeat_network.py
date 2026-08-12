"""Offline tests for heartbeat network configuration and recovery."""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp
import pytest
from aiohttp_socks import ProxyConnectionError, ProxyConnector

from engine.main import POLL_INTERVAL_S, run_heartbeat
from engine.proxy import make_proxied_session


@pytest.mark.asyncio
async def test_http_session_is_direct_when_proxy_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SOCKS5_PROXY", raising=False)

    session = make_proxied_session()
    try:
        assert isinstance(session.connector, aiohttp.TCPConnector)
        assert not isinstance(session.connector, ProxyConnector)
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_http_session_uses_configured_socks_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOCKS5_PROXY", "socks5://127.0.0.1:9999")
    monkeypatch.delenv("SOCKS5_SSL_VERIFY", raising=False)

    session = make_proxied_session()
    try:
        assert isinstance(session.connector, ProxyConnector)
        assert session.connector._ssl is not False  # type: ignore[attr-defined]
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_http_session_can_disable_ssl_verify_for_mitm_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOCKS5_PROXY", "socks5://[::1]:10811")
    monkeypatch.setenv("SOCKS5_SSL_VERIFY", "0")

    session = make_proxied_session()
    try:
        assert isinstance(session.connector, ProxyConnector)
        assert session.connector._ssl is False  # type: ignore[attr-defined]
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_heartbeat_retries_raw_proxy_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingExchange:
        attempts = 0

        async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
            self.attempts += 1
            raise ProxyConnectionError("proxy unavailable")

    class RecordingNotifier:
        messages: list[str] = []

        def send_message(self, text: str) -> None:
            self.messages.append(text)

    async def stop_after_retry(delay: float) -> None:
        assert delay == POLL_INTERVAL_S
        raise asyncio.CancelledError

    monkeypatch.setattr("engine.main.asyncio.sleep", stop_after_retry)
    exchange = FailingExchange()
    notifier = RecordingNotifier()

    with pytest.raises(asyncio.CancelledError):
        await run_heartbeat(
            mgr=None,  # type: ignore[arg-type]
            notifier=notifier,  # type: ignore[arg-type]
            exchange=exchange,  # type: ignore[arg-type]
            risk=None,  # type: ignore[arg-type]
            signal_engine=None,  # type: ignore[arg-type]
            session={"position_id": None},
        )

    assert exchange.attempts == 1
    assert notifier.messages == ["Heartbeat online — paper trading session started."]
