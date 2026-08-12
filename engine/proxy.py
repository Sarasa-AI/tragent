"""Shared SOCKS5-proxied aiohttp session factory.

All outbound HTTP/S traffic (Binance REST, Telegram Bot API) routes through
a SOCKS5 proxy endpoint so DNS resolution happens inside the tunnel
(``rdns=True``) rather than locally.  Without this, aiohttp resolves
hostnames before the proxy sees them, which causes silent timeouts when the
local DNS path is blocked — a common failure mode on VPN-gated hosts.

Typical usage::

    from engine.proxy import make_proxied_session

    # one session per long-lived consumer; close explicitly on shutdown
    session = make_proxied_session()

    # ccxt (async): pass the session in so ccxt reuses it for all REST calls
    exchange = ccxt.binance({"session": session, "enableRateLimit": True})

    # aiohttp directly:
    async with session.get(url) as resp:
        ...

Configure via environment variables::

    SOCKS5_PROXY=socks5://[::1]:10811
    SOCKS5_SSL_VERIFY=0   # needed when the local VPN MITMs TLS

When ``SOCKS5_PROXY`` is unset or empty, callers use a normal direct connection.
"""

from __future__ import annotations

import logging
import os

import aiohttp
from aiohttp_socks import ProxyConnector

logger = logging.getLogger(__name__)

_FALSEY = {"0", "false", "no", "off", ""}


def _ssl_verify_enabled() -> bool:
    """Return whether TLS certificate verification should stay on.

    Local VPN/PacketTunnel proxies often present a self-signed MITM cert that
    Python's certifi store rejects even when system curl trusts it. Set
    ``SOCKS5_SSL_VERIFY=0`` to disable verification for the proxied session.
    """
    raw = os.getenv("SOCKS5_SSL_VERIFY", "1").strip().lower()
    return raw not in _FALSEY


def make_proxied_session() -> aiohttp.ClientSession:
    """Return a new direct or SOCKS5-routed ``aiohttp.ClientSession``.

    Reads the optional proxy URL from the ``SOCKS5_PROXY`` environment
    variable.  An unset or empty value selects a direct connection.

    ``rdns=True`` delegates DNS resolution to the proxy rather than the local
    resolver — critical to avoid DNS-leak failures when local resolution of
    Binance or Telegram hostnames is restricted or unreliable.

    Each call creates a *new* session with its own connector.  Callers are
    responsible for closing the session (``await session.close()``) on
    shutdown to avoid ``ResourceWarning: Unclosed connector`` noise.
    """
    proxy_url = os.getenv("SOCKS5_PROXY", "").strip()
    if not proxy_url:
        logger.info("HTTP session: direct (SOCKS5_PROXY unset)")
        return aiohttp.ClientSession()

    verify = _ssl_verify_enabled()
    connector = ProxyConnector.from_url(proxy_url, rdns=True, ssl=verify)
    logger.info(
        "HTTP session: SOCKS5 proxy=%s ssl_verify=%s",
        proxy_url,
        verify,
    )
    return aiohttp.ClientSession(connector=connector)


__all__ = ["make_proxied_session"]
