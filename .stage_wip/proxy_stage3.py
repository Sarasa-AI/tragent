"""Shared SOCKS5-proxied aiohttp session factory with mandatory TLS verification.

All outbound HTTP/S traffic (Binance REST, Telegram Bot API) routes through an
optional SOCKS5 proxy endpoint so DNS resolution happens inside the tunnel
(``rdns=True``) rather than locally. Without this, aiohttp resolves hostnames
before the proxy sees them, which causes silent timeouts when the local DNS path
is blocked — a common failure mode on VPN-gated hosts.

TLS policy
----------
Certificate verification is **not optional and cannot be turned off**. There is
no environment variable, argument, or config key that disables it. A trading
client authenticates the exchange it sends orders to; an unverified TLS channel
to "Binance" is a channel to whoever holds the local network path, and an
attacker who can present a self-signed certificate can also rewrite order
payloads and market data.

The previous ``SOCKS5_SSL_VERIFY=0`` escape hatch has been removed. Setting it
to a falsey value is now a startup error (see ``tls_context``) rather than a
silent downgrade, because a stale ``.env`` line must not quietly restore the
insecure behaviour.

Making verification *succeed* through a TLS-terminating proxy
------------------------------------------------------------
When a local VPN / PacketTunnel terminates TLS it presents its own CA. The fix
is to trust that CA explicitly, not to trust everything:

1. Export the proxy's root certificate to a PEM file.
2. Point the client at it::

       TLS_CA_BUNDLE=/path/to/vpn-root-ca.pem

   A bundle may contain several PEM certificates; concatenating the proxy CA
   with ``python3 -m certifi`` output produces one file that validates both the
   proxy and the public internet.
3. Alternatively use a CA *directory* (OpenSSL hashed layout) — ``TLS_CA_BUNDLE``
   accepts either.

Resolution order for the trust store (first hit wins):

===========================  ==================================================
``TLS_CA_BUNDLE``            explicit, project-specific — preferred
``SSL_CERT_FILE``            OpenSSL / Python convention
``REQUESTS_CA_BUNDLE``       requests convention, often already set on VPN hosts
``certifi.where()``          bundled Mozilla store, when ``certifi`` is installed
system defaults              ``ssl.create_default_context()``
===========================  ==================================================

If a configured path does not exist, startup fails loudly — a typo in a CA path
must not fall through to a weaker store.

Typical usage::

    from engine.proxy import make_proxied_session

    session = make_proxied_session()          # verification always on
    exchange = ccxt.binance({"session": session, "enableRateLimit": True})

Configure via environment variables::

    SOCKS5_PROXY=socks5://[::1]:10811
    TLS_CA_BUNDLE=/etc/ssl/certs/vpn-root-ca.pem   # only if a proxy MITMs TLS
"""

from __future__ import annotations

import logging
import os
import ssl
from dataclasses import dataclass
from pathlib import Path

import aiohttp
from aiohttp_socks import ProxyConnector

logger = logging.getLogger(__name__)

#: Environment variables consulted for the CA trust store, in priority order.
CA_BUNDLE_ENV_VARS: tuple[str, ...] = (
    "TLS_CA_BUNDLE",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
)

#: Removed knob. Present only so its use can be rejected with an explanation.
_FORBIDDEN_VERIFY_ENV = "SOCKS5_SSL_VERIFY"

_FALSEY = {"0", "false", "no", "off", "disable", "disabled"}


class InsecureTlsConfigurationError(RuntimeError):
    """Raised when configuration asks for TLS verification to be weakened.

    Fatal on purpose. The alternative — logging a warning and continuing — is
    how ``ssl_verify=False`` survived in production in the first place.
    """


@dataclass(frozen=True)
class TlsSettings:
    """Where the trust store came from, for logs and startup diagnostics."""

    ca_source: str
    ca_path: str | None
    verify: bool = True

    def describe(self) -> str:
        target = f" path={self.ca_path}" if self.ca_path else ""
        return f"verify=True ca_source={self.ca_source}{target}"


def _reject_forbidden_env() -> None:
    """Fail fast if the removed verification-disabling knob is still set."""
    raw = os.getenv(_FORBIDDEN_VERIFY_ENV)
    if raw is None:
        return
    if raw.strip().lower() in _FALSEY:
        raise InsecureTlsConfigurationError(
            f"{_FORBIDDEN_VERIFY_ENV}={raw!r} is no longer supported: TLS "
            f"certificate verification cannot be disabled. If the connection "
            f"goes through a TLS-terminating SOCKS5 proxy, export that proxy's "
            f"root certificate and set TLS_CA_BUNDLE=/path/to/ca.pem instead "
            f"(a bundle may concatenate the proxy CA with the public certifi "
            f"store). Remove {_FORBIDDEN_VERIFY_ENV} from the environment / "
            f".env to continue."
        )
    logger.warning(
        "%s is set but ignored — TLS verification is always enabled; "
        "remove it from the environment.",
        _FORBIDDEN_VERIFY_ENV,
    )


def _resolve_ca_bundle() -> tuple[str, str | None]:
    """Return ``(source_label, path)`` for the CA trust store."""
    for var in CA_BUNDLE_ENV_VARS:
        raw = (os.getenv(var) or "").strip()
        if not raw:
            continue
        path = Path(raw).expanduser()
        if not path.exists():
            raise InsecureTlsConfigurationError(
                f"{var}={raw!r} does not exist. A missing CA bundle would "
                f"silently fall back to a different trust store; fix the path "
                f"or unset {var}."
            )
        return var, str(path)

    try:
        import certifi
    except ImportError:
        return "system", None
    return "certifi", certifi.where()


def tls_context() -> ssl.SSLContext:
    """Build a verifying ``SSLContext``.

    Always returns a context with ``verify_mode=CERT_REQUIRED`` and
    ``check_hostname=True``; there is no code path that returns anything weaker.
    """
    _reject_forbidden_env()
    source, ca_path = _resolve_ca_bundle()

    if ca_path is None:
        context = ssl.create_default_context()
    elif Path(ca_path).is_dir():
        context = ssl.create_default_context(capath=ca_path)
    else:
        context = ssl.create_default_context(cafile=ca_path)

    # create_default_context() already sets these; assert the posture explicitly
    # so a future edit cannot loosen it unnoticed.
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    logger.debug("TLS context built: %s", TlsSettings(source, ca_path).describe())
    return context


def tls_settings() -> TlsSettings:
    """Describe the active TLS posture without building a context."""
    _reject_forbidden_env()
    source, ca_path = _resolve_ca_bundle()
    return TlsSettings(ca_source=source, ca_path=ca_path)


def make_proxied_session(
    *,
    timeout_s: float | None = None,
) -> aiohttp.ClientSession:
    """Return a new direct or SOCKS5-routed ``aiohttp.ClientSession``.

    Reads the optional proxy URL from the ``SOCKS5_PROXY`` environment
    variable. An unset or empty value selects a direct connection. Either way
    the connector carries a verifying TLS context.

    ``rdns=True`` delegates DNS resolution to the proxy rather than the local
    resolver — critical to avoid DNS-leak failures when local resolution of
    Binance or Telegram hostnames is restricted or unreliable.

    Each call creates a *new* session with its own connector. Callers are
    responsible for closing the session (``await session.close()``) on
    shutdown to avoid ``ResourceWarning: Unclosed connector`` noise.
    """
    context = tls_context()
    settings = tls_settings()
    kwargs: dict[str, object] = {}
    if timeout_s is not None:
        kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout_s)

    proxy_url = os.getenv("SOCKS5_PROXY", "").strip()
    if not proxy_url:
        logger.info("HTTP session: direct (SOCKS5_PROXY unset) — %s", settings.describe())
        return aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=context), **kwargs
        )

    connector = ProxyConnector.from_url(proxy_url, rdns=True, ssl=context)
    logger.info(
        "HTTP session: SOCKS5 proxy=%s — %s",
        proxy_url,
        settings.describe(),
    )
    return aiohttp.ClientSession(connector=connector, **kwargs)


__all__ = [
    "CA_BUNDLE_ENV_VARS",
    "InsecureTlsConfigurationError",
    "TlsSettings",
    "make_proxied_session",
    "tls_context",
    "tls_settings",
]
