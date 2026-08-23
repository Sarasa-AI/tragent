"""TLS verification cannot be disabled — by configuration or by accident.

The prior implementation honoured ``SOCKS5_SSL_VERIFY=0`` and passed
``ssl=False`` into the SOCKS connector, which turns an authenticated channel to
the exchange into an unauthenticated one. These tests pin the replacement
behaviour: verification is always on, a stale disable flag is a startup error,
and a broken CA path fails loudly instead of silently falling back.
"""

from __future__ import annotations

import re
import ssl
import subprocess
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp_socks import ProxyConnector

from engine.proxy import (
    CA_BUNDLE_ENV_VARS,
    InsecureTlsConfigurationError,
    make_proxied_session,
    tls_context,
    tls_settings,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test from a known-clean TLS/proxy environment."""
    for var in ("SOCKS5_PROXY", "SOCKS5_SSL_VERIFY", *CA_BUNDLE_ENV_VARS):
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# The context always verifies
# ---------------------------------------------------------------------------


def test_tls_context_requires_certificates() -> None:
    ctx = tls_context()
    assert ctx.verify_mode is ssl.CERT_REQUIRED
    assert ctx.check_hostname is True


def test_tls_context_loads_trust_anchors() -> None:
    """A context with no CAs would verify nothing in practice."""
    ctx = tls_context()
    assert len(ctx.get_ca_certs()) > 0


# ---------------------------------------------------------------------------
# The removed escape hatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["0", "false", "False", "no", "off", "disabled"])
def test_legacy_disable_flag_is_a_hard_error(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """``SOCKS5_SSL_VERIFY=0`` must fail startup, not downgrade the connection."""
    monkeypatch.setenv("SOCKS5_SSL_VERIFY", value)
    with pytest.raises(InsecureTlsConfigurationError) as excinfo:
        tls_context()
    message = str(excinfo.value)
    assert "cannot be disabled" in message
    assert "TLS_CA_BUNDLE" in message  # tells the operator the correct fix


def test_legacy_disable_flag_blocks_session_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOCKS5_PROXY", "socks5://[::1]:10811")
    monkeypatch.setenv("SOCKS5_SSL_VERIFY", "0")
    with pytest.raises(InsecureTlsConfigurationError):
        make_proxied_session()


@pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
def test_truthy_legacy_flag_is_tolerated(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """A leftover ``=1`` asks for the behaviour we already guarantee."""
    monkeypatch.setenv("SOCKS5_SSL_VERIFY", value)
    ctx = tls_context()
    assert ctx.verify_mode is ssl.CERT_REQUIRED


def test_no_code_path_returns_a_falsey_ssl_value() -> None:
    """Static guard: the module must not contain an ssl-disabling literal in executable code."""
    source = Path("engine/proxy.py").read_text(encoding="utf-8")
    # Remove docstrings and comments to only check executable code
    code_only = re.sub(r'""".*?"""', '', source, flags=re.DOTALL)
    code_only = re.sub(r"'''.*?'''", '', code_only, flags=re.DOTALL)
    code_only = re.sub(r'#.*$', '', code_only, flags=re.MULTILINE)
    for forbidden in ("ssl=False", "ssl_verify=False", "verify=False", "ssl=None"):
        assert forbidden not in code_only, (
            f"engine/proxy.py contains {forbidden!r} in executable code -- TLS verification must "
            f"never be disabled"
        )

def test_repo_is_free_of_ssl_disabling_calls() -> None:
    """Sweep the shipped package for re-introduced TLS downgrades in executable code."""
    offenders: list[str] = []
    for path in Path("engine").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        # Remove docstrings and comments to only check executable code
        code_only = re.sub(r'""".*?"""', '', text, flags=re.DOTALL)
        code_only = re.sub(r"'''.*?'''", '', code_only, flags=re.DOTALL)
        code_only = re.sub(r'#.*$', '', code_only, flags=re.MULTILINE)
        for forbidden in ("ssl=False", "ssl_verify=False", "verify_ssl=False"):
            for lineno, line in enumerate(code_only.splitlines(), start=1):
                if forbidden in line and "must never" not in line:
                    offenders.append(f"{path}:{lineno}: {line.strip()}")
    assert not offenders, "TLS verification disabled at:\n" + "\n".join(offenders)


def test_static_tls_check_script_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/check_tls_verification.py"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# ---------------------------------------------------------------------------
# CA bundle resolution
# ---------------------------------------------------------------------------


def test_explicit_ca_bundle_is_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The documented fix for a TLS-terminating proxy: trust its CA explicitly."""
    import certifi

    bundle = tmp_path / "vpn-root-ca.pem"
    bundle.write_text(Path(certifi.where()).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("TLS_CA_BUNDLE", str(bundle))

    settings = tls_settings()
    assert settings.ca_source == "TLS_CA_BUNDLE"
    assert settings.ca_path == str(bundle)
    assert settings.verify is True

    ctx = tls_context()
    assert ctx.verify_mode is ssl.CERT_REQUIRED
    assert len(ctx.get_ca_certs()) > 0


def test_ca_bundle_priority_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import certifi

    pem = Path(certifi.where()).read_text(encoding="utf-8")
    first = tmp_path / "first.pem"
    second = tmp_path / "second.pem"
    first.write_text(pem, encoding="utf-8")
    second.write_text(pem, encoding="utf-8")
    monkeypatch.setenv("TLS_CA_BUNDLE", str(first))
    monkeypatch.setenv("SSL_CERT_FILE", str(second))
    assert tls_settings().ca_path == str(first)


def test_ssl_cert_file_is_honoured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import certifi

    bundle = tmp_path / "ca.pem"
    bundle.write_text(Path(certifi.where()).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    assert tls_settings().ca_source == "SSL_CERT_FILE"


def test_missing_ca_bundle_path_is_a_hard_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A typo must not silently fall through to a different trust store."""
    monkeypatch.setenv("TLS_CA_BUNDLE", str(tmp_path / "absent.pem"))
    with pytest.raises(InsecureTlsConfigurationError, match="does not exist"):
        tls_context()


def test_ca_directory_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    capath = tmp_path / "certs"
    capath.mkdir()
    monkeypatch.setenv("TLS_CA_BUNDLE", str(capath))
    ctx = tls_context()
    assert ctx.verify_mode is ssl.CERT_REQUIRED


def test_default_source_is_a_real_trust_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = tls_settings()
    assert settings.ca_source in {"certifi", "system"}
    assert settings.verify is True


# ---------------------------------------------------------------------------
# Sessions carry the verifying context
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_direct_session_carries_verifying_context() -> None:
    session = make_proxied_session()
    try:
        connector = session.connector
        assert isinstance(connector, aiohttp.TCPConnector)
        assert not isinstance(connector, ProxyConnector)
        assert isinstance(connector._ssl, ssl.SSLContext)  # type: ignore[attr-defined]
        assert connector._ssl.verify_mode is ssl.CERT_REQUIRED  # type: ignore[attr-defined]
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_proxied_session_carries_verifying_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOCKS5_PROXY", "socks5://127.0.0.1:9999")
    session = make_proxied_session()
    try:
        connector = session.connector
        assert isinstance(connector, ProxyConnector)
        ctx = connector._ssl  # type: ignore[attr-defined]
        assert ctx is not False
        assert isinstance(ctx, ssl.SSLContext)
        assert ctx.verify_mode is ssl.CERT_REQUIRED
        assert ctx.check_hostname is True
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_proxied_session_uses_the_explicit_ca_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import certifi

    bundle = tmp_path / "ca.pem"
    bundle.write_text(Path(certifi.where()).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("SOCKS5_PROXY", "socks5://[::1]:10811")
    monkeypatch.setenv("TLS_CA_BUNDLE", str(bundle))
    session = make_proxied_session()
    try:
        ctx = session.connector._ssl  # type: ignore[attr-defined]
        assert isinstance(ctx, ssl.SSLContext)
        assert len(ctx.get_ca_certs()) > 0
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_env_files_do_not_disable_verification() -> None:
    """``.env`` / ``.env.example`` must not ship an active disable flag."""
    for name in (".env", ".env.example"):
        path = Path(name)
        if not path.exists():
            continue
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            if stripped.startswith("#") or "=" not in stripped:
                continue
            key, _, value = stripped.partition("=")
            if key.strip() == "SOCKS5_SSL_VERIFY":
                pytest.fail(
                    f"{name}:{lineno} sets SOCKS5_SSL_VERIFY={value!r}; TLS "
                    f"verification may not be disabled — use TLS_CA_BUNDLE"
                )
