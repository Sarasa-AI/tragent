"""15m OHLCV acquisition and caching for the isolated 15m track.

Own symbol registry — and why
-----------------------------
This module deliberately does **not** read ``data/config/symbols.yaml``. Every
crypto entry there declares ``min_timeframe: 4h``, which is precisely the kind of
"timeframe-specific constant baked in from the 4h system" that the isolation rule
excludes from sharing: a 15m track cannot take its symbol metadata from a file
that declares 15m to be below the supported minimum. The registry here is three
fields per symbol, so duplicating it costs almost nothing and buys complete
decoupling — edits to the 4h symbol list (such as the Phase One diversification
candidates) cannot reach this track, and edits here cannot reach the 4h engine.

Own fetch path — and why
------------------------
``data.fetchers.BinanceVisionFetcher`` would otherwise be reusable: it takes
``timeframe`` as an argument and hard-codes no lookbacks. But it resolves symbols
through ``data.config.get_symbol_config``, so reusing it would drag the shared
registry back in. The download and parse are reimplemented here instead. The
parse is pinned by an offline test against a synthetic archive with known bytes,
so the second parser is verified rather than merely assumed to agree.

Storage
-------
Flat parquet under ``data/15m/parquet/`` (see ``architectures_15m.paths``), never
the 4h ``data/parquet`` tree and never the quarantined
``data/untested_15m_run/``. Download cache lives under ``data/15m/cache/``.

TLS
---
Certificate verification is always on. ``verify`` is never set to a false value
anywhere in this module. When one of the project's CA-bundle environment
variables is set, its path is resolved and passed through explicitly, in the same
priority order the live engine uses (``TLS_CA_BUNDLE`` → ``SSL_CERT_FILE`` →
``REQUESTS_CA_BUNDLE``); a variable that points at a nonexistent file is a hard
error rather than a silent fallback to a different trust store. With none set,
``requests`` uses its own bundled trust store with verification enabled.

Note that a successful download here is **not** closure of the outstanding
real-environment TLS backlog item: this reaches a public static archive over
plain HTTPS, not an authenticated Binance REST/WebSocket endpoint.
"""

from __future__ import annotations

import io
import logging
import os
import time
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from architectures_15m import BARS_PER_DAY
from architectures_15m.paths import FETCH_CACHE_DIR, PARQUET_DIR, ensure_dirs

logger = logging.getLogger(__name__)

TIMEFRAME = "15m"

BASE_URL = "https://data.binance.vision/data/spot"

#: Spot klines, matching the market the validated 4h track uses. Not futures.
MARKET_TYPE = "crypto"

_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]

#: CA-bundle variables, highest priority first. Same order as ``engine.proxy``.
CA_BUNDLE_ENV_VARS: tuple[str, ...] = (
    "TLS_CA_BUNDLE",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
)


@dataclass(frozen=True)
class Symbol15m:
    """Everything this track needs to know about a tradable symbol."""

    symbol: str
    binance_symbol: str
    market_type: str = MARKET_TYPE
    min_timeframe: str = TIMEFRAME


#: Pilot universe. Exactly two symbols, by instruction. Adding an entry here
#: registers a data source and nothing else — a symbol earns standing only from
#: its own WFO gate and shift-probe outcome.
SYMBOLS_15M: dict[str, Symbol15m] = {
    "BTC/USDT": Symbol15m(symbol="BTC/USDT", binance_symbol="BTCUSDT"),
    "ETH/USDT": Symbol15m(symbol="ETH/USDT", binance_symbol="ETHUSDT"),
}

#: History window for the pilot, in days.
#:
#: Binance spot 15m reaches back to 2017 for BTC, but the early years are a
#: materially different microstructure — thinner books and wider spreads at the
#: 15-minute scale. The cost model in ``architectures_15m.costs`` is calibrated to
#: current liquidity, so applying it to 2018 bars would understate the cost of
#: trading them and flatter the strategy on exactly the data where it is least
#: verifiable. Four years still spans the 2022 bear market, the 2023 recovery and
#: the 2024-25 advance, which is regime variety enough for a walk-forward.
DEFAULT_DAYS = 1460

#: Refuse to run a WFO on less than this. Five anchored folds over a 2,880-bar
#: volatility window need real length; 70k bars is ~2 years.
MIN_BARS = 70_000

REQUIRED_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")


class DataUnavailableError(RuntimeError):
    """Raised when a symbol cannot be assembled to the required depth."""


def get_symbol_15m(symbol: str) -> Symbol15m:
    try:
        return SYMBOLS_15M[symbol]
    except KeyError:
        raise KeyError(
            f"{symbol!r} is not registered in architectures_15m.data_access."
            f" Known: {sorted(SYMBOLS_15M)}"
        ) from None


def resolve_ca_bundle() -> str | None:
    """Return an explicit CA-bundle path, or ``None`` for the default trust store.

    Verification is on in either case. A variable that names a missing path
    raises, because falling back to a different trust store than the operator
    configured is a silent downgrade.
    """
    for var in CA_BUNDLE_ENV_VARS:
        raw = (os.getenv(var) or "").strip()
        if not raw:
            continue
        path = Path(raw).expanduser()
        if not path.exists():
            raise RuntimeError(
                f"{var}={raw!r} does not exist. A missing CA bundle would "
                f"silently fall back to a different trust store; fix the path "
                f"or unset {var}."
            )
        return str(path)
    return None


def parquet_path(symbol: str) -> Path:
    """Flat cache location for one symbol's 15m frame."""
    return PARQUET_DIR / f"{symbol.replace('/', '')}_{TIMEFRAME}.parquet"


def normalize_15m(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Sort, de-duplicate and type-normalize a raw 15m frame.

    ``timestamp`` is the candle's **close** time in UTC, matching the project-wide
    contract. Duplicates keep the last occurrence, as the 4h normalizer does:
    Binance's daily archives can overlap a monthly file at a month boundary, and
    the later file is the corrected one.
    """
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    out = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        out[column] = pd.to_numeric(out[column], errors="raise").astype(np.float64)
    out["symbol"] = symbol
    out["market_type"] = MARKET_TYPE
    out["timeframe"] = TIMEFRAME
    out = (
        out.sort_values("timestamp", kind="mergesort")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )
    return out


def parse_kline_zip(content: bytes) -> pd.DataFrame:
    """Parse one Binance kline ZIP into a close-time-indexed OHLCV frame.

    Newer archives carry a header row and microsecond ``close_time`` values;
    older ones have neither. Both are handled: the header is detected by trying to
    coerce the first row's ``open_time``, and microsecond stamps are detected by
    magnitude. A 15m candle's ``close_time`` is ``open_time + 15m - 1ms``, so the
    resulting timestamps land on ``:14:59.999``-style values — that is the
    intended close-time convention, not an off-by-one.
    """
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not names:
            raise ValueError("kline archive contains no CSV member")
        with archive.open(names[0]) as handle:
            raw = pd.read_csv(handle, header=None, names=_KLINE_COLUMNS)

    if not raw.empty and pd.to_numeric(raw["open_time"].iloc[:1], errors="coerce").isna().all():
        raw = raw.iloc[1:].reset_index(drop=True)
    if raw.empty:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS))

    close_stamp = pd.to_numeric(raw["close_time"], errors="raise").astype("int64")
    # Microsecond epochs appeared in 2025-era archives; normalize to ms.
    if close_stamp.max() > 1e15:
        close_stamp = close_stamp // 1000

    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(close_stamp, unit="ms", utc=True),
            "open": raw["open"].astype(np.float64),
            "high": raw["high"].astype(np.float64),
            "low": raw["low"].astype(np.float64),
            "close": raw["close"].astype(np.float64),
            "volume": raw["volume"].astype(np.float64),
        }
    )


def _archive_urls(binance_symbol: str, start: date, end: date) -> list[str]:
    """Monthly archives for complete months, then dailies for the current month."""
    urls: list[str] = []
    current_month_start = date(end.year, end.month, 1)

    cursor = date(start.year, start.month, 1)
    while cursor < current_month_start:
        month = cursor.strftime("%Y-%m")
        urls.append(
            f"{BASE_URL}/monthly/klines/{binance_symbol}/{TIMEFRAME}/"
            f"{binance_symbol}-{TIMEFRAME}-{month}.zip"
        )
        cursor = (
            date(cursor.year + 1, 1, 1)
            if cursor.month == 12
            else date(cursor.year, cursor.month + 1, 1)
        )

    day = max(start, current_month_start)
    while day <= end:
        urls.append(
            f"{BASE_URL}/daily/klines/{binance_symbol}/{TIMEFRAME}/"
            f"{binance_symbol}-{TIMEFRAME}-{day.isoformat()}.zip"
        )
        day += timedelta(days=1)

    return urls


def _download(
    url: str,
    *,
    cache_dir: Path,
    verify: str | None,
    max_retries: int,
    retry_delay: float,
) -> bytes | None:
    """Fetch one archive, cached on disk. ``None`` means 404 — a normal miss."""
    cache_path = cache_dir / url.rsplit("/", 1)[-1]
    if cache_path.exists():
        return cache_path.read_bytes()

    kwargs: dict[str, object] = {"timeout": 60}
    if verify is not None:
        kwargs["verify"] = verify

    for attempt in range(max_retries):
        try:
            response = requests.get(url, **kwargs)  # type: ignore[arg-type]
            if response.status_code == 404:
                logger.debug("not published (skip): %s", url)
                return None
            response.raise_for_status()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(response.content)
            return response.content
        except requests.RequestException as exc:
            logger.warning(
                "download attempt %d/%d failed for %s: %s",
                attempt + 1,
                max_retries,
                url,
                exc,
            )
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (2**attempt))

    logger.error("failed to download after %d attempts: %s", max_retries, url)
    return None


def fetch_15m(
    symbol: str,
    *,
    days: int = DEFAULT_DAYS,
    end: date | None = None,
    cache_dir: Path | None = None,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    progress: object = None,
) -> pd.DataFrame:
    """Download and assemble one symbol's 15m history."""
    entry = get_symbol_15m(symbol)
    ensure_dirs()
    cache_dir = Path(cache_dir) if cache_dir is not None else FETCH_CACHE_DIR
    verify = resolve_ca_bundle()

    end_date = end or datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days)
    urls = _archive_urls(entry.binance_symbol, start_date, end_date)

    log = progress if callable(progress) else None
    if log:
        log(f"{symbol}: {len(urls)} archives to assemble ({start_date} .. {end_date})")

    frames: list[pd.DataFrame] = []
    fetched = 0
    for index, url in enumerate(urls, start=1):
        content = _download(
            url,
            cache_dir=cache_dir,
            verify=verify,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        if content is None:
            continue
        frame = parse_kline_zip(content)
        if not frame.empty:
            frames.append(frame)
            fetched += 1
        if log and index % 25 == 0:
            log(f"  {symbol}: {index}/{len(urls)} archives, {fetched} with data")

    if not frames:
        raise DataUnavailableError(f"{symbol}: no 15m archives could be retrieved")

    combined = normalize_15m(pd.concat(frames, ignore_index=True), symbol)

    lower = pd.Timestamp(start_date, tz="UTC")
    upper = pd.Timestamp(
        datetime.combine(end_date, datetime.max.time()), tz="UTC"
    )
    combined = combined[
        (combined["timestamp"] >= lower) & (combined["timestamp"] <= upper)
    ].reset_index(drop=True)

    if log:
        span_days = len(combined) / BARS_PER_DAY
        log(f"{symbol}: assembled {len(combined)} bars (~{span_days:.0f}d)")
    return combined


def load_15m(
    symbol: str,
    *,
    days: int = DEFAULT_DAYS,
    min_bars: int = MIN_BARS,
    force_refresh: bool = False,
    progress: object = None,
) -> pd.DataFrame:
    """Return one symbol's 15m frame, from local parquet when it is deep enough.

    Raises :class:`DataUnavailableError` rather than returning a short frame: a
    WFO on insufficient history is not a weaker result, it is a meaningless one.
    """
    log = progress if callable(progress) else None
    path = parquet_path(symbol)

    if not force_refresh and path.exists():
        cached = pd.read_parquet(path, engine="pyarrow")
        if len(cached) >= min_bars:
            if log:
                log(f"{symbol}: reusing {path} ({len(cached)} bars)")
            return cached.reset_index(drop=True)
        if log:
            log(f"{symbol}: cached frame too short ({len(cached)} < {min_bars}); refetching")

    frame = fetch_15m(symbol, days=days, progress=progress)
    if len(frame) < min_bars:
        raise DataUnavailableError(
            f"{symbol}: assembled only {len(frame)} bars, below the {min_bars} "
            f"required for a valid 15m walk-forward"
        )

    ensure_dirs()
    frame.to_parquet(path, engine="pyarrow", index=False)
    if log:
        log(f"{symbol}: wrote {path}")
    return frame


__all__ = [
    "CA_BUNDLE_ENV_VARS",
    "DEFAULT_DAYS",
    "MIN_BARS",
    "REQUIRED_COLUMNS",
    "SYMBOLS_15M",
    "TIMEFRAME",
    "DataUnavailableError",
    "Symbol15m",
    "fetch_15m",
    "get_symbol_15m",
    "load_15m",
    "normalize_15m",
    "parquet_path",
    "parse_kline_zip",
    "resolve_ca_bundle",
]
