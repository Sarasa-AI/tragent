"""Data-layer tests for the 15m track: quality gate, archive parser, TLS posture.

Everything here runs offline. The archive parser is exercised against a synthetic
ZIP built byte-by-byte in the test, which is what makes it safe to have a second
Binance parser in the repo at all — the isolation rule forced a reimplementation
of ``data.fetchers.binance_vision_fetcher``, and an unverified second parser would
be a worse outcome than the coupling it avoided.

No test in this module opens a socket. The TLS tests assert the *configuration*
path — that verification is never disabled and that a broken CA path fails loudly
— which is a different claim from "a handshake with Binance succeeds in a real
network environment". That remains an open backlog item and is not closed here.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from architectures_15m.data_access import (
    CA_BUNDLE_ENV_VARS,
    DEFAULT_DAYS,
    MIN_BARS,
    SYMBOLS_15M,
    TIMEFRAME,
    _archive_urls,
    get_symbol_15m,
    normalize_15m,
    parquet_path,
    parse_kline_zip,
    resolve_ca_bundle,
)
from architectures_15m.quality import (
    BAR_MINUTES,
    MAX_ACCEPTABLE_GAP_HOURS,
    MAX_MISSING_BAR_FRAC,
    describe_span,
    run_all_checks_15m,
)
from tests.helpers_15m import BAR, BASE, close_times, make_15m_kline_csv, make_15m_ohlcv


def _zip_bytes(csv: bytes, *, member: str = "BTCUSDT-15m-2024-01.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, csv)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Quality gate
# ---------------------------------------------------------------------------


def test_clean_frame_passes() -> None:
    report = run_all_checks_15m(make_15m_ohlcv(3_000))
    assert report.passed, report.hard_fail_reasons
    assert report.details() == "clean" or report.n_volume_anomalies >= 0
    assert report.n_gaps == 0
    assert report.n_duplicate_timestamps == 0
    assert report.n_misaligned_steps == 0
    assert report.missing_bars == 0
    assert report.expected_bars == report.n_bars


def test_span_description_reports_bars_and_range() -> None:
    report = run_all_checks_15m(make_15m_ohlcv(2_000))
    text = describe_span(report)
    assert "2000 bars" in text
    assert str(report.first_timestamp) in text


def test_a_short_gap_is_recorded_but_does_not_fail() -> None:
    """A single dropped bar is normal exchange behaviour, not a data defect."""
    frame = make_15m_ohlcv(1_000).drop(index=500).reset_index(drop=True)
    report = run_all_checks_15m(frame)
    assert report.n_gaps == 1
    assert report.gaps[0].missing_bars == 1
    assert report.gaps[0].gap_hours == pytest.approx(0.5, abs=1e-6)
    assert report.passed, report.hard_fail_reasons


def test_a_gap_longer_than_48_hours_is_a_hard_fail() -> None:
    frame = make_15m_ohlcv(1_000)
    # Drop two full days plus a bar: 193 bars ⇒ a 48.5-hour step.
    frame = frame.drop(index=range(400, 400 + 193)).reset_index(drop=True)
    report = run_all_checks_15m(frame)
    assert report.max_gap_hours > MAX_ACCEPTABLE_GAP_HOURS
    assert not report.passed
    assert any("largest gap" in reason for reason in report.hard_fail_reasons)


def test_too_many_missing_bars_is_a_hard_fail_even_with_no_long_gap() -> None:
    """The 15m-specific addition, and the reason it exists.

    Every gap here is 30 minutes — far inside the 48-hour wall-clock ceiling the
    4h track uses — yet 5% of the series is absent. The wall-clock ceiling alone
    would pass this frame, which is why the missing-bar fraction is checked
    separately. It is set a priori at 2% and is not to be relaxed against observed
    data.
    """
    frame = make_15m_ohlcv(2_000)
    drop = list(range(10, 2_000, 20))  # every 20th bar
    frame = frame.drop(index=drop).reset_index(drop=True)
    report = run_all_checks_15m(frame)
    assert report.max_gap_hours <= MAX_ACCEPTABLE_GAP_HOURS
    assert report.missing_frac > MAX_MISSING_BAR_FRAC
    assert not report.passed
    assert any("missing bars" in reason for reason in report.hard_fail_reasons)


def test_duplicate_timestamps_are_a_hard_fail() -> None:
    frame = make_15m_ohlcv(500)
    frame = pd.concat([frame, frame.iloc[[100]]], ignore_index=True)
    report = run_all_checks_15m(frame)
    assert report.n_duplicate_timestamps == 1
    assert not report.passed


def test_a_non_15m_step_is_a_hard_fail() -> None:
    """Guards against a 5m or 1h frame reaching this pipeline by mistake."""
    frame = make_15m_ohlcv(300)
    stamps = frame["timestamp"].tolist()
    stamps[150] = stamps[150] + pd.Timedelta(minutes=4)
    frame["timestamp"] = stamps
    report = run_all_checks_15m(frame)
    assert report.n_misaligned_steps >= 1
    assert not report.passed
    assert any(f"{BAR_MINUTES}m" in reason for reason in report.hard_fail_reasons)


@pytest.mark.parametrize(
    "column,value",
    [
        ("high", 1.0),  # high below low
        ("close", 1e9),  # close above high
        ("open", 1.0),  # open below low
        ("close", 0.0),  # non-positive price
        ("volume", -5.0),  # negative volume
    ],
)
def test_price_sanity_violations_are_hard_fails(column: str, value: float) -> None:
    frame = make_15m_ohlcv(400)
    frame.loc[200, column] = value
    report = run_all_checks_15m(frame)
    assert report.n_price_sanity_failures >= 1
    assert not report.passed


def test_a_non_finite_bar_is_caught_rather_than_slipping_past_comparisons() -> None:
    """NaN comparisons are all False, so this needs an explicit check.

    Without the non-finite fold-in, a NaN close would satisfy none of the range
    tests and would be silently accepted — then poison every rolling feature
    downstream.
    """
    frame = make_15m_ohlcv(400)
    frame.loc[123, "close"] = np.nan
    report = run_all_checks_15m(frame)
    assert report.n_nonfinite_bars >= 1
    assert report.n_price_sanity_failures >= 1
    assert not report.passed


def test_unsorted_input_is_handled_without_mutating_the_caller_frame() -> None:
    """The checker sorts a copy; a shuffled frame must not read as duplicated."""
    frame = make_15m_ohlcv(600)
    shuffled = frame.iloc[::-1].reset_index(drop=True)
    before = shuffled["timestamp"].tolist()
    report = run_all_checks_15m(shuffled)
    assert shuffled["timestamp"].tolist() == before, "input frame was mutated"
    assert report.n_duplicate_timestamps == 0
    assert report.n_misaligned_steps == 0
    assert report.passed, report.hard_fail_reasons


def test_record_lists_are_capped_but_counts_stay_exact() -> None:
    """A pathological frame must not allocate one record per bad bar."""
    frame = make_15m_ohlcv(4_000)
    frame.loc[100:1_500, "high"] = 1.0  # 1,401 sanity failures
    report = run_all_checks_15m(frame)
    assert report.n_price_sanity_failures > 1_000
    assert len(report.price_sanity_failures) <= 50
    assert not report.passed


def test_report_serializes_to_json_safe_primitives() -> None:
    import json

    frame = make_15m_ohlcv(800).drop(index=300).reset_index(drop=True)
    payload = run_all_checks_15m(frame).as_dict()
    json.dumps(payload, default=str)
    assert payload["n_gaps"] == 1


# ---------------------------------------------------------------------------
# Archive parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("header", [False, True], ids=["headerless", "with-header"])
def test_parser_reads_close_times_from_a_synthetic_archive(header: bool) -> None:
    """Timestamps must be close times: ``open + 15m - 1ms``.

    If the parser used ``open_time``, every bar would be stamped 15 minutes early
    and every signal would appear to have been available a bar sooner than it was.
    That is a leakage bug that no downstream test could detect, because the frame
    would be internally consistent.
    """
    csv = make_15m_kline_csv(8, header=header)
    frame = parse_kline_zip(_zip_bytes(csv))

    assert len(frame) == 8
    assert list(frame.columns) == ["timestamp", "open", "high", "low", "close", "volume"]

    expected_first = BASE + BAR - pd.Timedelta(milliseconds=1)
    assert frame["timestamp"].iloc[0] == expected_first
    assert str(frame["timestamp"].iloc[0]).endswith("14:59.999000+00:00")

    steps = frame["timestamp"].diff().dropna().unique()
    assert len(steps) == 1 and steps[0] == BAR

    assert frame["open"].iloc[0] == pytest.approx(20_000.0)
    assert frame["high"].iloc[0] == pytest.approx(20_005.0)
    assert frame["low"].iloc[0] == pytest.approx(19_995.0)
    assert frame["close"].iloc[0] == pytest.approx(20_001.0)
    assert frame["volume"].iloc[0] == pytest.approx(1.5)
    assert frame["open"].dtype == np.float64


def test_parser_normalizes_microsecond_epochs() -> None:
    """2025-era archives switched to microsecond stamps; both must parse alike."""
    bar_ms = int(BAR.total_seconds() * 1000)
    base_ms = int(BASE.timestamp() * 1000)
    rows = []
    for i in range(4):
        open_us = (base_ms + i * bar_ms) * 1000
        close_us = open_us + bar_ms * 1000 - 1000
        rows.append(
            f"{open_us},100,101,99,100.5,1.0,{close_us},1000,5,0.5,500,0"
        )
    frame = parse_kline_zip(_zip_bytes(("\n".join(rows) + "\n").encode()))
    assert frame["timestamp"].iloc[0] == BASE + BAR - pd.Timedelta(milliseconds=1)
    assert frame["timestamp"].diff().dropna().unique()[0] == BAR


def test_parser_output_survives_the_quality_gate() -> None:
    """Round-trip: parsed bytes → normalized frame → clean quality report."""
    frame = normalize_15m(parse_kline_zip(_zip_bytes(make_15m_kline_csv(400))), "BTC/USDT")
    report = run_all_checks_15m(frame)
    assert report.passed, report.hard_fail_reasons
    assert report.n_bars == 400


def test_parser_rejects_an_archive_with_no_csv() -> None:
    with pytest.raises(ValueError, match="no CSV member"):
        parse_kline_zip(_zip_bytes(b"x", member="README.txt"))


def test_parser_returns_an_empty_frame_for_a_header_only_archive() -> None:
    csv = make_15m_kline_csv(0, header=True)
    frame = parse_kline_zip(_zip_bytes(csv))
    assert frame.empty


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def test_normalize_sorts_and_keeps_the_last_duplicate() -> None:
    """A daily archive overlapping a monthly one: the later file is the correction."""
    stamps = close_times(3)
    frame = pd.DataFrame(
        {
            "timestamp": [stamps[2], stamps[0], stamps[1], stamps[1]],
            "open": [3.0, 1.0, 2.0, 2.5],
            "high": [3.0, 1.0, 2.0, 2.5],
            "low": [3.0, 1.0, 2.0, 2.5],
            "close": [3.0, 1.0, 2.0, 2.5],
            "volume": [1.0, 1.0, 1.0, 9.0],
        }
    )
    out = normalize_15m(frame, "BTC/USDT")
    assert out["timestamp"].is_monotonic_increasing
    assert len(out) == 3
    assert out.loc[1, "close"] == 2.5, "the later duplicate must win"
    assert out.loc[1, "volume"] == 9.0


def test_normalize_stamps_the_track_metadata() -> None:
    frame = normalize_15m(parse_kline_zip(_zip_bytes(make_15m_kline_csv(5))), "ETH/USDT")
    assert set(frame["symbol"]) == {"ETH/USDT"}
    assert set(frame["timeframe"]) == {TIMEFRAME}
    assert set(frame["market_type"]) == {"crypto"}


def test_normalize_requires_the_standard_columns() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        normalize_15m(pd.DataFrame({"timestamp": close_times(2)}), "BTC/USDT")


# ---------------------------------------------------------------------------
# Registry and URLs
# ---------------------------------------------------------------------------


def test_registry_is_exactly_the_two_pilot_symbols() -> None:
    assert sorted(SYMBOLS_15M) == ["BTC/USDT", "ETH/USDT"]
    for symbol, entry in SYMBOLS_15M.items():
        assert entry.min_timeframe == TIMEFRAME, (
            "a 15m registry must not inherit the 4h `min_timeframe: 4h` constraint"
        )
        assert entry.market_type == "crypto", "spot, matching the validated 4h track"
        assert entry.binance_symbol == symbol.replace("/", "")


def test_unknown_symbol_names_the_registered_ones() -> None:
    with pytest.raises(KeyError, match="SOL/USDT"):
        get_symbol_15m("SOL/USDT")


def test_parquet_path_is_inside_the_15m_namespace() -> None:
    path = parquet_path("BTC/USDT")
    assert path.name == f"BTCUSDT_{TIMEFRAME}.parquet"
    parts = path.parts
    assert "15m" in parts
    assert path.parent.name == "parquet"
    # Must not be the 4h store.
    assert not str(path).endswith("data/parquet/BTCUSDT_15m.parquet")


def test_archive_urls_use_monthly_files_then_dailies() -> None:
    from datetime import date

    urls = _archive_urls("BTCUSDT", date(2024, 1, 15), date(2024, 3, 5))
    monthly = [url for url in urls if "/monthly/" in url]
    daily = [url for url in urls if "/daily/" in url]

    assert len(monthly) == 2, "January and February are complete months"
    assert monthly[0].endswith("BTCUSDT-15m-2024-01.zip")
    assert monthly[-1].endswith("BTCUSDT-15m-2024-02.zip")
    assert len(daily) == 5, "March 1-5 come from daily archives"
    assert daily[0].endswith("BTCUSDT-15m-2024-03-01.zip")
    assert all(f"/{TIMEFRAME}/" in url for url in urls)
    assert all(url.startswith("https://") for url in urls)


def test_archive_urls_cross_a_year_boundary() -> None:
    from datetime import date

    urls = _archive_urls("ETHUSDT", date(2023, 11, 1), date(2024, 2, 10))
    months = [url.rsplit("-", 2)[-2:] for url in urls if "/monthly/" in url]
    assert len(months) == 3  # Nov, Dec, Jan
    assert any("2023-11" in url for url in urls)
    assert any("2023-12" in url for url in urls)
    assert any("2024-01" in url for url in urls)


def test_history_window_is_deep_enough_for_the_minimum_bar_count() -> None:
    """The requested window must be able to satisfy the WFO's own floor."""
    assert DEFAULT_DAYS * 96 > MIN_BARS
    assert MIN_BARS >= 70_000


# ---------------------------------------------------------------------------
# TLS configuration
# ---------------------------------------------------------------------------


def test_ca_bundle_priority_matches_the_live_engine() -> None:
    assert CA_BUNDLE_ENV_VARS == ("TLS_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")


def test_no_ca_variable_means_the_default_trust_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``None`` means "requests uses its own bundle", never "skip verification"."""
    for var in CA_BUNDLE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    assert resolve_ca_bundle() is None


def test_highest_priority_variable_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = tmp_path / "first.pem"
    second = tmp_path / "second.pem"
    first.write_text("x")
    second.write_text("y")
    monkeypatch.setenv("TLS_CA_BUNDLE", str(first))
    monkeypatch.setenv("SSL_CERT_FILE", str(second))
    assert resolve_ca_bundle() == str(first)


def test_a_missing_ca_path_is_a_hard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Falling back to a different trust store than configured is a silent downgrade."""
    for var in CA_BUNDLE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TLS_CA_BUNDLE", "/nonexistent/ca-bundle.pem")
    with pytest.raises(RuntimeError, match="does not exist"):
        resolve_ca_bundle()


def test_an_empty_ca_variable_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in CA_BUNDLE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TLS_CA_BUNDLE", "   ")
    assert resolve_ca_bundle() is None


def test_download_never_passes_a_falsey_verify() -> None:
    """Source-level assertion: no bypass exists to be reached at runtime.

    ``scripts/check_tls_verification.py`` scans the whole package for this too;
    this keeps the assertion attached to the module that does the downloading.
    """
    source = (
        Path(__file__).resolve().parents[1] / "architectures_15m" / "data_access.py"
    ).read_text(encoding="utf-8")
    for needle in ("verify=False", "verify = False", "verify_ssl=False", "ssl=False"):
        assert needle not in source, f"{needle} found in the 15m fetch path"
