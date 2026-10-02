"""Storage namespace for the 15m architecture — separate from every 4h path.

Nothing in this module may resolve to a path the 4h system reads or writes.
``assert_isolated_from_4h`` is called at import time so a future edit that
points a 15m path at 4h state fails loudly instead of silently merging the two
systems' state.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: All 15m market data, caches, and any future paper-trading state.
DATA_DIR = ROOT / "data" / "15m"
PARQUET_DIR = DATA_DIR / "parquet"
FETCH_CACHE_DIR = DATA_DIR / "cache" / "binance_vision"

#: All 15m reports and logs.
REPORT_DIR = ROOT / "reports" / "15m"
SHIFT_REPORT_DIR = REPORT_DIR / "shift_validation"
WFO_REPORT_DIR = REPORT_DIR / "wfo"

#: Reserved for a future 15m paper engine. Created only when something writes
#: to it; declared here so it can never collide with ``data/paper_state.json``.
PAPER_STATE_PATH = DATA_DIR / "paper_state_15m.json"

#: Paths this track must never read or write. Two kinds:
#:
#: * State owned by the validated 4h system.
#: * ``data/untested_15m_run``, a quarantined artifact from a legacy paper path
#:   whose candle timeframe is not trusted. It is named "15m", so a future
#:   convenience glob could plausibly pick it up; that must fail loudly. No
#:   report from this track may cite it as performance.
_FORBIDDEN_4H_PATHS = (
    ROOT / "data" / "parquet",
    ROOT / "data" / "paper_state.json",
    ROOT / "data" / "risk_state.json",
    ROOT / "data" / "untested_15m_run",
    ROOT / "artifacts" / "wfo",
    ROOT / "configs",
)

_OWNED_PATHS = (
    DATA_DIR,
    PARQUET_DIR,
    FETCH_CACHE_DIR,
    REPORT_DIR,
    SHIFT_REPORT_DIR,
    WFO_REPORT_DIR,
    PAPER_STATE_PATH,
)


def assert_isolated_from_4h() -> None:
    """Fail if any 15m path is, or lives inside, a 4h-owned path."""
    for owned in _OWNED_PATHS:
        for forbidden in _FORBIDDEN_4H_PATHS:
            if owned == forbidden or forbidden in owned.parents:
                raise RuntimeError(
                    f"15m path {owned} collides with 4h-owned path {forbidden}; "
                    "the two systems' state must stay disjoint"
                )


def ensure_dirs() -> None:
    """Create the 15m directory tree. Never touches a 4h directory."""
    assert_isolated_from_4h()
    for directory in (
        DATA_DIR,
        PARQUET_DIR,
        FETCH_CACHE_DIR,
        REPORT_DIR,
        SHIFT_REPORT_DIR,
        WFO_REPORT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


assert_isolated_from_4h()
