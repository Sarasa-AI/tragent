"""Independent 15-minute trading architecture.

This package is a **separate system**, not a variation of the validated 4h
Architecture C/D stack. It deliberately imports nothing from the 4h strategy,
signal, regime, optimizer, backtest, or validation modules — see
``architectures_15m/README.md`` for the isolation contract and
``tests/test_15m_isolation.py`` for the enforced import check.

Everything here is offline research: features, a backtest engine, a
walk-forward optimizer, a gate, and a shift-validation leakage probe. Nothing
in this package touches a live or paper execution path, and nothing schedules
itself.
"""

from __future__ import annotations

TIMEFRAME = "15m"
BARS_PER_HOUR = 4
BARS_PER_DAY = 96
BARS_PER_YEAR = 365 * BARS_PER_DAY  # 35_040

__all__ = ["BARS_PER_DAY", "BARS_PER_HOUR", "BARS_PER_YEAR", "TIMEFRAME"]
