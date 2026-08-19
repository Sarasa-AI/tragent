"""Single source of truth for the leakage-validation feature shift.

Purpose
-------
A walk-forward result whose OOS expectancy *exceeds* its in-sample expectancy
(``wfo_efficiency > 1``) is statistically implausible for an honest strategy and
is flagged ``LEAKAGE_SUSPECT`` by the WFO consolidation step. The standard way
to test whether such a result is driven by look-ahead bias is to delay every
model input by one additional candle and re-run the identical optimization: if
the edge was real it degrades gracefully; if it came from information the bar
could not have known, it collapses.

``feature_shift`` is that delay, expressed in bars.

Contract
--------
``feature_shift=0`` (the default everywhere) MUST reproduce production
behaviour bit-for-bit — no shift is applied and no code path changes.

``feature_shift=n`` means every *derived* input observed on bar ``i`` is the
value that was derived for bar ``i - n``:

    shifted_feature[i] == original_feature[i - n]

Raw OHLCV is deliberately **not** shifted. Price is the observation the model
reacts to, not a model input feature; shifting it too would simply relabel the
bars and could not distinguish leakage from a timing offset. What is shifted:

===========================  ==================================================
Feature                      Shift site
===========================  ==================================================
ATR (sizing + trail)         ``engine.backtest.atr_engine.Backtester``
Donchian upper / lower band  ``engine.strategies.donchian_atr``
ADX                          ``engine.regime_filter.compute_regime_components``
EMA-200 direction flag       ``engine.regime_filter.compute_regime_components``
ATR volatility percentile    ``engine.regime_filter.compute_regime_components``
Regime mask (derived)        follows its three components
===========================  ==================================================

Because the regime mask is an element-wise threshold of its components,
shifting the components is equivalent to shifting the mask — the derived
feature inherits the delay automatically.

Warm-up is extended by ``feature_shift`` wherever it is applied so that the
extra leading NaNs introduced by the shift can never be consumed as signal.
"""

from __future__ import annotations

import pandas as pd

#: Production default — no shift, no behaviour change.
NO_SHIFT = 0

#: The shift used by the leakage validation harness (exactly one candle).
LEAKAGE_PROBE_SHIFT = 1


def validate_feature_shift(feature_shift: int, name: str = "feature_shift") -> int:
    """Return ``feature_shift`` as a non-negative int, or raise ``ValueError``."""
    shift = int(feature_shift)
    if shift < 0:
        raise ValueError(f"{name} must be >= 0, got {feature_shift}")
    return shift


def shift_feature(series: pd.Series, feature_shift: int) -> pd.Series:
    """Delay a derived feature by ``feature_shift`` bars.

    ``feature_shift=0`` returns the input object unchanged (identity, not a
    copy) so the production path pays nothing and stays byte-identical.
    """
    if feature_shift == 0:
        return series
    return series.shift(validate_feature_shift(feature_shift))


def shift_bool_feature(series: pd.Series, feature_shift: int) -> pd.Series:
    """Delay a boolean feature, filling the leading gap with ``False``.

    ``Series.shift`` on a ``bool`` dtype widens to ``object`` with ``NaN`` in
    the leading positions; those bars have no observable feature value, and for
    a gating flag "unknown" must read as "not permitted".
    """
    if feature_shift == 0:
        return series
    shifted = series.shift(validate_feature_shift(feature_shift))
    return shifted.fillna(False).astype(bool)


__all__ = [
    "LEAKAGE_PROBE_SHIFT",
    "NO_SHIFT",
    "shift_bool_feature",
    "shift_feature",
    "validate_feature_shift",
]
