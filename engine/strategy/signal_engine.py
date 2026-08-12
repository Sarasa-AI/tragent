"""
Live market evaluation for the paper / execution heartbeat.

The Strategy Engine decides *when* and *what* to trade. Position sizing,
stops, and exits remain the sole responsibility of ``PositionManager``.

Proprietary entry logic is intentionally left as a structured placeholder:
indicators (ATR, ADX, +DI/−DI) are computed here so a later rule set can
emit an ``EntrySignal`` without changing the FSM wiring.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Sequence

import pandas as pd

from engine.indicators.adx import adx as adx_indicator
from engine.indicators.adx import minus_di, plus_di
from engine.indicators.atr import atr as atr_indicator
from engine.position_manager.models import PositionSide

logger = logging.getLogger(__name__)

_OHLCV_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class IndicatorSnapshot:
    """Latest closed-bar indicator values used by sizing / regime gates."""

    atr: Decimal
    adx: Decimal
    plus_di: Decimal
    minus_di: Decimal
    close: Decimal


@dataclass(frozen=True)
class EntrySignal:
    """
    Immutable entry instruction from the strategy layer.

    ``stop_distance`` is ATR × ``atr_multiplier`` — a *suggestion* for the
    RiskEngine. ``adx_value`` feeds ``RiskEngine.compute_confidence_multiplier``.
    """

    direction: PositionSide
    atr_value: Decimal
    stop_distance: Decimal
    adx_value: Decimal
    reason: str = ""


class SignalEngine:
    """
    Process live OHLCV windows and optionally emit an ``EntrySignal``.

    Parameters
    ----------
    atr_period / adx_period:
        Wilder periods for ATR and ADX.
    atr_multiplier:
        Multiplier applied to ATR for the suggested stop distance.
    adx_threshold:
        Minimum ADX for the placeholder trend filter (proprietary logic
        will replace this gate).
    """

    def __init__(
        self,
        *,
        atr_period: int = 14,
        adx_period: int = 14,
        atr_multiplier: Decimal = Decimal("2"),
        adx_threshold: Decimal = Decimal("25"),
    ) -> None:
        if atr_period < 1 or adx_period < 1:
            raise ValueError("indicator periods must be >= 1")
        if atr_multiplier <= 0:
            raise ValueError(f"atr_multiplier must be > 0, got {atr_multiplier}")
        if adx_threshold < 0:
            raise ValueError(f"adx_threshold must be >= 0, got {adx_threshold}")

        self.atr_period = atr_period
        self.adx_period = adx_period
        self.atr_multiplier = atr_multiplier
        self.adx_threshold = adx_threshold
        self._last_indicators: IndicatorSnapshot | None = None

    @property
    def last_indicators(self) -> IndicatorSnapshot | None:
        """Most recent successful indicator snapshot (or ``None``)."""
        return self._last_indicators

    def compute_indicators(
        self,
        ohlcv_data: pd.DataFrame | Sequence[Sequence[Any]],
    ) -> IndicatorSnapshot | None:
        """
        Compute ATR / ADX / DI on the given OHLCV window.

        Returns ``None`` when the window is too short or the latest bar
        still has NaN indicator values (warm-up).
        """
        df = self._to_dataframe(ohlcv_data)
        min_bars = max(self.atr_period + 1, 2 * self.adx_period)
        if len(df) < min_bars:
            logger.debug(
                "OHLCV warm-up: have=%s need=%s",
                len(df),
                min_bars,
            )
            self._last_indicators = None
            return None

        atr_series = atr_indicator(df, self.atr_period)
        adx_series = adx_indicator(df, self.adx_period)
        plus = plus_di(df, self.adx_period)
        minus = minus_di(df, self.adx_period)

        atr_raw = atr_series.iloc[-1]
        adx_raw = adx_series.iloc[-1]
        plus_raw = plus.iloc[-1]
        minus_raw = minus.iloc[-1]
        close_raw = df["close"].iloc[-1]

        if any(pd.isna(v) for v in (atr_raw, adx_raw, plus_raw, minus_raw, close_raw)):
            logger.debug("Indicators not ready (NaN on latest bar)")
            self._last_indicators = None
            return None

        if float(atr_raw) <= 0:
            logger.warning("ATR <= 0 on latest bar — skipping")
            self._last_indicators = None
            return None

        snapshot = IndicatorSnapshot(
            atr=Decimal(str(atr_raw)),
            adx=Decimal(str(adx_raw)),
            plus_di=Decimal(str(plus_raw)),
            minus_di=Decimal(str(minus_raw)),
            close=Decimal(str(close_raw)),
        )
        self._last_indicators = snapshot
        return snapshot

    def evaluate_market(
        self,
        ohlcv_data: pd.DataFrame | Sequence[Sequence[Any]],
    ) -> EntrySignal | None:
        """
        Evaluate the latest closed-bar window for an entry opportunity.

        Computes ATR (volatility) and ADX (trend strength), then applies
        the placeholder rule below. Replace the placeholder block with
        proprietary logic when ready — keep the ``EntrySignal`` contract.
        """
        indicators = self.compute_indicators(ohlcv_data)
        if indicators is None:
            return None

        stop_distance = indicators.atr * self.atr_multiplier

        # ------------------------------------------------------------------
        # PLACEHOLDER ENTRY LOGIC
        # Proprietary strategy rules go here. The structure below is a
        # conservative ADX + DI directional filter so the live wiring can
        # be exercised without hard-coding a mock LONG.
        # ------------------------------------------------------------------
        signal = self._placeholder_entry_rule(indicators, stop_distance)
        # ------------------------------------------------------------------

        if signal is not None:
            logger.info(
                "EntrySignal %s atr=%s stop_distance=%s adx=%s (%s)",
                signal.direction.value,
                signal.atr_value,
                signal.stop_distance,
                signal.adx_value,
                signal.reason,
            )
        else:
            logger.debug(
                "No entry: atr=%s adx=%s +DI=%s -DI=%s",
                indicators.atr,
                indicators.adx,
                indicators.plus_di,
                indicators.minus_di,
            )
        return signal

    def _placeholder_entry_rule(
        self,
        indicators: IndicatorSnapshot,
        stop_distance: Decimal,
    ) -> EntrySignal | None:
        """
        Temporary trend filter — replace with proprietary logic later.

        LONG  when ADX >= threshold and +DI > -DI
        SHORT when ADX >= threshold and -DI > +DI
        else  no signal
        """
        if indicators.adx < self.adx_threshold:
            return None

        if indicators.plus_di > indicators.minus_di:
            return EntrySignal(
                direction=PositionSide.LONG,
                atr_value=indicators.atr,
                stop_distance=stop_distance,
                adx_value=indicators.adx,
                reason=(
                    f"placeholder ADX={indicators.adx} >= {self.adx_threshold}, "
                    f"+DI > -DI"
                ),
            )

        if indicators.minus_di > indicators.plus_di:
            return EntrySignal(
                direction=PositionSide.SHORT,
                atr_value=indicators.atr,
                stop_distance=stop_distance,
                adx_value=indicators.adx,
                reason=(
                    f"placeholder ADX={indicators.adx} >= {self.adx_threshold}, "
                    f"-DI > +DI"
                ),
            )

        return None

    @staticmethod
    def _to_dataframe(
        ohlcv_data: pd.DataFrame | Sequence[Sequence[Any]],
    ) -> pd.DataFrame:
        if isinstance(ohlcv_data, pd.DataFrame):
            df = ohlcv_data.copy()
        else:
            rows = list(ohlcv_data)
            if not rows:
                return pd.DataFrame(columns=list(_OHLCV_COLUMNS))
            df = pd.DataFrame(rows, columns=list(_OHLCV_COLUMNS))

        missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
        if missing:
            raise ValueError(f"OHLCV missing columns: {missing}")

        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = df[col].astype(float)
        return df
