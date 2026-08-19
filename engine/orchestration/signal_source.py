"""Live signal source driven by the strategy's WFO-validated parameters.

The legacy heartbeat evaluated a placeholder ADX/+DI rule that bore no relation
to the Donchian breakout architecture the walk-forward optimization actually
validated. Combined with a hardcoded 15m timeframe, the live path shared almost
nothing with the backtested one.

``DonchianAtrSignalSource`` closes that gap by evaluating the *same*
``DonchianAtrStrategy`` the backtester uses, constructed from the same
configuration object that startup validated against the WFO artifact. The
signal a live bar produces is therefore the signal the optimizer measured.

Bar discipline
--------------
Only *closed* bars are evaluated. Exchange OHLCV endpoints return the forming
candle as the last element; acting on it is look-ahead in live trading and would
also make the live path disagree with the backtest, which fills at the next
open. ``drop_forming_bar=True`` (the default) discards it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol, Sequence, runtime_checkable

import pandas as pd

from engine.indicators.adx import adx as adx_indicator
from engine.indicators.atr import atr as atr_indicator
from engine.position_manager.models import PositionSide
from engine.strategies.base import Signal
from engine.strategies.donchian_atr import DonchianAtrStrategy

logger = logging.getLogger(__name__)

_OHLCV_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class EngineSignal:
    """Entry instruction handed to the position manager.

    ``stop_distance`` is ATR × ``atr_mult_sl`` using the *validated* multiplier,
    so live risk per trade matches the backtested risk per trade.
    """

    direction: PositionSide
    atr_value: Decimal
    stop_distance: Decimal
    adx_value: Decimal
    close: Decimal
    bar_timestamp: pd.Timestamp | None = None
    reason: str = ""


@runtime_checkable
class SignalSource(Protocol):
    """What ``Engine`` needs from a signal producer."""

    def evaluate(
        self, ohlcv: pd.DataFrame | Sequence[Sequence[Any]]
    ) -> EngineSignal | None: ...

    def latest_atr(
        self, ohlcv: pd.DataFrame | Sequence[Sequence[Any]]
    ) -> Decimal | None: ...

    def warmup_bars(self) -> int: ...


def to_dataframe(
    ohlcv: pd.DataFrame | Sequence[Sequence[Any]],
) -> pd.DataFrame:
    """Normalize ccxt-style OHLCV rows or a DataFrame into a typed frame."""
    if isinstance(ohlcv, pd.DataFrame):
        df = ohlcv.copy()
    else:
        rows = list(ohlcv)
        if not rows:
            return pd.DataFrame(columns=list(_OHLCV_COLUMNS))
        df = pd.DataFrame(rows, columns=list(_OHLCV_COLUMNS))

    missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
    if missing:
        raise ValueError(f"OHLCV missing columns: {missing}")
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = df[col].astype(float)
    if "timestamp" in df.columns:
        df["timestamp"] = _to_utc_timestamps(df["timestamp"])
    return df.reset_index(drop=True)


def _to_utc_timestamps(column: pd.Series) -> pd.Series:
    """Parse a timestamp column that may be datetimes, epoch ms, or strings.

    ccxt returns epoch milliseconds; fixtures and parquet frames carry real
    datetimes; hand-written configs occasionally carry ISO strings. Guessing
    wrong shifts every bar by decades, so the integer case is handled explicitly
    and everything else is left to pandas' parser.
    """
    if pd.api.types.is_datetime64_any_dtype(column):
        return pd.to_datetime(column, utc=True)
    if pd.api.types.is_numeric_dtype(column):
        return pd.to_datetime(column, utc=True, unit="ms")
    return pd.to_datetime(column, utc=True)


class DonchianAtrSignalSource:
    """Evaluate the validated Donchian + regime architecture on a live window."""

    def __init__(
        self,
        *,
        donchian_period: int,
        atr_period: int,
        atr_mult_sl: float,
        rr: float,
        side: str,
        adx_threshold: float,
        vol_percentile_min: float,
        exit_mode: str,
        atr_mult_trail: float | None,
        adx_period: int = 14,
        ema_period: int = 200,
        vol_lookback: int = 100,
        use_regime_filter: bool = True,
        drop_forming_bar: bool = True,
    ) -> None:
        self.strategy = DonchianAtrStrategy(
            donchian_period=int(donchian_period),
            atr_period=int(atr_period),
            atr_mult_sl=float(atr_mult_sl),
            rr=float(rr),
            side=str(side),
            adx_threshold=float(adx_threshold),
            vol_percentile_min=float(vol_percentile_min),
            adx_period=int(adx_period),
            ema_period=int(ema_period),
            vol_lookback=int(vol_lookback),
            use_regime_filter=bool(use_regime_filter),
            exit_mode=str(exit_mode),
            atr_mult_trail=float(atr_mult_trail or 2.0),
        )
        self.atr_period = int(atr_period)
        self.atr_mult_sl = float(atr_mult_sl)
        self.adx_period = int(adx_period)
        self.allow_short = str(side) == "long_short"
        self.drop_forming_bar = bool(drop_forming_bar)

    @classmethod
    def from_settings(cls, settings: Any) -> "DonchianAtrSignalSource":
        """Build from ``StrategySettings`` — the WFO-validated values verbatim."""
        return cls(
            donchian_period=settings.indicators.donchian_period,
            atr_period=settings.indicators.atr_period,
            atr_mult_sl=settings.exits.atr_mult_sl,
            rr=settings.exits.rr,
            side=settings.entry.side,
            adx_threshold=settings.entry.adx_threshold,
            vol_percentile_min=settings.entry.vol_percentile_min,
            exit_mode=settings.exits.exit_mode,
            atr_mult_trail=settings.exits.atr_mult_trail,
            adx_period=settings.indicators.adx_period,
            ema_period=settings.indicators.ema_period,
            vol_lookback=settings.indicators.vol_lookback,
        )

    # ------------------------------------------------------------------

    def warmup_bars(self) -> int:
        return int(self.strategy.warmup_bars())

    def closed_bars(
        self, ohlcv: pd.DataFrame | Sequence[Sequence[Any]]
    ) -> pd.DataFrame:
        """Frame of closed bars only — the forming candle is dropped."""
        df = to_dataframe(ohlcv)
        if self.drop_forming_bar and len(df) > 1:
            df = df.iloc[:-1].reset_index(drop=True)
        return df

    def latest_atr(
        self, ohlcv: pd.DataFrame | Sequence[Sequence[Any]]
    ) -> Decimal | None:
        """ATR on the last closed bar, or ``None`` during warm-up."""
        df = self.closed_bars(ohlcv)
        if len(df) < self.atr_period + 1:
            return None
        value = atr_indicator(df, self.atr_period).iloc[-1]
        if pd.isna(value) or float(value) <= 0.0:
            return None
        return Decimal(str(value))

    def evaluate(
        self, ohlcv: pd.DataFrame | Sequence[Sequence[Any]]
    ) -> EngineSignal | None:
        """Return an entry signal for the last closed bar, or ``None``."""
        df = self.closed_bars(ohlcv)
        need = max(self.warmup_bars(), self.atr_period + 1, 2 * self.adx_period)
        if len(df) < need:
            logger.debug("signal warm-up: have=%d need=%d", len(df), need)
            return None

        signal = self.strategy.generate_signal(df)
        if signal is Signal.BUY:
            direction = PositionSide.LONG
        elif signal is Signal.SELL and self.allow_short:
            direction = PositionSide.SHORT
        else:
            return None

        atr_value = atr_indicator(df, self.atr_period).iloc[-1]
        if pd.isna(atr_value) or float(atr_value) <= 0.0:
            logger.debug("ATR unusable on signal bar (%s) — skipping entry", atr_value)
            return None

        adx_value = adx_indicator(df, self.adx_period).iloc[-1]
        if pd.isna(adx_value):
            logger.debug("ADX not ready on signal bar — skipping entry")
            return None

        atr_dec = Decimal(str(atr_value))
        stop_distance = atr_dec * Decimal(str(self.atr_mult_sl))
        bar_ts = (
            pd.Timestamp(df["timestamp"].iloc[-1])
            if "timestamp" in df.columns
            else None
        )
        return EngineSignal(
            direction=direction,
            atr_value=atr_dec,
            stop_distance=stop_distance,
            adx_value=Decimal(str(adx_value)),
            close=Decimal(str(df["close"].iloc[-1])),
            bar_timestamp=bar_ts,
            reason=(
                f"donchian({self.strategy.donchian_period}) breakout, "
                f"regime adx>{self.strategy.adx_threshold} "
                f"vol>={self.strategy.vol_percentile_min}"
            ),
        )


__all__ = [
    "DonchianAtrSignalSource",
    "EngineSignal",
    "SignalSource",
    "to_dataframe",
]
