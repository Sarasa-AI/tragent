"""Composable signal primitives."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from engine.config import (
    ADXParams,
    ATRParams,
    BollingerParams,
    EMAParams,
    MACrossParams,
    MeanReversionParams,
    RSIParams,
    SMAParams,
    SourceColumn,
    TrendFilterParams,
    VolatilityGateParams,
)
from engine.indicators.adx import adx
from engine.indicators.atr import atr
from engine.indicators.bollinger import bollinger_bands
from engine.indicators.ma import ema, sma
from engine.indicators.rsi import rsi
from engine.signals.types import Direction, Signal
from engine.signals.window import (
    SignalPrimitiveParams,
    required_window_size,
    validate_window_size,
)

SignalPrimitive = Callable[[pd.DataFrame, SignalPrimitiveParams], list[Signal]]


def _clamp_strength(value: float) -> float:
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return float(min(1.0, max(0.0, value)))


def _meta(df: pd.DataFrame) -> tuple[str, str]:
    symbol = str(df["symbol"].iloc[-1]) if "symbol" in df.columns else ""
    timeframe = str(df["timeframe"].iloc[-1]) if "timeframe" in df.columns else ""
    return symbol, timeframe


def _insufficient_warmup(df: pd.DataFrame, params: SignalPrimitiveParams) -> bool:
    return len(df) < required_window_size(params)


def trend_filter(df: pd.DataFrame, params: TrendFilterParams) -> list[Signal]:
    """ADX > threshold with DI direction filter."""
    if _insufficient_warmup(df, params):
        return []

    adx_df = adx(df, ADXParams(period=params.adx_period))
    symbol, timeframe = _meta(df)
    signals: list[Signal] = []

    for i in range(1, len(df)):
        row_adx = adx_df.iloc[i]
        if pd.isna(row_adx["adx"]) or pd.isna(row_adx["plus_di"]) or pd.isna(row_adx["minus_di"]):
            continue

        adx_val = float(row_adx["adx"])
        plus_di = float(row_adx["plus_di"])
        minus_di = float(row_adx["minus_di"])

        if adx_val <= params.adx_threshold:
            continue

        if plus_di > minus_di:
            direction = Direction.LONG
        elif minus_di > plus_di:
            direction = Direction.SHORT
        else:
            continue

        strength = _clamp_strength((adx_val - params.adx_threshold) / params.adx_threshold)
        ts = pd.Timestamp(df["timestamp"].iloc[i])
        signals.append(
            Signal(
                timestamp=ts,
                symbol=symbol,
                timeframe=timeframe,
                direction=direction,
                strength=strength,
                reason=f"ADX {adx_val:.2f} > {params.adx_threshold}, DI trend",
                indicator_snapshot={
                    "adx": adx_val,
                    "plus_di": plus_di,
                    "minus_di": minus_di,
                },
            )
        )

    return signals


def mean_reversion_trigger(df: pd.DataFrame, params: MeanReversionParams) -> list[Signal]:
    """%B cross and RSI overbought/oversold triggers."""
    if _insufficient_warmup(df, params):
        return []

    bb = bollinger_bands(
        df,
        BollingerParams(
            period=params.bb_period,
            std_mult=params.bb_std_mult,
            source=params.source,
        ),
    )
    rsi_vals = rsi(df, RSIParams(period=params.rsi_period, source=params.source))
    symbol, timeframe = _meta(df)
    signals: list[Signal] = []

    for i in range(1, len(df)):
        pct_b_prev = bb["pct_b"].iloc[i - 1]
        pct_b_curr = bb["pct_b"].iloc[i]
        rsi_curr = rsi_vals.iloc[i]

        if pd.isna(pct_b_curr) or pd.isna(rsi_curr):
            continue

        direction: Direction | None = None
        reason = ""

        if not pd.isna(pct_b_prev) and pct_b_prev >= 0 and pct_b_curr < 0:
            direction = Direction.LONG
            reason = "%B crossed below 0"
        elif not pd.isna(pct_b_prev) and pct_b_prev <= 1 and pct_b_curr > 1:
            direction = Direction.SHORT
            reason = "%B crossed above 1"
        elif float(rsi_curr) < params.rsi_oversold:
            direction = Direction.LONG
            reason = f"RSI {rsi_curr:.2f} < {params.rsi_oversold}"
        elif float(rsi_curr) > params.rsi_overbought:
            direction = Direction.SHORT
            reason = f"RSI {rsi_curr:.2f} > {params.rsi_overbought}"

        if direction is None:
            continue

        if direction == Direction.LONG:
            strength = _clamp_strength(
                max(
                    (params.rsi_oversold - float(rsi_curr)) / params.rsi_oversold
                    if float(rsi_curr) < params.rsi_oversold
                    else 0.0,
                    abs(float(pct_b_curr)) if pct_b_curr < 0 else 0.0,
                )
            )
        else:
            strength = _clamp_strength(
                max(
                    (float(rsi_curr) - params.rsi_overbought) / (100 - params.rsi_overbought)
                    if float(rsi_curr) > params.rsi_overbought
                    else 0.0,
                    abs(float(pct_b_curr) - 1.0) if pct_b_curr > 1 else 0.0,
                )
            )

        ts = pd.Timestamp(df["timestamp"].iloc[i])
        signals.append(
            Signal(
                timestamp=ts,
                symbol=symbol,
                timeframe=timeframe,
                direction=direction,
                strength=strength,
                reason=reason,
                indicator_snapshot={
                    "pct_b": float(pct_b_curr),
                    "rsi": float(rsi_curr),
                },
            )
        )

    return signals


def volatility_gate(df: pd.DataFrame, params: VolatilityGateParams) -> list[Signal]:
    """ATR percentile filter — FLAT pass/fail gate."""
    if _insufficient_warmup(df, params):
        return []

    atr_vals = atr(df, ATRParams(period=params.atr_period))
    symbol, timeframe = _meta(df)
    signals: list[Signal] = []

    for i in range(params.percentile_lookback, len(df)):
        window = atr_vals.iloc[i - params.percentile_lookback : i + 1]
        if window.isna().any():
            continue

        current = float(atr_vals.iloc[i])
        pct_rank = float((window < current).sum() / len(window) * 100)

        in_range = params.low_pct <= pct_rank <= params.high_pct
        ts = pd.Timestamp(df["timestamp"].iloc[i])
        signals.append(
            Signal(
                timestamp=ts,
                symbol=symbol,
                timeframe=timeframe,
                direction=Direction.FLAT,
                strength=1.0 if in_range else 0.0,
                reason=f"ATR percentile {pct_rank:.1f} in [{params.low_pct}, {params.high_pct}]"
                if in_range
                else f"ATR percentile {pct_rank:.1f} outside gate",
                indicator_snapshot={"atr": current, "atr_percentile": pct_rank},
            )
        )

    return signals


def _compute_ma(df: pd.DataFrame, period: int, ma_type: str, source: SourceColumn) -> pd.Series:
    if ma_type == "ema":
        return ema(df, EMAParams(period=period, source=source))
    return sma(df, SMAParams(period=period, source=source))


def ma_cross(df: pd.DataFrame, params: MACrossParams) -> list[Signal]:
    """MA cross confirmed on bar close."""
    if _insufficient_warmup(df, params):
        return []

    fast = _compute_ma(df, params.fast_period, params.fast_type, "close")
    slow = _compute_ma(df, params.slow_period, params.slow_type, "close")
    symbol, timeframe = _meta(df)
    close = df["close"].astype(float)
    signals: list[Signal] = []

    for i in range(1, len(df)):
        f_prev, f_curr = fast.iloc[i - 1], fast.iloc[i]
        s_prev, s_curr = slow.iloc[i - 1], slow.iloc[i]

        if any(pd.isna(v) for v in (f_prev, f_curr, s_prev, s_curr)):
            continue

        direction: Direction | None = None
        if f_prev <= s_prev and f_curr > s_curr:
            direction = Direction.LONG
        elif f_prev >= s_prev and f_curr < s_curr:
            direction = Direction.SHORT

        if direction is None:
            continue

        c = float(close.iloc[i])
        strength = _clamp_strength(abs(float(f_curr) - float(s_curr)) / c if c != 0 else 0.0)
        ts = pd.Timestamp(df["timestamp"].iloc[i])
        signals.append(
            Signal(
                timestamp=ts,
                symbol=symbol,
                timeframe=timeframe,
                direction=direction,
                strength=strength,
                reason=f"MA cross {params.fast_type}({params.fast_period})/"
                f"{params.slow_type}({params.slow_period})",
                indicator_snapshot={
                    "fast_ma": float(f_curr),
                    "slow_ma": float(s_curr),
                },
            )
        )

    return signals


PRIMITIVES: dict[str, Callable[..., list[Signal]]] = {
    "trend_filter": trend_filter,
    "mean_reversion_trigger": mean_reversion_trigger,
    "volatility_gate": volatility_gate,
    "ma_cross": ma_cross,
}


def compute_signals(
    df: pd.DataFrame,
    primitive: SignalPrimitive,
    params: SignalPrimitiveParams,
    *,
    strict_window: bool = False,
) -> list[Signal]:
    """Full-history batch mode."""
    validate_window_size(df, params, strict_window=strict_window)
    return primitive(df, params)


def compute_signals_incremental(
    window_df: pd.DataFrame,
    primitive: SignalPrimitive,
    params: SignalPrimitiveParams,
    *,
    strict_window: bool = False,
) -> list[Signal]:
    """Live mode: same code path, return signals for the last bar only."""
    if _insufficient_warmup(window_df, params):
        return []

    validate_window_size(window_df, params, strict_window=strict_window)
    all_signals = primitive(window_df, params)
    if not all_signals:
        return []

    last_ts = pd.Timestamp(window_df["timestamp"].iloc[-1])
    return [s for s in all_signals if s.timestamp == last_ts]
