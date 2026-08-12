"""EMA crossover + RSI strategy with optional ADX regime filter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.indicators.adx import adx
from engine.indicators.moving_average import ema
from engine.indicators.rsi import rsi
from engine.strategies.base import BaseStrategy, Signal


class EmaRsiStrategy(BaseStrategy):
    """
    Fast/slow EMA crossover with RSI confirmation and optional ADX regime gate.

    See ``BaseStrategy.generate_signal`` for the anti-look-ahead contract.
    """

    def __init__(
        self,
        *,
        fast_ema: int = 9,
        slow_ema: int = 21,
        rsi_period: int = 14,
        rsi_buy_threshold: float = 50.0,
        rsi_sell_threshold: float = 40.0,
        adx_period: int = 14,
        adx_threshold: float = 25.0,
        use_regime_filter: bool = True,
        allow_short: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        if fast_ema >= slow_ema:
            raise ValueError(f"fast_ema ({fast_ema}) must be < slow_ema ({slow_ema})")
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
        self.rsi_period = rsi_period
        self.rsi_buy_threshold = rsi_buy_threshold
        self.rsi_sell_threshold = rsi_sell_threshold
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.use_regime_filter = use_regime_filter
        self.allow_short = allow_short
        self._prepared_len: int = 0
        self._fast: pd.Series | None = None
        self._slow: pd.Series | None = None
        self._rsi: pd.Series | None = None
        self._adx: pd.Series | None = None

    def warmup_bars(self) -> int:
        """Minimum bars needed before indicators are valid on the last row."""
        need = max(self.slow_ema, self.rsi_period + 1)
        if self.use_regime_filter:
            need = max(need, 2 * self.adx_period)
        return need

    def prepare(self, df: pd.DataFrame, *, regime_mask: pd.Series | None = None) -> None:
        """Precompute EMA/RSI/(ADX) series once for the full backtest frame."""
        _ = regime_mask
        close = df["close"].astype(float)
        self._fast = ema(close, self.fast_ema)
        self._slow = ema(close, self.slow_ema)
        self._rsi = rsi(close, self.rsi_period)
        self._adx = adx(df, self.adx_period) if self.use_regime_filter else None
        self._prepared_len = len(df)

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """
        Emit a signal from indicators computed solely on ``df``.

        SELL closes a long; when ``allow_short`` is False the backtester treats
        SELL as exit-only (does not open a short).
        """
        _ = self.allow_short  # consumed by Backtester when opening shorts
        if len(df) < 2:
            return Signal.HOLD

        close = df["close"].astype(float)
        fast = ema(close, self.fast_ema)
        slow = ema(close, self.slow_ema)
        rsi_vals = rsi(close, self.rsi_period)

        fast_now = float(fast.iloc[-1])
        slow_now = float(slow.iloc[-1])
        fast_prev = float(fast.iloc[-2])
        slow_prev = float(slow.iloc[-2])
        rsi_now = float(rsi_vals.iloc[-1])

        if any(pd.isna(v) for v in (fast_now, slow_now, fast_prev, slow_prev, rsi_now)):
            return Signal.HOLD

        crossed_up = fast_prev <= slow_prev and fast_now > slow_now
        crossed_down = fast_prev >= slow_prev and fast_now < slow_now

        ranging = False
        if self.use_regime_filter:
            adx_line = adx(df, self.adx_period)
            adx_now = float(adx_line.iloc[-1])
            if pd.isna(adx_now):
                return Signal.HOLD
            ranging = adx_now <= self.adx_threshold

        # Ranging market: suppress crossover entries; still allow RSI-weakness exits.
        if ranging:
            if rsi_now < self.rsi_sell_threshold:
                return Signal.SELL
            return Signal.HOLD

        if crossed_up and rsi_now > self.rsi_buy_threshold:
            return Signal.BUY

        if crossed_down or rsi_now < self.rsi_sell_threshold:
            return Signal.SELL

        return Signal.HOLD

    def generate_signal_arrays(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """One-pass BUY/SELL masks matching ``generate_signal`` bar-by-bar."""
        n = len(df)
        buys = np.zeros(n, dtype=np.bool_)
        sells = np.zeros(n, dtype=np.bool_)
        if n < 2:
            return buys, sells

        if self._prepared_len != n or self._fast is None:
            self.prepare(df)
        assert self._fast is not None and self._slow is not None and self._rsi is not None

        fast_a = self._fast.to_numpy(dtype=np.float64, copy=False)
        slow_a = self._slow.to_numpy(dtype=np.float64, copy=False)
        rsi_a = self._rsi.to_numpy(dtype=np.float64, copy=False)

        if self.use_regime_filter:
            assert self._adx is not None
            adx_a = self._adx.to_numpy(dtype=np.float64, copy=False)
            adx_ok = np.isfinite(adx_a)
            ranging = adx_ok & (adx_a <= self.adx_threshold)
            adx_nan = ~adx_ok
        else:
            ranging = np.zeros(n, dtype=np.bool_)
            adx_nan = np.zeros(n, dtype=np.bool_)

        valid = (
            np.isfinite(fast_a)
            & np.isfinite(slow_a)
            & np.isfinite(rsi_a)
        )
        # Need prev bar indicators too.
        valid[1:] &= (
            np.isfinite(fast_a[:-1])
            & np.isfinite(slow_a[:-1])
        )
        valid[0] = False

        crossed_up = np.zeros(n, dtype=np.bool_)
        crossed_down = np.zeros(n, dtype=np.bool_)
        crossed_up[1:] = (fast_a[:-1] <= slow_a[:-1]) & (fast_a[1:] > slow_a[1:])
        crossed_down[1:] = (fast_a[:-1] >= slow_a[:-1]) & (fast_a[1:] < slow_a[1:])

        # Ranging: SELL on RSI weakness only; else HOLD (no buys).
        # Non-ranging: BUY on cross-up + RSI; SELL on cross-down or RSI weakness.
        # When ADX is NaN under regime filter → HOLD (matches generate_signal).
        rsi_weak = rsi_a < self.rsi_sell_threshold
        rsi_strong = rsi_a > self.rsi_buy_threshold

        buy_trend = valid & ~adx_nan & ~ranging & crossed_up & rsi_strong
        sell_ranging = valid & ~adx_nan & ranging & rsi_weak
        sell_trend = valid & ~adx_nan & ~ranging & (crossed_down | rsi_weak)

        buys[:] = buy_trend
        # BUY and SELL are mutually exclusive in generate_signal (BUY checked first).
        sells[:] = (sell_ranging | sell_trend) & ~buys
        return buys, sells
