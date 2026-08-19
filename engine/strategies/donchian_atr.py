"""Donchian channel breakout with ATR-risk stops (via Backtester)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.feature_shift import NO_SHIFT, validate_feature_shift
from engine.regime_filter import compute_regime_mask
from engine.strategies.base import BaseStrategy, Signal

VALID_SIDES = frozenset({"long_only", "long_short"})

PARAM_GRID: dict[str, list[float | int | str]] = {
    "donchian_period": [10, 20, 30, 40],
    "atr_period": [10, 14, 20],
    "atr_mult_sl": [1.5, 2.0, 2.5],
    "rr": [1.5, 2.0, 2.5],
    "side": ["long_only"],
    "adx_threshold": [20, 25, 30],
    "vol_percentile_min": [0.3, 0.5, 0.7],
    "exit_mode": ["fixed_rr", "chandelier", "partial_tp"],
    "atr_mult_trail": [1.5, 2.0, 2.5, 3.0],
}


class DonchianAtrStrategy(BaseStrategy):
    """
    Donchian breakout entries; ATR stop / RR target applied by ``Backtester``.

    Long: close > prior ``donchian_period`` high.
    Short / long-exit: close < prior ``donchian_period`` low (``Signal.SELL``).
    When ``side="long_only"``, SELL exits longs only (no short open).
    """

    def __init__(
        self,
        *,
        donchian_period: int = 20,
        atr_period: int = 14,
        atr_mult_sl: float = 2.0,
        rr: float = 2.0,
        side: str = "long_only",
        adx_threshold: float = 25.0,
        vol_percentile_min: float = 0.5,
        adx_period: int = 14,
        ema_period: int = 200,
        vol_lookback: int = 100,
        use_regime_filter: bool = True,
        exit_mode: str = "fixed_rr",
        atr_mult_trail: float = 2.0,
        feature_shift: int = NO_SHIFT,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        if donchian_period < 1:
            raise ValueError(f"donchian_period must be >= 1, got {donchian_period}")
        if atr_period < 1:
            raise ValueError(f"atr_period must be >= 1, got {atr_period}")
        if atr_mult_sl <= 0:
            raise ValueError(f"atr_mult_sl must be > 0, got {atr_mult_sl}")
        if rr <= 0:
            raise ValueError(f"rr must be > 0, got {rr}")
        if side not in VALID_SIDES:
            raise ValueError(f"side must be one of {sorted(VALID_SIDES)}, got {side!r}")
        if exit_mode not in {"fixed_rr", "chandelier", "partial_tp"}:
            raise ValueError(
                f"exit_mode must be one of fixed_rr|chandelier|partial_tp, got {exit_mode!r}"
            )
        if atr_mult_trail <= 0:
            raise ValueError(f"atr_mult_trail must be > 0, got {atr_mult_trail}")
        self.donchian_period = int(donchian_period)
        self.atr_period = int(atr_period)
        self.atr_mult_sl = float(atr_mult_sl)
        self.rr = float(rr)
        self.side = side
        self.allow_short = side == "long_short"
        self.adx_threshold = float(adx_threshold)
        self.vol_percentile_min = float(vol_percentile_min)
        self.adx_period = int(adx_period)
        self.ema_period = int(ema_period)
        self.vol_lookback = int(vol_lookback)
        self.use_regime_filter = bool(use_regime_filter)
        self.exit_mode = str(exit_mode)
        self.atr_mult_trail = float(atr_mult_trail)
        self.feature_shift = validate_feature_shift(feature_shift)
        self._regime_mask: pd.Series | None = None
        self._prepared_len: int = 0

    def warmup_bars(self) -> int:
        """Minimum bars so Donchian channel and regime indicators are valid."""
        donchian_need = self.donchian_period + 1 + self.feature_shift
        if not self.use_regime_filter:
            return donchian_need
        regime_need = (
            max(2 * self.adx_period, self.ema_period, self.vol_lookback + 14)
            + self.feature_shift
        )
        return max(donchian_need, regime_need)

    def donchian_channels(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Prior-window Donchian upper / lower bands aligned to each bar.

        The base ``.shift(1)`` excludes the current bar's own high/low, so the
        breakout test on bar ``i`` only ever sees bars ``< i``. ``feature_shift``
        adds further delay for leakage validation (0 in production).
        """
        lag = 1 + self.feature_shift
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        upper = high.rolling(self.donchian_period).max().shift(lag)
        lower = low.rolling(self.donchian_period).min().shift(lag)
        return upper, lower

    def prepare(self, df: pd.DataFrame, *, regime_mask: pd.Series | None = None) -> None:
        """Precompute/cache regime mask for the full backtest run."""
        self._regime_mask = regime_mask
        if self.use_regime_filter and self._regime_mask is None:
            self._regime_mask = compute_regime_mask(
                df,
                adx_period=self.adx_period,
                adx_threshold=self.adx_threshold,
                ema_period=self.ema_period,
                vol_lookback=self.vol_lookback,
                vol_percentile_min=self.vol_percentile_min,
                feature_shift=self.feature_shift,
            )
        self._prepared_len = len(df)

    def _regime_allows_entry(self, df: pd.DataFrame) -> bool:
        if not self.use_regime_filter:
            return True
        if self._regime_mask is None or len(self._regime_mask) != len(df):
            self.prepare(df)
        assert self._regime_mask is not None
        return bool(self._regime_mask.iloc[-1])

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """
        Emit breakout signal from Donchian channels on ``df`` only.

        Channel uses ``.shift(1)`` so the current bar is compared to the prior
        lookback window (no look-ahead on the signal bar's high/low).
        """
        _ = self.allow_short  # consumed by Backtester when opening shorts
        if len(df) < self.warmup_bars():
            return Signal.HOLD

        close = df["close"].astype(float)
        upper, lower = self.donchian_channels(df)

        close_now = float(close.iloc[-1])
        upper_now = float(upper.iloc[-1])
        lower_now = float(lower.iloc[-1])

        if any(pd.isna(v) for v in (close_now, upper_now, lower_now)):
            return Signal.HOLD

        if close_now > upper_now:
            if not self._regime_allows_entry(df):
                return Signal.HOLD
            return Signal.BUY
        if close_now < lower_now:
            return Signal.SELL
        return Signal.HOLD

    def generate_signal_arrays(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        One-pass Donchian BUY/SELL masks (signal-bar timing, not fill-bar).

        Returns
        -------
        buys, sells : bool_ arrays of length ``len(df)``
            True when a BUY/SELL would be emitted on that closed bar
            (same rules as ``generate_signal``). Bars before strategy
            warmup are False. Regime filter applies to buys only.
        """
        n = len(df)
        buys = np.zeros(n, dtype=np.bool_)
        sells = np.zeros(n, dtype=np.bool_)
        warmup = self.warmup_bars()
        if n < warmup:
            return buys, sells

        close = df["close"].astype(float)
        upper, lower = self.donchian_channels(df)

        close_a = close.to_numpy(dtype=np.float64, copy=False)
        upper_a = upper.to_numpy(dtype=np.float64, copy=False)
        lower_a = lower.to_numpy(dtype=np.float64, copy=False)

        if self.use_regime_filter:
            if self._regime_mask is None or len(self._regime_mask) != n:
                self.prepare(df)
            assert self._regime_mask is not None
            regime = self._regime_mask.to_numpy(dtype=np.bool_, copy=False)
        else:
            regime = np.ones(n, dtype=np.bool_)

        valid = np.isfinite(close_a) & np.isfinite(upper_a) & np.isfinite(lower_a)
        # Mirror generate_signal: first eligible index is warmup-1 (len == warmup).
        eligible = np.zeros(n, dtype=np.bool_)
        eligible[warmup - 1 :] = True
        breakout_up = eligible & valid & (close_a > upper_a)
        breakout_down = eligible & valid & (close_a < lower_a) & ~breakout_up
        buys[:] = breakout_up & regime
        sells[:] = breakout_down
        return buys, sells