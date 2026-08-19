"""ATR-risk backtester with next-open execution (Phase 2 path)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.backtest.atr_types import (
    VALID_EXIT_MODES,
    AtrBacktestResult,
    AtrTrade,
    ExitMode,
    ExitReason,
    Side,
)
from engine.backtest.exits import (
    EXIT_STOP,
    aggregate_r_multiple,
    calculate_chandelier_exit,
    chandelier_stop_long,
    chandelier_stop_short,
    partial_tp_price_long,
    partial_tp_price_short,
)
from engine.backtest.metrics import (
    annualized_sharpe_ratio,
    expectancy_pct,
    expectancy_r,
    max_drawdown_pct,
    profit_factor_from_pnls,
    sortino_ratio,
)
from engine.feature_shift import NO_SHIFT, shift_feature, validate_feature_shift
from engine.indicators.atr import atr as atr_indicator
from engine.strategies.base import BaseStrategy, Signal

_OHLCV = ("open", "high", "low", "close", "volume")
_NEVER_HIT_LONG_TARGET = float("inf")
_NEVER_HIT_SHORT_TARGET = float("-inf")


@dataclass
class _Position:
    side: Side
    entry_time: pd.Timestamp
    entry_price: float
    size: float
    stop_price: float
    target_price: float
    stop_distance: float
    entry_fee: float
    initial_size: float
    highest_high: float
    lowest_low: float
    partial_taken: bool = False
    realized_pnl: float = 0.0
    realized_fees: float = 0.0
    entry_fee_full: float = 0.0


class Backtester:
    """
    Sequential ATR-risk backtester.

    Signals are evaluated on closed bar ``i`` using ``df.iloc[:i+1]`` only;
    fills always occur at the next bar's open (never the signal bar's close).

    Entry sizing uses the signal-bar ATR. Chandelier / post-partial trail
    stops on fill bar ``i`` use ``ATR[i-1]`` (prior closed bar), never
    same-bar ``ATR[i]``, so open-of-bar exits never require incomplete ATR.

    Exit behaviour is controlled by ``exit_mode``:
    - ``fixed_rr``: fixed ATR stop + RR target (baseline).
    - ``chandelier``: ATR trailing stop only (no fixed TP).
    - ``partial_tp``: close 50% at RR=1.0, move remainder to BE, then trail.
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        initial_balance: float = 10000.0,
        fee_pct: float = 0.00075,
        slippage_pct: float = 0.0005,
        risk_per_trade_pct: float = 1.0,
        atr_period: int = 14,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        use_atr_stops: bool = True,
        exit_mode: ExitMode = "fixed_rr",
        atr_mult_trail: float = 2.0,
        feature_shift: int = NO_SHIFT,
    ) -> None:
        if initial_balance <= 0:
            raise ValueError(f"initial_balance must be > 0, got {initial_balance}")
        if fee_pct < 0 or slippage_pct < 0:
            raise ValueError("fee_pct and slippage_pct must be >= 0")
        if risk_per_trade_pct <= 0:
            raise ValueError(f"risk_per_trade_pct must be > 0, got {risk_per_trade_pct}")
        if atr_period < 1:
            raise ValueError(f"atr_period must be >= 1, got {atr_period}")
        if sl_atr_mult <= 0:
            raise ValueError(f"sl_atr_mult must be > 0, got {sl_atr_mult}")
        if exit_mode not in VALID_EXIT_MODES:
            raise ValueError(
                f"exit_mode must be one of {sorted(VALID_EXIT_MODES)}, got {exit_mode!r}"
            )
        if exit_mode == "fixed_rr" and tp_atr_mult <= 0:
            raise ValueError("tp_atr_mult must be > 0 for fixed_rr exit_mode")
        if exit_mode != "fixed_rr" and atr_mult_trail <= 0:
            raise ValueError(
                f"atr_mult_trail must be > 0 for exit_mode={exit_mode!r}, got {atr_mult_trail}"
            )
        self.strategy = strategy
        self.initial_balance = float(initial_balance)
        self.fee_pct = float(fee_pct)
        self.slippage_pct = float(slippage_pct)
        self.risk_per_trade_pct = float(risk_per_trade_pct)
        self.atr_period = int(atr_period)
        self.sl_atr_mult = float(sl_atr_mult)
        self.tp_atr_mult = float(tp_atr_mult)
        self.use_atr_stops = bool(use_atr_stops)
        self.exit_mode: ExitMode = exit_mode  # type: ignore[assignment]
        self.atr_mult_trail = float(atr_mult_trail)
        self.feature_shift = validate_feature_shift(feature_shift)

    def _warmup(self) -> int:
        atr_warm = self.atr_period + 1 + self.feature_shift
        strat_warm = 0
        if hasattr(self.strategy, "warmup_bars"):
            strat_warm = int(self.strategy.warmup_bars())  # type: ignore[attr-defined]
        return max(atr_warm, strat_warm, 2)

    def atr_series(self, data: pd.DataFrame) -> pd.Series:
        """ATR aligned to each bar, delayed by ``feature_shift`` bars.

        This is the single ATR source for sizing, stop distance, and trail
        math, so the leakage-validation shift cannot miss one of them.
        """
        return shift_feature(atr_indicator(data, self.atr_period), self.feature_shift)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            raise ValueError("df is empty")
        required = {"timestamp", "open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"df missing columns: {sorted(missing)}")

        out = df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
        out = out.reset_index(drop=True)
        return out

    def run(self, df: pd.DataFrame, *, regime_mask: pd.Series | None = None) -> AtrBacktestResult:
        data = self._prepare(df)
        warmup = self._warmup()
        if len(data) <= warmup + 1:
            return self._empty_result()

        atr_vals = self.atr_series(data)

        prepare = getattr(self.strategy, "prepare", None)
        if callable(prepare):
            prepare(data, regime_mask=regime_mask)

        # After warm-up, OHLCV must be clean.
        body = data.iloc[warmup:]
        for col in _OHLCV:
            if body[col].isna().any():
                raise ValueError(f"NaN in {col} after warm-up window")

        allow_short = bool(getattr(self.strategy, "allow_short", False))
        if self.exit_mode == "chandelier" and not allow_short:
            return self._run_chandelier_fast(data, atr_vals, warmup)

        return self._run_legacy(data, atr_vals, warmup, allow_short)

    def _run_chandelier_fast(
        self,
        data: pd.DataFrame,
        atr_vals: pd.Series,
        warmup: int,
    ) -> AtrBacktestResult:
        """Numba chandelier path: precompute exits, then Python trade accounting."""
        n = len(data)
        opens = data["open"].to_numpy(dtype=np.float64, copy=False)
        highs = data["high"].to_numpy(dtype=np.float64, copy=False)
        lows = data["low"].to_numpy(dtype=np.float64, copy=False)
        closes = data["close"].to_numpy(dtype=np.float64, copy=False)
        atrs = atr_vals.to_numpy(dtype=np.float64, copy=True)
        timestamps = pd.to_datetime(data["timestamp"], utc=True)

        buys, sells = self._signal_arrays(data, warmup)
        entries, signal_exits, entry_atr_i = self._fill_time_masks(
            buys, sells, atrs, warmup
        )

        exits, exit_prices, reasons = calculate_chandelier_exit(
            highs,
            lows,
            closes,
            atrs,
            entries,
            signal_exits,
            True,  # long-only fast path
            float(self.atr_mult_trail),
        )
        data["chandelier_exit"] = exits
        data["chandelier_exit_price"] = exit_prices
        data["chandelier_exit_reason"] = reasons

        cash = self.initial_balance
        position: _Position | None = None
        trades: list[AtrTrade] = []
        equity_curve: list[float] = []
        ts_list: list[pd.Timestamp] = []

        for i in range(n):
            ts = pd.Timestamp(timestamps.iloc[i])
            open_px = float(opens[i])
            high_px = float(highs[i])
            low_px = float(lows[i])
            close_px = float(closes[i])
            atr_now = float(atrs[i]) if atrs[i] == atrs[i] else float("nan")
            atr_trail = self._lagged_atr(atrs, i)

            if position is None and entries[i]:
                atr_i = int(entry_atr_i[i])
                atr_signal = float(atrs[atr_i]) if atr_i >= 0 else atr_now
                position, cash = self._open_long(
                    open_px=open_px,
                    high_px=high_px,
                    low_px=low_px,
                    entry_time=ts,
                    atr_value=atr_signal,
                    atr_bar=atr_trail,
                    equity=cash,
                )

            if position is not None and exits[i]:
                reason_code = int(reasons[i])
                if reason_code == EXIT_STOP:
                    exit_price = float(exit_prices[i])
                    exit_reason: ExitReason = "stop"
                else:
                    # Signal exit (and any non-stop) fills at open with slippage.
                    exit_price = self._exit_fill(open_px, position.side)
                    exit_reason = "signal"
                trade, cash = self._close_position(
                    position,
                    exit_price=exit_price,
                    exit_time=ts,
                    exit_reason=exit_reason,
                    cash=cash,
                )
                trades.append(trade)
                position = None

            equity_curve.append(self._mark_equity(cash, position, close_px))
            ts_list.append(ts)

        return self._build_result(trades, equity_curve, ts_list)

    def _signal_arrays(
        self, data: pd.DataFrame, warmup: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Signal-bar BUY/SELL masks; prefer vectorized Donchian when available."""
        batch = getattr(self.strategy, "generate_signal_arrays", None)
        if callable(batch):
            buys, sells = batch(data)
            # Suppress signals outside the backtester warm-up / last-bar rules.
            n = len(data)
            if warmup > 0:
                buys[: warmup] = False
                sells[: warmup] = False
            if n > 0:
                buys[n - 1] = False
                sells[n - 1] = False
            return buys, sells
        return self._walk_signal_arrays(data, warmup)

    def _walk_signal_arrays(
        self, data: pd.DataFrame, warmup: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fallback: walk ``generate_signal`` once into BUY/SELL arrays."""
        n = len(data)
        buys = np.zeros(n, dtype=np.bool_)
        sells = np.zeros(n, dtype=np.bool_)
        for i in range(warmup, n - 1):
            sig = self.strategy.generate_signal(data.iloc[: i + 1])
            if sig is Signal.BUY:
                buys[i] = True
            elif sig is Signal.SELL:
                sells[i] = True
        return buys, sells

    @staticmethod
    def _lagged_atr(atrs: np.ndarray, i: int) -> float:
        """Prior closed-bar ATR for trail math on bar ``i`` (NaN when ``i==0``)."""
        if i <= 0:
            return float("nan")
        prev = atrs[i - 1]
        return float(prev) if prev == prev else float("nan")

    @staticmethod
    def _fill_time_masks(
        buys: np.ndarray,
        sells: np.ndarray,
        atrs: np.ndarray,
        warmup: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map signal-bar BUY/SELL → next-open fill entries / signal_exits."""
        n = len(buys)
        entries = np.zeros(n, dtype=np.bool_)
        signal_exits = np.zeros(n, dtype=np.bool_)
        entry_atr_i = np.full(n, -1, dtype=np.int64)
        for i in range(warmup, n - 1):
            atr_v = atrs[i]
            if buys[i] and atr_v == atr_v and atr_v > 0.0:
                entries[i + 1] = True
                entry_atr_i[i + 1] = i
            if sells[i]:
                signal_exits[i + 1] = True
        return entries, signal_exits, entry_atr_i

    def _run_legacy(
        self,
        data: pd.DataFrame,
        atr_vals: pd.Series,
        warmup: int,
        allow_short: bool,
    ) -> AtrBacktestResult:
        """Bar-by-bar path for fixed_rr, partial_tp, and short-enabled runs.

        Signals are precomputed once via ``_signal_arrays`` (vectorized when
        the strategy provides ``generate_signal_arrays``), eliminating the
        O(n^2) per-bar ``generate_signal(df.iloc[:i+1])`` bottleneck. Position
        and pending-fill state transitions are unchanged.
        """
        n = len(data)
        opens = data["open"].to_numpy(dtype=np.float64, copy=False)
        highs = data["high"].to_numpy(dtype=np.float64, copy=False)
        lows = data["low"].to_numpy(dtype=np.float64, copy=False)
        closes = data["close"].to_numpy(dtype=np.float64, copy=False)
        atrs = atr_vals.to_numpy(dtype=np.float64, copy=True)
        ts_index = pd.to_datetime(data["timestamp"], utc=True)

        buys, sells = self._signal_arrays(data, warmup)

        cash = self.initial_balance
        position: _Position | None = None
        pending: Signal | None = None
        signal_atr_i: int | None = None
        trades: list[AtrTrade] = []
        equity_curve: list[float] = []
        timestamps: list[pd.Timestamp] = []

        for i in range(n):
            ts = pd.Timestamp(ts_index.iloc[i])
            open_px = float(opens[i])
            high_px = float(highs[i])
            low_px = float(lows[i])
            close_px = float(closes[i])
            atr_raw = atrs[i]
            atr_now = float(atr_raw) if atr_raw == atr_raw else float("nan")
            atr_trail = self._lagged_atr(atrs, i)

            # --- Execute pending signal from previous closed bar at this open ---
            if pending is not None and i > 0:
                if position is None and pending is Signal.BUY:
                    atr_i = signal_atr_i if signal_atr_i is not None else i - 1
                    position, cash = self._open_long(
                        open_px=open_px,
                        high_px=high_px,
                        low_px=low_px,
                        entry_time=ts,
                        atr_value=float(atrs[atr_i]),
                        atr_bar=atr_trail,
                        equity=cash,
                    )
                elif position is None and pending is Signal.SELL and allow_short:
                    atr_i = signal_atr_i if signal_atr_i is not None else i - 1
                    position, cash = self._open_short(
                        open_px=open_px,
                        high_px=high_px,
                        low_px=low_px,
                        entry_time=ts,
                        atr_value=float(atrs[atr_i]),
                        atr_bar=atr_trail,
                        equity=cash,
                    )
                elif position is not None and pending is Signal.SELL:
                    trade, cash = self._close_position(
                        position,
                        exit_price=self._exit_fill(open_px, position.side),
                        exit_time=ts,
                        exit_reason="signal",
                        cash=cash,
                    )
                    trades.append(trade)
                    position = None
                pending = None
                signal_atr_i = None

            # --- Intrabar exits (after open fill) ---
            if position is not None and self.use_atr_stops:
                # 1) Update trailing extremes / stop for chandelier & post-partial.
                # Trail ATR is lagged (prior closed bar) — known at open.
                if (
                    self.exit_mode in ("chandelier", "partial_tp")
                    and not pd.isna(atr_trail)
                    and atr_trail > 0
                ):
                    self._update_trailing(position, high_px, low_px, atr_trail)

                # 2) Partial TP (pre-partial only); stop wins if both hit same bar.
                if self.exit_mode == "partial_tp" and not position.partial_taken:
                    stop_hit = self._stop_hit(position, high_px, low_px)
                    tp_hit = self._partial_tp_hit(position, high_px, low_px)
                    if stop_hit:
                        trade, cash = self._close_position(
                            position,
                            exit_price=position.stop_price,
                            exit_time=ts,
                            exit_reason="stop",
                            cash=cash,
                        )
                        trades.append(trade)
                        position = None
                    elif tp_hit:
                        position, cash = self._partial_close(position, cash=cash)
                        # After partial, trail with lagged ATR if available.
                        if (
                            position is not None
                            and not pd.isna(atr_trail)
                            and atr_trail > 0
                        ):
                            self._update_trailing(position, high_px, low_px, atr_trail)

                # 3) Stop / target check for remaining position.
                if position is not None:
                    hit = self._intrabar_exit(position, high_px, low_px)
                    if hit is not None:
                        exit_price, reason = hit
                        trade, cash = self._close_position(
                            position,
                            exit_price=exit_price,
                            exit_time=ts,
                            exit_reason=reason,
                            cash=cash,
                        )
                        trades.append(trade)
                        position = None

            # --- Mark-to-market equity ---
            equity = self._mark_equity(cash, position, close_px)
            equity_curve.append(equity)
            timestamps.append(ts)

            # --- Signal on closed bar i for next-bar execution ---
            # (buys/sells already suppressed below warmup and on the last bar)
            if position is None:
                if buys[i]:
                    atr_v = atrs[i]
                    if atr_v == atr_v and atr_v > 0:
                        pending = Signal.BUY
                        signal_atr_i = i
                elif sells[i] and allow_short:
                    atr_v = atrs[i]
                    if atr_v == atr_v and atr_v > 0:
                        pending = Signal.SELL
                        signal_atr_i = i
            elif sells[i]:
                pending = Signal.SELL

        return self._build_result(trades, equity_curve, timestamps)

    def _open_long(
        self,
        *,
        open_px: float,
        high_px: float,
        low_px: float,
        entry_time: pd.Timestamp,
        atr_value: float,
        atr_bar: float,
        equity: float,
    ) -> tuple[_Position | None, float]:
        if pd.isna(atr_value) or atr_value <= 0 or equity <= 0:
            return None, equity
        entry_price = open_px * (1.0 + self.slippage_pct)
        stop_distance = atr_value * self.sl_atr_mult
        if stop_distance <= 0:
            return None, equity
        risk_cash = equity * (self.risk_per_trade_pct / 100.0)
        size = risk_cash / stop_distance
        if size <= 0:
            return None, equity
        notional = entry_price * size
        entry_fee = notional * self.fee_pct
        if notional + entry_fee > equity:
            size = equity / (entry_price * (1.0 + self.fee_pct))
            if size <= 0:
                return None, equity
            notional = entry_price * size
            entry_fee = notional * self.fee_pct

        highest_high = max(high_px, entry_price)
        lowest_low = min(low_px, entry_price)
        stop_price, target_price = self._initial_levels_long(
            entry_price=entry_price,
            stop_distance=stop_distance,
            highest_high=highest_high,
            atr_bar=atr_bar if not pd.isna(atr_bar) and atr_bar > 0 else atr_value,
        )
        new_cash = equity - notional - entry_fee
        pos = _Position(
            side="long",
            entry_time=entry_time,
            entry_price=entry_price,
            size=size,
            stop_price=stop_price,
            target_price=target_price,
            stop_distance=stop_distance,
            entry_fee=entry_fee,
            initial_size=size,
            highest_high=highest_high,
            lowest_low=lowest_low,
            entry_fee_full=entry_fee,
        )
        return pos, max(0.0, new_cash)

    def _open_short(
        self,
        *,
        open_px: float,
        high_px: float,
        low_px: float,
        entry_time: pd.Timestamp,
        atr_value: float,
        atr_bar: float,
        equity: float,
    ) -> tuple[_Position | None, float]:
        if pd.isna(atr_value) or atr_value <= 0 or equity <= 0:
            return None, equity
        entry_price = open_px * (1.0 - self.slippage_pct)
        stop_distance = atr_value * self.sl_atr_mult
        if stop_distance <= 0:
            return None, equity
        risk_cash = equity * (self.risk_per_trade_pct / 100.0)
        size = risk_cash / stop_distance
        if size <= 0:
            return None, equity
        notional = entry_price * size
        entry_fee = notional * self.fee_pct
        # Short: reserve notional + fee from cash (paper-style).
        if notional + entry_fee > equity:
            size = equity / (entry_price * (1.0 + self.fee_pct))
            if size <= 0:
                return None, equity
            notional = entry_price * size
            entry_fee = notional * self.fee_pct

        highest_high = max(high_px, entry_price)
        lowest_low = min(low_px, entry_price)
        stop_price, target_price = self._initial_levels_short(
            entry_price=entry_price,
            stop_distance=stop_distance,
            lowest_low=lowest_low,
            atr_bar=atr_bar if not pd.isna(atr_bar) and atr_bar > 0 else atr_value,
        )
        new_cash = equity - notional - entry_fee
        pos = _Position(
            side="short",
            entry_time=entry_time,
            entry_price=entry_price,
            size=size,
            stop_price=stop_price,
            target_price=target_price,
            stop_distance=stop_distance,
            entry_fee=entry_fee,
            initial_size=size,
            highest_high=highest_high,
            lowest_low=lowest_low,
            entry_fee_full=entry_fee,
        )
        return pos, max(0.0, new_cash)

    def _initial_levels_long(
        self,
        *,
        entry_price: float,
        stop_distance: float,
        highest_high: float,
        atr_bar: float,
    ) -> tuple[float, float]:
        if self.exit_mode == "fixed_rr":
            stop_price = entry_price - stop_distance
            target_price = entry_price + stop_distance * (self.tp_atr_mult / self.sl_atr_mult)
            return stop_price, target_price
        if self.exit_mode == "chandelier":
            stop_price = chandelier_stop_long(
                highest_high, atr_bar, self.atr_mult_trail, floor=float("-inf")
            )
            return stop_price, _NEVER_HIT_LONG_TARGET
        # partial_tp
        stop_price = entry_price - stop_distance
        target_price = partial_tp_price_long(entry_price, stop_distance)
        return stop_price, target_price

    def _initial_levels_short(
        self,
        *,
        entry_price: float,
        stop_distance: float,
        lowest_low: float,
        atr_bar: float,
    ) -> tuple[float, float]:
        if self.exit_mode == "fixed_rr":
            stop_price = entry_price + stop_distance
            target_price = entry_price - stop_distance * (self.tp_atr_mult / self.sl_atr_mult)
            return stop_price, target_price
        if self.exit_mode == "chandelier":
            stop_price = chandelier_stop_short(
                lowest_low, atr_bar, self.atr_mult_trail, ceiling=float("inf")
            )
            return stop_price, _NEVER_HIT_SHORT_TARGET
        # partial_tp
        stop_price = entry_price + stop_distance
        target_price = partial_tp_price_short(entry_price, stop_distance)
        return stop_price, target_price

    def _exit_fill(self, open_px: float, side: Side) -> float:
        if side == "long":
            return open_px * (1.0 - self.slippage_pct)
        return open_px * (1.0 + self.slippage_pct)

    def _update_trailing(
        self, position: _Position, high_px: float, low_px: float, atr: float
    ) -> None:
        """Ratchet chandelier stop; for partial_tp only after partial is taken."""
        if self.exit_mode == "partial_tp" and not position.partial_taken:
            # Still track extremes so trail starts correctly after partial.
            position.highest_high = max(position.highest_high, high_px)
            position.lowest_low = min(position.lowest_low, low_px)
            return

        position.highest_high = max(position.highest_high, high_px)
        position.lowest_low = min(position.lowest_low, low_px)

        if position.side == "long":
            floor = position.stop_price  # never move down
            if self.exit_mode == "partial_tp" and position.partial_taken:
                floor = max(floor, position.entry_price)  # BE floor
            new_stop = chandelier_stop_long(
                position.highest_high, atr, self.atr_mult_trail, floor=floor
            )
            position.stop_price = new_stop
        else:
            ceiling = position.stop_price  # never move up (worsen) for shorts
            if self.exit_mode == "partial_tp" and position.partial_taken:
                ceiling = min(ceiling, position.entry_price)  # BE ceiling
            new_stop = chandelier_stop_short(
                position.lowest_low, atr, self.atr_mult_trail, ceiling=ceiling
            )
            position.stop_price = new_stop

    @staticmethod
    def _stop_hit(position: _Position, high_px: float, low_px: float) -> bool:
        if position.side == "long":
            return low_px <= position.stop_price
        return high_px >= position.stop_price

    @staticmethod
    def _partial_tp_hit(position: _Position, high_px: float, low_px: float) -> bool:
        if position.side == "long":
            return high_px >= position.target_price
        return low_px <= position.target_price

    def _intrabar_exit(
        self, position: _Position, high_px: float, low_px: float
    ) -> tuple[float, ExitReason] | None:
        if self.exit_mode == "fixed_rr":
            return self._intrabar_exit_fixed_rr(position, high_px, low_px)
        if self.exit_mode == "chandelier":
            return self._intrabar_exit_chandelier(position, high_px, low_px)
        # partial_tp after partial taken: stop only (target disabled).
        # Pre-partial stop is handled earlier in run(); here only remaining stop.
        return self._intrabar_exit_chandelier(position, high_px, low_px)

    def _intrabar_exit_fixed_rr(
        self, position: _Position, high_px: float, low_px: float
    ) -> tuple[float, ExitReason] | None:
        if position.side == "long":
            stop_hit = low_px <= position.stop_price
            target_hit = high_px >= position.target_price
            if stop_hit and target_hit:
                return position.stop_price, "stop"  # conservative: assume stop first
            if stop_hit:
                return position.stop_price, "stop"
            if target_hit:
                return position.target_price, "target"
        else:
            stop_hit = high_px >= position.stop_price
            target_hit = low_px <= position.target_price
            if stop_hit and target_hit:
                return position.stop_price, "stop"
            if stop_hit:
                return position.stop_price, "stop"
            if target_hit:
                return position.target_price, "target"
        return None

    def _intrabar_exit_chandelier(
        self, position: _Position, high_px: float, low_px: float
    ) -> tuple[float, ExitReason] | None:
        if self._stop_hit(position, high_px, low_px):
            return position.stop_price, "stop"
        return None

    def _partial_close(
        self, position: _Position, *, cash: float
    ) -> tuple[_Position, float]:
        """Close 50% at the partial TP price; move stop to breakeven."""
        close_size = position.size * 0.5
        if close_size <= 0:
            return position, cash

        exit_price = position.target_price
        exit_fee = abs(exit_price * close_size) * self.fee_pct
        if position.side == "long":
            gross = (exit_price - position.entry_price) * close_size
        else:
            gross = (position.entry_price - exit_price) * close_size

        # Prorate entry fee by size fraction of initial_size.
        frac = close_size / position.initial_size if position.initial_size else 0.5
        prorated_entry_fee = position.entry_fee_full * frac
        # Cap so we never go negative on remaining entry_fee.
        prorated_entry_fee = min(prorated_entry_fee, position.entry_fee)

        entry_notional_partial = position.entry_price * close_size
        new_cash = cash + entry_notional_partial + gross - exit_fee

        position.size -= close_size
        position.realized_pnl += gross - prorated_entry_fee - exit_fee
        position.realized_fees += prorated_entry_fee + exit_fee
        position.entry_fee -= prorated_entry_fee
        position.partial_taken = True
        position.stop_price = position.entry_price  # breakeven
        # Disable fixed target; remainder trails via chandelier.
        if position.side == "long":
            position.target_price = _NEVER_HIT_LONG_TARGET
        else:
            position.target_price = _NEVER_HIT_SHORT_TARGET
        return position, new_cash

    def _close_position(
        self,
        position: _Position,
        *,
        exit_price: float,
        exit_time: pd.Timestamp,
        exit_reason: ExitReason,
        cash: float,
    ) -> tuple[AtrTrade, float]:
        exit_fee = abs(exit_price * position.size) * self.fee_pct
        if position.side == "long":
            gross = (exit_price - position.entry_price) * position.size
        else:
            gross = (position.entry_price - exit_price) * position.size
        final_leg_pnl = gross - position.entry_fee - exit_fee
        total_pnl = position.realized_pnl + final_leg_pnl
        fees = position.realized_fees + position.entry_fee + exit_fee
        entry_notional_full = position.entry_price * position.initial_size
        pnl_pct = (total_pnl / entry_notional_full) * 100.0 if entry_notional_full else 0.0
        r_multiple = aggregate_r_multiple(
            total_pnl, position.stop_distance, position.initial_size
        )
        # Release reserved notional for remaining size + gross; pay exit fee.
        entry_notional = position.entry_price * position.size
        new_cash = cash + entry_notional + gross - exit_fee
        trade = AtrTrade(
            entry_time=position.entry_time,
            exit_time=exit_time,
            side=position.side,
            entry_price=position.entry_price,
            exit_price=exit_price,
            size=position.initial_size,
            pnl=total_pnl,
            pnl_pct=pnl_pct,
            r_multiple=r_multiple,
            fees_paid=fees,
            exit_reason=exit_reason,
            stop_distance=position.stop_distance,
        )
        return trade, new_cash

    @staticmethod
    def _mark_equity(cash: float, position: _Position | None, close_px: float) -> float:
        if position is None:
            return cash
        entry_notional = position.entry_price * position.size
        if position.side == "long":
            unrealized = (close_px - position.entry_price) * position.size
        else:
            unrealized = (position.entry_price - close_px) * position.size
        return cash + entry_notional + unrealized

    def _empty_result(self) -> AtrBacktestResult:
        return AtrBacktestResult(
            trades=pd.DataFrame(),
            equity_curve=[self.initial_balance],
            total_trades=0,
            win_rate=0.0,
            net_profit_pct=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown_pct=0.0,
            profit_factor=0.0,
            expectancy_pct=0.0,
            expectancy_r=0.0,
            trade_records=[],
            exit_mode=self.exit_mode,
            atr_mult_trail=self.atr_mult_trail if self.exit_mode != "fixed_rr" else None,
        )

    def _build_result(
        self,
        trades: list[AtrTrade],
        equity_curve: list[float],
        timestamps: list[pd.Timestamp],
    ) -> AtrBacktestResult:
        if equity_curve:
            eq = pd.Series(equity_curve, dtype=float)
            rets = eq.pct_change().dropna()
        else:
            rets = pd.Series(dtype=float)

        pnls = [t.pnl for t in trades]
        pnl_pcts = [t.pnl_pct for t in trades]
        r_mults = [t.r_multiple for t in trades]
        wins = sum(1 for p in pnls if p > 0.0)
        total = len(trades)
        start = equity_curve[0] if equity_curve else self.initial_balance
        end = equity_curve[-1] if equity_curve else self.initial_balance
        net_profit_pct = ((end / start) - 1.0) * 100.0 if start else 0.0

        trades_df = pd.DataFrame(
            [
                {
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                    "side": t.side,
                    "entry_price": t.entry_price,
                    "exit_price": t.exit_price,
                    "size": t.size,
                    "pnl": t.pnl,
                    "pnl_pct": t.pnl_pct,
                    "r_multiple": t.r_multiple,
                    "fees_paid": t.fees_paid,
                    "exit_reason": t.exit_reason,
                }
                for t in trades
            ]
        )

        return AtrBacktestResult(
            trades=trades_df,
            equity_curve=equity_curve,
            total_trades=total,
            win_rate=(wins / total) if total else 0.0,
            net_profit_pct=net_profit_pct,
            sharpe_ratio=annualized_sharpe_ratio(rets, timestamps),
            sortino_ratio=sortino_ratio(rets, timestamps),
            max_drawdown_pct=max_drawdown_pct(equity_curve),
            profit_factor=profit_factor_from_pnls(pnls),
            expectancy_pct=expectancy_pct(pnl_pcts),
            expectancy_r=expectancy_r(r_mults),
            trade_records=trades,
            exit_mode=self.exit_mode,
            atr_mult_trail=self.atr_mult_trail if self.exit_mode != "fixed_rr" else None,
        )
