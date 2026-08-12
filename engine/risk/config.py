"""Typed configuration for the risk management layer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskConfig:
    """Portfolio and execution risk thresholds.

    Every guard is individually disable-able by setting its threshold to
    ``None``. Defaults are production-oriented but still opt-in at the
    runner/CLI layer (pass ``risk_manager=None`` to skip risk entirely).
    """

    # Portfolio RiskEngine
    max_daily_drawdown_pct: float | None = 5.0
    max_position_notional: float | None = None
    max_leverage: float | None = 1.0
    max_consecutive_losses: int | None = 3
    cooldown_hours: float = 24.0

    # CircuitBreaker
    max_feed_staleness_sec: float | None = 300.0
    max_slippage_pct: float | None = 1.0
    max_orders_per_window: int | None = 10
    order_rate_window_sec: float = 60.0

    # Proactive extras
    max_bar_range_mult: float | None = 20.0
    max_total_drawdown_pct: float | None = 20.0
    reconcile_cash_tolerance: float = 1.0
    reconcile_size_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        if self.max_daily_drawdown_pct is not None and not (
            0.0 < self.max_daily_drawdown_pct <= 100.0
        ):
            raise ValueError(
                f"max_daily_drawdown_pct must be in (0, 100], "
                f"got {self.max_daily_drawdown_pct}"
            )
        if self.max_position_notional is not None and self.max_position_notional <= 0:
            raise ValueError(
                f"max_position_notional must be > 0, got {self.max_position_notional}"
            )
        if self.max_leverage is not None and self.max_leverage <= 0:
            raise ValueError(f"max_leverage must be > 0, got {self.max_leverage}")
        if self.max_consecutive_losses is not None and self.max_consecutive_losses < 1:
            raise ValueError(
                f"max_consecutive_losses must be >= 1, got {self.max_consecutive_losses}"
            )
        if self.cooldown_hours < 0:
            raise ValueError(f"cooldown_hours must be >= 0, got {self.cooldown_hours}")
        if self.max_feed_staleness_sec is not None and self.max_feed_staleness_sec < 0:
            raise ValueError(
                f"max_feed_staleness_sec must be >= 0, got {self.max_feed_staleness_sec}"
            )
        if self.max_slippage_pct is not None and self.max_slippage_pct < 0:
            raise ValueError(
                f"max_slippage_pct must be >= 0, got {self.max_slippage_pct}"
            )
        if self.max_orders_per_window is not None and self.max_orders_per_window < 1:
            raise ValueError(
                f"max_orders_per_window must be >= 1, got {self.max_orders_per_window}"
            )
        if self.order_rate_window_sec <= 0:
            raise ValueError(
                f"order_rate_window_sec must be > 0, got {self.order_rate_window_sec}"
            )
        if self.max_bar_range_mult is not None and self.max_bar_range_mult <= 0:
            raise ValueError(
                f"max_bar_range_mult must be > 0, got {self.max_bar_range_mult}"
            )
        if self.max_total_drawdown_pct is not None and not (
            0.0 < self.max_total_drawdown_pct <= 100.0
        ):
            raise ValueError(
                f"max_total_drawdown_pct must be in (0, 100], "
                f"got {self.max_total_drawdown_pct}"
            )
        if self.reconcile_cash_tolerance < 0:
            raise ValueError(
                f"reconcile_cash_tolerance must be >= 0, "
                f"got {self.reconcile_cash_tolerance}"
            )
        if self.reconcile_size_tolerance < 0:
            raise ValueError(
                f"reconcile_size_tolerance must be >= 0, "
                f"got {self.reconcile_size_tolerance}"
            )
