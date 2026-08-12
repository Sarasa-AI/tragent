"""
Deterministic risk and position-sizing calculations.

All arithmetic uses ``decimal.Decimal`` with explicit rounding.
Results are reproducible given identical inputs.

Volatility parity is achieved by sizing inversely to ATR stop distance.
Trend-strength scaling is applied via ``confidence_multiplier``.
"""

from __future__ import annotations

import logging
from decimal import ROUND_DOWN, Decimal
from typing import NamedTuple

from engine.position_manager.models import PositionSide

logger = logging.getLogger(__name__)

_CONF_MIN = Decimal("0.5")
_CONF_MAX = Decimal("1.5")
_MAX_EFFECTIVE_RISK_PCT = Decimal("0.02")  # hard circuit breaker — never exceed 2%
_DEFAULT_WEAK_ADX = Decimal("20")
_DEFAULT_STRONG_ADX = Decimal("40")


class SizingResult(NamedTuple):
    """Immutable output of initial position sizing."""

    qty: Decimal
    risk_amount: Decimal
    stop_distance: Decimal
    initial_stop_price: Decimal
    effective_risk_pct: Decimal
    confidence_multiplier: Decimal


class RiskEngine:
    """
    Computes initial size and anchors stops to actual fills.

    Formula chain::

        effective_risk_pct = min(
            risk_pct × clamp(confidence_multiplier, 0.5, 1.5),
            0.02,  # absolute circuit breaker
        )
        risk_amount        = account_equity × effective_risk_pct
        stop_distance      = atr_value × atr_multiplier   # volatility parity
        qty                = risk_amount / stop_distance  (ROUND_DOWN to precision)
        initial_stop       = entry ± stop_distance        (side-dependent)
    """

    def __init__(self, *, qty_precision: int = 8, price_precision: int = 8) -> None:
        if qty_precision < 0 or price_precision < 0:
            raise ValueError("precision must be >= 0")
        self._qty_precision = qty_precision
        self._price_precision = price_precision

    # ------------------------------------------------------------------
    # Confidence / trend-strength helper
    # ------------------------------------------------------------------

    @staticmethod
    def compute_confidence_multiplier(
        adx_value: Decimal,
        *,
        weak_adx: Decimal = _DEFAULT_WEAK_ADX,
        strong_adx: Decimal = _DEFAULT_STRONG_ADX,
    ) -> Decimal:
        """
        Map ADX into ``[0.5, 1.5]`` for trend-strength sizing.

        - ADX <= ``weak_adx``  → 0.5 (choppy / weak trend)
        - ADX >= ``strong_adx`` → 1.5 (exceptionally strong signal)
        - Mid-band: linear interpolation between the endpoints
        """
        if not isinstance(adx_value, Decimal):
            raise TypeError(f"adx_value must be Decimal, got {type(adx_value).__name__}")
        if adx_value < 0:
            raise ValueError(f"adx_value must be >= 0, got {adx_value}")
        if not isinstance(weak_adx, Decimal) or not isinstance(strong_adx, Decimal):
            raise TypeError("weak_adx and strong_adx must be Decimal")
        if strong_adx <= weak_adx:
            raise ValueError("strong_adx must be > weak_adx")

        if adx_value <= weak_adx:
            return _CONF_MIN
        if adx_value >= strong_adx:
            return _CONF_MAX

        span = strong_adx - weak_adx
        t = (adx_value - weak_adx) / span
        return _CONF_MIN + t * (_CONF_MAX - _CONF_MIN)

    @staticmethod
    def _clamp_confidence(multiplier: Decimal) -> Decimal:
        if not isinstance(multiplier, Decimal):
            raise TypeError(
                f"confidence_multiplier must be Decimal, got {type(multiplier).__name__}"
            )
        if multiplier <= 0:
            raise ValueError(f"confidence_multiplier must be > 0, got {multiplier}")
        if multiplier < _CONF_MIN:
            return _CONF_MIN
        if multiplier > _CONF_MAX:
            return _CONF_MAX
        return multiplier

    # ------------------------------------------------------------------
    # Initial sizing
    # ------------------------------------------------------------------

    def calculate_position_size(
        self,
        account_equity: Decimal,
        risk_pct: Decimal,
        atr_value: Decimal,
        atr_multiplier: Decimal,
        *,
        entry_price: Decimal | None = None,
        side: PositionSide = PositionSide.LONG,
        confidence_multiplier: Decimal = Decimal("1"),
        min_notional: Decimal | None = None,
    ) -> SizingResult:
        """
        Calculate initial position size and stop from equity risk and ATR.

        Parameters
        ----------
        account_equity:
            Current account equity (Decimal).
        risk_pct:
            Base fraction of equity to risk (e.g. ``Decimal("0.01")`` = 1%).
            After confidence scaling, ``effective_risk_pct`` is hard-capped
            at ``Decimal("0.02")``.
        atr_value:
            Lagged ATR used for stop distance (volatility parity divisor).
        atr_multiplier:
            Multiplier applied to ATR for stop distance.
        entry_price:
            Optional estimated entry; used to materialize ``initial_stop_price``
            and for ``min_notional`` clamping.
        side:
            LONG or SHORT — determines stop direction from entry.
        confidence_multiplier:
            Trend-strength scale; clamped to ``[0.5, 1.5]``. Cannot push
            ``effective_risk_pct`` above the 2% circuit breaker.
        min_notional:
            Optional exchange minimum notional. When provided with
            ``entry_price``, qty is bumped to the minimum viable size.
        """
        equity = self._require_positive(account_equity, "account_equity")
        risk = self._require_positive(risk_pct, "risk_pct")
        atr = self._require_positive(atr_value, "atr_value")
        mult = self._require_positive(atr_multiplier, "atr_multiplier")
        conf = self._clamp_confidence(confidence_multiplier)

        effective_risk_pct = risk * conf
        if effective_risk_pct > _MAX_EFFECTIVE_RISK_PCT:
            logger.warning(
                "effective_risk_pct %s exceeds circuit breaker %s; capping.",
                effective_risk_pct,
                _MAX_EFFECTIVE_RISK_PCT,
            )
            effective_risk_pct = _MAX_EFFECTIVE_RISK_PCT
        risk_amount = (equity * effective_risk_pct).quantize(
            Decimal("0.01"),
            rounding=ROUND_DOWN,
        )
        stop_distance = atr * mult

        if stop_distance <= 0:
            raise ValueError(f"stop_distance must be > 0, got {stop_distance}")

        qty_quantum = Decimal(10) ** -self._qty_precision
        qty = (risk_amount / stop_distance).quantize(qty_quantum, rounding=ROUND_DOWN)

        if min_notional is not None:
            floor = self._require_positive(min_notional, "min_notional")
            if entry_price is None:
                raise ValueError("entry_price is required when min_notional is set")
            entry = self._require_positive(entry_price, "entry_price")
            notional = qty * entry
            if notional < floor:
                logger.warning(
                    "Computed notional %s < min_notional %s; "
                    "clamping qty to minimum viable order.",
                    notional,
                    floor,
                )
                qty = (floor / entry).quantize(qty_quantum, rounding=ROUND_DOWN)

        if qty <= 0:
            raise ValueError(
                f"Computed qty={qty} after ROUND_DOWN — "
                "equity/risk_pct too small for this instrument."
            )

        if entry_price is not None:
            stop_price = self.recalc_stop_from_fill(entry_price, stop_distance, side)
        else:
            stop_price = Decimal("0")

        logger.info(
            "Sizing: equity=%s risk_pct=%s conf=%s → effective_risk=%s "
            "risk_amount=%s qty=%s stop_distance=%s",
            equity,
            risk,
            conf,
            effective_risk_pct,
            risk_amount,
            qty,
            stop_distance,
        )
        return SizingResult(
            qty=qty,
            risk_amount=risk_amount,
            stop_distance=stop_distance,
            initial_stop_price=stop_price,
            effective_risk_pct=effective_risk_pct,
            confidence_multiplier=conf,
        )

    # ------------------------------------------------------------------
    # Fill-anchored stop
    # ------------------------------------------------------------------

    def recalc_stop_from_fill(
        self,
        fill_price: Decimal,
        stop_distance: Decimal,
        side: PositionSide,
    ) -> Decimal:
        """
        Anchor the initial stop to the *actual* fill price.

        LONG  → ``fill_price - stop_distance``
        SHORT → ``fill_price + stop_distance``

        Must be called after entry fill confirmation so slippage cannot
        silently inflate risk beyond the sized stop distance.
        """
        fill = self._require_positive(fill_price, "fill_price")
        distance = self._require_positive(stop_distance, "stop_distance")

        if side is PositionSide.LONG:
            stop = fill - distance
        else:
            stop = fill + distance

        price_quantum = Decimal(10) ** -self._price_precision
        return stop.quantize(price_quantum, rounding=ROUND_DOWN)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_positive(value: Decimal, name: str) -> Decimal:
        if not isinstance(value, Decimal):
            raise TypeError(f"{name} must be Decimal, got {type(value).__name__}")
        if value <= 0:
            raise ValueError(f"{name} must be > 0, got {value}")
        return value
