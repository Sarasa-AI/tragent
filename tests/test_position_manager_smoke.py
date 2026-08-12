"""Smoke tests for engine.position_manager Decimal sizing, ensemble exits, and FSM isolation."""

from __future__ import annotations

from decimal import Decimal

import pytest

from engine.position_manager.exit_orchestrator import ExitOrchestrator
from engine.position_manager.models import (
    ExitReason,
    OrderIntent,
    Position,
    PositionSide,
    PositionState,
)
from engine.position_manager.risk_engine import RiskEngine
from engine.regime import MarketRegime


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _open_long(
    *,
    qty: Decimal = Decimal("2"),
    entry: Decimal = Decimal("100"),
    stop: Decimal = Decimal("90"),
    tp: Decimal = Decimal("110"),
    partial_fired: bool = False,
) -> Position:
    return Position(
        symbol="BTCUSDT",
        side=PositionSide.LONG,
        entry_price=entry,
        qty=qty,
        remaining_qty=qty,
        state=PositionState.OPEN,
        partial_tp_fired=partial_fired,
        partial_tp_price=tp,
        initial_stop_price=stop,
        current_stop_price=stop,
    )


# ---------------------------------------------------------------------------
# RiskEngine — volatility parity + confidence scaling
# ---------------------------------------------------------------------------


class TestRiskEngineSizing:
    def setup_method(self) -> None:
        self.engine = RiskEngine(qty_precision=4, price_precision=2)

    def test_base_sizing_uses_round_down_and_decimals(self) -> None:
        result = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.01"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            entry_price=Decimal("100"),
            side=PositionSide.LONG,
        )
        # risk_amount = 10000 * 0.01 = 100; stop_distance = 20; qty = 5
        assert result.qty == Decimal("5.0000")
        assert result.risk_amount == Decimal("100.00")
        assert result.stop_distance == Decimal("20")
        assert result.initial_stop_price == Decimal("80.00")
        assert result.effective_risk_pct == Decimal("0.01")
        assert result.confidence_multiplier == Decimal("1")
        assert all(
            isinstance(v, Decimal)
            for v in (
                result.qty,
                result.risk_amount,
                result.stop_distance,
                result.initial_stop_price,
                result.effective_risk_pct,
                result.confidence_multiplier,
            )
        )

    def test_confidence_multiplier_scales_qty(self) -> None:
        base = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.01"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            confidence_multiplier=Decimal("1"),
        )
        half = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.01"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            confidence_multiplier=Decimal("0.5"),
        )
        strong = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.01"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            confidence_multiplier=Decimal("1.5"),
        )
        assert half.qty == Decimal("2.5000")
        assert base.qty == Decimal("5.0000")
        assert strong.qty == Decimal("7.5000")
        assert half.effective_risk_pct == Decimal("0.005")
        assert strong.effective_risk_pct == Decimal("0.015")

    def test_confidence_multiplier_clamped_to_bounds(self) -> None:
        low = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.01"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            confidence_multiplier=Decimal("0.1"),
        )
        high = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.01"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            confidence_multiplier=Decimal("3"),
        )
        assert low.confidence_multiplier == Decimal("0.5")
        assert high.confidence_multiplier == Decimal("1.5")
        assert low.qty == Decimal("2.5000")
        assert high.qty == Decimal("7.5000")

    def test_effective_risk_pct_circuit_breaker_at_2pct(self) -> None:
        # 0.02 * 1.5 = 0.03 would exceed the hard 0.02 cap
        result = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.02"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            confidence_multiplier=Decimal("1.5"),
        )
        assert result.effective_risk_pct == Decimal("0.02")
        assert result.confidence_multiplier == Decimal("1.5")
        # risk_amount = 10000 * 0.02 = 200; stop = 20; qty = 10
        assert result.risk_amount == Decimal("200.00")
        assert result.qty == Decimal("10.0000")

        # Base risk alone above 2% is also capped
        capped = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.05"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            confidence_multiplier=Decimal("1"),
        )
        assert capped.effective_risk_pct == Decimal("0.02")
        assert capped.risk_amount == Decimal("200.00")

    def test_qty_round_down_never_oversize(self) -> None:
        # risk_amount=100, stop_distance=30 → 3.333... → ROUND_DOWN to 3.3333
        result = self.engine.calculate_position_size(
            account_equity=Decimal("10000"),
            risk_pct=Decimal("0.01"),
            atr_value=Decimal("15"),
            atr_multiplier=Decimal("2"),
        )
        assert result.qty == Decimal("3.3333")
        assert result.qty * result.stop_distance <= result.risk_amount

    def test_min_notional_clamp(self) -> None:
        result = self.engine.calculate_position_size(
            account_equity=Decimal("100"),
            risk_pct=Decimal("0.01"),
            atr_value=Decimal("10"),
            atr_multiplier=Decimal("2"),
            entry_price=Decimal("100"),
            min_notional=Decimal("50"),
        )
        # Without clamp: risk=1, stop=20 → qty=0.05, notional=5 < 50
        # With clamp: qty = 50/100 = 0.5
        assert result.qty == Decimal("0.5000")

    def test_rejects_non_decimal_inputs(self) -> None:
        with pytest.raises(TypeError, match="account_equity"):
            self.engine.calculate_position_size(
                account_equity=10000,  # type: ignore[arg-type]
                risk_pct=Decimal("0.01"),
                atr_value=Decimal("10"),
                atr_multiplier=Decimal("2"),
            )


class TestConfidenceMultiplierHelper:
    def test_adx_endpoints_and_midpoint(self) -> None:
        assert RiskEngine.compute_confidence_multiplier(Decimal("10")) == Decimal("0.5")
        assert RiskEngine.compute_confidence_multiplier(Decimal("20")) == Decimal("0.5")
        assert RiskEngine.compute_confidence_multiplier(Decimal("40")) == Decimal("1.5")
        assert RiskEngine.compute_confidence_multiplier(Decimal("50")) == Decimal("1.5")
        mid = RiskEngine.compute_confidence_multiplier(Decimal("30"))
        assert mid == Decimal("1.0")


# ---------------------------------------------------------------------------
# ExitOrchestrator — ensemble regime switching
# ---------------------------------------------------------------------------


class TestEnsembleExits:
    def setup_method(self) -> None:
        self.orch = ExitOrchestrator(
            partial_tp_fraction=Decimal("0.5"),
            chandelier_multiplier=Decimal("3"),
            qty_precision=4,
            price_precision=2,
        )

    def test_trend_skips_partial_tp_emits_chandelier(self) -> None:
        pos = _open_long()
        # Price crossed TP (110) and highs allow a tighter chandelier stop
        instructions = self.orch.evaluate(
            pos,
            current_price=Decimal("120"),
            bar_highs=[Decimal("100"), Decimal("125")],
            atr_value=Decimal("5"),
            regime_state=MarketRegime.TREND,
        )
        assert len(instructions) == 1
        assert instructions[0].reason is ExitReason.TRAILING_STOP
        assert instructions[0].intent is OrderIntent.STOP_UPDATE
        # candidate = 125 - 3*5 = 110; ratchet max(110, 90) = 110
        assert instructions[0].stop_price == Decimal("110.00")
        assert pos.partial_tp_fired is False
        assert pos.state is PositionState.OPEN

    def test_mean_reversion_fires_partial_tp_same_bar_skip(self) -> None:
        pos = _open_long()
        instructions = self.orch.evaluate(
            pos,
            current_price=Decimal("120"),
            bar_highs=[Decimal("100"), Decimal("125")],
            atr_value=Decimal("5"),
            regime_state=MarketRegime.MEAN_REVERSION,
        )
        assert len(instructions) == 1
        assert instructions[0].reason is ExitReason.PARTIAL_TP
        assert instructions[0].intent is OrderIntent.PARTIAL_EXIT
        assert instructions[0].qty == Decimal("1.0000")
        # Orchestrator must not mutate position
        assert pos.partial_tp_fired is False
        assert pos.state is PositionState.OPEN

    def test_default_none_regime_uses_architecture_d(self) -> None:
        pos = _open_long()
        instructions = self.orch.evaluate(
            pos,
            current_price=Decimal("120"),
            bar_highs=[Decimal("125")],
            atr_value=Decimal("5"),
            regime_state=None,
        )
        assert len(instructions) == 1
        assert instructions[0].reason is ExitReason.PARTIAL_TP

    def test_closed_position_returns_empty(self) -> None:
        pos = _open_long()
        pos.state = PositionState.CLOSED
        instructions = self.orch.evaluate(
            pos,
            current_price=Decimal("120"),
            bar_highs=[Decimal("125")],
            atr_value=Decimal("5"),
        )
        assert instructions == []
        assert pos.state is PositionState.CLOSED

    def test_evaluate_does_not_mutate_fsm_fields(self) -> None:
        pos = _open_long()
        before_state = pos.state
        before_fired = pos.partial_tp_fired
        before_stop = pos.current_stop_price
        self.orch.evaluate(
            pos,
            current_price=Decimal("120"),
            bar_highs=[Decimal("125")],
            atr_value=Decimal("5"),
            regime_state=MarketRegime.TREND,
        )
        assert pos.state is before_state
        assert pos.partial_tp_fired is before_fired
        assert pos.current_stop_price == before_stop

    def test_after_partial_fired_both_regimes_use_chandelier(self) -> None:
        pos = _open_long(partial_fired=True)
        pos.state = PositionState.PARTIALLY_CLOSED
        for regime in (MarketRegime.TREND, MarketRegime.MEAN_REVERSION, None):
            instructions = self.orch.evaluate(
                pos,
                current_price=Decimal("120"),
                bar_highs=[Decimal("125")],
                atr_value=Decimal("5"),
                regime_state=regime,
            )
            assert len(instructions) == 1
            assert instructions[0].reason is ExitReason.TRAILING_STOP
