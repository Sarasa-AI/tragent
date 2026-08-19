"""Every alert names the strategy that produced it.

The vague message this replaces was ``"Strategy stopped"`` — indistinguishable
between Architecture C and Architecture D running the same symbol. These tests
pin attribution: strategy id, architecture, symbol, timeframe, event, state,
reason, timestamp, and risk context on every strategy-scoped alert; and an
explicit ``PORTFOLIO`` label on the only alerts that are allowed to be global.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from engine.notifications.strategy_notifier import (
    AlertEvent,
    PortfolioNotifier,
    StrategyAlert,
    StrategyIdentity,
    StrategyNotifier,
    identity_from_settings,
)
from engine.orchestration.risk_manager import (
    PortfolioRiskConfig,
    PortfolioRiskManager,
    StrategyAllocation,
)

FIXED_NOW = pd.Timestamp("2026-08-18T12:00:00Z")


class RecordingTransport:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def send_message(self, text: str) -> None:
        self.messages.append(text)


class BrokenTransport:
    def send_message(self, text: str) -> None:
        raise RuntimeError("telegram unreachable")


def identity(
    strategy_id: str = "Architecture-D-ETH",
    architecture: str = "regime_partial_tp",
) -> StrategyIdentity:
    return StrategyIdentity(
        strategy_id=strategy_id,
        architecture=architecture,
        symbol="ETH/USDT",
        timeframe="4h",
    )


def notifier(
    strategy_id: str = "Architecture-D-ETH",
    architecture: str = "regime_partial_tp",
    *,
    state: str = "FLAT",
    transport: Any = None,
) -> tuple[StrategyNotifier, RecordingTransport]:
    tx = transport if transport is not None else RecordingTransport()
    return (
        StrategyNotifier(
            tx,
            identity(strategy_id, architecture),
            state_provider=lambda: state,
            now_fn=lambda: FIXED_NOW,
        ),
        tx,
    )


# ---------------------------------------------------------------------------
# The two example alerts from the brief
# ---------------------------------------------------------------------------


def test_arch_d_stopped_connection_timeout() -> None:
    """``Architecture-D-ETH stopped: connection timeout``"""
    n, tx = notifier("Architecture-D-ETH", "regime_partial_tp", state="STOPPED")
    alert = n.notify_stopped("connection timeout")
    assert alert.summary() == "Architecture-D-ETH stopped: connection timeout"
    body = tx.messages[-1]
    assert "Architecture-D-ETH" in body
    assert "connection timeout" in body
    assert "STOPPED" in body


def test_arch_c_stopped_risk_limit_exceeded() -> None:
    """``Architecture-C-ETH stopped: risk limit exceeded``"""
    n, tx = notifier("Architecture-C-ETH", "regime_chandelier", state="STOPPED")
    alert = n.notify_stopped("risk limit exceeded")
    assert alert.summary() == "Architecture-C-ETH stopped: risk limit exceeded"
    assert "Architecture-C-ETH" in tx.messages[-1]


def test_two_strategies_produce_distinguishable_stop_alerts() -> None:
    tx = RecordingTransport()
    d, _ = notifier("Architecture-D-ETH", "regime_partial_tp", transport=tx)
    c, _ = notifier("Architecture-C-ETH", "regime_chandelier", transport=tx)
    d.notify_stopped("connection timeout")
    c.notify_stopped("risk limit exceeded")
    assert len(tx.messages) == 2
    assert "Architecture-D-ETH" in tx.messages[0]
    assert "Architecture-C-ETH" in tx.messages[1]
    assert tx.messages[0] != tx.messages[1]


def test_no_alert_is_anonymous() -> None:
    """Every strategy-scoped alert carries the strategy id in its body."""
    n, tx = notifier()
    n.notify_started()
    n.notify_state_change("FLAT", "LONG", reason="breakout")
    n.notify_entry(side="long", qty=1.5, price=2_000)
    n.notify_partial_tp(realized_pnl=25.0, remaining_qty=0.75)
    n.notify_exit(total_pnl=50.0, reason="trailing_stop")
    n.notify_kill_switch("manual stop")
    n.notify_error("sizing failed")
    n.notify_stopped("shutdown")
    assert len(tx.messages) == 8
    for message in tx.messages:
        assert "Architecture-D-ETH" in message
        assert "ETH/USDT" in message
        assert "4h" in message


# ---------------------------------------------------------------------------
# Required alert fields
# ---------------------------------------------------------------------------


def test_alert_contains_every_required_field() -> None:
    n, tx = notifier(state="LONG")
    n.alert(
        AlertEvent.ERROR,
        reason="order rejected",
        risk={"portfolio_exposure": 4_200.0},
    )
    body = tx.messages[-1]
    assert "Architecture-D-ETH" in body  # strategy id
    assert "regime_partial_tp" in body  # architecture
    assert "ETH/USDT" in body  # symbol
    assert "4h" in body  # timeframe
    assert "ERROR" in body  # event type
    assert "LONG" in body  # current state
    assert "order rejected" in body  # reason
    assert str(FIXED_NOW) in body  # timestamp
    assert "portfolio_exposure" in body  # risk info


def test_alert_as_dict_is_machine_readable() -> None:
    n, _ = notifier(state="LONG")
    alert = n.notify_stopped("connection timeout", risk={"scope": "strategy"})
    payload = alert.as_dict()
    assert payload["strategy_id"] == "Architecture-D-ETH"
    assert payload["architecture"] == "regime_partial_tp"
    assert payload["symbol"] == "ETH/USDT"
    assert payload["timeframe"] == "4h"
    assert payload["event"] == "STOPPED"
    assert payload["state"] == "LONG"
    assert payload["reason"] == "connection timeout"
    assert payload["timestamp"] == str(FIXED_NOW)
    assert payload["risk"]["scope"] == "strategy"


def test_state_is_read_live_from_the_owning_strategy() -> None:
    current = {"value": "FLAT"}
    n = StrategyNotifier(
        RecordingTransport(),
        identity(),
        state_provider=lambda: current["value"],
        now_fn=lambda: FIXED_NOW,
    )
    first = n.notify_error("a")
    current["value"] = "ERROR"
    second = n.notify_error("b")
    assert first.state == "FLAT"
    assert second.state == "ERROR"


def test_explicit_state_overrides_the_provider() -> None:
    n, _ = notifier(state="FLAT")
    alert = n.notify_stopped("x", state="STOPPED")
    assert alert.state == "STOPPED"


def test_broken_state_provider_does_not_break_alerting() -> None:
    def boom() -> str:
        raise RuntimeError("state unavailable")

    n = StrategyNotifier(RecordingTransport(), identity(), state_provider=boom)
    alert = n.notify_error("something")
    assert alert.state == "UNKNOWN"


# ---------------------------------------------------------------------------
# Risk-rejection attribution
# ---------------------------------------------------------------------------


def test_risk_rejection_is_attributed_to_the_requesting_strategy() -> None:
    risk = PortfolioRiskManager(
        config=PortfolioRiskConfig(max_total_exposure_pct=0.1),
        initial_equity=10_000.0,
    )
    risk.register(StrategyAllocation("Architecture-D-ETH", 1.0))
    decision = risk.reserve("Architecture-D-ETH", 5_000.0)
    assert not decision.allowed

    n, tx = notifier("Architecture-D-ETH")
    alert = n.notify_risk_rejected(decision)
    assert alert.event is AlertEvent.RISK_REJECTED
    assert alert.risk["requested_notional"] == pytest.approx(5_000.0)
    assert alert.risk["global_limit"] == pytest.approx(1_000.0)
    assert alert.risk["code"] == "GLOBAL_EXPOSURE_EXCEEDED"
    body = tx.messages[-1]
    assert "Architecture-D-ETH" in body
    assert "GLOBAL_EXPOSURE_EXCEEDED" in body


def test_risk_rejection_includes_the_full_portfolio_breakdown() -> None:
    risk = PortfolioRiskManager(
        config=PortfolioRiskConfig(max_total_exposure_pct=0.5),
        initial_equity=10_000.0,
    )
    risk.register(StrategyAllocation("Architecture-D-ETH", 0.6))
    risk.register(StrategyAllocation("Architecture-C-ETH", 0.4))
    risk.reserve("Architecture-C-ETH", 4_000.0)
    decision = risk.reserve("Architecture-D-ETH", 2_000.0)

    n, _ = notifier("Architecture-D-ETH")
    alert = n.notify_risk_rejected(decision)
    breakdown = alert.risk["per_strategy_exposure"]
    assert breakdown["Architecture-C-ETH"] == pytest.approx(4_000.0)
    assert breakdown["Architecture-D-ETH"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Portfolio-scoped alerts
# ---------------------------------------------------------------------------


def test_portfolio_alert_is_explicitly_labelled() -> None:
    tx = RecordingTransport()
    p = PortfolioNotifier(tx, now_fn=lambda: FIXED_NOW)
    p.notify(
        "HALT",
        "aggregate drawdown breach",
        strategies=["Architecture-C-ETH", "Architecture-D-ETH"],
        risk={"total_exposure": 9_500.0},
    )
    body = tx.messages[-1]
    assert "PORTFOLIO HALT" in body
    assert "aggregate drawdown breach" in body
    assert "Architecture-C-ETH" in body
    assert "Architecture-D-ETH" in body
    assert "Strategies affected (2)" in body
    assert "total_exposure" in body


def test_portfolio_alert_names_every_strategy_it_stopped() -> None:
    tx = RecordingTransport()
    p = PortfolioNotifier(tx)
    ids = [f"S{i}" for i in range(5)]
    p.notify("HALT", "exchange outage", strategies=ids)
    body = tx.messages[-1]
    for sid in ids:
        assert sid in body


def test_a_generic_stopped_message_is_not_reachable_per_strategy() -> None:
    """A strategy notifier cannot emit an unattributed 'stopped' message."""
    n, tx = notifier()
    n.notify_stopped("")
    body = tx.messages[-1]
    assert "Architecture-D-ETH" in body
    # And the one-line summary still identifies the owner even with no reason.
    assert n.sent[-1].summary() == "Architecture-D-ETH stopped"


# ---------------------------------------------------------------------------
# Delivery robustness
# ---------------------------------------------------------------------------


def test_transport_failure_never_propagates() -> None:
    n = StrategyNotifier(BrokenTransport(), identity())
    alert = n.notify_stopped("connection timeout")  # must not raise
    assert alert.reason == "connection timeout"
    assert len(n.sent) == 1


def test_alerts_are_recorded_even_without_a_transport() -> None:
    n = StrategyNotifier(None, identity())
    n.notify_started()
    n.notify_stopped("done")
    assert [a.event for a in n.sent] == [AlertEvent.STARTED, AlertEvent.STOPPED]


def test_portfolio_transport_failure_never_propagates() -> None:
    p = PortfolioNotifier(BrokenTransport())
    p.notify("HALT", "outage")  # must not raise
    assert len(p.sent) == 1


# ---------------------------------------------------------------------------
# FSM bridge and helpers
# ---------------------------------------------------------------------------


def test_fsm_transition_bridge_attributes_the_strategy() -> None:
    n, tx = notifier()

    class FakeState:
        def __init__(self, value: str) -> None:
            self.value = value

    n.on_fsm_transition(
        position=object(),
        from_state=FakeState("OPEN"),
        to_state=FakeState("CLOSED"),
        reason="trailing stop",
    )
    body = tx.messages[-1]
    assert "Architecture-D-ETH" in body
    assert "OPEN" in body
    assert "CLOSED" in body
    assert "trailing stop" in body


def test_identity_from_settings() -> None:
    from engine.strategy_config import strategy_settings_from_mapping

    settings = strategy_settings_from_mapping(
        {
            "strategy_id": "Architecture-C-ETH",
            "architecture": "regime_chandelier",
            "symbol": "ETH/USDT",
            "timeframe": "4h",
            "wfo_artifact": "artifacts/wfo/eth_arch_c.json",
            "indicators": {"donchian_period": 30, "atr_period": 10},
            "entry": {"adx_threshold": 25.0, "vol_percentile_min": 0.3},
            "exits": {
                "exit_mode": "chandelier",
                "atr_mult_sl": 1.5,
                "rr": 1.5,
                "atr_mult_trail": 3.0,
            },
            "risk": {"allocation_pct": 0.4},
        }
    )
    ident = identity_from_settings(settings)
    assert ident.strategy_id == "Architecture-C-ETH"
    assert ident.architecture == "regime_chandelier"
    assert ident.timeframe == "4h"


@pytest.mark.parametrize(
    "event,expected",
    [
        (AlertEvent.STOPPED, "stopped"),
        (AlertEvent.STARTED, "started"),
        (AlertEvent.KILL_SWITCH, "kill switch engaged"),
        (AlertEvent.RISK_REJECTED, "order rejected by portfolio risk"),
        (AlertEvent.ERROR, "error"),
        (AlertEvent.ENTRY, "entered"),
        (AlertEvent.EXIT, "exited"),
        (AlertEvent.PARTIAL_TP, "took partial profit"),
        (AlertEvent.STATE_CHANGE, "state change"),
        (AlertEvent.HEARTBEAT, "heartbeat"),
    ],
)
def test_every_event_has_a_summary_verb(event: AlertEvent, expected: str) -> None:
    alert = StrategyAlert(
        identity=identity(), event=event, state="FLAT", reason="why"
    )
    assert alert.summary() == f"Architecture-D-ETH {expected}: why"


def test_kill_switch_alert_records_scope() -> None:
    n, tx = notifier()
    n.notify_kill_switch("portfolio halt", scope="portfolio")
    assert "portfolio" in tx.messages[-1]


def test_entry_alert_carries_risk_context() -> None:
    n, tx = notifier()
    n.notify_entry(
        side="long",
        qty=2.0,
        price=2_100,
        stop_price=2_050,
        risk={"allocation_pct": 0.6, "portfolio_exposure": 4_200.0},
    )
    body = tx.messages[-1]
    assert "LONG" in body
    assert "2050" in body.replace(",", "")
    assert "allocation_pct" in body
