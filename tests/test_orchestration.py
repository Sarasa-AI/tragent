"""Multi-strategy orchestration: state isolation, allocation, independent kills.

The failure mode these tests guard against is a single process-wide notion of
"the strategy": one ``state=FLAT``, one kill switch, one capital pool. Every test
below runs two engines at once and asserts that acting on one leaves the other
untouched.
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import yaml

from engine.notifications.strategy_notifier import StrategyNotifier, identity_from_settings
from engine.orchestration import (
    Engine,
    PortfolioRiskConfig,
    PortfolioRiskManager,
    StrategyAllocation,
    StrategyOrchestrator,
    StrategyState,
)
from engine.strategy_config import (
    TimeframeMismatchError,
    strategy_settings_from_mapping,
)

# ---------------------------------------------------------------------------
# Fixtures / doubles
# ---------------------------------------------------------------------------


def _ohlcv(n: int = 400, *, trend: float = 0.0, seed: int = 3) -> list[list[float]]:
    """ccxt-shaped OHLCV rows: [ms, open, high, low, close, volume]."""
    rng = np.random.default_rng(seed)
    price = 2_000.0
    base_ms = 1_600_000_000_000
    step_ms = 4 * 3600 * 1000
    rows: list[list[float]] = []
    for i in range(n):
        price *= 1.0 + trend + float(rng.normal(0, 0.004))
        high = price * 1.006
        low = price * 0.994
        rows.append(
            [base_ms + i * step_ms, price * 0.999, high, low, price, 1_000.0]
        )
    return rows


class FakeMarketData:
    """Deterministic market data; can be told to fail."""

    def __init__(
        self,
        *,
        last: float = 2_000.0,
        ohlcv: list[list[float]] | None = None,
        fail_with: Exception | None = None,
    ) -> None:
        self.last = last
        self.rows = ohlcv if ohlcv is not None else _ohlcv()
        self.fail_with = fail_with
        self.ticker_calls = 0
        self.ohlcv_calls: list[tuple[str, str, int]] = []

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        self.ticker_calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return {"symbol": symbol, "last": self.last}

    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> Sequence[Sequence[Any]]:
        if self.fail_with is not None:
            raise self.fail_with
        self.ohlcv_calls.append((symbol, timeframe, limit))
        return self.rows[-limit:]


class RecordingTransport:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def send_message(self, text: str) -> None:
        self.messages.append(text)


def settings_for(
    strategy_id: str,
    *,
    architecture: str = "regime_chandelier",
    exit_mode: str = "chandelier",
    timeframe: str = "4h",
    allocation_pct: float = 0.5,
    symbol: str = "ETH/USDT",
    donchian_period: int = 20,
) -> Any:
    return strategy_settings_from_mapping(
        {
            "strategy_id": strategy_id,
            "architecture": architecture,
            "symbol": symbol,
            "timeframe": timeframe,
            "wfo_artifact": "artifacts/wfo/fake.json",
            "indicators": {
                "donchian_period": donchian_period,
                "atr_period": 10,
                "adx_period": 14,
                "ema_period": 50,
                "vol_lookback": 50,
            },
            "entry": {
                "adx_threshold": 10.0,
                "vol_percentile_min": 0.0,
                "side": "long_only",
            },
            "exits": {
                "exit_mode": exit_mode,
                "atr_mult_sl": 1.5,
                "rr": 1.5,
                "atr_mult_trail": 3.0,
            },
            "risk": {"risk_pct": 0.01, "allocation_pct": allocation_pct},
            "execution": {
                "poll_interval_s": 0.001,
                "ohlcv_limit": 300,
                "bar_history_cap": 60,
            },
        },
        source_path=f"<{strategy_id}>",
    )


def build_engine(
    strategy_id: str,
    *,
    risk: PortfolioRiskManager,
    market_data: Any = None,
    transport: Any = None,
    **kwargs: Any,
) -> Engine:
    settings = settings_for(strategy_id, **kwargs)
    if strategy_id not in risk.per_strategy_exposure():
        risk.register(
            StrategyAllocation(
                strategy_id=strategy_id,
                allocation_pct=settings.risk.allocation_pct,
                architecture=settings.architecture,
                symbol=settings.symbol,
                timeframe=settings.timeframe,
            )
        )
    engine = Engine(
        settings,
        market_data=market_data or FakeMarketData(),
        risk_manager=risk,
        allocated_equity=Decimal(str(risk.equity()))
        * Decimal(str(settings.risk.allocation_pct)),
    )
    engine.notifier = StrategyNotifier(
        transport,
        identity_from_settings(settings),
        state_provider=lambda: engine.state.state.value,
    )
    return engine


@pytest.fixture
def risk() -> PortfolioRiskManager:
    return PortfolioRiskManager(
        config=PortfolioRiskConfig(max_total_exposure_pct=1.0),
        initial_equity=10_000.0,
    )


# ---------------------------------------------------------------------------
# State isolation
# ---------------------------------------------------------------------------


def test_each_engine_owns_its_own_state(risk: PortfolioRiskManager) -> None:
    d = build_engine("Architecture-D-ETH", risk=risk, allocation_pct=0.6)
    c = build_engine("Architecture-C-ETH", risk=risk, allocation_pct=0.4)
    assert d.state is not c.state
    d.state.transition(StrategyState.LONG, reason="test")
    assert d.state.state is StrategyState.LONG
    assert c.state.state is StrategyState.INITIALIZING


def test_state_snapshot_always_names_its_owner(risk: PortfolioRiskManager) -> None:
    d = build_engine("Architecture-D-ETH", risk=risk, architecture="regime_partial_tp",
                     exit_mode="partial_tp")
    snap = d.state.snapshot()
    assert snap["strategy_id"] == "Architecture-D-ETH"
    assert snap["architecture"] == "regime_partial_tp"
    assert snap["symbol"] == "ETH/USDT"
    assert snap["timeframe"] == "4h"
    assert "state" in snap


def test_state_label_identifies_the_strategy(risk: PortfolioRiskManager) -> None:
    engine = build_engine("Architecture-C-ETH", risk=risk)
    label = engine.state.label()
    assert "Architecture-C-ETH" in label
    assert "regime_chandelier" in label
    assert "ETH/USDT" in label
    assert "4h" in label


def test_orchestrator_reports_state_per_strategy(risk: PortfolioRiskManager) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    for sid, alloc in (("Architecture-D-ETH", 0.6), ("Architecture-C-ETH", 0.4)):
        orch.add_engine(
            settings_for(sid, allocation_pct=alloc),
            market_data=market,
            total_equity=10_000.0,
        )
    orch.engine("Architecture-D-ETH").state.transition(
        StrategyState.LONG, reason="test"
    )
    states = orch.states()
    assert states == {
        "Architecture-C-ETH": "INITIALIZING",
        "Architecture-D-ETH": "LONG",
    }
    assert len(set(states.values())) == 2, "states must not be shared"


def test_transitions_are_counted_per_strategy(risk: PortfolioRiskManager) -> None:
    d = build_engine("D", risk=risk)
    c = build_engine("C", risk=risk)
    d.state.transition(StrategyState.FLAT, reason="a")
    d.state.transition(StrategyState.LONG, reason="b")
    assert d.state.transitions == 2
    assert c.state.transitions == 0


def test_error_state_records_the_error_on_that_strategy_only(
    risk: PortfolioRiskManager,
) -> None:
    d = build_engine("D", risk=risk)
    c = build_engine("C", risk=risk)
    d.state.transition(StrategyState.ERROR, reason="boom")
    assert d.state.last_error == "boom"
    assert d.state.errors == 1
    assert c.state.last_error is None
    assert c.state.errors == 0


# ---------------------------------------------------------------------------
# Capital allocation
# ---------------------------------------------------------------------------


def test_allocation_splits_equity_60_40(risk: PortfolioRiskManager) -> None:
    d = build_engine("Architecture-D-ETH", risk=risk, allocation_pct=0.6)
    c = build_engine("Architecture-C-ETH", risk=risk, allocation_pct=0.4)
    assert d.allocated_equity == Decimal("6000.0")
    assert c.allocated_equity == Decimal("4000.0")
    assert d.position_manager.get_account_equity() == Decimal("6000.0")
    assert c.position_manager.get_account_equity() == Decimal("4000.0")


def test_each_engine_has_its_own_position_manager(risk: PortfolioRiskManager) -> None:
    d = build_engine("D", risk=risk, allocation_pct=0.6)
    c = build_engine("C", risk=risk, allocation_pct=0.4)
    assert d.position_manager is not c.position_manager


def test_orchestrator_registers_allocations_with_risk_manager(
    risk: PortfolioRiskManager,
) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(
        settings_for("Architecture-D-ETH", allocation_pct=0.6),
        market_data=market,
        total_equity=10_000.0,
    )
    orch.add_engine(
        settings_for("Architecture-C-ETH", allocation_pct=0.4),
        market_data=market,
        total_equity=10_000.0,
    )
    snap = risk.snapshot()
    assert snap["strategies"]["Architecture-D-ETH"]["allocation_pct"] == 0.6
    assert snap["strategies"]["Architecture-C-ETH"]["allocation_pct"] == 0.4
    assert risk.strategy_limit("Architecture-D-ETH") == pytest.approx(6_000.0)
    assert risk.strategy_limit("Architecture-C-ETH") == pytest.approx(4_000.0)


def test_duplicate_strategy_id_is_rejected(risk: PortfolioRiskManager) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("D"), market_data=market, total_equity=10_000.0)
    with pytest.raises(ValueError, match="already registered"):
        orch.add_engine(settings_for("D"), market_data=market, total_equity=10_000.0)


# ---------------------------------------------------------------------------
# Per-strategy timeframe
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_each_engine_requests_its_own_timeframe(
    risk: PortfolioRiskManager,
) -> None:
    """Timeframe is per-strategy: two engines, two different bar sizes."""
    market_4h = FakeMarketData()
    market_1h = FakeMarketData()
    four = build_engine("four-hour", risk=risk, market_data=market_4h,
                        timeframe="4h", allocation_pct=0.5)
    one = build_engine("one-hour", risk=risk, market_data=market_1h,
                       timeframe="1h", allocation_pct=0.5)
    await four.tick()
    await one.tick()
    assert market_4h.ohlcv_calls[0][1] == "4h"
    assert market_1h.ohlcv_calls[0][1] == "1h"


def test_engine_exposes_its_validated_timeframe(risk: PortfolioRiskManager) -> None:
    engine = build_engine("D", risk=risk, timeframe="4h")
    assert engine.timeframe == "4h"


def test_orchestrator_lists_timeframes_per_strategy(
    risk: PortfolioRiskManager,
) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("A", timeframe="4h", allocation_pct=0.5),
                    market_data=market, total_equity=10_000.0)
    orch.add_engine(settings_for("B", timeframe="1h", allocation_pct=0.5),
                    market_data=market, total_equity=10_000.0)
    assert orch.timeframes() == {"A": "4h", "B": "1h"}


# ---------------------------------------------------------------------------
# Independent kill switches
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stopping_d_does_not_stop_c(risk: PortfolioRiskManager) -> None:
    """The headline requirement: kill switches are independent."""
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("Architecture-D-ETH", allocation_pct=0.6),
                    market_data=market, total_equity=10_000.0)
    orch.add_engine(settings_for("Architecture-C-ETH", allocation_pct=0.4),
                    market_data=market, total_equity=10_000.0)

    await orch.stop_strategy("Architecture-D-ETH", "connection timeout")

    d = orch.engine("Architecture-D-ETH")
    c = orch.engine("Architecture-C-ETH")
    assert d.kill_switch.engaged
    assert d.state.state is StrategyState.STOPPED
    assert not c.kill_switch.engaged
    assert c.state.state is not StrategyState.STOPPED
    assert risk.is_strategy_killed("Architecture-D-ETH")
    assert not risk.is_strategy_killed("Architecture-C-ETH")


@pytest.mark.asyncio
async def test_stopped_strategy_places_no_orders_but_the_other_still_can(
    risk: PortfolioRiskManager,
) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("D", allocation_pct=0.6), market_data=market,
                    total_equity=10_000.0)
    orch.add_engine(settings_for("C", allocation_pct=0.4), market_data=market,
                    total_equity=10_000.0)
    await orch.stop_strategy("D", "risk limit exceeded")
    assert not risk.reserve("D", 100.0).allowed
    assert risk.reserve("C", 100.0).allowed


def test_kill_switch_keeps_the_first_reason(risk: PortfolioRiskManager) -> None:
    engine = build_engine("D", risk=risk)
    assert engine.kill_switch.engage("connection timeout")
    assert not engine.kill_switch.engage("later portfolio sweep")
    assert engine.kill_switch.reason == "connection timeout"
    assert engine.kill_switch.scope == "strategy"


def test_kill_switch_records_scope(risk: PortfolioRiskManager) -> None:
    engine = build_engine("D", risk=risk)
    engine.kill_switch.engage("exchange outage", scope="portfolio")
    assert engine.kill_switch.scope == "portfolio"


def test_kill_switch_reset(risk: PortfolioRiskManager) -> None:
    engine = build_engine("D", risk=risk)
    engine.kill_switch.engage("x")
    engine.kill_switch.reset()
    assert not engine.kill_switch.engaged
    assert engine.kill_switch.reason == ""


@pytest.mark.asyncio
async def test_killed_engine_skips_its_tick(risk: PortfolioRiskManager) -> None:
    market = FakeMarketData()
    engine = build_engine("D", risk=risk, market_data=market)
    engine.kill_switch.engage("stopped")
    result = await engine.tick()
    assert result == {"skipped": "kill_switch"}
    assert market.ticker_calls == 0


# ---------------------------------------------------------------------------
# Portfolio-level halt — the only sanctioned global stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_portfolio_halt_stops_every_strategy(
    risk: PortfolioRiskManager,
) -> None:
    transport = RecordingTransport()
    orch = StrategyOrchestrator(risk_manager=risk, transport=transport)
    market = FakeMarketData()
    orch.add_engine(settings_for("D", allocation_pct=0.6), market_data=market,
                    total_equity=10_000.0)
    orch.add_engine(settings_for("C", allocation_pct=0.4), market_data=market,
                    total_equity=10_000.0)

    affected = await orch.halt_portfolio("exchange outage")

    assert sorted(affected) == ["C", "D"]
    for sid in ("C", "D"):
        engine = orch.engine(sid)
        assert engine.kill_switch.engaged
        assert engine.kill_switch.scope == "portfolio"
        assert engine.state.state is StrategyState.STOPPED
    assert any("PORTFOLIO HALT" in m for m in transport.messages)


@pytest.mark.asyncio
async def test_portfolio_halt_alert_lists_every_strategy(
    risk: PortfolioRiskManager,
) -> None:
    transport = RecordingTransport()
    orch = StrategyOrchestrator(risk_manager=risk, transport=transport)
    market = FakeMarketData()
    orch.add_engine(settings_for("Architecture-D-ETH", allocation_pct=0.6),
                    market_data=market, total_equity=10_000.0)
    orch.add_engine(settings_for("Architecture-C-ETH", allocation_pct=0.4),
                    market_data=market, total_equity=10_000.0)
    await orch.halt_portfolio("aggregate drawdown breach")
    halt = [m for m in transport.messages if "PORTFOLIO HALT" in m]
    assert halt
    assert "Architecture-D-ETH" in halt[0]
    assert "Architecture-C-ETH" in halt[0]
    assert "aggregate drawdown breach" in halt[0]


# ---------------------------------------------------------------------------
# Failure isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_engine_data_failure_does_not_touch_the_other(
    risk: PortfolioRiskManager,
) -> None:
    healthy_market = FakeMarketData()
    broken_market = FakeMarketData(fail_with=OSError("connection timeout"))
    orch = StrategyOrchestrator(risk_manager=risk)
    orch.add_engine(settings_for("healthy", allocation_pct=0.5),
                    market_data=healthy_market, total_equity=10_000.0)
    orch.add_engine(settings_for("broken", allocation_pct=0.5),
                    market_data=broken_market, total_equity=10_000.0)

    results = await orch.tick_all()

    assert "error" in results["broken"]
    assert "error" not in results["healthy"]
    assert orch.engine("broken").state.state is StrategyState.ERROR
    assert orch.engine("healthy").state.state is not StrategyState.ERROR
    assert not orch.engine("healthy").kill_switch.engaged


@pytest.mark.asyncio
async def test_repeated_data_failures_stop_only_that_strategy(
    risk: PortfolioRiskManager,
) -> None:
    broken = FakeMarketData(fail_with=OSError("connection timeout"))
    engine = build_engine("Architecture-D-ETH", risk=risk, market_data=broken)
    engine._max_consecutive_data_failures = 3
    for _ in range(3):
        await engine.tick()
    assert engine.kill_switch.engaged
    assert "connection timeout" in engine.kill_switch.reason
    assert engine.state.state is StrategyState.STOPPED
    assert risk.is_strategy_killed("Architecture-D-ETH")


@pytest.mark.asyncio
async def test_data_failure_counter_resets_on_recovery(
    risk: PortfolioRiskManager,
) -> None:
    market = FakeMarketData(fail_with=OSError("blip"))
    engine = build_engine("D", risk=risk, market_data=market)
    engine._max_consecutive_data_failures = 5
    await engine.tick()
    assert engine.stats.consecutive_data_failures == 1
    market.fail_with = None
    await engine.tick()
    assert engine.stats.consecutive_data_failures == 0
    assert not engine.kill_switch.engaged


@pytest.mark.asyncio
async def test_supervised_engine_crash_is_contained(
    risk: PortfolioRiskManager,
) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("crasher", allocation_pct=0.5),
                    market_data=market, total_equity=10_000.0)
    orch.add_engine(settings_for("survivor", allocation_pct=0.5),
                    market_data=market, total_equity=10_000.0)

    crasher = orch.engine("crasher")

    async def explode() -> None:
        raise RuntimeError("unexpected engine fault")

    crasher.run = explode  # type: ignore[method-assign]
    await orch._supervise(crasher)

    assert crasher.state.state is StrategyState.STOPPED
    assert risk.is_strategy_killed("crasher")
    assert not risk.is_strategy_killed("survivor")
    assert orch.engine("survivor").state.state is not StrategyState.STOPPED


@pytest.mark.asyncio
async def test_missing_ticker_price_is_a_data_failure(
    risk: PortfolioRiskManager,
) -> None:
    class NoPrice(FakeMarketData):
        async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
            return {"symbol": symbol, "last": None}

    engine = build_engine("D", risk=risk, market_data=NoPrice())
    result = await engine.tick()
    assert "error" in result
    assert engine.state.state is StrategyState.ERROR


# ---------------------------------------------------------------------------
# Risk gate wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_entry_is_blocked_when_the_portfolio_is_full(
    risk: PortfolioRiskManager,
) -> None:
    """A strategy with a valid signal still cannot trade past the global limit."""
    transport = RecordingTransport()
    market = FakeMarketData(ohlcv=_ohlcv(400, trend=0.004, seed=11))
    engine = build_engine(
        "Architecture-D-ETH", risk=risk, market_data=market, transport=transport,
        allocation_pct=1.0,
    )
    # Consume the whole portfolio limit from another strategy.
    risk.register(StrategyAllocation("other", 1.0))
    risk.reserve("other", 10_000.0)

    for _ in range(6):
        await engine.tick()

    assert engine.stats.entries == 0
    assert risk.exposure_of("Architecture-D-ETH") == 0.0


@pytest.mark.asyncio
async def test_tick_returns_per_strategy_payload(risk: PortfolioRiskManager) -> None:
    engine = build_engine("Architecture-C-ETH", risk=risk)
    result = await engine.tick()
    assert result["strategy_id"] == "Architecture-C-ETH"
    assert "state" in result


@pytest.mark.asyncio
async def test_status_includes_identity_and_risk(risk: PortfolioRiskManager) -> None:
    engine = build_engine("Architecture-D-ETH", risk=risk, allocation_pct=0.6)
    status = engine.status()
    assert status["strategy_id"] == "Architecture-D-ETH"
    assert status["timeframe"] == "4h"
    assert status["allocated_equity"] == pytest.approx(6_000.0)
    assert "portfolio_exposure" in status


def test_orchestrator_status_is_keyed_by_strategy(risk: PortfolioRiskManager) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("D", allocation_pct=0.6), market_data=market,
                    total_equity=10_000.0)
    orch.add_engine(settings_for("C", allocation_pct=0.4), market_data=market,
                    total_equity=10_000.0)
    status = orch.status()
    assert set(status["strategies"]) == {"C", "D"}
    assert status["portfolio"]["global_limit"] == pytest.approx(10_000.0)


def test_exposure_report_breaks_down_by_strategy(risk: PortfolioRiskManager) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("D", allocation_pct=0.6), market_data=market,
                    total_equity=10_000.0)
    orch.add_engine(settings_for("C", allocation_pct=0.4), market_data=market,
                    total_equity=10_000.0)
    risk.reserve("D", 1_000.0)
    report = orch.exposure_report()
    assert report["per_strategy"]["D"] == pytest.approx(1_000.0)
    assert report["per_strategy"]["C"] == pytest.approx(0.0)
    assert report["total_exposure"] == pytest.approx(1_000.0)


def test_refresh_equity_sums_strategy_equities(risk: PortfolioRiskManager) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("D", allocation_pct=0.6), market_data=market,
                    total_equity=10_000.0)
    orch.add_engine(settings_for("C", allocation_pct=0.4), market_data=market,
                    total_equity=10_000.0)
    assert orch.refresh_equity() == pytest.approx(10_000.0)


# ---------------------------------------------------------------------------
# from_configs: validation happens before anything runs
# ---------------------------------------------------------------------------


def _write_config_pair(
    tmp_path: Path,
    *,
    strategy_id: str,
    architecture: str,
    exit_mode: str,
    config_timeframe: str,
    artifact_timeframe: str,
    allocation_pct: float,
) -> Path:
    params = {
        "donchian_period": 20,
        "atr_period": 10,
        "atr_mult_sl": 1.5,
        "rr": 1.5,
        "side": "long_only",
        "adx_threshold": 10.0,
        "vol_percentile_min": 0.0,
        "exit_mode": exit_mode,
        "atr_mult_trail": 3.0,
    }
    art_dir = tmp_path / "artifacts" / "wfo"
    art_dir.mkdir(parents=True, exist_ok=True)
    art_name = f"{strategy_id}.json"
    (art_dir / art_name).write_text(
        json.dumps(
            {
                "strategy_id": strategy_id,
                "architecture": architecture,
                "symbol": "ETH/USDT",
                "timeframe": artifact_timeframe,
                "params": params,
            }
        ),
        encoding="utf-8",
    )
    cfg = {
        "strategy_id": strategy_id,
        "architecture": architecture,
        "symbol": "ETH/USDT",
        "timeframe": config_timeframe,
        "wfo_artifact": f"artifacts/wfo/{art_name}",
        "indicators": {
            "donchian_period": 20,
            "atr_period": 10,
            "adx_period": 14,
            "ema_period": 50,
            "vol_lookback": 50,
        },
        "entry": {
            "adx_threshold": 10.0,
            "vol_percentile_min": 0.0,
            "side": "long_only",
        },
        "exits": {
            "exit_mode": exit_mode,
            "atr_mult_sl": 1.5,
            "rr": 1.5,
            "atr_mult_trail": 3.0,
        },
        "risk": {"risk_pct": 0.01, "allocation_pct": allocation_pct},
        "execution": {"poll_interval_s": 0.001},
    }
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / f"{strategy_id}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_from_configs_builds_two_isolated_engines(tmp_path: Path) -> None:
    paths = [
        _write_config_pair(
            tmp_path,
            strategy_id="Architecture-D-ETH",
            architecture="regime_partial_tp",
            exit_mode="partial_tp",
            config_timeframe="4h",
            artifact_timeframe="4h",
            allocation_pct=0.6,
        ),
        _write_config_pair(
            tmp_path,
            strategy_id="Architecture-C-ETH",
            architecture="regime_chandelier",
            exit_mode="chandelier",
            config_timeframe="4h",
            artifact_timeframe="4h",
            allocation_pct=0.4,
        ),
    ]
    orch = StrategyOrchestrator.from_configs(
        paths,
        market_data=FakeMarketData(),
        total_equity=10_000.0,
        root=tmp_path,
    )
    assert orch.strategy_ids == ["Architecture-C-ETH", "Architecture-D-ETH"]
    assert orch.engine("Architecture-D-ETH").allocated_equity == Decimal("6000.0")
    assert orch.engine("Architecture-C-ETH").allocated_equity == Decimal("4000.0")
    assert orch.engine("Architecture-D-ETH").state is not orch.engine(
        "Architecture-C-ETH"
    ).state


def test_from_configs_refuses_a_timeframe_mismatch(tmp_path: Path) -> None:
    """No orchestrator, no engine, no order — the process stops at load."""
    paths = [
        _write_config_pair(
            tmp_path,
            strategy_id="Architecture-D-ETH",
            architecture="regime_partial_tp",
            exit_mode="partial_tp",
            config_timeframe="15m",  # the bug
            artifact_timeframe="4h",
            allocation_pct=0.6,
        )
    ]
    with pytest.raises(TimeframeMismatchError):
        StrategyOrchestrator.from_configs(
            paths,
            market_data=FakeMarketData(),
            total_equity=10_000.0,
            root=tmp_path,
        )


def test_from_configs_rejects_oversubscribed_allocations(tmp_path: Path) -> None:
    paths = [
        _write_config_pair(
            tmp_path,
            strategy_id="A",
            architecture="regime_chandelier",
            exit_mode="chandelier",
            config_timeframe="4h",
            artifact_timeframe="4h",
            allocation_pct=0.7,
        ),
        _write_config_pair(
            tmp_path,
            strategy_id="B",
            architecture="regime_chandelier",
            exit_mode="chandelier",
            config_timeframe="4h",
            artifact_timeframe="4h",
            allocation_pct=0.6,
        ),
    ]
    from engine.orchestration.risk_manager import PortfolioRiskError

    with pytest.raises(PortfolioRiskError, match="oversubscribed"):
        StrategyOrchestrator.from_configs(
            paths,
            market_data=FakeMarketData(),
            total_equity=10_000.0,
            root=tmp_path,
        )


@pytest.mark.asyncio
async def test_run_starts_all_engines_then_shuts_down(
    risk: PortfolioRiskManager,
) -> None:
    transport = RecordingTransport()
    orch = StrategyOrchestrator(risk_manager=risk, transport=transport)
    market = FakeMarketData()
    orch.add_engine(settings_for("D", allocation_pct=0.6), market_data=market,
                    total_equity=10_000.0)
    orch.add_engine(settings_for("C", allocation_pct=0.4), market_data=market,
                    total_equity=10_000.0)

    task = asyncio.create_task(orch.run())
    await asyncio.sleep(0.05)
    assert all(
        e.state.state is not StrategyState.INITIALIZING
        for e in orch.engines.values()
    )
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert any("PORTFOLIO STARTED" in m for m in transport.messages)


@pytest.mark.asyncio
async def test_run_without_engines_raises(risk: PortfolioRiskManager) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    with pytest.raises(RuntimeError, match="no engines"):
        await orch.run()


@pytest.mark.asyncio
async def test_shutdown_stops_every_engine(risk: PortfolioRiskManager) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    market = FakeMarketData()
    orch.add_engine(settings_for("D", allocation_pct=0.6), market_data=market,
                    total_equity=10_000.0)
    orch.add_engine(settings_for("C", allocation_pct=0.4), market_data=market,
                    total_equity=10_000.0)
    await orch.shutdown("operator stop")
    assert all(
        e.state.state is StrategyState.STOPPED for e in orch.engines.values()
    )


def test_unknown_strategy_lookup_raises(risk: PortfolioRiskManager) -> None:
    orch = StrategyOrchestrator(risk_manager=risk)
    with pytest.raises(KeyError, match="unknown strategy_id"):
        orch.engine("nope")
