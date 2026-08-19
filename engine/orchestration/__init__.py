"""Multi-strategy orchestration: per-strategy engines, one portfolio risk gate.

    from engine.orchestration import StrategyOrchestrator, PortfolioRiskConfig

    orchestrator = StrategyOrchestrator.from_configs(
        ["configs/eth_arch_d.yaml", "configs/eth_arch_c.yaml"],
        market_data=CcxtMarketData(exchange),
        total_equity=10_000.0,
        risk_config=PortfolioRiskConfig(max_total_exposure_pct=0.5),
        transport=telegram_notifier,
    )
    await orchestrator.run()

``RiskManager`` exported here is the **portfolio-level** manager
(``PortfolioRiskManager``). ``engine.risk.RiskManager`` remains the per-strategy
drawdown / circuit-breaker facade and is untouched.
"""

from __future__ import annotations

from engine.orchestration.engine import (
    CcxtMarketData,
    Engine,
    EngineStats,
    MarketDataSource,
    MarketDataUnavailable,
)
from engine.orchestration.orchestrator import (
    StrategyOrchestrator,
    orchestrator_from_config_dir,
)
from engine.orchestration.risk_manager import (
    ExposureDecision,
    PortfolioRiskConfig,
    PortfolioRiskError,
    PortfolioRiskManager,
    RiskDecisionType,
    RiskManager,
    RiskRejectionCode,
    StrategyAllocation,
    allocations_from_settings,
)
from engine.orchestration.signal_source import (
    DonchianAtrSignalSource,
    EngineSignal,
    SignalSource,
)
from engine.orchestration.state import (
    KillSwitchEngaged,
    StrategyKillSwitch,
    StrategyRuntimeState,
    StrategyState,
)

__all__ = [
    "CcxtMarketData",
    "DonchianAtrSignalSource",
    "Engine",
    "EngineSignal",
    "EngineStats",
    "ExposureDecision",
    "KillSwitchEngaged",
    "MarketDataSource",
    "MarketDataUnavailable",
    "PortfolioRiskConfig",
    "PortfolioRiskError",
    "PortfolioRiskManager",
    "RiskDecisionType",
    "RiskManager",
    "RiskRejectionCode",
    "SignalSource",
    "StrategyAllocation",
    "StrategyKillSwitch",
    "StrategyOrchestrator",
    "StrategyRuntimeState",
    "StrategyState",
    "allocations_from_settings",
    "orchestrator_from_config_dir",
]
