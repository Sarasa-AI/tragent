"""``StrategyOrchestrator`` — run several ``Engine`` instances concurrently.

Responsibilities
----------------
* **Construct** one ``Engine`` per validated strategy config. Validation happens
  before construction, so a timeframe mismatch prevents the orchestrator from
  ever existing rather than being caught mid-flight.
* **Allocate** capital: each strategy gets ``allocation_pct`` of total portfolio
  equity, registered with the central risk manager. Allocations that oversubscribe
  the portfolio are rejected at startup.
* **Isolate** failures: one engine raising, timing out, or hitting its own kill
  switch stops that engine only. The others keep trading.
* **Escalate** deliberately: portfolio-level emergencies (``halt``) are the one
  path that stops everything, and they are an explicit central decision with a
  portfolio-scoped alert, not a side effect of a single strategy's fault.

Concurrency model
-----------------
Engines run as sibling asyncio tasks. ``asyncio.gather(..., return_exceptions=True)``
would let one crash silently; instead each engine is wrapped in ``_supervise``,
which converts an escaped exception into a stop for *that* strategy plus an
attributed alert, and leaves the rest of the portfolio running.
"""

from __future__ import annotations

import asyncio
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import pandas as pd

from engine.notifications.strategy_notifier import (
    PortfolioNotifier,
    StrategyNotifier,
    identity_from_settings,
)
from engine.orchestration.engine import Engine, MarketDataSource
from engine.orchestration.risk_manager import (
    ExposureDecision,
    PortfolioRiskConfig,
    PortfolioRiskManager,
    StrategyAllocation,
    allocations_from_settings,
)
from engine.orchestration.state import StrategyState
from engine.strategy_config import (
    StrategySettings,
    WfoArtifact,
    load_validated_strategies,
)

logger = logging.getLogger(__name__)


class StrategyOrchestrator:
    """Owns the portfolio: many engines, one risk manager, one alert fan-out."""

    def __init__(
        self,
        *,
        risk_manager: PortfolioRiskManager,
        portfolio_notifier: PortfolioNotifier | None = None,
        transport: Any = None,
    ) -> None:
        self.risk_manager = risk_manager
        self.transport = transport
        self.portfolio_notifier = portfolio_notifier or PortfolioNotifier(transport)
        self._engines: dict[str, Engine] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        # Guards add/remove so a concurrent halt cannot observe a half-built set.
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        config_paths: Sequence[str | Path],
        *,
        market_data: MarketDataSource,
        total_equity: float,
        risk_config: PortfolioRiskConfig | None = None,
        transport: Any = None,
        root: str | Path | None = None,
        check_params: bool = True,
        engine_factory: Callable[..., Engine] | None = None,
        market_data_for: Callable[[StrategySettings], MarketDataSource] | None = None,
    ) -> "StrategyOrchestrator":
        """Load, validate, and wire every strategy. Raises on any bad config.

        ``load_validated_strategies`` performs the timeframe / symbol /
        architecture / parameter contract check against each strategy's WFO
        artifact and raises on the first violation, so a misconfigured portfolio
        never produces a running orchestrator.
        """
        validated = load_validated_strategies(
            list(config_paths), root=root, check_params=check_params
        )
        risk_manager = PortfolioRiskManager(
            config=risk_config or PortfolioRiskConfig(),
            initial_equity=float(total_equity),
        )
        orchestrator = cls(risk_manager=risk_manager, transport=transport)
        risk_manager.set_reject_callback(orchestrator._on_risk_reject)

        risk_manager.register_many(
            allocations_from_settings([s for s, _ in validated])
        )
        risk_manager.validate_allocations()

        for settings, artifact in validated:
            orchestrator.add_engine(
                settings,
                artifact=artifact,
                market_data=(
                    market_data_for(settings)
                    if market_data_for is not None
                    else market_data
                ),
                total_equity=float(total_equity),
                engine_factory=engine_factory,
            )
        return orchestrator

    def add_engine(
        self,
        settings: StrategySettings,
        *,
        artifact: WfoArtifact | None = None,
        market_data: MarketDataSource,
        total_equity: float | None = None,
        engine_factory: Callable[..., Engine] | None = None,
        **engine_kwargs: Any,
    ) -> Engine:
        """Build and register one engine. Each gets its own notifier and state."""
        if settings.strategy_id in self._engines:
            raise ValueError(
                f"strategy_id {settings.strategy_id!r} is already registered"
            )
        if settings.strategy_id not in self.risk_manager.per_strategy_exposure():
            self.risk_manager.register(
                StrategyAllocation(
                    strategy_id=settings.strategy_id,
                    allocation_pct=float(settings.risk.allocation_pct),
                    architecture=settings.architecture,
                    symbol=settings.symbol,
                    timeframe=settings.timeframe,
                )
            )

        equity = (
            total_equity if total_equity is not None else self.risk_manager.equity()
        )
        allocated = Decimal(str(equity)) * Decimal(str(settings.risk.allocation_pct))

        factory = engine_factory or Engine
        engine = factory(
            settings,
            artifact=artifact,
            market_data=market_data,
            risk_manager=self.risk_manager,
            notifier=None,
            allocated_equity=allocated,
            **engine_kwargs,
        )
        # Bind a per-strategy alert channel over the shared transport.
        engine.notifier = StrategyNotifier(
            self.transport,
            identity_from_settings(settings),
            state_provider=lambda e=engine: e.state.state.value,
        )
        self._engines[settings.strategy_id] = engine
        logger.info(
            "registered %s allocation=%.0f%% allocated_equity=%s timeframe=%s "
            "artifact=%s",
            settings.strategy_id,
            settings.risk.allocation_pct * 100,
            allocated,
            settings.timeframe,
            artifact.source_path if artifact is not None else "n/a",
        )
        return engine

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    @property
    def strategy_ids(self) -> list[str]:
        return sorted(self._engines)

    @property
    def engines(self) -> dict[str, Engine]:
        return dict(self._engines)

    def engine(self, strategy_id: str) -> Engine:
        try:
            return self._engines[strategy_id]
        except KeyError:
            raise KeyError(f"unknown strategy_id {strategy_id!r}") from None

    def states(self) -> dict[str, str]:
        """Per-strategy state — never a single portfolio-wide value."""
        return {sid: e.state.state.value for sid, e in sorted(self._engines.items())}

    def status(self) -> dict[str, Any]:
        return {
            "portfolio": self.risk_manager.snapshot(),
            "strategies": {
                sid: engine.status() for sid, engine in sorted(self._engines.items())
            },
        }

    def timeframes(self) -> dict[str, str]:
        """Each strategy's own timeframe — the config is per-strategy by design."""
        return {sid: e.timeframe for sid, e in sorted(self._engines.items())}

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    async def _supervise(self, engine: Engine) -> None:
        """Run one engine; contain its failure to itself."""
        try:
            await engine.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — isolate the blast radius
            reason = f"{type(exc).__name__}: {exc}"
            logger.exception(
                "%s: engine crashed — stopping this strategy only",
                engine.state.label(),
            )
            engine.state.transition(StrategyState.ERROR, reason=reason)
            self.risk_manager.kill_strategy(engine.strategy_id, reason)
            await engine.stop(reason)

    async def run(self) -> None:
        """Start every engine concurrently and wait for all of them."""
        async with self._lock:
            if not self._engines:
                raise RuntimeError("no engines registered")
            self.portfolio_notifier.notify(
                "STARTED",
                f"{len(self._engines)} strategies online",
                strategies=self.strategy_ids,
                risk={
                    "equity": self.risk_manager.equity(),
                    "global_limit": self.risk_manager.global_limit(),
                    "allocations": {
                        sid: f"{e.settings.risk.allocation_pct:.0%}"
                        for sid, e in sorted(self._engines.items())
                    },
                    "timeframes": self.timeframes(),
                },
            )
            self._tasks = {
                sid: asyncio.create_task(
                    self._supervise(engine), name=f"engine:{sid}"
                )
                for sid, engine in self._engines.items()
            }
            tasks = list(self._tasks.values())
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            await self.shutdown("orchestrator cancelled")
            raise

    async def start_engine(self, strategy_id: str) -> asyncio.Task[None]:
        """Start one engine independently (used by tests and manual control)."""
        engine = self.engine(strategy_id)
        task = asyncio.create_task(
            self._supervise(engine), name=f"engine:{strategy_id}"
        )
        self._tasks[strategy_id] = task
        return task

    async def tick_all(self) -> dict[str, Any]:
        """Advance every engine one iteration concurrently.

        Deterministic alternative to ``run()`` for tests. An exception from one
        engine is contained and reported against that strategy only.
        """
        engines = [e for e in self._engines.values() if not e.kill_switch.engaged]
        results = await asyncio.gather(
            *(e.tick() for e in engines), return_exceptions=True
        )
        out: dict[str, Any] = {}
        for engine, result in zip(engines, results, strict=True):
            if isinstance(result, BaseException):
                reason = f"{type(result).__name__}: {result}"
                engine.state.transition(StrategyState.ERROR, reason=reason)
                engine.notifier.notify_error(reason)
                out[engine.strategy_id] = {"error": reason}
            else:
                out[engine.strategy_id] = result
        return out

    # ------------------------------------------------------------------
    # Stopping — per strategy, and portfolio-wide
    # ------------------------------------------------------------------

    async def stop_strategy(
        self,
        strategy_id: str,
        reason: str,
        *,
        flatten: bool = True,
    ) -> None:
        """Stop exactly one strategy. Every other strategy keeps trading."""
        engine = self.engine(strategy_id)
        self.risk_manager.kill_strategy(strategy_id, reason)
        await engine.stop(reason, scope="strategy", flatten=flatten)
        task = self._tasks.pop(strategy_id, None)
        if task is not None and not task.done():
            task.cancel()

    async def halt_portfolio(
        self,
        reason: str,
        *,
        flatten: bool = True,
    ) -> list[str]:
        """Portfolio-level emergency: stop every strategy, deliberately.

        The only sanctioned path from one strategy's problem to another's stop.
        Emits a portfolio-scoped alert listing every strategy affected, so the
        message cannot be mistaken for a single-strategy event.
        """
        affected = self.risk_manager.halt_portfolio(reason)
        for strategy_id in affected:
            engine = self._engines.get(strategy_id)
            if engine is None:
                continue
            await engine.stop(reason, scope="portfolio", flatten=flatten)
        for strategy_id, task in list(self._tasks.items()):
            if not task.done():
                task.cancel()
        self._tasks.clear()
        self.portfolio_notifier.notify(
            "HALT",
            reason,
            strategies=affected,
            risk={
                "total_exposure": self.risk_manager.total_exposure(),
                "global_limit": self.risk_manager.global_limit(),
                "equity": self.risk_manager.equity(),
            },
        )
        return affected

    async def shutdown(self, reason: str = "shutdown") -> None:
        """Orderly stop of every engine (normal termination, not an emergency)."""
        for strategy_id, engine in list(self._engines.items()):
            try:
                await engine.stop(reason, scope="portfolio", flatten=True)
            except Exception as exc:  # noqa: BLE001 — shutdown must complete
                logger.warning("%s: stop failed during shutdown: %s", strategy_id, exc)
        for task in self._tasks.values():
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()
        self.portfolio_notifier.notify(
            "SHUTDOWN", reason, strategies=self.strategy_ids
        )

    # ------------------------------------------------------------------
    # Risk plumbing
    # ------------------------------------------------------------------

    def _on_risk_reject(self, decision: ExposureDecision) -> None:
        """Route a portfolio-risk denial to the strategy that caused it."""
        engine = self._engines.get(decision.strategy_id)
        if engine is None:
            self.portfolio_notifier.notify(
                "RISK REJECT",
                decision.reason,
                strategies=[decision.strategy_id],
            )
            return
        # Engine._on_risk_rejected already alerts on its own channel; avoid a
        # duplicate here and only log the portfolio context.
        logger.info(
            "portfolio risk denied %s: total=%.4f limit=%.4f",
            decision.strategy_id,
            decision.projected_total,
            decision.limit,
        )

    def refresh_equity(self) -> float:
        """Recompute portfolio equity as the sum of per-strategy equities."""
        total = sum(
            float(e.position_manager.get_account_equity())
            for e in self._engines.values()
        )
        self.risk_manager.set_equity(total)
        return total

    def exposure_report(self) -> dict[str, Any]:
        snapshot = self.risk_manager.snapshot()
        return {
            "timestamp": str(pd.Timestamp.now(tz="UTC")),
            "total_exposure": snapshot["total_exposure"],
            "global_limit": snapshot["global_limit"],
            "headroom": snapshot["headroom"],
            "per_strategy": {
                sid: data["exposure"] for sid, data in snapshot["strategies"].items()
            },
        }


def orchestrator_from_config_dir(
    config_dir: str | Path,
    *,
    market_data: MarketDataSource,
    total_equity: float,
    patterns: Iterable[str] = ("*.yaml", "*.yml"),
    **kwargs: Any,
) -> StrategyOrchestrator:
    """Build an orchestrator from every strategy config in a directory."""
    directory = Path(config_dir)
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(sorted(directory.glob(pattern)))
    if not paths:
        raise FileNotFoundError(f"no strategy configs found under {directory}")
    return StrategyOrchestrator.from_configs(
        paths, market_data=market_data, total_equity=total_equity, **kwargs
    )


__all__ = [
    "StrategyOrchestrator",
    "orchestrator_from_config_dir",
]
