"""One strategy instance: its own state, capital, kill switch, and risk gate.

``Engine`` is the unit the orchestrator multiplies. Everything a strategy needs
to run is held on the instance — no module-level ``SYMBOL``, ``TIMEFRAME``, or
shared ``state`` variable exists, so two engines in one process cannot read or
clobber each other's lifecycle.

Order path
----------
Every entry passes the portfolio risk gate *before* any order is submitted::

    signal → size → notional = qty × price
           → PortfolioRiskManager.reserve(strategy_id, notional)
           → ALLOW ? submit order : drop the signal and alert

The reservation is committed by the risk manager atomically against the
aggregate exposure of all strategies, so a second engine racing for the same
headroom is denied rather than admitted. On exit the exposure is released.

Timeframe
---------
``settings.timeframe`` is used for every market-data request and is the value
startup verified against the WFO artifact. There is no fallback and no default:
if the config and artifact disagree the process never reaches this class.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol, Sequence, runtime_checkable

import pandas as pd

from engine.notifications.strategy_notifier import (
    StrategyNotifier,
    identity_from_settings,
)
from engine.orchestration.risk_manager import (
    ExposureDecision,
    PortfolioRiskManager,
)
from engine.orchestration.signal_source import (
    DonchianAtrSignalSource,
    EngineSignal,
    SignalSource,
)
from engine.orchestration.state import StrategyRuntimeState, StrategyState
from engine.position_manager import (
    ExchangeOrderSnapshot,
    ExitInstruction,
    ExitOrchestrator,
    ExitReason,
    OrderIntent,
    PaperPositionManager,
    Position,
    PositionSide,
    PositionState,
    ReconciliationOutcome,
    RiskEngine,
)
from engine.strategy_config import (
    StrategySettings,
    WfoArtifact,
    validate_against_wfo_artifact,
)

logger = logging.getLogger(__name__)


@runtime_checkable
class MarketDataSource(Protocol):
    """Minimal async market-data surface (satisfied by ``ccxt.async_support``)."""

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]: ...

    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> Sequence[Sequence[Any]]: ...


class CcxtMarketData:
    """Adapter pinning a ccxt exchange to keyword-style OHLCV calls."""

    def __init__(self, exchange: Any) -> None:
        self.exchange = exchange

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        return await self.exchange.fetch_ticker(symbol)

    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> Sequence[Sequence[Any]]:
        return await self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)


class MarketDataUnavailable(RuntimeError):
    """Transient market-data failure; the engine retries rather than stops."""


@dataclass
class EngineStats:
    """Counters surfaced in status output and heartbeat alerts."""

    ticks: int = 0
    signals: int = 0
    entries: int = 0
    exits: int = 0
    risk_rejections: int = 0
    data_failures: int = 0
    consecutive_data_failures: int = 0


class Engine:
    """A single strategy's live loop.

    Construct one per strategy config. All collaborators are injected so the
    loop is testable without an exchange, a Telegram token, or a clock.
    """

    def __init__(
        self,
        settings: StrategySettings,
        *,
        artifact: WfoArtifact | None = None,
        market_data: MarketDataSource,
        risk_manager: PortfolioRiskManager,
        notifier: StrategyNotifier | None = None,
        position_manager: PaperPositionManager | None = None,
        signal_source: SignalSource | None = None,
        allocated_equity: Decimal | None = None,
        max_consecutive_data_failures: int = 12,
        sleep: Any = None,
    ) -> None:
        # Keep the WFO contract enforced at the engine boundary as well as in
        # the config loader. Direct integrations must not bypass startup safety.
        if artifact is not None:
            validate_against_wfo_artifact(settings, artifact)

        self.settings = settings
        self.artifact = artifact
        self.market_data = market_data
        self.risk_manager = risk_manager
        self.stats = EngineStats()
        self._max_consecutive_data_failures = int(max_consecutive_data_failures)
        self._sleep = sleep or asyncio.sleep

        self.state = StrategyRuntimeState(
            strategy_id=settings.strategy_id,
            architecture=settings.architecture,
            symbol=settings.symbol,
            timeframe=settings.timeframe,
            allocation_pct=float(settings.risk.allocation_pct),
        )

        self.notifier = notifier or StrategyNotifier(
            None,
            identity_from_settings(settings),
            state_provider=lambda: self.state.state.value,
        )
        # Attribute every FSM/state transition to this strategy automatically.
        self.state.subscribe(self._on_state_transition)

        equity = (
            allocated_equity
            if allocated_equity is not None
            else Decimal(str(risk_manager.equity()))
            * Decimal(str(settings.risk.allocation_pct))
        )
        self.allocated_equity = equity
        self.position_manager = position_manager or PaperPositionManager(
            virtual_balance=equity,
            latency_s=0.0,
            risk_engine=RiskEngine(
                qty_precision=settings.execution.qty_precision,
                price_precision=settings.execution.price_precision,
            ),
            exit_orchestrator=ExitOrchestrator(
                partial_tp_fraction=Decimal(str(settings.exits.partial_tp_fraction)),
                chandelier_multiplier=Decimal(
                    str(settings.exits.atr_mult_trail or 2.0)
                ),
                qty_precision=settings.execution.qty_precision,
                price_precision=settings.execution.price_precision,
            ),
        )
        self.signal_source = signal_source or DonchianAtrSignalSource.from_settings(
            settings
        )

        self._position_id: Any = None
        self._highs: list[Decimal] = []
        self._lows: list[Decimal] = []
        self._bars_seeded = False
        self._running = False

    # ------------------------------------------------------------------
    # Identity / status
    # ------------------------------------------------------------------

    @property
    def strategy_id(self) -> str:
        return self.settings.strategy_id

    @property
    def timeframe(self) -> str:
        """The WFO-validated timeframe this engine trades. Never global."""
        return self.settings.timeframe

    @property
    def symbol(self) -> str:
        return self.settings.symbol

    @property
    def kill_switch(self) -> Any:
        """This strategy's own switch — independent of every other engine."""
        return self.state.kill_switch

    def status(self) -> dict[str, Any]:
        snap = self.state.snapshot()
        snap.update(
            {
                "allocated_equity": float(self.allocated_equity),
                "account_equity": float(self.position_manager.get_account_equity()),
                "portfolio_exposure": self.risk_manager.exposure_of(self.strategy_id),
                "ticks": self.stats.ticks,
                "signals": self.stats.signals,
                "entries": self.stats.entries,
                "exits": self.stats.exits,
                "risk_rejections": self.stats.risk_rejections,
                "data_failures": self.stats.data_failures,
                "wfo_artifact": (
                    self.artifact.source_path if self.artifact is not None else None
                ),
            }
        )
        return snap

    def _on_state_transition(
        self,
        state: StrategyRuntimeState,
        old: StrategyState,
        new: StrategyState,
        reason: str,
    ) -> None:
        logger.info("%s: %s → %s (%s)", state.label(), old.value, new.value, reason)
        self.notifier.notify_state_change(old.value, new.value, reason=reason)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Announce the strategy and move it out of ``INITIALIZING``."""
        self.state.started_at = pd.Timestamp.now(tz="UTC")
        self.state.transition(StrategyState.FLAT, reason="engine started")
        self.notifier.notify_started(
            reason="engine started",
            timeframe=self.timeframe,
            allocation_pct=f"{self.settings.risk.allocation_pct:.0%}",
            allocated_equity=f"{self.allocated_equity}",
            wfo_artifact=(
                self.artifact.source_path if self.artifact is not None else "n/a"
            ),
        )

    async def run(self) -> None:
        """Poll until stopped, cancelled, or the kill switch engages."""
        self._running = True
        await self.start()
        try:
            while self._running and not self.kill_switch.engaged:
                await self.tick()
                await self._sleep(self.settings.execution.poll_interval_s)
        except asyncio.CancelledError:
            await self.stop("cancelled", flatten=True)
            raise
        finally:
            self._running = False

    async def stop(
        self,
        reason: str,
        *,
        scope: str = "strategy",
        flatten: bool = True,
    ) -> None:
        """Engage this strategy's kill switch and wind it down.

        Stopping one engine never touches another. Portfolio-wide stops arrive
        here as ``scope="portfolio"`` from the orchestrator, which is the only
        component entitled to make that call.
        """
        self._running = False
        newly = self.kill_switch.engage(reason, scope=scope)
        if flatten:
            try:
                self.flatten(reason)
            except Exception as exc:  # noqa: BLE001 — shutdown must not raise
                logger.warning("%s: flatten failed: %s", self.state.label(), exc)
        self.state.transition(StrategyState.STOPPED, reason=reason)
        if newly:
            self.notifier.notify_stopped(
                reason,
                risk={
                    "scope": scope,
                    "strategy_exposure": self.risk_manager.exposure_of(
                        self.strategy_id
                    ),
                    "portfolio_exposure": self.risk_manager.total_exposure(),
                },
            )

    # ------------------------------------------------------------------
    # One iteration
    # ------------------------------------------------------------------

    async def tick(self) -> dict[str, Any]:
        """Fetch data, manage the open position, and consider a new entry."""
        if self.kill_switch.engaged:
            return {"skipped": "kill_switch"}

        try:
            ticker, ohlcv = await self._fetch_market()
        except MarketDataUnavailable as exc:
            return self._handle_data_failure(str(exc))

        self.stats.consecutive_data_failures = 0
        last_raw = ticker.get("last") if isinstance(ticker, dict) else None
        if last_raw is None:
            return self._handle_data_failure("ticker missing 'last' price")
        price = Decimal(str(last_raw))

        if not self._bars_seeded and ohlcv:
            self._seed_bar_history(ohlcv)
            self._bars_seeded = True

        self.stats.ticks = self.state.record_tick()

        position = self._active_position()
        atr_value = self.signal_source.latest_atr(ohlcv)

        if position is not None and not position.is_terminal:
            self._manage_open_position(position, price=price, atr=atr_value)
            position = self._active_position()

        entered = False
        if self._entry_eligible(position):
            signal = self.signal_source.evaluate(ohlcv)
            if signal is not None:
                self.stats.signals += 1
                entered = self._try_enter(signal, price=price)

        logger.info(
            "%s tick price=%s state=%s equity=%s atr=%s exposure=%.4f",
            self.state.label(),
            price,
            self.state.state.value,
            self.position_manager.get_account_equity(),
            atr_value if atr_value is not None else "n/a",
            self.risk_manager.exposure_of(self.strategy_id),
        )
        return {
            "strategy_id": self.strategy_id,
            "price": float(price),
            "state": self.state.state.value,
            "entered": entered,
        }

    async def _fetch_market(self) -> tuple[dict[str, Any], Sequence[Sequence[Any]]]:
        try:
            ticker = await self.market_data.fetch_ticker(self.symbol)
            ohlcv = await self.market_data.fetch_ohlcv(
                self.symbol,
                self.timeframe,
                self.settings.execution.ohlcv_limit,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — classify as transient
            raise MarketDataUnavailable(str(exc) or type(exc).__name__) from exc
        return ticker, ohlcv

    def _handle_data_failure(self, detail: str) -> dict[str, Any]:
        self.stats.data_failures += 1
        self.stats.consecutive_data_failures += 1
        self.state.transition(
            StrategyState.ERROR, reason=f"market data unavailable: {detail}"
        )
        if (
            self.stats.consecutive_data_failures
            >= self._max_consecutive_data_failures
        ):
            reason = (
                f"connection timeout: {self.stats.consecutive_data_failures} "
                f"consecutive market-data failures ({detail})"
            )
            self.kill_switch.engage(reason)
            self.risk_manager.kill_strategy(self.strategy_id, reason)
            self.state.transition(StrategyState.STOPPED, reason=reason)
            self.notifier.notify_stopped(
                reason,
                risk={
                    "scope": "strategy",
                    "consecutive_failures": self.stats.consecutive_data_failures,
                },
            )
        else:
            self.notifier.notify_error(
                f"market data unavailable: {detail}",
                consecutive_failures=self.stats.consecutive_data_failures,
            )
        return {"strategy_id": self.strategy_id, "error": detail}

    # ------------------------------------------------------------------
    # Entry path — risk gate lives here
    # ------------------------------------------------------------------

    def _entry_eligible(self, position: Position | None) -> bool:
        if self.kill_switch.engaged:
            return False
        if self.risk_manager.is_strategy_killed(self.strategy_id):
            return False
        if position is None:
            return True
        return position.state is PositionState.CLOSED

    def _try_enter(self, signal: EngineSignal, *, price: Decimal) -> bool:
        """Size, clear the portfolio risk gate, then submit. In that order."""
        sizing = self._size(signal, price)
        if sizing is None:
            return False

        notional = float(sizing.qty * price)
        decision = self.risk_manager.reserve(
            self.strategy_id,
            notional,
            reason=f"entry {signal.direction.value} {self.symbol}",
        )
        if not decision.allowed:
            self.stats.risk_rejections += 1
            self._on_risk_rejected(decision)
            return False

        try:
            position = self._submit_entry(signal, sizing, price)
        except Exception as exc:  # noqa: BLE001
            # The reservation must not outlive a failed submission, or the
            # portfolio would carry phantom exposure that starves other
            # strategies of headroom.
            self.risk_manager.release(self.strategy_id, notional)
            self.state.transition(StrategyState.ERROR, reason=f"entry failed: {exc}")
            self.notifier.notify_error(f"entry submission failed: {exc}")
            return False

        if position is None or position.state is not PositionState.OPEN:
            self.risk_manager.release(self.strategy_id, notional)
            return False

        filled_notional = float(
            (position.entry_price or price) * position.remaining_qty
        )
        self.risk_manager.set_exposure(self.strategy_id, filled_notional)
        self.state.set_exposure(filled_notional)
        self.stats.entries += 1
        return True

    def _on_risk_rejected(self, decision: ExposureDecision) -> None:
        logger.warning(
            "%s: entry blocked by portfolio risk — %s",
            self.state.label(),
            decision.reason,
        )
        self.notifier.notify_risk_rejected(decision)

    def _size(self, signal: EngineSignal, price: Decimal) -> Any:
        equity = self.position_manager.get_account_equity()
        confidence = RiskEngine.compute_confidence_multiplier(signal.adx_value)
        try:
            sizing = self.position_manager.size_position(
                account_equity=equity,
                risk_pct=Decimal(str(self.settings.risk.risk_pct)),
                atr_value=signal.atr_value,
                atr_multiplier=Decimal(str(self.settings.exits.atr_mult_sl)),
                entry_price=price,
                side=signal.direction,
                confidence_multiplier=confidence,
            )
        except ValueError as exc:
            logger.error("%s: sizing failed — %s", self.state.label(), exc)
            return None
        if sizing.qty <= 0:
            logger.error("%s: sizing returned qty=%s", self.state.label(), sizing.qty)
            return None
        return sizing

    def _submit_entry(
        self, signal: EngineSignal, sizing: Any, price: Decimal
    ) -> Position | None:
        if signal.direction is PositionSide.LONG:
            partial_tp = price + sizing.stop_distance
        else:
            partial_tp = price - sizing.stop_distance

        position = Position(
            symbol=self.symbol,
            side=signal.direction,
            qty=sizing.qty,
            remaining_qty=sizing.qty,
            state=PositionState.PENDING_ENTRY,
            partial_tp_price=partial_tp,
            initial_stop_price=sizing.initial_stop_price,
            current_stop_price=sizing.initial_stop_price,
        )
        self.position_manager.register(position)
        self._position_id = position.position_id
        self.state.set_position(str(position.position_id))
        self.state.transition(
            StrategyState.PENDING_ENTRY, reason=f"entry submitted: {signal.reason}"
        )

        ack = self.position_manager._submit_entry_order(position, sizing.qty, price)
        result = self.position_manager.reconcile_entry(
            position.position_id,
            ExchangeOrderSnapshot(
                exchange_order_id=ack["exchange_order_id"],
                status=ack["status"],
                filled_qty=ack["filled_qty"],
                avg_fill_price=ack["avg_fill_price"],
                remaining_qty=ack.get("remaining_qty"),
            ),
            expected_qty=sizing.qty,
        )
        if (
            result.outcome is not ReconciliationOutcome.OK
            or str(ack["status"]).upper() != "FILLED"
        ):
            reason = f"entry reconcile failed: {result.outcome} / {ack['status']}"
            self.state.transition(StrategyState.ERROR, reason=reason)
            self.notifier.notify_error(reason)
            return position

        fill = Decimal(str(ack["avg_fill_price"]))
        stop = self.position_manager.risk_engine.recalc_stop_from_fill(
            fill, sizing.stop_distance, signal.direction
        )
        position.entry_price = fill
        position.current_stop_price = stop
        position.initial_stop_price = stop
        position.partial_tp_price = (
            fill + sizing.stop_distance
            if signal.direction is PositionSide.LONG
            else fill - sizing.stop_distance
        )
        self.position_manager.state_machine.transition(
            position, PositionState.OPEN, reason="entry filled"
        )
        self.state.transition(
            StrategyState.LONG
            if signal.direction is PositionSide.LONG
            else StrategyState.SHORT,
            reason="entry filled",
        )
        self.notifier.notify_entry(
            side=signal.direction.value,
            qty=sizing.qty,
            price=fill,
            stop_price=stop,
            risk={
                "risk_pct": self.settings.risk.risk_pct,
                "allocation_pct": self.settings.risk.allocation_pct,
                "portfolio_exposure": self.risk_manager.total_exposure(),
                "global_limit": self.risk_manager.global_limit(),
            },
        )
        return position

    # ------------------------------------------------------------------
    # Exit path
    # ------------------------------------------------------------------

    def _active_position(self) -> Position | None:
        if self._position_id is None:
            return None
        return self.position_manager.get_position(self._position_id)

    def _seed_bar_history(self, ohlcv: Sequence[Sequence[Any]]) -> None:
        cap = self.settings.execution.bar_history_cap
        closed = list(ohlcv[:-1]) if len(ohlcv) > 1 else list(ohlcv)
        self._highs = [Decimal(str(c[2])) for c in closed[-cap:]]
        self._lows = [Decimal(str(c[3])) for c in closed[-cap:]]

    def _append_bar(self, price: Decimal) -> None:
        cap = self.settings.execution.bar_history_cap
        self._highs.append(price)
        self._lows.append(price)
        if len(self._highs) > cap:
            del self._highs[: len(self._highs) - cap]
        if len(self._lows) > cap:
            del self._lows[: len(self._lows) - cap]

    def _manage_open_position(
        self,
        position: Position,
        *,
        price: Decimal,
        atr: Decimal | None,
    ) -> None:
        if position.state not in (
            PositionState.OPEN,
            PositionState.PARTIALLY_CLOSED,
        ):
            return
        if self._check_stop_hit(position, price):
            return
        if atr is None:
            return
        self._append_bar(price)
        instructions = self.position_manager.exit_orchestrator.evaluate(
            position, price, self._highs, atr, bar_lows=self._lows
        )
        for instruction in instructions:
            self._apply_exit(position, instruction)
            if position.is_terminal:
                break

    def _check_stop_hit(self, position: Position, price: Decimal) -> bool:
        stop = position.current_stop_price
        if stop is None:
            return False
        if position.state not in (
            PositionState.OPEN,
            PositionState.PARTIALLY_CLOSED,
        ):
            return False
        hit = (position.side is PositionSide.LONG and price <= stop) or (
            position.side is PositionSide.SHORT and price >= stop
        )
        if not hit or position.remaining_qty <= 0:
            return False
        self._apply_exit(
            position,
            ExitInstruction(
                reason=ExitReason.TRAILING_STOP,
                intent=OrderIntent.FULL_EXIT,
                qty=position.remaining_qty,
                order_type="MARKET",
                price=stop,
                reduce_only=True,
            ),
        )
        return True

    def _apply_exit(self, position: Position, instruction: ExitInstruction) -> None:
        if instruction.intent is OrderIntent.STOP_UPDATE:
            ack = self.position_manager._submit_exit_order(position, instruction)
            new_stop = ack.get("stop_price") or instruction.stop_price
            if new_stop is not None:
                position.current_stop_price = Decimal(str(new_stop))
            return

        if instruction.intent not in (
            OrderIntent.PARTIAL_EXIT,
            OrderIntent.FULL_EXIT,
            OrderIntent.FLATTEN,
        ):
            return

        self.state.transition(
            StrategyState.PENDING_EXIT,
            reason=f"exit {instruction.intent.value}",
        )
        ack = self.position_manager._submit_exit_order(position, instruction)
        if str(ack["status"]).upper() != "FILLED":
            self.notifier.notify_error(f"exit not filled: {ack['status']}")
            return

        result = self.position_manager.reconcile_exit(
            position.position_id,
            ExchangeOrderSnapshot(
                exchange_order_id=ack["exchange_order_id"],
                status=ack["status"],
                filled_qty=ack["filled_qty"],
                avg_fill_price=ack.get("avg_fill_price"),
                remaining_qty=ack.get("remaining_qty"),
            ),
            expected_exit_qty=instruction.qty,
        )
        if result.outcome is not ReconciliationOutcome.OK:
            reason = f"exit reconcile failed: {result.outcome}"
            self.state.transition(StrategyState.ERROR, reason=reason)
            self.notifier.notify_error(reason)
            return

        filled = Decimal(str(ack["filled_qty"]))
        pnl = Decimal(str(ack.get("realized_pnl", "0")))
        position.remaining_qty = max(Decimal("0"), position.remaining_qty - filled)
        released_notional = float(filled * (position.entry_price or Decimal("0")))

        if instruction.intent is OrderIntent.PARTIAL_EXIT:
            position.partial_tp_fired = True
            self.position_manager.state_machine.transition(
                position, PositionState.PARTIALLY_CLOSED, reason="partial TP filled"
            )
            self.risk_manager.release(self.strategy_id, released_notional)
            self.state.set_exposure(self.risk_manager.exposure_of(self.strategy_id))
            self.state.transition(
                StrategyState.PARTIALLY_CLOSED, reason="partial TP filled"
            )
            self.notifier.notify_partial_tp(
                realized_pnl=pnl,
                remaining_qty=position.remaining_qty,
                risk={"portfolio_exposure": self.risk_manager.total_exposure()},
            )
            return

        position.remaining_qty = Decimal("0")
        reason = instruction.reason.value if instruction.reason else "full exit"
        self.position_manager.state_machine.transition(
            position, PositionState.CLOSED, reason=reason
        )
        self.risk_manager.release(self.strategy_id, None)
        self.state.set_exposure(0.0)
        self.state.set_position(None)
        self._position_id = None
        self.stats.exits += 1
        self.state.transition(StrategyState.FLAT, reason=reason)
        if instruction.reason is ExitReason.KILL_SWITCH:
            self.notifier.notify_kill_switch(reason)
        else:
            self.notifier.notify_exit(
                total_pnl=pnl,
                reason=reason,
                risk={"portfolio_exposure": self.risk_manager.total_exposure()},
            )

    def flatten(self, reason: str) -> None:
        """Close any open position and release this strategy's exposure."""
        position = self._active_position()
        if position is None or position.is_terminal:
            self.risk_manager.release(self.strategy_id, None)
            self.state.set_exposure(0.0)
            return
        for instruction in self.position_manager.engage_kill_switch(
            position.position_id
        ):
            self._apply_exit(position, instruction)
        if not position.is_terminal and position.remaining_qty == 0:
            self.position_manager.state_machine.transition(
                position, PositionState.CLOSED, reason=reason
            )
        self.risk_manager.release(self.strategy_id, None)
        self.state.set_exposure(0.0)


__all__ = [
    "CcxtMarketData",
    "Engine",
    "EngineStats",
    "MarketDataSource",
    "MarketDataUnavailable",
]
