"""
Paper-trading heartbeat — single-strategy async event loop (LEGACY).

Wires TelegramNotifier + PaperPositionManager + SignalEngine to anonymous
Binance public market data. Each tick fetches an OHLCV window, evaluates
entry signals when flat/CLOSED, and manages exits while a position is OPEN.

Timeframe
---------
This module used to hardcode ``TIMEFRAME = "15m"`` at import time while
Architectures C and D were validated by walk-forward optimization on **4h**
bars. Timeframe is a property of a strategy, not of a process, so ``main()``
now loads a strategy config (``configs/*.yaml``) and takes the symbol and
timeframe from it — after ``load_validated_strategy`` has confirmed they match
the strategy's WFO artifact. A mismatch aborts startup.

``DEFAULT_SYMBOL`` / ``DEFAULT_TIMEFRAME`` below exist only as the fallback for
``run_heartbeat`` callers that pass neither (tests and ad-hoc probes). They are
not a trading configuration; ``main()`` never uses them.

For multi-strategy operation use ``scripts/run_portfolio.py``, which runs one
``engine.orchestration.Engine`` per strategy behind a central portfolio risk
manager.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

import aiohttp
import ccxt.async_support as ccxt
from aiohttp_socks import ProxyConnectionError

from engine.notifications import TelegramNotifier
from engine.proxy import make_proxied_session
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
from engine.strategy import EntrySignal, SignalEngine
from engine.strategy_config import StrategyConfigError, load_validated_strategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("engine.main")

#: Strategy config used when ``STRATEGY_CONFIG`` is not set in the environment.
DEFAULT_STRATEGY_CONFIG = "configs/eth_arch_d.yaml"

#: Fallbacks for ``run_heartbeat`` callers that pass no symbol/timeframe.
#: Not a trading configuration — ``main()`` always sources both from the
#: validated strategy config.
DEFAULT_SYMBOL = "ETH/USDT"
DEFAULT_TIMEFRAME = "4h"

# Back-compat aliases. Kept so existing imports resolve; prefer the DEFAULT_*
# names, and prefer taking both values from a StrategySettings object.
SYMBOL = DEFAULT_SYMBOL
TIMEFRAME = DEFAULT_TIMEFRAME

OHLCV_LIMIT = 100
POLL_INTERVAL_S = 5.0
BAR_HISTORY_CAP = 20


@dataclass(frozen=True)
class RiskParameters:
    """Institutional paper-trading defaults for the heartbeat."""

    risk_pct: Decimal = Decimal("0.01")
    atr_multiplier: Decimal = Decimal("2")
    partial_tp_fraction: Decimal = Decimal("0.5")
    chandelier_multiplier: Decimal = Decimal("3")
    virtual_balance: Decimal = Decimal("10000")
    qty_precision: int = 4
    price_precision: int = 2
    adx_threshold: Decimal = Decimal("25")


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        logger.error("Missing required environment variable: %s", name)
        sys.exit(1)
    return value


def _append_bar(
    highs: list[Decimal],
    lows: list[Decimal],
    price: Decimal,
) -> None:
    highs.append(price)
    lows.append(price)
    if len(highs) > BAR_HISTORY_CAP:
        del highs[: len(highs) - BAR_HISTORY_CAP]
    if len(lows) > BAR_HISTORY_CAP:
        del lows[: len(lows) - BAR_HISTORY_CAP]


def _seed_bar_history(
    ohlcv: list,
    highs: list[Decimal],
    lows: list[Decimal],
) -> None:
    """Prime chandelier lookback from closed OHLCV highs/lows."""
    if not ohlcv:
        return
    # Drop the forming candle if present; use closed bars only.
    closed = ohlcv[:-1] if len(ohlcv) > 1 else ohlcv
    window = closed[-BAR_HISTORY_CAP:]
    highs.clear()
    lows.clear()
    for candle in window:
        highs.append(Decimal(str(candle[2])))
        lows.append(Decimal(str(candle[3])))


def _is_entry_eligible(position: Position | None) -> bool:
    """Enter only when flat or the tracked position is CLOSED."""
    if position is None:
        return True
    return position.state is PositionState.CLOSED


def _transition(
    mgr: PaperPositionManager,
    notifier: TelegramNotifier,
    position: Position,
    new_state: PositionState,
    reason: str,
) -> None:
    old = position.state
    if old is new_state:
        return
    mgr.state_machine.transition(position, new_state, reason=reason)
    logger.info(
        "FSM %s: %s → %s (%s)",
        position.symbol,
        old.value,
        position.state.value,
        reason,
    )
    notifier.on_fsm_transition(position, old, position.state, reason)


def submit_entry(
    mgr: PaperPositionManager,
    notifier: TelegramNotifier,
    signal: EntrySignal,
    *,
    price: Decimal,
    risk: RiskParameters,
    symbol: str = DEFAULT_SYMBOL,
) -> Position | None:
    """
    Construct and open a position from a strategy ``EntrySignal``.

    Sizing / stops stay in the PositionManager; the signal only supplies
    direction, ATR, and ADX for the confidence multiplier.
    """
    confidence = RiskEngine.compute_confidence_multiplier(signal.adx_value)
    equity = mgr.get_account_equity()
    try:
        sizing = mgr.size_position(
            account_equity=equity,
            risk_pct=risk.risk_pct,
            atr_value=signal.atr_value,
            atr_multiplier=risk.atr_multiplier,
            entry_price=price,
            side=signal.direction,
            confidence_multiplier=confidence,
        )
    except ValueError as exc:
        logger.error("Sizing failed — skipping entry: %s", exc)
        return None

    if sizing.qty <= 0:
        logger.error("Sizing returned qty=%s — skipping entry", sizing.qty)
        return None

    # 1R partial TP relative to side.
    if signal.direction is PositionSide.LONG:
        partial_tp = price + sizing.stop_distance
    else:
        partial_tp = price - sizing.stop_distance

    position = Position(
        symbol=symbol,
        side=signal.direction,
        qty=sizing.qty,
        remaining_qty=sizing.qty,
        state=PositionState.PENDING_ENTRY,
        partial_tp_price=partial_tp,
        initial_stop_price=sizing.initial_stop_price,
        current_stop_price=sizing.initial_stop_price,
    )
    mgr.register(position)
    logger.info(
        "Entry submitted %s: qty=%s entry≈%s stop=%s tp=%s conf=%s adx=%s (%s)",
        signal.direction.value,
        sizing.qty,
        price,
        sizing.initial_stop_price,
        partial_tp,
        confidence,
        signal.adx_value,
        signal.reason,
    )

    ack = mgr._submit_entry_order(position, sizing.qty, price)
    order = ExchangeOrderSnapshot(
        exchange_order_id=ack["exchange_order_id"],
        status=ack["status"],
        filled_qty=ack["filled_qty"],
        avg_fill_price=ack["avg_fill_price"],
        remaining_qty=ack.get("remaining_qty"),
    )
    result = mgr.reconcile_entry(
        position.position_id,
        order,
        expected_qty=sizing.qty,
    )

    if (
        result.outcome is not ReconciliationOutcome.OK
        or str(ack["status"]).upper() != "FILLED"
    ):
        logger.error(
            "Entry reconcile failed outcome=%s status=%s",
            result.outcome,
            ack["status"],
        )
        return position

    fill = Decimal(str(ack["avg_fill_price"]))
    stop = mgr.risk_engine.recalc_stop_from_fill(
        fill,
        sizing.stop_distance,
        signal.direction,
    )
    position.entry_price = fill
    position.current_stop_price = stop
    position.initial_stop_price = stop
    if signal.direction is PositionSide.LONG:
        position.partial_tp_price = fill + sizing.stop_distance
    else:
        position.partial_tp_price = fill - sizing.stop_distance

    _transition(mgr, notifier, position, PositionState.OPEN, "entry filled")
    notifier.notify_entry(
        position.symbol,
        signal.direction.value,
        sizing.qty,
        fill,
    )
    logger.info(
        "Entry OPEN: fill=%s stop=%s tp=%s equity=%s",
        fill,
        stop,
        position.partial_tp_price,
        mgr.get_account_equity(),
    )
    return position


def _ack_to_order_snapshot(ack: dict) -> ExchangeOrderSnapshot:
    return ExchangeOrderSnapshot(
        exchange_order_id=ack["exchange_order_id"],
        status=ack["status"],
        filled_qty=ack["filled_qty"],
        avg_fill_price=ack.get("avg_fill_price"),
        remaining_qty=ack.get("remaining_qty"),
    )


def apply_exit_instruction(
    mgr: PaperPositionManager,
    notifier: TelegramNotifier,
    position: Position,
    instruction: ExitInstruction,
) -> None:
    """Dispatch one ExitOrchestrator instruction and notify on fills."""
    if instruction.intent is OrderIntent.STOP_UPDATE:
        ack = mgr._submit_exit_order(position, instruction)
        new_stop = ack.get("stop_price") or instruction.stop_price
        if new_stop is not None:
            position.current_stop_price = Decimal(str(new_stop))
            logger.info(
                "Stop updated %s → %s",
                position.symbol,
                position.current_stop_price,
            )
        return

    if instruction.intent not in (
        OrderIntent.PARTIAL_EXIT,
        OrderIntent.FULL_EXIT,
        OrderIntent.FLATTEN,
    ):
        logger.warning("Ignoring unexpected intent=%s", instruction.intent)
        return

    ack = mgr._submit_exit_order(position, instruction)
    if str(ack["status"]).upper() != "FILLED":
        logger.warning("Exit not filled status=%s", ack["status"])
        return

    order = _ack_to_order_snapshot(ack)
    result = mgr.reconcile_exit(
        position.position_id,
        order,
        expected_exit_qty=instruction.qty,
    )
    if result.outcome is not ReconciliationOutcome.OK:
        logger.error("Exit reconcile failed outcome=%s", result.outcome)
        return

    filled = Decimal(str(ack["filled_qty"]))
    pnl = Decimal(str(ack.get("realized_pnl", "0")))
    position.remaining_qty = max(Decimal("0"), position.remaining_qty - filled)

    if instruction.intent is OrderIntent.PARTIAL_EXIT:
        position.partial_tp_fired = True
        _transition(
            mgr,
            notifier,
            position,
            PositionState.PARTIALLY_CLOSED,
            "partial TP filled",
        )
        notifier.notify_partial_tp(
            position.symbol,
            pnl,
            position.remaining_qty,
        )
        logger.info(
            "Partial TP: pnl=%s remaining=%s",
            pnl,
            position.remaining_qty,
        )
        return

    # FULL_EXIT / FLATTEN
    position.remaining_qty = Decimal("0")
    reason = instruction.reason.value if instruction.reason else "full exit"
    _transition(mgr, notifier, position, PositionState.CLOSED, reason)
    if instruction.reason is ExitReason.KILL_SWITCH:
        notifier.notify_kill_switch(position.symbol, reason)
    else:
        notifier.notify_exit(position.symbol, pnl, reason)
    logger.info("Position CLOSED reason=%s pnl=%s", reason, pnl)


def check_stop_hit(
    mgr: PaperPositionManager,
    notifier: TelegramNotifier,
    position: Position,
    price: Decimal,
) -> bool:
    """
    Market-stop fill when last price breaches current_stop_price.

    ExitOrchestrator emits STOP_UPDATE (trail ratchet), not stop fills —
    the heartbeat owns stop-hit detection for paper trading.
    """
    stop = position.current_stop_price
    if stop is None:
        return False
    if position.state not in (PositionState.OPEN, PositionState.PARTIALLY_CLOSED):
        return False

    hit = (
        (position.side is PositionSide.LONG and price <= stop)
        or (position.side is PositionSide.SHORT and price >= stop)
    )
    if not hit:
        return False

    qty = position.remaining_qty
    if qty <= 0:
        return False

    instruction = ExitInstruction(
        reason=ExitReason.TRAILING_STOP,
        intent=OrderIntent.FULL_EXIT,
        qty=qty,
        order_type="MARKET",
        price=stop,
        reduce_only=True,
    )
    logger.warning(
        "Stop hit %s price=%s stop=%s qty=%s",
        position.symbol,
        price,
        stop,
        qty,
    )
    apply_exit_instruction(mgr, notifier, position, instruction)
    return True


def manage_open_position(
    mgr: PaperPositionManager,
    notifier: TelegramNotifier,
    position: Position,
    *,
    price: Decimal,
    highs: list[Decimal],
    lows: list[Decimal],
    atr: Decimal,
) -> None:
    if position.state not in (PositionState.OPEN, PositionState.PARTIALLY_CLOSED):
        return

    if check_stop_hit(mgr, notifier, position, price):
        return

    _append_bar(highs, lows, price)
    instructions = mgr.exit_orchestrator.evaluate(
        position,
        price,
        highs,
        atr,
        bar_lows=lows,
    )
    for instruction in instructions:
        apply_exit_instruction(mgr, notifier, position, instruction)
        if position.is_terminal:
            break


def flatten_on_shutdown(
    mgr: PaperPositionManager,
    notifier: TelegramNotifier,
    position_id: UUID | None,
) -> None:
    if position_id is None:
        return
    position = mgr.get_position(position_id)
    if position is None or position.is_terminal:
        return

    logger.warning("Shutdown flatten for %s state=%s", position.symbol, position.state)
    instructions = mgr.engage_kill_switch(position_id)
    for instruction in instructions:
        apply_exit_instruction(mgr, notifier, position, instruction)

    if not position.is_terminal and position.remaining_qty == 0:
        _transition(mgr, notifier, position, PositionState.CLOSED, "shutdown flatten")


async def run_heartbeat(
    mgr: PaperPositionManager,
    notifier: TelegramNotifier,
    exchange: ccxt.binance,
    risk: RiskParameters,
    signal_engine: SignalEngine,
    session: dict[str, UUID | None],
    *,
    symbol: str = DEFAULT_SYMBOL,
    timeframe: str = DEFAULT_TIMEFRAME,
) -> None:
    """Continuous paper session until cancelled.

    ``symbol`` / ``timeframe`` are passed in by ``main()`` from the validated
    strategy config. The defaults exist only so ad-hoc callers work; they are
    not a trading configuration.
    """
    last_seen_state: PositionState | None = None
    highs: list[Decimal] = []
    lows: list[Decimal] = []
    bars_seeded = False

    notifier.send_message("Heartbeat online — paper trading session started.")
    logger.info(
        "Heartbeat started symbol=%s tf=%s poll=%ss",
        symbol,
        timeframe,
        POLL_INTERVAL_S,
    )

    while True:
        try:
            ticker = await exchange.fetch_ticker(symbol)
            ohlcv = await exchange.fetch_ohlcv(
                symbol,
                timeframe=timeframe,
                limit=OHLCV_LIMIT,
            )
        except (
            ccxt.NetworkError,
            ccxt.ExchangeError,
            aiohttp.ClientError,
            ProxyConnectionError,
            OSError,
        ) as exc:
            logger.warning(
                "Market data unavailable (%s); retrying in %ss",
                exc,
                POLL_INTERVAL_S,
            )
            await asyncio.sleep(POLL_INTERVAL_S)
            continue

        last_raw = ticker.get("last")
        if last_raw is None:
            logger.warning("Ticker missing last price; retrying")
            await asyncio.sleep(POLL_INTERVAL_S)
            continue
        last = Decimal(str(last_raw))

        if not bars_seeded and ohlcv:
            _seed_bar_history(ohlcv, highs, lows)
            bars_seeded = True

        active_id = session.get("position_id")
        position = mgr.get_position(active_id) if active_id else None

        # Strategy owns entries when flat/CLOSED; always refresh ATR for exits.
        if _is_entry_eligible(position):
            signal = signal_engine.evaluate_market(ohlcv)
            if signal is not None:
                position = submit_entry(
                    mgr,
                    notifier,
                    signal,
                    price=last,
                    risk=risk,
                    symbol=symbol,
                )
                if position is not None:
                    session["position_id"] = position.position_id
                    last_seen_state = position.state
                    _append_bar(highs, lows, last)
        else:
            signal_engine.compute_indicators(ohlcv)

        indicators = signal_engine.last_indicators
        live_atr = indicators.atr if indicators is not None else None
        state_label = position.state.value if position else "FLAT"
        logger.info(
            "tick price=%s equity=%s state=%s atr=%s adx=%s",
            last,
            mgr.get_account_equity(),
            state_label,
            live_atr if live_atr is not None else "n/a",
            indicators.adx if indicators is not None else "n/a",
        )

        if (
            position is not None
            and not position.is_terminal
            and live_atr is not None
        ):
            manage_open_position(
                mgr,
                notifier,
                position,
                price=last,
                highs=highs,
                lows=lows,
                atr=live_atr,
            )

        if position is not None and position.state is not last_seen_state:
            logger.info(
                "State change observed: %s → %s",
                last_seen_state.value if last_seen_state else "None",
                position.state.value,
            )
            last_seen_state = position.state

        await asyncio.sleep(POLL_INTERVAL_S)


async def check_connectivity(exchange: ccxt.binance) -> bool:
    """Probe Binance ``/api/v3/time`` through the market session on boot.

    Logs success or failure immediately so network/proxy misconfiguration
    surfaces before the heartbeat loop rather than as a cryptic retry-loop
    error. Returns ``True`` on success, ``False`` on failure; the loop starts
    either way.
    """
    try:
        server_time = await exchange.fetch_time()
        logger.info("Market connectivity OK — Binance server time: %d ms", server_time)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Market connectivity check FAILED — Binance/Telegram requests may fail: %s",
            exc,
        )
        return False


async def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    # ── Startup validation: the strategy's timeframe must equal the one its
    #    WFO artifact records. A mismatch raises and the process exits before
    #    any exchange session or order path is created. ──
    config_path = os.getenv("STRATEGY_CONFIG", DEFAULT_STRATEGY_CONFIG)
    try:
        settings, artifact = load_validated_strategy(config_path)
    except StrategyConfigError as exc:
        logger.error("STARTUP VALIDATION FAILED — refusing to start the engine")
        logger.error("%s", exc)
        sys.exit(2)

    symbol = settings.symbol
    timeframe = settings.timeframe
    logger.info(
        "strategy=%s architecture=%s symbol=%s timeframe=%s "
        "(WFO-validated on %s, artifact=%s)",
        settings.strategy_id,
        settings.architecture,
        symbol,
        timeframe,
        artifact.timeframe,
        artifact.source_path,
    )

    token = _require_env("TELEGRAM_BOT_TOKEN")
    chat_id = _require_env("TELEGRAM_CHAT_ID")
    risk = RiskParameters(
        risk_pct=Decimal(str(settings.risk.risk_pct)),
        atr_multiplier=Decimal(str(settings.exits.atr_mult_sl)),
        partial_tp_fraction=Decimal(str(settings.exits.partial_tp_fraction)),
        chandelier_multiplier=Decimal(str(settings.exits.atr_mult_trail or 3)),
        qty_precision=settings.execution.qty_precision,
        price_precision=settings.execution.price_precision,
        adx_threshold=Decimal(str(settings.entry.adx_threshold)),
    )

    notifier = TelegramNotifier(token, chat_id)
    mgr = PaperPositionManager(
        virtual_balance=risk.virtual_balance,
        latency_s=0.0,
        risk_engine=RiskEngine(
            qty_precision=risk.qty_precision,
            price_precision=risk.price_precision,
        ),
        exit_orchestrator=ExitOrchestrator(
            partial_tp_fraction=risk.partial_tp_fraction,
            chandelier_multiplier=risk.chandelier_multiplier,
            qty_precision=risk.qty_precision,
            price_precision=risk.price_precision,
        ),
    )
    signal_engine = SignalEngine(
        atr_period=settings.indicators.atr_period,
        adx_period=settings.indicators.adx_period,
        atr_multiplier=risk.atr_multiplier,
        adx_threshold=risk.adx_threshold,
    )
    # Anonymous public client — no API keys.
    # The session is direct unless SOCKS5_PROXY is configured. Telegram uses
    # the same factory independently. Keep market_session in scope because
    # ccxt does not own an externally injected session.
    # Spot-only markets: futures endpoints (fapi) are often blocked and are
    # unused by this paper heartbeat.
    market_session = make_proxied_session()
    exchange = ccxt.binance(
        {
            "enableRateLimit": True,
            "session": market_session,
            "options": {
                "defaultType": "spot",
                "fetchMarkets": ["spot"],
            },
        }
    )
    session: dict[str, UUID | None] = {"position_id": None}

    try:
        await check_connectivity(exchange)
        await run_heartbeat(
            mgr,
            notifier,
            exchange,
            risk,
            signal_engine,
            session,
            symbol=symbol,
            timeframe=timeframe,
        )
    except asyncio.CancelledError:
        logger.info("Cancelled — shutting down")
        raise
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down")
    finally:
        # ── 1. Flatten any open position synchronously (no await needed) ──
        try:
            flatten_on_shutdown(mgr, notifier, session.get("position_id"))
        except Exception as exc:  # noqa: BLE001 — never block cleanup
            logger.warning("Shutdown flatten failed: %s", exc)

        # ── 2. Enqueue the "Shutting Down" alert ──
        notifier.send_message("Bot Shutting Down")

        # ── 3. Drain pending Telegram sends and close the HTTP session.
        #       asyncio.shield protects the inner coroutine from a second
        #       CancelledError so the session is always closed cleanly, even
        #       when this coroutine is being cancelled. ──
        try:
            await asyncio.shield(notifier.aclose())
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
            logger.warning("Notifier close failed: %s", exc)

        # ── 4. Close the exchange WebSocket / REST session ──
        try:
            await asyncio.shield(exchange.close())
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
            logger.warning("Exchange close failed: %s", exc)

        # ── 5. Close the HTTP session we injected into ccxt ──
        #       ccxt does not own the session lifetime when one is passed
        #       externally, so we close it here to avoid Unclosed connector
        #       warnings.
        try:
            await asyncio.shield(market_session.close())
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
            logger.warning("Proxied session close failed: %s", exc)

        logger.info("Shutdown complete")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
