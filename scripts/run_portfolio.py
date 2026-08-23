#!/usr/bin/env python3
"""
Multi-strategy live entry point.

Replaces the single-strategy heartbeat (``python -m engine.main``) for portfolio
operation. Each strategy is configured by its own YAML file and validated against
its own WFO artifact *before* any engine is constructed, so a timeframe or
parameter mismatch aborts the process instead of reaching an order path.

    python3 scripts/run_portfolio.py \
        --config configs/eth_arch_d.yaml \
        --equity 10000 \
        --max-total-exposure 0.6

Startup sequence
----------------
1. Load and validate every strategy config against its WFO artifact.
   *Any* mismatch → non-zero exit, no orders, no engines.
2. Print the timeframe contract table (config vs artifact) for the operator.
3. Register allocations with the central portfolio ``RiskManager`` and reject
   oversubscribed portfolios.
4. Build one ``Engine`` per strategy, each with its own state, capital, kill
   switch, and Telegram channel.
5. Run all engines concurrently; a single strategy's failure stops only itself.

``--dry-run`` performs steps 1–3 and exits, which is the check to run in CI or
before a deploy.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.notifications import TelegramNotifier  # noqa: E402
from engine.orchestration import (  # noqa: E402
    CcxtMarketData,
    PortfolioRiskConfig,
    StrategyOrchestrator,
)
from engine.strategy_config import (  # noqa: E402
    StrategyConfigError,
    load_validated_strategies,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("scripts.run_portfolio")

# ETH Architecture C is deliberately absent: its artifact is QUARANTINED after
# the fixed-parameter shift probe.  Explicitly naming its config also fails in
# load_validated_strategy before any engine is constructed.
DEFAULT_CONFIGS = ("configs/eth_arch_d.yaml",)


def print_contract_table(validated: list) -> None:
    """Show the timeframe contract each strategy satisfied to get this far."""
    print()
    print("=== Strategy / WFO timeframe contract ===")
    header = (
        f"{'strategy_id':<24} {'architecture':<22} {'symbol':<10} "
        f"{'config tf':<10} {'wfo tf':<8} {'match':<6} {'alloc':<7}"
    )
    print(header)
    print("-" * len(header))
    for settings, artifact in validated:
        match = "OK" if settings.timeframe == artifact.timeframe else "FAIL"
        print(
            f"{settings.strategy_id:<24} {settings.architecture:<22} "
            f"{settings.symbol:<10} {settings.timeframe:<10} "
            f"{artifact.timeframe:<8} {match:<6} "
            f"{settings.risk.allocation_pct:<7.0%}"
        )
    print()
    for settings, artifact in validated:
        print(f"  {settings.strategy_id}: artifact={artifact.source_path}")
        if artifact.leakage_flag:
            print(f"    leakage_flag={artifact.leakage_flag}")
        if artifact.shift_validation:
            print(
                f"    shift_validation={artifact.shift_validation.get('verdict')}"
            )
    print()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a multi-strategy portfolio")
    p.add_argument(
        "--config",
        action="append",
        dest="configs",
        help="strategy config YAML (repeatable)",
    )
    p.add_argument(
        "--config-dir",
        default=None,
        help="load every *.yaml in this directory instead of --config",
    )
    p.add_argument("--equity", type=float, default=10_000.0)
    p.add_argument(
        "--max-total-exposure",
        type=float,
        default=1.0,
        help="global portfolio exposure ceiling as a fraction of equity",
    )
    p.add_argument(
        "--max-strategy-utilization",
        type=float,
        default=1.0,
        help="how much of its own allocation a strategy may use",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="validate configs, print the contract table, and exit",
    )
    p.add_argument(
        "--no-telegram",
        action="store_true",
        help="skip Telegram wiring (alerts are logged only)",
    )
    return p


def resolve_config_paths(args: argparse.Namespace) -> list[Path]:
    if args.config_dir:
        directory = Path(args.config_dir)
        if not directory.is_absolute():
            directory = ROOT / directory
        paths = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml"))
        if not paths:
            raise SystemExit(f"no strategy configs found under {directory}")
        return paths
    raw = args.configs or list(DEFAULT_CONFIGS)
    paths = []
    for item in raw:
        path = Path(item)
        paths.append(path if path.is_absolute() else ROOT / path)
    return paths


async def run(args: argparse.Namespace) -> int:
    config_paths = resolve_config_paths(args)
    logger.info("loading %d strategy config(s)", len(config_paths))

    # STEP 1 — fail fast. A mismatch raises here, before any engine exists.
    try:
        validated = load_validated_strategies(config_paths, root=ROOT)
    except StrategyConfigError as exc:
        logger.error("STARTUP VALIDATION FAILED — refusing to start")
        logger.error("%s", exc)
        return 2

    print_contract_table(validated)

    risk_config = PortfolioRiskConfig(
        max_total_exposure_pct=float(args.max_total_exposure),
        max_strategy_utilization=float(args.max_strategy_utilization),
    )

    if args.dry_run:
        total_alloc = sum(s.risk.allocation_pct for s, _ in validated)
        print(
            f"dry-run OK: {len(validated)} strategies validated, "
            f"allocations sum to {total_alloc:.0%}, "
            f"global exposure ceiling {args.max_total_exposure:.0%} of "
            f"{args.equity:,.2f}"
        )
        return 0

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    import os

    import ccxt.async_support as ccxt

    from engine.proxy import make_proxied_session

    transport = None
    if not args.no_telegram:
        token = os.getenv("TELEGRAM_BOT_TOKEN")
        chat_id = os.getenv("TELEGRAM_CHAT_ID")
        if not token or not chat_id:
            logger.error(
                "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing; pass "
                "--no-telegram to run without alerting"
            )
            return 1
        transport = TelegramNotifier(token, chat_id)

    # TLS verification is always on; make_proxied_session raises if a stale
    # SOCKS5_SSL_VERIFY=0 is still present in the environment.
    market_session = make_proxied_session()
    exchange = ccxt.binance(
        {
            "enableRateLimit": True,
            "session": market_session,
            "options": {"defaultType": "spot", "fetchMarkets": ["spot"]},
        }
    )

    orchestrator = StrategyOrchestrator.from_configs(
        config_paths,
        market_data=CcxtMarketData(exchange),
        total_equity=float(args.equity),
        risk_config=risk_config,
        transport=transport,
        root=ROOT,
    )

    try:
        await orchestrator.run()
    except asyncio.CancelledError:
        logger.info("cancelled — shutting down")
    except KeyboardInterrupt:
        logger.info("interrupted — shutting down")
    finally:
        try:
            await orchestrator.shutdown("process exit")
        except Exception as exc:  # noqa: BLE001
            logger.warning("shutdown failed: %s", exc)
        if transport is not None:
            try:
                await asyncio.shield(transport.aclose())
            except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
                logger.warning("notifier close failed: %s", exc)
        for closer, label in (
            (exchange.close, "exchange"),
            (market_session.close, "market session"),
        ):
            try:
                await asyncio.shield(closer())
            except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
                logger.warning("%s close failed: %s", label, exc)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
