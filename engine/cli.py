"""Unified CLI for backtest, optimize, paper trading, and status."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from data.storage.parquet_store import ParquetStore
from engine.backtest.types import BacktestResult
from engine.config import BacktestConfig, StrategyConfig
from engine.optimizer import grid_search
from engine.pipeline import run_pipeline
from engine.reporting import export_summary_json, generate_markdown_report
from engine.risk.config import RiskConfig
from engine.risk.manager import RiskManager, default_risk_state_path
from engine.runner.broker import PaperBroker
from engine.runner.feed import CcxtCandleFeed, normalize_bar, open_time_to_close_time
from engine.runner.notifier import TelegramNotifier
from engine.runner.runner import run_paper_trading
from engine.strategy_config import (
    StrategyConfigError,
    load_validated_strategy,
)


class _LivePollNextBarFeed:
    """Adapt ``engine.feed.CcxtCandleFeed.poll_next_bar`` to the runner CandleFeed protocol."""

    def __init__(
        self,
        live_feed: Any,
        *,
        symbol: str,
        timeframe: str,
        poll_interval_sec: float = 5.0,
        market_type: str = "crypto",
    ) -> None:
        self._live_feed = live_feed
        self.symbol = symbol
        self.timeframe = timeframe
        self.poll_interval_sec = poll_interval_sec
        self.market_type = market_type

    def poll(self) -> list[dict[str, Any]]:
        bar = self._live_feed.poll_next_bar()
        if bar is None:
            return []
        close_ts = open_time_to_close_time(bar["timestamp"], self.timeframe)
        return [
            normalize_bar(
                {**bar, "timestamp": close_ts},
                symbol=self.symbol,
                timeframe=self.timeframe,
                market_type=self.market_type,
            )
        ]

    def close(self) -> None:
        return None


def _load_ohlcv(parquet_dir: str, symbol: str, timeframe: str) -> pd.DataFrame:
    store = ParquetStore(parquet_dir)
    df = store.load(symbol, timeframe)
    if df.empty:
        raise SystemExit(
            f"No OHLCV data for {symbol} {timeframe} under {parquet_dir}. "
            "Run the data pipeline first."
        )
    return df


def _parse_param_args(params: list[str]) -> dict[str, list[Any]]:
    """Parse ``section.field=v1,v2`` CLI args into a grid_search param_grid."""
    grid: dict[str, list[Any]] = {}
    for raw in params:
        if "=" not in raw:
            raise SystemExit(f"Invalid --param {raw!r}; expected section.field=v1,v2")
        key, _, values_raw = raw.partition("=")
        key = key.strip()
        if "." not in key:
            raise SystemExit(f"Invalid --param key {key!r}; expected dotted section.field")
        parts = [p.strip() for p in values_raw.split(",") if p.strip()]
        if not parts:
            raise SystemExit(f"--param {key} has no values")
        parsed: list[Any] = []
        for part in parts:
            try:
                if "." in part or "e" in part.lower():
                    parsed.append(float(part))
                else:
                    parsed.append(int(part))
            except ValueError:
                parsed.append(part)
        grid[key] = parsed
    return grid


def _resolve_telegram_notifier(args: argparse.Namespace) -> TelegramNotifier | None:
    """Build a TelegramNotifier from CLI flags or env vars; both required.

    Enabled when both token and chat id resolve, and any of:
    ``--telegram``, ``TELEGRAM_BOT_TOKEN`` in the environment, or an explicit
    ``--telegram-token`` flag was passed.
    """
    cli_token = getattr(args, "telegram_token", None)
    env_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    token = cli_token or env_token
    chat_id = getattr(args, "telegram_chat_id", None) or os.environ.get(
        "TELEGRAM_CHAT_ID"
    )
    if not token or not chat_id:
        return None
    enabled = (
        bool(getattr(args, "telegram", False))
        or bool(env_token)
        or bool(cli_token)
    )
    if not enabled:
        return None
    return TelegramNotifier(str(token), str(chat_id))


def _add_telegram_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--telegram",
        action="store_true",
        help="Enable Telegram alerts (credentials from flags or env)",
    )
    parser.add_argument(
        "--telegram-token",
        default=None,
        help="Telegram bot token (or env TELEGRAM_BOT_TOKEN)",
    )
    parser.add_argument(
        "--telegram-chat-id",
        default=None,
        help="Telegram chat id (or env TELEGRAM_CHAT_ID)",
    )


def _resolve_risk_state_path(args: argparse.Namespace) -> Path:
    custom = getattr(args, "risk_state_file", None)
    if custom:
        return Path(custom)
    state_file = getattr(args, "state_file", "data/paper_state.json")
    return default_risk_state_path(state_file)


def _build_risk_config(args: argparse.Namespace) -> RiskConfig:
    kwargs: dict[str, Any] = {}
    if getattr(args, "max_daily_drawdown_pct", None) is not None:
        kwargs["max_daily_drawdown_pct"] = args.max_daily_drawdown_pct
    if getattr(args, "max_consecutive_losses", None) is not None:
        kwargs["max_consecutive_losses"] = args.max_consecutive_losses
    if getattr(args, "max_feed_staleness_sec", None) is not None:
        kwargs["max_feed_staleness_sec"] = args.max_feed_staleness_sec
    if getattr(args, "max_slippage_pct", None) is not None:
        kwargs["max_slippage_pct"] = args.max_slippage_pct
    if getattr(args, "max_orders_per_min", None) is not None:
        kwargs["max_orders_per_window"] = args.max_orders_per_min
        kwargs["order_rate_window_sec"] = 60.0
    if getattr(args, "max_position_notional", None) is not None:
        kwargs["max_position_notional"] = args.max_position_notional
    if getattr(args, "max_leverage", None) is not None:
        kwargs["max_leverage"] = args.max_leverage
    return RiskConfig(**kwargs)


def _add_risk_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--risk",
        action="store_true",
        help="Enable RiskManager / circuit breakers for paper trading",
    )
    parser.add_argument(
        "--risk-state-file",
        default=None,
        help="Risk state JSON path (default: beside --state-file)",
    )
    parser.add_argument("--max-daily-drawdown-pct", type=float, default=None)
    parser.add_argument("--max-consecutive-losses", type=int, default=None)
    parser.add_argument("--max-feed-staleness-sec", type=float, default=None)
    parser.add_argument("--max-slippage-pct", type=float, default=None)
    parser.add_argument("--max-orders-per-min", type=int, default=None)
    parser.add_argument("--max-position-notional", type=float, default=None)
    parser.add_argument("--max-leverage", type=float, default=None)


def _print_metrics(result: BacktestResult) -> None:
    print("metrics:")
    for key, value in sorted(result.metrics.items()):
        print(f"  {key}: {value}")
    print(f"n_trades: {len(result.trades)}")


def _print_atr_metrics(result: Any) -> None:
    rows = [
        ("exit_mode", getattr(result, "exit_mode", "fixed_rr")),
        ("atr_mult_trail", getattr(result, "atr_mult_trail", None)),
        ("total_trades", result.total_trades),
        ("win_rate", f"{result.win_rate:.4f}"),
        ("net_profit_pct", f"{result.net_profit_pct:.4f}"),
        ("sharpe_ratio", f"{result.sharpe_ratio:.4f}"),
        ("sortino_ratio", f"{result.sortino_ratio:.4f}"),
        ("max_drawdown_pct", f"{result.max_drawdown_pct:.4f}"),
        ("profit_factor", result.profit_factor),
        ("expectancy_pct", f"{result.expectancy_pct:.4f}"),
        ("expectancy_r", f"{result.expectancy_r:.4f}"),
    ]
    key_width = max(len(k) for k, _ in rows)
    print("ATR backtest summary:")
    for key, value in rows:
        print(f"  {key:<{key_width}}  {value}")


def _timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    unit = timeframe[-1]
    try:
        amount = int(timeframe[:-1])
    except ValueError as exc:
        raise ValueError(f"unsupported timeframe: {timeframe!r}") from exc
    if unit == "m":
        return pd.Timedelta(minutes=amount)
    if unit == "h":
        return pd.Timedelta(hours=amount)
    if unit == "d":
        return pd.Timedelta(days=amount)
    raise ValueError(f"unsupported timeframe: {timeframe!r}")


def _synthetic_ohlcv_for_days(
    symbol: str,
    timeframe: str,
    days: int,
    seed: int,
) -> pd.DataFrame:
    import numpy as np

    delta = _timeframe_to_timedelta(timeframe)
    bars = max(int((pd.Timedelta(days=days) / delta)), 50)
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    returns = rng.normal(0, 0.02, bars)
    closes = 100.0 * np.cumprod(1 + returns)
    noise = rng.uniform(0.5, 2.0, bars)
    return pd.DataFrame(
        {
            "timestamp": [base + delta * i for i in range(bars)],
            "open": closes - noise * 0.3,
            "high": closes + noise,
            "low": closes - noise,
            "close": closes,
            "volume": rng.uniform(1000, 5000, bars),
            "symbol": symbol,
            "market_type": "crypto",
            "timeframe": timeframe,
        }
    )

def _fetch_ohlcv_ccxt(
    symbol: str,
    timeframe: str,
    days: int,
) -> pd.DataFrame:
    """Paginate CCXT OHLCV since ``now - days``. Raises on failure."""
    from engine.feed.ccxt_feed import CcxtCandleFeed

    since_ms = int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)).timestamp() * 1000)
    feed = CcxtCandleFeed(symbol=symbol, timeframe=timeframe, limit=1000)
    exchange = feed.exchange
    all_rows: list[list[Any]] = []
    cursor = since_ms
    for _ in range(50):
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=1000)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = int(batch[-1][0])
        next_cursor = last_ts + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(batch) < 1000:
            break

    if not all_rows:
        raise RuntimeError("CCXT returned no OHLCV rows")

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df["symbol"] = symbol
    df["timeframe"] = timeframe
    df["market_type"] = "crypto"
    return df.reset_index(drop=True)


def _load_ohlcv_for_atr_backtest(args: argparse.Namespace) -> pd.DataFrame:
    """
    Load OHLCV for the ATR path: parquet → CCXT → seeded synthetic fallback.

    Never raises for data availability; synthetic fallback prints a warning.
    """
    days = int(getattr(args, "days", 90))
    seed = int(getattr(args, "seed", 42))
    symbol = args.symbol
    timeframe = args.timeframe

    # 1) Prefer local parquet covering the window.
    try:
        store = ParquetStore(args.parquet_dir)
        df = store.load(symbol, timeframe)
        if not df.empty:
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
            ts = pd.to_datetime(df["timestamp"], utc=True)
            clipped = df.loc[ts >= cutoff].reset_index(drop=True)
            if len(clipped) >= 50:
                return clipped
            if len(df) >= 50:
                return df.tail(max(50, int(len(df) * min(1.0, days / 365)))).reset_index(
                    drop=True
                )
    except Exception:
        pass

    # 2) Live/historical CCXT fetch.
    try:
        return _fetch_ohlcv_ccxt(symbol, timeframe, days)
    except Exception as exc:
        print(
            f"warning: historical fetch failed ({exc}); "
            f"using seeded synthetic OHLCV (seed={seed})",
            file=sys.stderr,
        )

    # 3) Synthetic fallback for offline / failed fetch.
    return _synthetic_ohlcv_for_days(symbol, timeframe, days, seed)


def cmd_backtest(args: argparse.Namespace) -> int:
    strategy_name = getattr(args, "strategy", None)
    if strategy_name:
        return _cmd_atr_backtest(args)

    df = _load_ohlcv(args.parquet_dir, args.symbol, args.timeframe)
    result = run_pipeline(df, StrategyConfig(), BacktestConfig())
    _print_metrics(result)
    if args.report:
        print()
        print(generate_markdown_report(result))
    if args.json_out:
        export_summary_json(result, args.json_out)
        print(f"wrote summary JSON to {args.json_out}")
    return 0


def _cmd_atr_backtest(args: argparse.Namespace) -> int:
    from engine.backtest.atr_engine import Backtester
    from engine.strategies.donchian_atr import DonchianAtrStrategy
    from engine.strategies.registry import create_strategy

    days = int(args.days)
    if days < 60:
        print(
            f"warning: --days={days} is < 60; sample size may be statistically weak",
            file=sys.stderr,
        )

    df = _load_ohlcv_for_atr_backtest(args)
    use_regime = not bool(args.no_regime_filter)
    try:
        if args.strategy == "ema_rsi":
            strategy = create_strategy("ema_rsi", use_regime_filter=use_regime)
            atr_period = 14
            sl_atr_mult = float(args.sl_atr_mult)
            tp_atr_mult = float(args.tp_atr_mult)
        elif args.strategy == "donchian_atr":
            strategy = create_strategy("donchian_atr")
            assert isinstance(strategy, DonchianAtrStrategy)
            atr_period = strategy.atr_period
            # Prefer strategy RR mapping when CLI left at argparse defaults.
            if float(args.sl_atr_mult) == 1.5 and float(args.tp_atr_mult) == 3.0:
                sl_atr_mult = strategy.atr_mult_sl
                tp_atr_mult = strategy.atr_mult_sl * strategy.rr
            else:
                sl_atr_mult = float(args.sl_atr_mult)
                tp_atr_mult = float(args.tp_atr_mult)
        else:
            raise SystemExit(f"unknown strategy: {args.strategy!r}")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    bt = Backtester(
        strategy,
        initial_balance=float(args.initial_balance),
        fee_pct=float(args.fee_pct),
        slippage_pct=float(args.slippage_pct),
        risk_per_trade_pct=float(args.risk_per_trade),
        atr_period=atr_period,
        sl_atr_mult=sl_atr_mult,
        tp_atr_mult=tp_atr_mult,
        exit_mode=str(getattr(args, "exit_mode", "fixed_rr")),  # type: ignore[arg-type]
        atr_mult_trail=float(getattr(args, "atr_mult_trail", 2.0)),
    )
    result = bt.run(df)
    _print_atr_metrics(result)

    export_csv = getattr(args, "export_csv", None)
    if export_csv:
        path = Path(export_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.trades.to_csv(path, index=False)
        print(f"wrote trades CSV to {path}")
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    strategy_name = getattr(args, "strategy", None)
    if strategy_name in ("ema_rsi", "donchian_atr"):
        return _cmd_wfo_optimize(args)
    if strategy_name:
        raise SystemExit(f"unknown strategy for optimize: {strategy_name!r}")
    if not args.param:
        raise SystemExit("optimize requires at least one --param section.field=v1,v2")
    df = _load_ohlcv(args.parquet_dir, args.symbol, args.timeframe)
    param_grid = _parse_param_args(args.param)
    ranked = grid_search(
        df,
        param_grid,
        BacktestConfig(),
        metric=args.metric,
        n_jobs=args.n_jobs,
    )
    top_n = int(args.top) if args.top is not None else 5
    print(f"ranked {len(ranked)} configs by {args.metric}:")
    for i, (cfg, result) in enumerate(ranked[:top_n], start=1):
        metric_val = result.metrics.get(args.metric, float("nan"))
        print(f"  #{i} {args.metric}={metric_val} n_trades={len(result.trades)} config={cfg}")
    return 0


def _cmd_wfo_optimize(args: argparse.Namespace) -> int:
    """Walk-forward optimize ATR strategy parameters with overfit guardrails."""
    from engine.backtest.exits import warmup_numba_compilers
    from engine.optimize import (
        DONCHIAN_ATR_WFO_GRID,
        compare_architectures,
        export_wfo_candidates,
        format_comparative_report,
        format_wfo_report,
        summarize_exit_modes,
        walk_forward_optimize,
    )

    # JIT-compile all Numba kernels in the main process before any
    # ProcessPoolExecutor spawns (macOS spawn workers re-warm in their
    # initializer; this keeps the parent warm for serial paths too).
    warmup_numba_compilers()

    strategy_name = str(args.strategy)
    days = int(getattr(args, "days", 180))
    if days < 60:
        print(
            f"warning: --days={days} is < 60; sample size may be statistically weak",
            file=sys.stderr,
        )

    df = _load_ohlcv_for_atr_backtest(args)
    use_regime = not bool(getattr(args, "no_regime_filter", False))
    top_n = int(args.top) if args.top is not None else 10
    n_folds = int(getattr(args, "n_folds", 5))
    report_dir = str(
        getattr(args, "export_dir", None)
        or getattr(args, "report_dir", None)
        or "reports"
    )

    grid = None
    if strategy_name == "donchian_atr":
        grid = dict(DONCHIAN_ATR_WFO_GRID)
        exit_mode = getattr(args, "exit_mode", None)
        atr_mult_trail = getattr(args, "atr_mult_trail", None)
        if exit_mode is not None:
            grid["exit_mode"] = [str(exit_mode)]
        if atr_mult_trail is not None:
            grid["atr_mult_trail"] = [float(atr_mult_trail)]

    common_kwargs = {
        "wf_split": float(args.wf_split),
        "n_folds": n_folds,
        "top": top_n,
        "n_jobs": int(args.n_jobs),
        "stage_top": int(getattr(args, "stage_top", 200)),
        "initial_balance": float(getattr(args, "initial_balance", 10_000.0)),
        "fee_pct": float(getattr(args, "fee_pct", 0.00075)),
        "slippage_pct": float(getattr(args, "slippage_pct", 0.0005)),
        "risk_per_trade_pct": float(getattr(args, "risk_per_trade", 1.0)),
    }

    if bool(getattr(args, "compare_architectures", False)):
        if strategy_name != "donchian_atr":
            raise SystemExit("--compare-architectures requires --strategy donchian_atr")
        summary, by_arch = compare_architectures(df, **common_kwargs)
        print(format_comparative_report(summary))
        all_cands = [c for cands in by_arch.values() for c in cands]
        # Prefer robust candidates across architectures for the export pool.
        robust = [c for c in all_cands if c.flag == "ROBUST"]
        export_pool = robust if robust else all_cands
        export_pool.sort(
            key=lambda c: (
                -(c.test.expectancy_r if c.test is not None else float("-inf")),
                -c.stability_frac,
                -c.stability_score,
            )
        )
        candidates = export_pool[:top_n]
        print(
            format_wfo_report(
                candidates,
                symbol=args.symbol,
                timeframe=args.timeframe,
                days=days,
                wf_split=float(args.wf_split),
                n_folds=n_folds,
            )
        )
        exit_summary = summarize_exit_modes(candidates)
        if not exit_summary.empty:
            print("\n=== summarize_exit_modes() ===")
            print(exit_summary.to_string(index=False))
        json_path, csv_path = export_wfo_candidates(
            candidates,
            output_dir=report_dir,
            stem="wfo_top10",
        )
        # Also keep a symbol-scoped copy for audit trails.
        export_wfo_candidates(
            candidates,
            output_dir=report_dir,
            stem=f"wfo_arch_compare_{args.symbol.replace('/', '_')}_{args.timeframe}",
        )
        summary.to_csv(Path(report_dir) / "wfo_comparative_summary.csv", index=False)
        symbol_stem = f"{args.symbol.replace('/', '_')}_{args.timeframe}"
        scoped_summary = Path(report_dir) / f"wfo_comparative_summary_{symbol_stem}.csv"
        summary.to_csv(scoped_summary, index=False)
        print(f"wrote {json_path}")
        print(f"wrote {csv_path}")
        print(f"wrote {scoped_summary}")
        return 0

    candidates = walk_forward_optimize(
        df,
        strategy=strategy_name,
        grid=grid,
        use_regime_filter=use_regime,
        **common_kwargs,
    )
    print(
        format_wfo_report(
            candidates,
            symbol=args.symbol,
            timeframe=args.timeframe,
            days=days,
            wf_split=float(args.wf_split),
            n_folds=n_folds,
        )
    )
    exit_summary = summarize_exit_modes(candidates)
    if not exit_summary.empty:
        print("\n=== summarize_exit_modes() ===")
        print(exit_summary.to_string(index=False))

    json_path, csv_path = export_wfo_candidates(
        candidates,
        output_dir=report_dir,
        stem="wfo_top10",
    )
    export_wfo_candidates(
        candidates,
        output_dir=report_dir,
        stem=f"wfo_top_{args.symbol.replace('/', '_')}_{args.timeframe}",
    )
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    return 0


def cmd_paper(args: argparse.Namespace) -> int:
    # Load and validate strategy config against WFO artifact
    # This ensures timeframe/symbol match the validated WFO parameters
    config_path = getattr(args, "config", None) or "configs/eth_arch_d.yaml"
    try:
        settings, artifact = load_validated_strategy(config_path)
    except StrategyConfigError as exc:
        print(f"STARTUP VALIDATION FAILED — refusing to start the engine")
        print(f"{exc}")
        return 2

    symbol = settings.symbol
    timeframe = settings.timeframe

    history = ParquetStore(args.parquet_dir).load(symbol, timeframe)
    notifier = _resolve_telegram_notifier(args)
    broker = PaperBroker(BacktestConfig(), args.state_file, notifier=notifier)
    risk_manager = None
    if args.risk:
        risk_manager = RiskManager(
            _build_risk_config(args),
            _resolve_risk_state_path(args),
            notifier=notifier,
        )
    risk_label = "on" if risk_manager is not None else "off"
    print(
        f"starting paper trading {symbol} {timeframe} "
        f"(strategy={settings.strategy_id}, architecture={settings.architecture}, "
        f"state={args.state_file}, history_bars={len(history)}"
        f"{', risk=on' if risk_manager is not None else ''})"
    )
    if notifier is not None:
        notifier.notify_message(
            "🚀 Retinopasy Live Paper Trading Started | "
            f"Strategy: {settings.strategy_id} | Symbol: {symbol} | Timeframe: {timeframe} | Risk: {risk_label}"
        )

    try:
        if args.live_feed:
            from engine.feed import CcxtCandleFeed as LiveCcxtCandleFeed

            proxy = (
                args.proxy
                or os.environ.get("HTTPS_PROXY")
                or os.environ.get("HTTP_PROXY")
            )
            live = LiveCcxtCandleFeed(
                exchange_id=args.exchange,
                symbol=symbol,
                timeframe=timeframe,
                proxy=proxy,
                fallback_exchange_id=args.fallback_exchange,
            )
            feed = _LivePollNextBarFeed(
                live,
                symbol=symbol,
                timeframe=timeframe,
                poll_interval_sec=args.poll_interval,
            )
            try:
                run_paper_trading(
                    symbol,
                    timeframe,
                    StrategyConfig(),
                    BacktestConfig(),
                    feed=feed,
                    broker=broker,
                    history=history if not history.empty else None,
                    max_bars=args.max_bars,
                    poll_interval_sec=args.poll_interval,
                    status_report_every_n_bars=args.status_every_bars,
                    risk_manager=risk_manager,
                )
            except KeyboardInterrupt:
                print("paper trading interrupted (KeyboardInterrupt)")
        else:
            feed = CcxtCandleFeed(
                symbol,
                timeframe,
                exchange_id=args.exchange,
                poll_interval_sec=args.poll_interval,
            )
            try:
                run_paper_trading(
                    symbol,
                    timeframe,
                    StrategyConfig(),
                    BacktestConfig(),
                    feed=feed,
                    broker=broker,
                    history=history if not history.empty else None,
                    max_bars=args.max_bars,
                    poll_interval_sec=args.poll_interval,
                    status_report_every_n_bars=args.status_every_bars,
                    risk_manager=risk_manager,
                )
            except KeyboardInterrupt:
                print("paper trading interrupted (KeyboardInterrupt)")
    finally:
        if notifier is not None:
            notifier.notify_message("🛑 Retinopasy Paper Trading Stopped safely.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    path = Path(args.state_file)
    if not path.exists():
        print(f"no paper state at {path}")
        return 1
    raw = json.loads(path.read_text(encoding="utf-8"))
    print(f"state_file: {path}")
    print(f"cash: {raw.get('cash')}")
    print(f"symbol: {raw.get('symbol')}")
    print(f"timeframe: {raw.get('timeframe')}")
    print(f"n_trades: {len(raw.get('trades', []))}")
    print(f"position: {json.dumps(raw.get('position'), sort_keys=True)}")
    print(f"pending: {json.dumps(raw.get('pending'), sort_keys=True)}")
    print(f"updated_at: {raw.get('updated_at')}")

    risk_path = _resolve_risk_state_path(args)
    if risk_path.exists():
        risk_raw = json.loads(risk_path.read_text(encoding="utf-8"))
        print(f"risk_state_file: {risk_path}")
        print(f"risk_status: {risk_raw.get('status')}")
        print(f"risk_halt_reason: {risk_raw.get('halt_reason')}")
        print(f"risk_consecutive_losses: {risk_raw.get('consecutive_losses')}")
        print(f"risk_cooldown_until: {risk_raw.get('cooldown_until')}")
        print(f"risk_daily_peak_equity: {risk_raw.get('daily_peak_equity')}")

    notifier = _resolve_telegram_notifier(args)
    if notifier is not None:
        broker = PaperBroker(
            BacktestConfig(),
            path,
            load_existing=True,
            notifier=notifier,
        )
        broker.send_status_report()
        print("status report sent to Telegram")
    return 0


def cmd_kill(args: argparse.Namespace) -> int:
    """Cancel pending orders, flatten via FLAT queue, and lock HALTED."""
    reason = args.reason or "kill_switch"
    path = Path(args.state_file)
    notifier = _resolve_telegram_notifier(args)
    broker = PaperBroker(
        BacktestConfig(),
        path,
        load_existing=path.exists(),
        notifier=notifier,
    )
    # Cancel pending immediately.
    broker.queue_signal(None)

    # Queue a FLAT so the next bar open flattens any open leg.
    if broker.position is not None:
        from engine.signals.types import Direction, Signal

        flat = Signal(
            timestamp=pd.Timestamp.now(tz="UTC"),
            symbol=broker.symbol or args.symbol,
            timeframe=broker.timeframe or args.timeframe,
            direction=Direction.FLAT,
            strength=0.0,
            reason=f"risk:{reason}",
            indicator_snapshot={},
        )
        broker.queue_signal(flat)

    risk = RiskManager(
        RiskConfig(),
        _resolve_risk_state_path(args),
        notifier=notifier,
    )
    risk.trigger_kill_switch(reason)
    print(f"kill-switch triggered: status={risk.state.status.value} reason={reason}")
    return 0


def cmd_risk_reset(args: argparse.Namespace) -> int:
    """Clear HALTED / COOLDOWN and re-arm the risk manager."""
    reason = args.reason or "manual_reset"
    notifier = _resolve_telegram_notifier(args)
    risk = RiskManager(
        RiskConfig(),
        _resolve_risk_state_path(args),
        notifier=notifier,
    )
    risk.reset(reason)
    print(f"risk reset: status={risk.state.status.value}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="retinopasy",
        description="Retinopasy trading engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--symbol", default="BTC/USDT")
        p.add_argument("--timeframe", default="4h")
        p.add_argument("--parquet-dir", default="data/parquet")

    p_bt = sub.add_parser("backtest", help="Run strategy backtest on stored OHLCV")
    add_common(p_bt)
    p_bt.add_argument("--report", action="store_true", help="Print markdown report")
    p_bt.add_argument("--json-out", default=None, help="Write summary JSON path")
    p_bt.add_argument(
        "--strategy",
        choices=["ema_rsi", "donchian_atr"],
        default=None,
        help="Opt-in ATR-risk strategy path (default: legacy regime pipeline)",
    )
    p_bt.add_argument("--days", type=int, default=90, help="Lookback days for ATR path")
    p_bt.add_argument("--initial-balance", type=float, default=10000.0)
    p_bt.add_argument("--risk-per-trade", type=float, default=1.0)
    p_bt.add_argument("--sl-atr-mult", type=float, default=1.5)
    p_bt.add_argument("--tp-atr-mult", type=float, default=3.0)
    p_bt.add_argument(
        "--exit-mode",
        choices=["fixed_rr", "chandelier", "partial_tp"],
        default="fixed_rr",
        help="ATR exit mode (fixed_rr | chandelier | partial_tp)",
    )
    p_bt.add_argument(
        "--atr-mult-trail",
        type=float,
        default=2.0,
        help="ATR multiple for chandelier / partial_tp trailing stop",
    )
    p_bt.add_argument("--fee-pct", type=float, default=0.00075)
    p_bt.add_argument("--slippage-pct", type=float, default=0.0005)
    p_bt.add_argument(
        "--no-regime-filter",
        action="store_true",
        help="Disable ADX regime gating on ema_rsi",
    )
    p_bt.add_argument("--export-csv", default=None, help="Write ATR trades CSV path")
    p_bt.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for synthetic OHLCV fallback on ATR path",
    )
    p_bt.set_defaults(func=cmd_backtest)

    p_opt = sub.add_parser(
        "optimize",
        help="Grid-search StrategyConfig, or walk-forward optimize ATR strategies",
    )
    add_common(p_opt)
    p_opt.add_argument(
        "--param",
        action="append",
        default=[],
        help="Dotted grid param, e.g. ma_cross.fast_period=5,10 (legacy path)",
    )
    p_opt.add_argument("--metric", default="sharpe_ratio")
    p_opt.add_argument("--n-jobs", type=int, default=1)
    p_opt.add_argument(
        "--top",
        type=int,
        default=None,
        help="Print top N ranked configs (default: 5 legacy, 10 for ATR WFO)",
    )
    p_opt.add_argument(
        "--strategy",
        choices=["ema_rsi", "donchian_atr"],
        default=None,
        help="Walk-forward optimize ATR strategy; omit for legacy grid search",
    )
    p_opt.add_argument(
        "--days",
        type=int,
        default=180,
        help="Lookback days for ATR walk-forward path",
    )
    p_opt.add_argument(
        "--wf-split",
        type=float,
        default=0.6,
        help="Initial train fraction before first OOS fold (default 0.6)",
    )
    p_opt.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of anchored OOS folds for rolling WFO (default 5)",
    )
    p_opt.add_argument(
        "--stage-top",
        type=int,
        default=200,
        help="After fold-0 full grid, re-score this many params on later folds (default 200)",
    )
    p_opt.add_argument(
        "--report-dir",
        default="reports",
        help="Directory for WFO JSON/CSV exports (default: reports)",
    )
    p_opt.add_argument(
        "--export-dir",
        default=None,
        help="Alias for --report-dir (writes wfo_top10.json/csv)",
    )
    p_opt.add_argument(
        "--compare-architectures",
        action="store_true",
        help="Compare baseline vs regime+exit Donchian architectures (donchian_atr only)",
    )
    p_opt.add_argument("--initial-balance", type=float, default=10000.0)
    p_opt.add_argument("--risk-per-trade", type=float, default=1.0)
    p_opt.add_argument("--fee-pct", type=float, default=0.00075)
    p_opt.add_argument("--slippage-pct", type=float, default=0.0005)
    p_opt.add_argument(
        "--exit-mode",
        choices=["fixed_rr", "chandelier", "partial_tp"],
        default=None,
        help="Optional override: restrict Donchian WFO to a single exit_mode",
    )
    p_opt.add_argument(
        "--atr-mult-trail",
        type=float,
        default=None,
        help="Optional override: restrict Donchian WFO to a single atr_mult_trail",
    )
    p_opt.add_argument(
        "--no-regime-filter",
        action="store_true",
        help="Disable ADX regime gating on ATR WFO",
    )
    p_opt.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for synthetic OHLCV fallback on ema_rsi WFO path",
    )
    p_opt.set_defaults(func=cmd_optimize)

    p_paper = sub.add_parser("paper", help="Run paper trading loop")
    p_paper.add_argument(
        "--config",
        default="configs/eth_arch_d.yaml",
        help="Strategy config YAML (validated against its WFO artifact)",
    )
    p_paper.add_argument("--parquet-dir", default="data/parquet")
    # Note: --symbol and --timeframe from add_common are now ignored;
    # they are sourced from the validated strategy config.
    p_paper.add_argument("--state-file", default="data/paper_state.json")
    p_paper.add_argument(
        "--live-feed",
        action="store_true",
        help="Poll live closed bars via engine.feed.CcxtCandleFeed",
    )
    p_paper.add_argument(
        "--proxy",
        default=None,
        help="HTTP(S) proxy URL for live CCXT feed (falls back to HTTPS_PROXY/HTTP_PROXY)",
    )
    p_paper.add_argument("--exchange", default="binance")
    p_paper.add_argument(
        "--fallback-exchange",
        default=None,
        help="Secondary CCXT exchange if the primary fails repeatedly (live feed)",
    )
    p_paper.add_argument("--poll-interval", type=float, default=5.0)
    p_paper.add_argument(
        "--max-bars",
        type=int,
        default=None,
        help="Stop after N new closed bars (default: run forever)",
    )
    p_paper.add_argument(
        "--status-every-bars",
        type=int,
        default=None,
        help="Send a status report every N processed bars (requires Telegram)",
    )
    _add_telegram_flags(p_paper)
    _add_risk_flags(p_paper)
    p_paper.set_defaults(func=cmd_paper)

    p_status = sub.add_parser("status", help="Show paper broker state")
    p_status.add_argument("--state-file", default="data/paper_state.json")
    p_status.add_argument(
        "--risk-state-file",
        default=None,
        help="Risk state JSON path (default: beside --state-file)",
    )
    _add_telegram_flags(p_status)
    p_status.set_defaults(func=cmd_status)

    p_kill = sub.add_parser("kill", help="Trigger kill-switch: flatten and halt")
    p_kill.add_argument("--state-file", default="data/paper_state.json")
    p_kill.add_argument("--risk-state-file", default=None)
    p_kill.add_argument("--symbol", default="BTC/USDT")
    p_kill.add_argument("--timeframe", default="4h")
    p_kill.add_argument("--reason", default="kill_switch")
    _add_telegram_flags(p_kill)
    p_kill.set_defaults(func=cmd_kill)

    p_reset = sub.add_parser("risk-reset", help="Clear HALTED/COOLDOWN and re-arm risk")
    p_reset.add_argument("--state-file", default="data/paper_state.json")
    p_reset.add_argument("--risk-state-file", default=None)
    p_reset.add_argument("--reason", default="manual_reset")
    _add_telegram_flags(p_reset)
    p_reset.set_defaults(func=cmd_risk_reset)

    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
