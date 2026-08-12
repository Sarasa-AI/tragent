#!/usr/bin/env python3
"""Download, store, and quality-check the anchor dataset (BTC/USDT 4h)."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

from data.config import get_symbol_config
from data.fetchers.binance_vision_fetcher import BinanceVisionFetcher
from data.quality_checks import run_all_checks
from data.storage.parquet_store import ParquetStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run anchor data pipeline")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--start", default="2019-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument(
        "--end",
        default=date.today().isoformat(),
        help="End date YYYY-MM-DD",
    )
    parser.add_argument(
        "--parquet-dir",
        default="data/parquet",
        help="Parquet storage directory",
    )
    args = parser.parse_args()

    start_date = date.fromisoformat(args.start)
    end_date = date.fromisoformat(args.end)

    config = get_symbol_config(args.symbol)
    logger.info(
        "Fetching %s %s from %s to %s (source=%s)",
        args.symbol,
        args.timeframe,
        start_date,
        end_date,
        config["source"],
    )

    fetcher = BinanceVisionFetcher()
    df = fetcher.fetch(args.symbol, args.timeframe, start_date, end_date)

    if df.empty:
        logger.error("No data fetched")
        return 1

    logger.info(
        "Fetched %d candles: %s -> %s",
        len(df),
        df["timestamp"].min(),
        df["timestamp"].max(),
    )

    store = ParquetStore(args.parquet_dir)
    path = store.save(df, args.symbol, args.timeframe)
    logger.info("Saved to %s", path)

    report = run_all_checks(df, args.timeframe)
    print(report.summary())

    if report.has_price_sanity_failures:
        logger.error("Price sanity checks failed — see report above")
        return 1

    if report.gaps or report.duplicates or report.volume_anomalies:
        logger.warning(
            "Non-critical quality issues found (gaps/duplicates/anomalies) — "
            "review report above"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
