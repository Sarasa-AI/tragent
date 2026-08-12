"""
Dukascopy historical data fetcher (skeleton for Phase 1).

Uses dukascopy-python when fully implemented. Dukascopy returns candle
open-time by default; when implementing, map to close-time UTC to match
schema.TIMESTAMP_SEMANTICS before calling normalize_ohlcv().
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from data.config import get_symbol_config
from data.fetchers.base_fetcher import BaseFetcher

logger = logging.getLogger(__name__)

# Instrument name mapping from symbols.yaml -> dukascopy_python.instruments attribute
DUKASCOPY_INSTRUMENT_MAP = {
    "INSTRUMENT_FX_MAJORS_EUR_USD": "INSTRUMENT_FX_MAJORS_EUR_USD",
    "INSTRUMENT_FX_MAJORS_GBP_USD": "INSTRUMENT_FX_MAJORS_GBP_USD",
    "INSTRUMENT_METAL_XAU_USD": "INSTRUMENT_METAL_XAU_USD",
}


class DukascopyFetcher(BaseFetcher):
    """Fetch forex/commodity OHLCV from Dukascopy (Phase 2 implementation)."""

    def fetch(
        self,
        symbol: str,
        timeframe: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        config = get_symbol_config(symbol)
        if config["source"] != "dukascopy":
            raise ValueError(f"Symbol {symbol} is not configured for dukascopy")

        instrument_key = config.get("dukascopy_instrument")
        if not instrument_key:
            raise ValueError(f"No dukascopy_instrument configured for {symbol}")

        logger.info(
            "DukascopyFetcher.fetch called for %s %s (%s to %s) — "
            "not implemented in Phase 1. Instrument: %s",
            symbol,
            timeframe,
            start_date,
            end_date,
            instrument_key,
        )

        raise NotImplementedError(
            f"DukascopyFetcher is a skeleton for Phase 1. "
            f"Full implementation for {symbol} ({instrument_key}) "
            f"will be added in a later phase. "
            f"When implementing: use dukascopy_python.fetch(), then convert "
            f"open-time candles to close-time UTC per schema.TIMESTAMP_SEMANTICS."
        )
