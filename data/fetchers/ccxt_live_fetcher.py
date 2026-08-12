"""
CCXT live/paper trading fetcher (skeleton for Phase 2).

ccxt exchange.fetch_ohlcv() returns klines with open-time as the timestamp
(first element of each row). When implementing, convert:

    close_time = open_time + timeframe_duration - 1ms

before calling normalize_ohlcv() so live and historical data share the same
close-time UTC semantics (schema.TIMESTAMP_SEMANTICS = "close").
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from data.fetchers.base_fetcher import BaseFetcher


class CcxtLiveFetcher(BaseFetcher):
    """Fetch live/recent OHLCV via ccxt (Phase 2 implementation)."""

    def __init__(self, exchange_id: str = "binance"):
        self.exchange_id = exchange_id

    def fetch(
        self,
        symbol: str,
        timeframe: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        raise NotImplementedError(
            f"Phase 2: live/paper trading via ccxt ({self.exchange_id}). "
            f"Map ccxt open-time klines to close-time UTC before storage."
        )
