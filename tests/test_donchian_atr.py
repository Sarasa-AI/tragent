"""Tests for DonchianAtrStrategy breakout signals and registry wiring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.strategies import DonchianAtrStrategy, Signal, create_strategy
from tests.conftest import make_ohlcv


def _ohlcv(
    highs: list[float],
    lows: list[float],
    closes: list[float],
) -> pd.DataFrame:
    n = len(closes)
    assert len(highs) == n and len(lows) == n
    base = pd.Timestamp("2024-01-01", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
            "open": closes,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, 1000.0),
        }
    )


class TestDonchianAtrSignals:
    def test_buy_on_close_above_prior_high(self) -> None:
        # period=2: prior upper on last bar = max(high[-3], high[-2]) after shift
        # bars: h=[10, 11, 12], prior upper at i=2 is max(10,11)=11; close 12 > 11
        df = _ohlcv(
            highs=[10.0, 11.0, 12.0],
            lows=[9.0, 10.0, 11.0],
            closes=[9.5, 10.5, 12.0],
        )
        strat = DonchianAtrStrategy(donchian_period=2, use_regime_filter=False)
        assert strat.generate_signal(df) is Signal.BUY

    def test_sell_on_close_below_prior_low(self) -> None:
        # prior lower at last bar = min(10, 9)=9; close 8 < 9
        df = _ohlcv(
            highs=[12.0, 11.0, 10.0],
            lows=[10.0, 9.0, 8.0],
            closes=[11.0, 10.0, 8.0],
        )
        strat = DonchianAtrStrategy(donchian_period=2, use_regime_filter=False)
        assert strat.generate_signal(df) is Signal.SELL

    def test_hold_inside_channel(self) -> None:
        # prior upper=max(10,11)=11, prior lower=min(9,10)=9; close 10.5 inside
        df = _ohlcv(
            highs=[10.0, 11.0, 11.0],
            lows=[9.0, 10.0, 10.0],
            closes=[9.5, 10.5, 10.5],
        )
        strat = DonchianAtrStrategy(donchian_period=2, use_regime_filter=False)
        assert strat.generate_signal(df) is Signal.HOLD

    def test_hold_on_insufficient_warmup(self) -> None:
        df = _ohlcv(
            highs=[10.0, 11.0],
            lows=[9.0, 10.0],
            closes=[9.5, 10.5],
        )
        strat = DonchianAtrStrategy(donchian_period=2, use_regime_filter=False)
        assert len(df) < strat.warmup_bars()
        assert strat.generate_signal(df) is Signal.HOLD

    def test_regime_filter_suppresses_buy_on_flat_data(self) -> None:
        df = make_ohlcv(n=250, constant=True)
        # Force a Donchian breakout on the last bar with a short period.
        df.loc[df.index[-1], "close"] = float(df["high"].max()) + 1.0
        strat = DonchianAtrStrategy(
            donchian_period=5,
            use_regime_filter=True,
            adx_period=14,
            ema_period=50,
            vol_lookback=30,
        )
        strat.prepare(df)
        assert strat.generate_signal(df) is Signal.HOLD


class TestDonchianAtrConfig:
    def test_warmup_bars_without_regime_filter(self) -> None:
        strat = DonchianAtrStrategy(donchian_period=20, use_regime_filter=False)
        assert strat.warmup_bars() == 21

    def test_warmup_bars_with_regime_filter(self) -> None:
        strat = DonchianAtrStrategy(donchian_period=20, use_regime_filter=True)
        assert strat.warmup_bars() == 200

    def test_long_only_disables_short(self) -> None:
        strat = DonchianAtrStrategy(side="long_only")
        assert strat.allow_short is False

    def test_long_short_enables_short(self) -> None:
        strat = DonchianAtrStrategy(side="long_short")
        assert strat.allow_short is True

    def test_invalid_side_raises(self) -> None:
        with pytest.raises(ValueError, match="side"):
            DonchianAtrStrategy(side="both")

    def test_invalid_period_raises(self) -> None:
        with pytest.raises(ValueError, match="donchian_period"):
            DonchianAtrStrategy(donchian_period=0)

    def test_registry_create(self) -> None:
        strat = create_strategy("donchian_atr", donchian_period=10)
        assert isinstance(strat, DonchianAtrStrategy)
        assert strat.donchian_period == 10
