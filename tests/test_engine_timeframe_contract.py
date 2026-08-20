"""Engine-level regression tests for the WFO timeframe contract."""

from __future__ import annotations

from decimal import Decimal

import pytest

from engine.orchestration import Engine, PortfolioRiskConfig, PortfolioRiskManager
from engine.strategy_config import (
    TimeframeMismatchError,
    WfoArtifact,
    strategy_settings_from_mapping,
)


class _MarketData:
    async def fetch_ticker(self, symbol: str) -> dict[str, float | str]:
        return {"symbol": symbol, "last": 2_000.0}

    async def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> list[list[float]]:
        return []


def _settings(timeframe: str):
    return strategy_settings_from_mapping(
        {
            "strategy_id": "Architecture-C-ETH",
            "architecture": "regime_chandelier",
            "symbol": "ETH/USDT",
            "timeframe": timeframe,
            "wfo_artifact": "artifacts/wfo/eth_arch_c.json",
            "indicators": {
                "donchian_period": 30,
                "atr_period": 10,
                "adx_period": 14,
                "ema_period": 200,
                "vol_lookback": 100,
            },
            "entry": {
                "adx_threshold": 25.0,
                "vol_percentile_min": 0.3,
                "side": "long_only",
            },
            "exits": {
                "exit_mode": "chandelier",
                "atr_mult_sl": 1.5,
                "rr": 1.5,
                "atr_mult_trail": 3.0,
            },
            "risk": {"risk_pct": 0.01, "allocation_pct": 1.0},
        },
        source_path="<test>",
    )


def test_engine_refuses_timeframe_divergence_before_runtime_construction() -> None:
    """A 15m engine cannot be built from a strategy validated on 4h."""
    settings = _settings("15m")
    artifact = WfoArtifact(
        strategy_id=settings.strategy_id,
        architecture=settings.architecture,
        symbol=settings.symbol,
        timeframe="4h",
        params={},
        source_path="<wfo-artifact>",
    )
    risk = PortfolioRiskManager(
        config=PortfolioRiskConfig(max_total_exposure_pct=1.0),
        initial_equity=10_000.0,
    )

    with pytest.raises(TimeframeMismatchError, match="TIMEFRAME MISMATCH"):
        Engine(
            settings,
            artifact=artifact,
            market_data=_MarketData(),
            risk_manager=risk,
            allocated_equity=Decimal("10000"),
        )
