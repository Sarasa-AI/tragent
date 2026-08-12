"""Symbol configuration loader."""

from pathlib import Path
from typing import Any

import yaml

_CONFIG_PATH = Path(__file__).parent / "symbols.yaml"


def load_symbols() -> list[dict[str, Any]]:
    """Load symbol definitions from symbols.yaml."""
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["symbols"]


def get_symbol_config(symbol: str) -> dict[str, Any]:
    """Return config for a single symbol by canonical name (e.g. BTC/USDT)."""
    for entry in load_symbols():
        if entry["symbol"] == symbol:
            return entry
    raise KeyError(f"Symbol not found in config: {symbol}")
