"""Export and format backtest results."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from engine.backtest.types import BacktestResult, Trade


def _json_safe(value: float) -> float | None | str:
    if math.isnan(value):
        return None
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _trade_to_dict(trade: Trade) -> dict[str, Any]:
    return {
        "entry_time": pd.Timestamp(trade.entry_time).isoformat(),
        "exit_time": pd.Timestamp(trade.exit_time).isoformat(),
        "symbol": trade.symbol,
        "direction": trade.direction.value,
        "entry_price": trade.entry_price,
        "exit_price": trade.exit_price,
        "size": trade.size,
        "pnl": trade.pnl,
        "net_pnl": trade.net_pnl,
        "fee": trade.fee,
        "reason": trade.reason,
    }


def _equity_bounds(equity: pd.Series) -> tuple[float | None, float | None]:
    if len(equity) == 0:
        return None, None
    return float(equity.iloc[0]), float(equity.iloc[-1])


def export_summary_json(result: BacktestResult, filepath: str) -> None:
    """Write structured metrics and trade summary to JSON."""
    equity_start, equity_end = _equity_bounds(result.equity_curve)
    payload = {
        "metrics": {k: _json_safe(float(v)) for k, v in result.metrics.items()},
        "n_trades": len(result.trades),
        "equity_start": equity_start,
        "equity_end": equity_end,
        "trades": [_trade_to_dict(t) for t in result.trades],
    }
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _drawdown_episodes(
    equity: pd.Series, *, limit: int = 3
) -> list[dict[str, Any]]:
    """Largest peak-to-trough drawdown episodes from the equity curve."""
    if len(equity) == 0:
        return []

    eq = equity.astype(float)
    peak = eq.cummax()
    dd = (eq / peak) - 1.0

    episodes: list[dict[str, Any]] = []
    in_drawdown = False
    peak_idx: int | None = None
    trough_idx: int | None = None
    trough_depth = 0.0

    for i in range(len(eq)):
        depth = float(dd.iloc[i])
        if depth < 0.0:
            if not in_drawdown:
                in_drawdown = True
                # Peak is the last bar where equity equaled the running max.
                peak_idx = i - 1 if i > 0 else 0
                trough_idx = i
                trough_depth = depth
            elif depth < trough_depth:
                trough_idx = i
                trough_depth = depth
        elif in_drawdown:
            assert peak_idx is not None and trough_idx is not None
            episodes.append(
                {
                    "peak_time": str(eq.index[peak_idx]),
                    "trough_time": str(eq.index[trough_idx]),
                    "depth": trough_depth,
                }
            )
            in_drawdown = False
            peak_idx = None
            trough_idx = None
            trough_depth = 0.0

    if in_drawdown and peak_idx is not None and trough_idx is not None:
        episodes.append(
            {
                "peak_time": str(eq.index[peak_idx]),
                "trough_time": str(eq.index[trough_idx]),
                "depth": trough_depth,
            }
        )

    episodes.sort(key=lambda e: e["depth"])  # most negative first
    return episodes[:limit]


def generate_markdown_report(result: BacktestResult) -> str:
    """Format a performance report with metrics, trades, and drawdowns."""
    lines: list[str] = ["# Backtest Performance Report", ""]

    lines.append("## Metrics")
    lines.append("")
    for key in sorted(result.metrics):
        value = result.metrics[key]
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            display = str(value)
        else:
            display = f"{value:.6g}" if isinstance(value, float) else str(value)
        lines.append(f"- **{key}**: {display}")
    lines.append("")

    ranked = sorted(result.trades, key=lambda t: t.net_pnl, reverse=True)
    top = ranked[:5]
    worst = list(reversed(ranked[-5:])) if ranked else []

    lines.append("## Top Trades")
    lines.append("")
    if not top:
        lines.append("_No trades._")
    else:
        for i, trade in enumerate(top, start=1):
            lines.append(
                f"{i}. {trade.direction.value} {trade.symbol} "
                f"net_pnl={trade.net_pnl:.4f} "
                f"({trade.entry_time} → {trade.exit_time}, {trade.reason})"
            )
    lines.append("")

    lines.append("## Worst Trades")
    lines.append("")
    if not worst:
        lines.append("_No trades._")
    else:
        for i, trade in enumerate(worst, start=1):
            lines.append(
                f"{i}. {trade.direction.value} {trade.symbol} "
                f"net_pnl={trade.net_pnl:.4f} "
                f"({trade.entry_time} → {trade.exit_time}, {trade.reason})"
            )
    lines.append("")

    lines.append("## Drawdowns")
    lines.append("")
    max_dd = result.metrics.get("max_drawdown", 0.0)
    lines.append(f"- **max_drawdown**: {max_dd:.6g}")
    episodes = _drawdown_episodes(result.equity_curve, limit=3)
    if not episodes:
        lines.append("- No drawdown episodes.")
    else:
        for i, ep in enumerate(episodes, start=1):
            lines.append(
                f"{i}. peak={ep['peak_time']} trough={ep['trough_time']} "
                f"depth={ep['depth']:.6g}"
            )
    lines.append("")

    return "\n".join(lines)
