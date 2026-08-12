"""Persistent risk state with atomic JSON save/load."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd


class RiskStatus(str, Enum):
    ACTIVE = "ACTIVE"
    COOLDOWN = "COOLDOWN"
    HALTED = "HALTED"


def _ts_to_iso(ts: pd.Timestamp | None) -> str | None:
    if ts is None:
        return None
    return pd.Timestamp(ts).isoformat()


def _ts_from_iso(value: str | None) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


@dataclass
class RiskState:
    """Mutable risk runtime state, persisted beside paper_state.json."""

    status: RiskStatus = RiskStatus.ACTIVE
    halt_reason: str | None = None
    daily_peak_equity: float | None = None
    daily_anchor_utc: str | None = None  # YYYY-MM-DD
    consecutive_losses: int = 0
    cooldown_until: pd.Timestamp | None = None
    recent_order_timestamps: list[float] = field(default_factory=list)
    initial_equity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "halt_reason": self.halt_reason,
            "daily_peak_equity": self.daily_peak_equity,
            "daily_anchor_utc": self.daily_anchor_utc,
            "consecutive_losses": self.consecutive_losses,
            "cooldown_until": _ts_to_iso(self.cooldown_until),
            "recent_order_timestamps": list(self.recent_order_timestamps),
            "initial_equity": self.initial_equity,
            "updated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RiskState:
        status_raw = data.get("status", RiskStatus.ACTIVE.value)
        try:
            status = RiskStatus(str(status_raw))
        except ValueError:
            status = RiskStatus.ACTIVE
        return cls(
            status=status,
            halt_reason=data.get("halt_reason"),
            daily_peak_equity=(
                float(data["daily_peak_equity"])
                if data.get("daily_peak_equity") is not None
                else None
            ),
            daily_anchor_utc=data.get("daily_anchor_utc"),
            consecutive_losses=int(data.get("consecutive_losses") or 0),
            cooldown_until=_ts_from_iso(data.get("cooldown_until")),
            recent_order_timestamps=[
                float(t) for t in data.get("recent_order_timestamps", [])
            ],
            initial_equity=(
                float(data["initial_equity"])
                if data.get("initial_equity") is not None
                else None
            ),
        )


class RiskStateStore:
    """Atomic JSON persistence for :class:`RiskState`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> RiskState:
        if not self.path.exists():
            return RiskState()
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return RiskState.from_dict(raw)

    def save(self, state: RiskState) -> None:
        payload = state.to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def reload(self) -> RiskState:
        """Re-read from disk so external kill/reset is visible mid-loop."""
        return self.load()
