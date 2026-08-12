"""State reconciliation hooks for broker vs external balance/position checks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from engine.risk.config import RiskConfig


@dataclass(frozen=True)
class Discrepancy:
    field: str
    internal: Any
    external: Any
    message: str


class StateReconciler(ABC):
    """Abstract validation of internal state against an external snapshot."""

    @abstractmethod
    def fetch_external_snapshot(self) -> dict[str, Any]:
        """Return cash / position / open-leg fields from the external source."""

    def reconcile(
        self,
        broker_status: dict[str, Any],
        *,
        config: RiskConfig | None = None,
        external: dict[str, Any] | None = None,
    ) -> list[Discrepancy]:
        snap = external if external is not None else self.fetch_external_snapshot()
        cfg = config or RiskConfig()
        issues: list[Discrepancy] = []

        internal_cash = float(broker_status.get("cash") or 0.0)
        external_cash = float(snap.get("cash") or 0.0)
        if abs(internal_cash - external_cash) > cfg.reconcile_cash_tolerance:
            issues.append(
                Discrepancy(
                    field="cash",
                    internal=internal_cash,
                    external=external_cash,
                    message=(
                        f"cash mismatch: internal={internal_cash} "
                        f"external={external_cash}"
                    ),
                )
            )

        internal_pos = broker_status.get("position")
        external_pos = snap.get("position")

        if (internal_pos is None) != (external_pos is None):
            issues.append(
                Discrepancy(
                    field="position",
                    internal=internal_pos,
                    external=external_pos,
                    message="position presence mismatch",
                )
            )
        elif internal_pos is not None and external_pos is not None:
            for key in ("direction", "symbol"):
                if str(internal_pos.get(key)) != str(external_pos.get(key)):
                    issues.append(
                        Discrepancy(
                            field=f"position.{key}",
                            internal=internal_pos.get(key),
                            external=external_pos.get(key),
                            message=f"position.{key} mismatch",
                        )
                    )
            i_size = float(internal_pos.get("size") or 0.0)
            e_size = float(external_pos.get("size") or 0.0)
            if abs(i_size - e_size) > cfg.reconcile_size_tolerance:
                issues.append(
                    Discrepancy(
                        field="position.size",
                        internal=i_size,
                        external=e_size,
                        message=(
                            f"position.size mismatch: "
                            f"internal={i_size} external={e_size}"
                        ),
                    )
                )
            i_entry = float(internal_pos.get("entry_price") or 0.0)
            e_entry = float(external_pos.get("entry_price") or 0.0)
            if abs(i_entry - e_entry) > cfg.reconcile_cash_tolerance:
                issues.append(
                    Discrepancy(
                        field="position.entry_price",
                        internal=i_entry,
                        external=e_entry,
                        message=(
                            f"position.entry_price mismatch: "
                            f"internal={i_entry} external={e_entry}"
                        ),
                    )
                )

        return issues


class PaperReconciler(StateReconciler):
    """Compare broker status against an injected external snapshot dict.

    Future live-broker adapters implement :class:`StateReconciler` the same way,
    fetching balances/legs from the exchange API.
    """

    def __init__(self, snapshot: dict[str, Any] | None = None) -> None:
        self._snapshot: dict[str, Any] = dict(snapshot or {})

    def set_snapshot(self, snapshot: dict[str, Any]) -> None:
        self._snapshot = dict(snapshot)

    def fetch_external_snapshot(self) -> dict[str, Any]:
        return dict(self._snapshot)
