"""Portfolio-level aggregate exposure enforcement, including under contention.

The property under test: no sequence or interleaving of ``reserve()`` calls from
any number of strategies can leave the sum of committed exposure above the global
limit. The concurrency tests exist because a check-then-commit split — the
natural way to write this wrongly — passes every single-threaded test and fails
in production the first time two strategies signal on the same bar.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from engine.orchestration.risk_manager import (
    PortfolioRiskConfig,
    PortfolioRiskError,
    PortfolioRiskManager,
    RiskRejectionCode,
    StrategyAllocation,
)


def manager(
    *,
    equity: float = 10_000.0,
    max_total: float = 1.0,
    max_util: float = 1.0,
    allocations: dict[str, float] | None = None,
    enforce_allocation_cap: bool = True,
) -> PortfolioRiskManager:
    risk = PortfolioRiskManager(
        config=PortfolioRiskConfig(
            max_total_exposure_pct=max_total,
            max_strategy_utilization=max_util,
            enforce_allocation_cap=enforce_allocation_cap,
        ),
        initial_equity=equity,
    )
    for sid, pct in (allocations or {"D": 0.6, "C": 0.4}).items():
        risk.register(StrategyAllocation(strategy_id=sid, allocation_pct=pct))
    return risk


# ---------------------------------------------------------------------------
# Single strategy
# ---------------------------------------------------------------------------


def test_single_strategy_within_limit_is_allowed() -> None:
    risk = manager(max_total=0.5)
    decision = risk.reserve("D", 2_000.0)
    assert decision.allowed
    assert risk.exposure_of("D") == pytest.approx(2_000.0)
    assert risk.total_exposure() == pytest.approx(2_000.0)


def test_single_strategy_over_global_limit_is_denied() -> None:
    risk = manager(max_total=0.5)  # limit = 5_000
    decision = risk.reserve("D", 6_000.0)
    assert not decision.allowed
    assert decision.code is RiskRejectionCode.GLOBAL_EXPOSURE_EXCEEDED
    assert risk.total_exposure() == 0.0, "a denied request must commit nothing"


def test_exposure_accumulates_across_calls() -> None:
    risk = manager(max_total=1.0)
    assert risk.reserve("D", 2_000.0).allowed
    assert risk.reserve("D", 3_000.0).allowed
    assert risk.exposure_of("D") == pytest.approx(5_000.0)


def test_exactly_at_the_limit_is_allowed() -> None:
    risk = manager(max_total=0.5, allocations={"D": 1.0})
    assert risk.reserve("D", 5_000.0).allowed
    assert risk.total_exposure() == pytest.approx(5_000.0)


def test_one_cent_over_the_limit_is_denied() -> None:
    risk = manager(max_total=0.5, allocations={"D": 1.0})
    assert not risk.reserve("D", 5_000.01).allowed


def test_zero_and_negative_notional_are_rejected() -> None:
    risk = manager()
    for bad in (0.0, -1.0):
        decision = risk.reserve("D", bad)
        assert not decision.allowed
        assert decision.code is RiskRejectionCode.INVALID_REQUEST


def test_zero_equity_rejects_everything() -> None:
    risk = manager(equity=0.0)
    decision = risk.reserve("D", 1.0)
    assert not decision.allowed
    assert decision.code is RiskRejectionCode.NO_EQUITY


def test_unregistered_strategy_is_rejected() -> None:
    risk = manager()
    decision = risk.reserve("GHOST", 100.0)
    assert not decision.allowed
    assert decision.code is RiskRejectionCode.UNREGISTERED_STRATEGY


# ---------------------------------------------------------------------------
# Aggregate across strategies — the core requirement
# ---------------------------------------------------------------------------


def test_aggregate_limit_counts_every_strategy() -> None:
    """Strategy B is denied because of exposure strategy A already holds."""
    risk = manager(max_total=0.5, allocations={"A": 0.5, "B": 0.5})  # limit 5_000
    assert risk.reserve("A", 4_000.0).allowed
    decision = risk.reserve("B", 2_000.0)
    assert not decision.allowed
    assert decision.code is RiskRejectionCode.GLOBAL_EXPOSURE_EXCEEDED
    assert "across 2 strategies" in decision.reason
    assert risk.total_exposure() == pytest.approx(4_000.0)


def test_denied_strategy_can_still_fit_a_smaller_order() -> None:
    risk = manager(max_total=0.5, allocations={"A": 0.5, "B": 0.5})
    assert risk.reserve("A", 4_000.0).allowed
    assert not risk.reserve("B", 2_000.0).allowed
    assert risk.reserve("B", 1_000.0).allowed
    assert risk.total_exposure() == pytest.approx(5_000.0)


def test_three_strategies_approaching_the_limit() -> None:
    risk = manager(
        max_total=0.9,
        allocations={"A": 0.34, "B": 0.33, "C": 0.33},
    )  # limit 9_000
    assert risk.reserve("A", 3_400.0).allowed
    assert risk.reserve("B", 3_300.0).allowed
    assert risk.reserve("C", 2_300.0).allowed
    assert risk.total_exposure() == pytest.approx(9_000.0)
    assert not risk.reserve("C", 0.02).allowed


def test_decision_reports_the_full_exposure_breakdown() -> None:
    risk = manager(max_total=0.5, allocations={"A": 0.5, "B": 0.5})
    risk.reserve("A", 4_000.0)
    decision = risk.reserve("B", 2_000.0)
    assert decision.per_strategy_exposure == {
        "A": pytest.approx(4_000.0),
        "B": pytest.approx(0.0),
    }
    assert decision.limit == pytest.approx(5_000.0)
    assert decision.equity == pytest.approx(10_000.0)


def test_release_frees_headroom_for_other_strategies() -> None:
    risk = manager(max_total=0.5, allocations={"A": 0.5, "B": 0.5})
    risk.reserve("A", 5_000.0)
    assert not risk.reserve("B", 1_000.0).allowed
    risk.release("A", 3_000.0)
    assert risk.reserve("B", 1_000.0).allowed


def test_release_all_zeroes_the_strategy() -> None:
    risk = manager()
    risk.reserve("D", 1_000.0)
    assert risk.release("D", None) == 0.0


def test_double_release_cannot_go_negative() -> None:
    """Negative exposure would manufacture headroom out of nothing."""
    risk = manager()
    risk.reserve("D", 1_000.0)
    risk.release("D", 1_000.0)
    risk.release("D", 1_000.0)
    assert risk.exposure_of("D") == 0.0
    assert risk.total_exposure() == 0.0


def test_set_exposure_reconciles_to_observed_fill() -> None:
    risk = manager()
    risk.reserve("D", 1_000.0)
    risk.set_exposure("D", 950.0)
    assert risk.exposure_of("D") == pytest.approx(950.0)


def test_set_exposure_clamps_negatives() -> None:
    risk = manager()
    risk.set_exposure("D", -5.0)
    assert risk.exposure_of("D") == 0.0


def test_release_on_unknown_strategy_raises() -> None:
    risk = manager()
    with pytest.raises(PortfolioRiskError):
        risk.release("GHOST", 1.0)


# ---------------------------------------------------------------------------
# Per-strategy allocation cap
# ---------------------------------------------------------------------------


def test_strategy_cannot_exceed_its_allocation() -> None:
    """60/40 split: D may use 6_000 even though the global limit is 10_000."""
    risk = manager(max_total=1.0, allocations={"D": 0.6, "C": 0.4})
    assert risk.reserve("D", 6_000.0).allowed
    decision = risk.reserve("D", 500.0)
    assert not decision.allowed
    assert decision.code is RiskRejectionCode.STRATEGY_ALLOCATION_EXCEEDED


def test_allocation_cap_is_independent_per_strategy() -> None:
    risk = manager(max_total=1.0, allocations={"D": 0.6, "C": 0.4})
    risk.reserve("D", 6_000.0)
    assert not risk.reserve("D", 1.0).allowed
    assert risk.reserve("C", 4_000.0).allowed
    assert risk.total_exposure() == pytest.approx(10_000.0)


def test_allocation_cap_can_be_disabled_but_global_limit_cannot() -> None:
    risk = manager(
        max_total=0.5,
        allocations={"D": 0.1, "C": 0.1},
        enforce_allocation_cap=False,
    )
    assert risk.reserve("D", 5_000.0).allowed  # above its 1_000 allocation
    assert not risk.reserve("C", 1.0).allowed  # global limit still binds


def test_strategy_limit_reflects_allocation_and_utilization() -> None:
    risk = manager(max_total=1.0, max_util=0.5, allocations={"D": 0.6})
    assert risk.strategy_limit("D") == pytest.approx(3_000.0)


def test_oversubscribed_allocations_are_rejected() -> None:
    risk = manager(allocations={"A": 0.7, "B": 0.6})
    with pytest.raises(PortfolioRiskError, match="oversubscribed"):
        risk.validate_allocations()


def test_under_allocation_is_legal() -> None:
    risk = manager(allocations={"A": 0.3, "B": 0.2})
    risk.validate_allocations()


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.01])
def test_invalid_allocation_pct_is_rejected(bad: float) -> None:
    with pytest.raises(PortfolioRiskError, match="allocation_pct"):
        StrategyAllocation(strategy_id="X", allocation_pct=bad)


# ---------------------------------------------------------------------------
# Concurrency — check and commit must be atomic
# ---------------------------------------------------------------------------


def test_two_strategies_racing_for_the_last_slot() -> None:
    """Both request the entire remaining headroom simultaneously; one must lose."""
    risk = manager(max_total=0.5, allocations={"A": 0.5, "B": 0.5})  # limit 5_000
    barrier = threading.Barrier(2)
    results: dict[str, bool] = {}

    def attempt(sid: str) -> None:
        barrier.wait()
        results[sid] = risk.reserve(sid, 5_000.0).allowed

    threads = [
        threading.Thread(target=attempt, args=(sid,)) for sid in ("A", "B")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(results.values()) == 1, f"exactly one must win, got {results}"
    assert risk.total_exposure() == pytest.approx(5_000.0)


def test_many_concurrent_reservations_never_breach_the_limit() -> None:
    """40 threads × 8 strategies hammering a limit that fits only 10 orders."""
    strategies = [f"S{i}" for i in range(8)]
    risk = manager(
        equity=10_000.0,
        max_total=0.1,  # limit 1_000
        allocations={sid: 1.0 / len(strategies) for sid in strategies},
        enforce_allocation_cap=False,
    )
    order = 100.0
    n_attempts = 40
    barrier = threading.Barrier(n_attempts)

    def attempt(i: int) -> bool:
        barrier.wait()
        return risk.reserve(strategies[i % len(strategies)], order).allowed

    with ThreadPoolExecutor(max_workers=n_attempts) as pool:
        outcomes = list(pool.map(attempt, range(n_attempts)))

    approved = sum(outcomes)
    assert approved == 10, f"limit fits exactly 10 orders, approved {approved}"
    assert risk.total_exposure() == pytest.approx(1_000.0)
    assert risk.total_exposure() <= risk.global_limit() + 1e-9


def test_concurrent_reserve_and_release_stay_consistent() -> None:
    """Interleaved reserves and releases must never leave a negative or over-limit sum."""
    risk = manager(max_total=1.0, allocations={"A": 0.5, "B": 0.5})
    stop = threading.Event()
    breaches: list[str] = []

    def churn(sid: str) -> None:
        while not stop.is_set():
            decision = risk.reserve(sid, 500.0)
            total = risk.total_exposure()
            if total > risk.global_limit() + 1e-6:
                breaches.append(f"{sid}: total={total}")
            if decision.allowed:
                risk.release(sid, 500.0)
            if risk.exposure_of(sid) < 0:
                breaches.append(f"{sid}: negative exposure")

    threads = [threading.Thread(target=churn, args=(sid,)) for sid in ("A", "B")]
    for t in threads:
        t.start()
    threading.Event().wait(0.25)
    stop.set()
    for t in threads:
        t.join()

    assert not breaches, breaches
    assert risk.total_exposure() >= 0.0


def test_rejection_and_approval_counters_are_consistent() -> None:
    risk = manager(max_total=0.5, allocations={"A": 1.0})
    assert risk.reserve("A", 5_000.0).allowed
    assert not risk.reserve("A", 1.0).allowed
    snap = risk.snapshot()
    assert snap["approvals"] == 1
    assert snap["rejections"] == 1


# ---------------------------------------------------------------------------
# Kill switches and portfolio halt
# ---------------------------------------------------------------------------


def test_killing_one_strategy_leaves_the_other_trading() -> None:
    risk = manager(max_total=1.0, allocations={"D": 0.6, "C": 0.4})
    risk.kill_strategy("D", "connection timeout")
    denied = risk.reserve("D", 100.0)
    assert not denied.allowed
    assert denied.code is RiskRejectionCode.STRATEGY_KILLED
    assert risk.reserve("C", 100.0).allowed


def test_first_kill_reason_is_retained() -> None:
    risk = manager()
    risk.kill_strategy("D", "connection timeout")
    risk.kill_strategy("D", "something later")
    assert risk.snapshot()["strategies"]["D"]["kill_reason"] == "connection timeout"


def test_revive_restores_a_single_strategy() -> None:
    risk = manager()
    risk.kill_strategy("D", "temporary")
    risk.revive_strategy("D")
    assert risk.reserve("D", 100.0).allowed


def test_portfolio_halt_stops_everything_and_reports_who() -> None:
    risk = manager(max_total=1.0, allocations={"D": 0.6, "C": 0.4})
    affected = risk.halt_portfolio("exchange outage")
    assert affected == ["C", "D"]
    for sid in ("C", "D"):
        decision = risk.reserve(sid, 10.0)
        assert not decision.allowed
        assert decision.code is RiskRejectionCode.PORTFOLIO_HALTED
    assert risk.halted
    assert risk.halt_reason == "exchange outage"


def test_resume_portfolio_clears_all_kills() -> None:
    risk = manager()
    risk.halt_portfolio("outage")
    risk.resume_portfolio()
    assert not risk.halted
    assert risk.reserve("D", 100.0).allowed


def test_kill_unknown_strategy_raises() -> None:
    risk = manager()
    with pytest.raises(PortfolioRiskError):
        risk.kill_strategy("GHOST", "why")


# ---------------------------------------------------------------------------
# Equity and reporting
# ---------------------------------------------------------------------------


def test_equity_provider_wins_over_stored_value() -> None:
    risk = PortfolioRiskManager(equity_provider=lambda: 42_000.0, initial_equity=1.0)
    assert risk.equity() == pytest.approx(42_000.0)


def test_limit_tracks_equity_changes() -> None:
    risk = manager(max_total=0.5)
    assert risk.global_limit() == pytest.approx(5_000.0)
    risk.set_equity(20_000.0)
    assert risk.global_limit() == pytest.approx(10_000.0)


def test_falling_equity_can_put_existing_exposure_over_the_limit() -> None:
    """Drawdown shrinks the limit; new orders are then denied even though the
    existing position is untouched. Reporting must make that visible."""
    risk = manager(max_total=1.0, allocations={"D": 1.0})
    risk.reserve("D", 9_000.0)
    risk.set_equity(5_000.0)
    assert risk.total_exposure() > risk.global_limit()
    assert not risk.reserve("D", 1.0).allowed
    assert risk.snapshot()["headroom"] < 0


def test_snapshot_shape() -> None:
    risk = manager(max_total=0.8, allocations={"D": 0.6, "C": 0.4})
    risk.reserve("D", 1_000.0)
    snap = risk.snapshot()
    assert snap["equity"] == pytest.approx(10_000.0)
    assert snap["global_limit"] == pytest.approx(8_000.0)
    assert snap["total_exposure"] == pytest.approx(1_000.0)
    assert snap["headroom"] == pytest.approx(7_000.0)
    assert snap["utilization_pct"] == pytest.approx(0.125)
    assert set(snap["strategies"]) == {"C", "D"}
    assert snap["strategies"]["D"]["allocation_pct"] == pytest.approx(0.6)


def test_reject_callback_receives_the_decision() -> None:
    seen: list[str] = []
    risk = PortfolioRiskManager(
        config=PortfolioRiskConfig(max_total_exposure_pct=0.1),
        initial_equity=1_000.0,
        on_reject=lambda d: seen.append(d.strategy_id),
    )
    risk.register(StrategyAllocation("D", 1.0))
    risk.reserve("D", 5_000.0)
    assert seen == ["D"]


def test_reject_callback_failure_does_not_break_risk() -> None:
    def boom(_decision: object) -> None:
        raise RuntimeError("alerting is down")

    risk = PortfolioRiskManager(
        config=PortfolioRiskConfig(max_total_exposure_pct=0.1),
        initial_equity=1_000.0,
        on_reject=boom,
    )
    risk.register(StrategyAllocation("D", 1.0))
    decision = risk.reserve("D", 5_000.0)
    assert not decision.allowed  # the denial still stands


def test_decision_as_dict_is_serializable() -> None:
    risk = manager()
    payload = risk.reserve("D", 100.0).as_dict()
    assert payload["decision"] == "ALLOW"
    assert payload["strategy_id"] == "D"
    assert "utilization_pct" in payload


@pytest.mark.parametrize("bad", [0.0, -1.0, 10.1])
def test_invalid_max_total_exposure_is_rejected(bad: float) -> None:
    with pytest.raises(PortfolioRiskError, match="max_total_exposure_pct"):
        PortfolioRiskConfig(max_total_exposure_pct=bad)
