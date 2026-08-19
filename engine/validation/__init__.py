"""Validation harnesses that probe the WFO pipeline for methodological faults."""

from __future__ import annotations

from engine.validation.leakage import (
    FIXED_PROBE_METRICS,
    LEAKAGE_CONFIRMED,
    LEAKAGE_SUSPECT,
    NO_CLEAR_LEAKAGE,
    REPORT_METRICS,
    ArchitectureShiftResult,
    FixedParamProbe,
    LeakageThresholds,
    MetricDelta,
    SelectionSpread,
    ShiftMetrics,
    classify_leakage,
    combine_verdicts,
    format_shift_report,
    metric_deltas,
    oos_metric_bundle,
    run_fixed_param_probe,
    run_shift_validation,
)

__all__ = [
    "FIXED_PROBE_METRICS",
    "LEAKAGE_CONFIRMED",
    "LEAKAGE_SUSPECT",
    "NO_CLEAR_LEAKAGE",
    "REPORT_METRICS",
    "ArchitectureShiftResult",
    "FixedParamProbe",
    "LeakageThresholds",
    "MetricDelta",
    "SelectionSpread",
    "ShiftMetrics",
    "classify_leakage",
    "combine_verdicts",
    "format_shift_report",
    "metric_deltas",
    "oos_metric_bundle",
    "run_fixed_param_probe",
    "run_shift_validation",
]
