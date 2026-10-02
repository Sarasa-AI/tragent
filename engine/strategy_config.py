"""Per-strategy runtime configuration, bound to a validated WFO artifact.

Why this module exists
----------------------
The live heartbeat used to carry module-level ``SYMBOL`` / ``TIMEFRAME``
constants. Architectures C and D were validated by walk-forward optimization on
the **4h** timeframe while the engine ran ``tf=15m``: a strategy executing on
bars it was never optimized for, with no mechanism to notice. Timeframe is a
property of a *strategy*, not of the process, so it lives here — one file per
strategy — and startup refuses to proceed unless the configured timeframe is
identical to the one recorded in that strategy's WFO artifact.

Failure mode is fatal by design. ``load_validated_strategy`` raises; it does not
warn, does not fall back, and does not "continue with the WFO timeframe". A
mismatch means the operator's intent is unknown, and guessing which side is
right is exactly the class of decision that put a 4h-validated strategy on 15m
bars in the first place.

Usage
-----
    settings, artifact = load_validated_strategy("configs/eth_arch_d.yaml")
    # -> raises TimeframeMismatchError / ParameterDriftError before any order

Loading without validation is deliberately awkward: ``load_strategy_config``
returns the settings but performs no contract check, and is intended for tests
and tooling that inspect configs rather than trade them.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class StrategyConfigError(Exception):
    """Base class for strategy-configuration failures."""


class WfoContractError(StrategyConfigError):
    """The live configuration disagrees with its validated WFO artifact."""


class TimeframeMismatchError(WfoContractError):
    """Configured timeframe differs from the WFO-recorded timeframe.

    This is the specific guard against running a 4h-validated strategy on 15m
    bars. It is always fatal.
    """


class SymbolMismatchError(WfoContractError):
    """Configured symbol differs from the WFO-recorded symbol."""


class ArchitectureMismatchError(WfoContractError):
    """Configured architecture differs from the WFO-recorded architecture."""


class ParameterDriftError(WfoContractError):
    """A WFO-critical parameter differs from the validated value."""


class QuarantinedStrategyError(WfoContractError):
    """The WFO artifact explicitly excludes a strategy from deployment."""


class IncompleteParamRecordError(StrategyConfigError):
    """A WFO artifact was about to be published without a complete parameter
    record — every setting needed to reproduce the validated backtest exactly.

    This is a *publication* failure, not a live-config mismatch: the artifact
    writer refuses to emit a record that cannot reproduce its own winner.
    """


# ---------------------------------------------------------------------------
# Timeframe handling
# ---------------------------------------------------------------------------

_TIMEFRAME_RE = re.compile(r"^(\d+)([smhdw])$", re.IGNORECASE)

_UNIT_SECONDS = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86_400,
    "w": 604_800,
}


def timeframe_seconds(timeframe: str) -> int:
    """Bar duration in seconds, e.g. ``4h`` → 14400. Raises on junk input."""
    match = _TIMEFRAME_RE.match(str(timeframe).strip())
    if match is None:
        raise StrategyConfigError(
            f"unparseable timeframe {timeframe!r}; expected forms like "
            f"'15m', '4h', '1d'"
        )
    count, unit = int(match.group(1)), match.group(2).lower()
    if count < 1:
        raise StrategyConfigError(f"timeframe count must be >= 1, got {timeframe!r}")
    return count * _UNIT_SECONDS[unit]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

#: Parameters that define the validated edge. Any divergence between config and
#: artifact is a hard failure — this is the "do not silently change the
#: validated WFO parameters" guarantee, enforced rather than documented.
WFO_CRITICAL_PARAMS: tuple[str, ...] = (
    "donchian_period",
    "atr_period",
    "atr_mult_sl",
    "rr",
    "side",
    "adx_threshold",
    "vol_percentile_min",
    "exit_mode",
    "atr_mult_trail",
)

_VALID_SIDES = frozenset({"long_only", "long_short"})
_VALID_EXIT_MODES = frozenset({"fixed_rr", "chandelier", "partial_tp"})

#: The rest of the backtest's parameter surface — settings that are not searched
#: by the WFO grid but still decide which candidate wins and how its metrics come
#: out. ``WFO_CRITICAL_PARAMS`` is the subset the live engine re-checks at
#: startup; a *published* artifact must persist this superset.
#:
#: Before this existed, artifacts carried only the nine critical fields, so the
#: partial-TP exit size, the regime lookbacks (adx/ema/vol), the cost model and
#: the feature-shift setting were all implicit in "whatever code was checked out
#: at the time" — a documented winner nobody could reproduce from the artifact.
WFO_REPRODUCTION_EXTRA_PARAMS: tuple[str, ...] = (
    "partial_tp_fraction",
    "use_regime_filter",
    "adx_period",
    "ema_period",
    "vol_lookback",
    "initial_balance",
    "fee_pct",
    "slippage_pct",
    "risk_per_trade_pct",
    "feature_shift",
)

#: Complete parameter record required inside a published WFO artifact.
WFO_REPRODUCTION_PARAMS: tuple[str, ...] = WFO_CRITICAL_PARAMS + WFO_REPRODUCTION_EXTRA_PARAMS


@dataclass(frozen=True)
class IndicatorSettings:
    """Indicator periods — must equal the WFO-validated values."""

    donchian_period: int
    atr_period: int
    adx_period: int = 14
    ema_period: int = 200
    vol_lookback: int = 100

    def __post_init__(self) -> None:
        for name in ("donchian_period", "atr_period", "adx_period", "ema_period",
                     "vol_lookback"):
            value = getattr(self, name)
            if int(value) < 1:
                raise StrategyConfigError(f"{name} must be >= 1, got {value}")


@dataclass(frozen=True)
class EntrySettings:
    """Regime gate + direction for entries."""

    adx_threshold: float
    vol_percentile_min: float
    side: str = "long_only"

    def __post_init__(self) -> None:
        if self.adx_threshold < 0:
            raise StrategyConfigError(
                f"adx_threshold must be >= 0, got {self.adx_threshold}"
            )
        if not 0.0 <= self.vol_percentile_min <= 1.0:
            raise StrategyConfigError(
                f"vol_percentile_min must be in [0, 1], got {self.vol_percentile_min}"
            )
        if self.side not in _VALID_SIDES:
            raise StrategyConfigError(
                f"side must be one of {sorted(_VALID_SIDES)}, got {self.side!r}"
            )


@dataclass(frozen=True)
class ExitSettings:
    """Exit architecture and its multipliers."""

    exit_mode: str
    atr_mult_sl: float
    rr: float
    atr_mult_trail: float | None = None
    partial_tp_fraction: float = 0.5

    def __post_init__(self) -> None:
        if self.exit_mode not in _VALID_EXIT_MODES:
            raise StrategyConfigError(
                f"exit_mode must be one of {sorted(_VALID_EXIT_MODES)}, "
                f"got {self.exit_mode!r}"
            )
        if self.atr_mult_sl <= 0:
            raise StrategyConfigError(
                f"atr_mult_sl must be > 0, got {self.atr_mult_sl}"
            )
        if self.rr <= 0:
            raise StrategyConfigError(f"rr must be > 0, got {self.rr}")
        if self.exit_mode != "fixed_rr":
            if self.atr_mult_trail is None or self.atr_mult_trail <= 0:
                raise StrategyConfigError(
                    f"atr_mult_trail must be > 0 for exit_mode="
                    f"{self.exit_mode!r}, got {self.atr_mult_trail}"
                )
        if not 0.0 < self.partial_tp_fraction <= 1.0:
            raise StrategyConfigError(
                f"partial_tp_fraction must be in (0, 1], "
                f"got {self.partial_tp_fraction}"
            )


@dataclass(frozen=True)
class StrategyRiskSettings:
    """Per-strategy risk envelope.

    ``allocation_pct`` is this strategy's share of total portfolio equity and is
    enforced by the portfolio risk manager, not by the strategy itself.
    """

    risk_pct: float = 0.01
    allocation_pct: float = 1.0
    max_concurrent_positions: int = 1
    max_position_notional_pct: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.risk_pct <= 1.0:
            raise StrategyConfigError(
                f"risk_pct must be in (0, 1], got {self.risk_pct}"
            )
        if not 0.0 < self.allocation_pct <= 1.0:
            raise StrategyConfigError(
                f"allocation_pct must be in (0, 1], got {self.allocation_pct}"
            )
        if self.max_concurrent_positions < 1:
            raise StrategyConfigError(
                f"max_concurrent_positions must be >= 1, "
                f"got {self.max_concurrent_positions}"
            )
        if not 0.0 < self.max_position_notional_pct <= 1.0:
            raise StrategyConfigError(
                f"max_position_notional_pct must be in (0, 1], "
                f"got {self.max_position_notional_pct}"
            )


@dataclass(frozen=True)
class ExecutionSettings:
    """Live-loop mechanics. Not WFO-critical, but must suit the timeframe."""

    poll_interval_s: float = 30.0
    ohlcv_limit: int = 300
    bar_history_cap: int = 60
    qty_precision: int = 4
    price_precision: int = 2

    def __post_init__(self) -> None:
        if self.poll_interval_s <= 0:
            raise StrategyConfigError(
                f"poll_interval_s must be > 0, got {self.poll_interval_s}"
            )
        if self.ohlcv_limit < 2:
            raise StrategyConfigError(
                f"ohlcv_limit must be >= 2, got {self.ohlcv_limit}"
            )
        if self.bar_history_cap < 2:
            raise StrategyConfigError(
                f"bar_history_cap must be >= 2, got {self.bar_history_cap}"
            )
        if self.qty_precision < 0 or self.price_precision < 0:
            raise StrategyConfigError("precisions must be >= 0")


@dataclass(frozen=True)
class StrategySettings:
    """One strategy's complete live configuration."""

    strategy_id: str
    architecture: str
    symbol: str
    timeframe: str
    indicators: IndicatorSettings
    entry: EntrySettings
    exits: ExitSettings
    risk: StrategyRiskSettings
    execution: ExecutionSettings
    wfo_artifact: str
    arm: str = ""
    description: str = ""
    source_path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.strategy_id).strip():
            raise StrategyConfigError("strategy_id must be a non-empty string")
        if not str(self.symbol).strip():
            raise StrategyConfigError("symbol must be a non-empty string")
        # Raises on malformed timeframes before anything downstream sees them.
        timeframe_seconds(self.timeframe)
        if not str(self.wfo_artifact).strip():
            raise StrategyConfigError(
                f"{self.strategy_id}: wfo_artifact is required — a strategy may "
                f"not run without the artifact that validated it"
            )

    @property
    def timeframe_seconds(self) -> int:
        return timeframe_seconds(self.timeframe)

    def wfo_critical_params(self) -> dict[str, Any]:
        """The parameter set that must match the validated artifact exactly."""
        return {
            "donchian_period": int(self.indicators.donchian_period),
            "atr_period": int(self.indicators.atr_period),
            "atr_mult_sl": float(self.exits.atr_mult_sl),
            "rr": float(self.exits.rr),
            "side": str(self.entry.side),
            "adx_threshold": float(self.entry.adx_threshold),
            "vol_percentile_min": float(self.entry.vol_percentile_min),
            "exit_mode": str(self.exits.exit_mode),
            "atr_mult_trail": (
                None
                if self.exits.exit_mode == "fixed_rr"
                else float(self.exits.atr_mult_trail or 0.0)
            ),
        }

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise StrategyConfigError(f"{where}: missing required key {key!r}")
    return mapping[key]


def _section(mapping: Mapping[str, Any], key: str, where: str) -> dict[str, Any]:
    value = _require(mapping, key, where)
    if not isinstance(value, Mapping):
        raise StrategyConfigError(f"{where}: {key!r} must be a mapping")
    return dict(value)


def strategy_settings_from_mapping(
    raw: Mapping[str, Any],
    *,
    source_path: str = "",
) -> StrategySettings:
    """Build ``StrategySettings`` from a parsed config mapping."""
    where = source_path or "<mapping>"
    if not isinstance(raw, Mapping):
        raise StrategyConfigError(f"{where}: config root must be a mapping")

    known = {
        "strategy_id",
        "architecture",
        "arm",
        "symbol",
        "timeframe",
        "description",
        "wfo_artifact",
        "indicators",
        "entry",
        "exits",
        "risk",
        "execution",
    }
    extra = {k: v for k, v in raw.items() if k not in known}

    return StrategySettings(
        strategy_id=str(_require(raw, "strategy_id", where)),
        architecture=str(_require(raw, "architecture", where)),
        arm=str(raw.get("arm", "")),
        symbol=str(_require(raw, "symbol", where)),
        timeframe=str(_require(raw, "timeframe", where)),
        description=str(raw.get("description", "")),
        wfo_artifact=str(_require(raw, "wfo_artifact", where)),
        indicators=IndicatorSettings(**_section(raw, "indicators", where)),
        entry=EntrySettings(**_section(raw, "entry", where)),
        exits=ExitSettings(**_section(raw, "exits", where)),
        risk=StrategyRiskSettings(**_section(raw, "risk", where)),
        execution=ExecutionSettings(**dict(raw.get("execution", {}) or {})),
        source_path=source_path,
        extra=extra,
    )


def load_strategy_config(path: str | Path) -> StrategySettings:
    """Parse a strategy YAML file. Performs **no** WFO contract validation."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise StrategyConfigError(f"strategy config not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise StrategyConfigError(f"{cfg_path}: invalid YAML — {exc}") from exc
    if raw is None:
        raise StrategyConfigError(f"{cfg_path}: config file is empty")
    return strategy_settings_from_mapping(raw, source_path=str(cfg_path))


# ---------------------------------------------------------------------------
# WFO artifact
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WfoArtifact:
    """Recorded outcome of the walk-forward run that validated a strategy."""

    strategy_id: str
    architecture: str
    symbol: str
    timeframe: str
    params: dict[str, Any]
    arm: str = ""
    oos_metrics: dict[str, Any] = field(default_factory=dict)
    is_metrics: dict[str, Any] = field(default_factory=dict)
    wfo_config: dict[str, Any] = field(default_factory=dict)
    leakage_flag: str | None = None
    shift_validation: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    deployment_status: str = "VALIDATED"
    source_path: str = ""

    @property
    def timeframe_seconds(self) -> int:
        return timeframe_seconds(self.timeframe)


def load_wfo_artifact(path: str | Path) -> WfoArtifact:
    """Read a WFO metadata artifact (JSON)."""
    art_path = Path(path)
    if not art_path.exists():
        raise StrategyConfigError(
            f"WFO artifact not found: {art_path} — a strategy may not run "
            f"without the artifact that validated it"
        )
    try:
        payload = json.loads(art_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StrategyConfigError(f"{art_path}: invalid JSON — {exc}") from exc
    if not isinstance(payload, Mapping):
        raise StrategyConfigError(f"{art_path}: artifact root must be an object")

    for key in ("architecture", "symbol", "timeframe", "params"):
        if key not in payload:
            raise StrategyConfigError(f"{art_path}: artifact missing {key!r}")
    params = payload["params"]
    if not isinstance(params, Mapping):
        raise StrategyConfigError(f"{art_path}: 'params' must be an object")

    return WfoArtifact(
        strategy_id=str(payload.get("strategy_id", "")),
        architecture=str(payload["architecture"]),
        symbol=str(payload["symbol"]),
        timeframe=str(payload["timeframe"]),
        params=dict(params),
        arm=str(payload.get("arm", "")),
        oos_metrics=dict(payload.get("oos_metrics", {}) or {}),
        is_metrics=dict(payload.get("is_metrics", {}) or {}),
        wfo_config=dict(payload.get("wfo_config", {}) or {}),
        leakage_flag=payload.get("leakage_flag"),
        shift_validation=dict(payload.get("shift_validation", {}) or {}),
        provenance=dict(payload.get("provenance", {}) or {}),
        deployment_status=str(payload.get("deployment_status", "VALIDATED")),
        source_path=str(art_path),
    )



def missing_reproduction_params(params: Mapping[str, Any]) -> list[str]:
    """Field names a published parameter record still has to carry, in order."""
    return [name for name in WFO_REPRODUCTION_PARAMS if name not in params]


def assert_reproduction_params_complete(
    params: Mapping[str, Any],
    *,
    where: str = "<params>",
) -> None:
    """Raise unless ``params`` reproduces the validated backtest exactly.

    Used by the artifact writers so an incomplete record fails at publication
    time rather than being discovered by whoever later tries to re-derive the
    result. A missing field is not defaulted here on purpose: substituting a
    default would silently publish a guess about which backtest was run.
    """
    if not isinstance(params, Mapping):
        raise IncompleteParamRecordError(
            f"{where}: parameter record must be an object, got "
            f"{type(params).__name__}"
        )
    missing = missing_reproduction_params(params)
    if missing:
        raise IncompleteParamRecordError(
            f"{where}: incomplete WFO parameter record — missing "
            f"{len(missing)} field(s) {missing}. A published artifact must "
            f"record every setting needed to reproduce its winning backtest "
            f"(strategy params, exit logic, regime settings, cost model, "
            f"feature shift), not just the summary metrics."
        )


def resolve_artifact_path(
    settings: StrategySettings,
    *,
    root: str | Path | None = None,
) -> Path:
    """Resolve ``wfo_artifact`` relative to the config file, then to ``root``."""
    candidate = Path(settings.wfo_artifact)
    if candidate.is_absolute():
        return candidate
    bases: list[Path] = []
    if settings.source_path:
        bases.append(Path(settings.source_path).resolve().parent)
        bases.append(Path(settings.source_path).resolve().parent.parent)
    if root is not None:
        bases.append(Path(root))
    bases.append(Path.cwd())
    for base in bases:
        probe = base / candidate
        if probe.exists():
            return probe
    # Nothing found — return the most explicit path so the error names it.
    return (bases[0] / candidate) if bases else candidate


# ---------------------------------------------------------------------------
# The contract check
# ---------------------------------------------------------------------------


def _params_differ(configured: Any, validated: Any) -> bool:
    """Compare a parameter pair with float tolerance, ``None``-aware."""
    if configured is None or validated is None:
        return configured is not validated and configured != validated
    if isinstance(configured, (int, float)) and isinstance(validated, (int, float)):
        return not (abs(float(configured) - float(validated)) <= 1e-9)
    return str(configured) != str(validated)


def validate_against_wfo_artifact(
    settings: StrategySettings,
    artifact: WfoArtifact,
    *,
    check_params: bool = True,
) -> None:
    """Raise unless the live config matches the artifact that validated it.

    Order matters: timeframe is checked first because it is the failure that
    motivated this module, and its error message is the one an operator needs to
    see at the top of a crash.
    """
    configured_tf = str(settings.timeframe).strip()
    validated_tf = str(artifact.timeframe).strip()
    if configured_tf != validated_tf:
        raise TimeframeMismatchError(
            f"TIMEFRAME MISMATCH for strategy {settings.strategy_id!r}: "
            f"live config timeframe={configured_tf!r} "
            f"(from {settings.source_path or '<mapping>'}) != "
            f"WFO-validated timeframe={validated_tf!r} "
            f"(from {artifact.source_path or '<artifact>'}). "
            f"The strategy was optimized on {validated_tf!r} bars and its "
            f"parameters are meaningless on {configured_tf!r} bars. "
            f"Refusing to start. Fix the config or re-run WFO on "
            f"{configured_tf!r} and publish a new artifact."
        )

    if artifact.deployment_status.upper() != "VALIDATED":
        raise QuarantinedStrategyError(
            f"STRATEGY QUARANTINED for {settings.strategy_id!r}: WFO artifact "
            f"status={artifact.deployment_status!r} ({artifact.source_path}). "
            f"Refusing to start or deploy this strategy until a fresh, clean "
            f"validation artifact is published. Validation gates are unchanged."
        )

    configured_symbol = str(settings.symbol).strip()
    validated_symbol = str(artifact.symbol).strip()
    if configured_symbol != validated_symbol:
        raise SymbolMismatchError(
            f"SYMBOL MISMATCH for strategy {settings.strategy_id!r}: "
            f"live config symbol={configured_symbol!r} != WFO-validated "
            f"symbol={validated_symbol!r} (from "
            f"{artifact.source_path or '<artifact>'}). Refusing to start."
        )

    configured_arch = str(settings.architecture).strip()
    validated_arch = str(artifact.architecture).strip()
    if configured_arch != validated_arch:
        raise ArchitectureMismatchError(
            f"ARCHITECTURE MISMATCH for strategy {settings.strategy_id!r}: "
            f"live config architecture={configured_arch!r} != WFO-validated "
            f"architecture={validated_arch!r} (from "
            f"{artifact.source_path or '<artifact>'}). Refusing to start."
        )

    if not check_params:
        return

    configured_params = settings.wfo_critical_params()
    drift: list[str] = []
    for name in WFO_CRITICAL_PARAMS:
        if name not in artifact.params:
            drift.append(f"{name}: not recorded in artifact")
            continue
        want = artifact.params[name]
        got = configured_params.get(name)
        if _params_differ(got, want):
            drift.append(f"{name}: config={got!r} != wfo={want!r}")
    if drift:
        raise ParameterDriftError(
            f"WFO PARAMETER DRIFT for strategy {settings.strategy_id!r} "
            f"({len(drift)} field(s)): " + "; ".join(drift) + ". "
            f"Live parameters must equal the validated set exactly. "
            f"Refusing to start."
        )


def load_validated_strategy(
    path: str | Path,
    *,
    root: str | Path | None = None,
    check_params: bool = True,
) -> tuple[StrategySettings, WfoArtifact]:
    """Load a strategy config and its artifact, or raise.

    This is the only loader the live engine should call. It performs the
    startup validation described in the module docstring: on any mismatch it
    raises, so no order can be placed by a misconfigured strategy.
    """
    settings = load_strategy_config(path)
    artifact = load_wfo_artifact(resolve_artifact_path(settings, root=root))
    validate_against_wfo_artifact(settings, artifact, check_params=check_params)
    return settings, artifact


def load_validated_strategies(
    paths: list[str] | list[Path],
    *,
    root: str | Path | None = None,
    check_params: bool = True,
) -> list[tuple[StrategySettings, WfoArtifact]]:
    """Load several strategies, failing on the first contract violation.

    Fails fast rather than collecting errors: if any strategy in a portfolio is
    misconfigured the process must not come up at all, so there is nothing to
    gain from continuing to parse the rest.
    """
    out: list[tuple[StrategySettings, WfoArtifact]] = []
    seen: dict[str, str] = {}
    for path in paths:
        settings, artifact = load_validated_strategy(
            path, root=root, check_params=check_params
        )
        if settings.strategy_id in seen:
            raise StrategyConfigError(
                f"duplicate strategy_id {settings.strategy_id!r} in "
                f"{settings.source_path} — already defined by "
                f"{seen[settings.strategy_id]}"
            )
        seen[settings.strategy_id] = settings.source_path
        out.append((settings, artifact))
    return out


def sha256_of(path: str | Path) -> str:
    """Content hash used for artifact provenance."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "WFO_CRITICAL_PARAMS",
    "WFO_REPRODUCTION_EXTRA_PARAMS",
    "WFO_REPRODUCTION_PARAMS",
    "ArchitectureMismatchError",
    "EntrySettings",
    "ExecutionSettings",
    "ExitSettings",
    "IncompleteParamRecordError",
    "IndicatorSettings",
    "ParameterDriftError",
    "QuarantinedStrategyError",
    "StrategyConfigError",
    "StrategyRiskSettings",
    "StrategySettings",
    "SymbolMismatchError",
    "TimeframeMismatchError",
    "WfoArtifact",
    "WfoContractError",
    "assert_reproduction_params_complete",
    "load_strategy_config",
    "load_validated_strategies",
    "load_validated_strategy",
    "load_wfo_artifact",
    "missing_reproduction_params",
    "resolve_artifact_path",
    "sha256_of",
    "strategy_settings_from_mapping",
    "timeframe_seconds",
    "validate_against_wfo_artifact",
]
