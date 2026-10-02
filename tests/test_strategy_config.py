"""Per-strategy configuration and the WFO timeframe contract.

The regression this file exists for: Architectures C and D were validated by
walk-forward optimization on **4h** bars while the live engine ran **15m**. The
tests below assert that this exact configuration can no longer start — as a hard
failure, not a warning, and before any order path is reachable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from engine.strategy_config import (
    WFO_CRITICAL_PARAMS,
    ArchitectureMismatchError,
    ExecutionSettings,
    ParameterDriftError,
    QuarantinedStrategyError,
    StrategyConfigError,
    StrategyRiskSettings,
    SymbolMismatchError,
    TimeframeMismatchError,
    WfoContractError,
    load_strategy_config,
    load_validated_strategies,
    load_validated_strategy,
    load_wfo_artifact,
    resolve_artifact_path,
    strategy_settings_from_mapping,
    timeframe_seconds,
    validate_against_wfo_artifact,
)

VALIDATED_PARAMS: dict[str, Any] = {
    "donchian_period": 30,
    "atr_period": 10,
    "atr_mult_sl": 1.5,
    "rr": 1.5,
    "side": "long_only",
    "adx_threshold": 25.0,
    "vol_percentile_min": 0.3,
    "exit_mode": "chandelier",
    "atr_mult_trail": 3.0,
}


def config_mapping(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "strategy_id": "Architecture-C-ETH",
        "architecture": "regime_chandelier",
        "arm": "c",
        "symbol": "ETH/USDT",
        "timeframe": "4h",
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
            "partial_tp_fraction": 0.5,
        },
        "risk": {"risk_pct": 0.01, "allocation_pct": 0.4},
        "execution": {"poll_interval_s": 30.0},
    }
    base.update(overrides)
    return base


def artifact_payload(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 1,
        "strategy_id": "Architecture-C-ETH",
        "architecture": "regime_chandelier",
        "arm": "c",
        "symbol": "ETH/USDT",
        "timeframe": "4h",
        "params": dict(VALIDATED_PARAMS),
        "oos_metrics": {"profit_factor": 2.32, "win_rate": 0.486},
    }
    base.update(overrides)
    return base


def write_pair(
    tmp_path: Path,
    *,
    config: dict[str, Any] | None = None,
    artifact: dict[str, Any] | None = None,
) -> Path:
    """Write a config + artifact pair on disk and return the config path."""
    import yaml

    art_dir = tmp_path / "artifacts" / "wfo"
    art_dir.mkdir(parents=True, exist_ok=True)
    art_path = art_dir / "eth_arch_c.json"
    art_path.write_text(json.dumps(artifact or artifact_payload()), encoding="utf-8")

    cfg = config or config_mapping()
    cfg = dict(cfg)
    cfg["wfo_artifact"] = "artifacts/wfo/eth_arch_c.json"
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "eth_arch_c.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


# ---------------------------------------------------------------------------
# THE regression: 4h validated, 15m configured
# ---------------------------------------------------------------------------


def test_wfo_4h_vs_live_15m_is_a_hard_failure() -> None:
    """The exact bug: WFO timeframe 4h, live engine 15m. Must not start."""
    settings = strategy_settings_from_mapping(
        config_mapping(timeframe="15m"), source_path="configs/eth_arch_c.yaml"
    )
    artifact = load_artifact_from_mapping(artifact_payload(timeframe="4h"))
    with pytest.raises(TimeframeMismatchError) as excinfo:
        validate_against_wfo_artifact(settings, artifact)
    message = str(excinfo.value)
    assert "TIMEFRAME MISMATCH" in message
    assert "15m" in message
    assert "4h" in message
    assert "Refusing to start" in message


def test_timeframe_mismatch_raises_before_any_params_are_checked() -> None:
    """Timeframe is reported first — it is the failure an operator must see."""
    settings = strategy_settings_from_mapping(
        config_mapping(
            timeframe="15m",
            indicators={
                "donchian_period": 999,  # also wrong, but must not be the message
                "atr_period": 10,
                "adx_period": 14,
                "ema_period": 200,
                "vol_lookback": 100,
            },
        )
    )
    artifact = load_artifact_from_mapping(artifact_payload())
    with pytest.raises(TimeframeMismatchError):
        validate_against_wfo_artifact(settings, artifact)


def test_load_validated_strategy_fails_fast_on_timeframe(tmp_path: Path) -> None:
    """End-to-end: the loader the engine calls raises on a 15m/4h mismatch."""
    cfg_path = write_pair(
        tmp_path,
        config=config_mapping(timeframe="15m"),
        artifact=artifact_payload(timeframe="4h"),
    )
    with pytest.raises(TimeframeMismatchError):
        load_validated_strategy(cfg_path, root=tmp_path)


@pytest.mark.parametrize(
    "live_tf,wfo_tf",
    [
        ("15m", "4h"),
        ("1h", "4h"),
        ("4h", "1d"),
        ("5m", "15m"),
        ("240m", "4h"),  # semantically equal, textually different → still fatal
        ("4H", "4h"),  # case difference is ambiguity, not equivalence
    ],
)
def test_every_timeframe_disagreement_is_fatal(live_tf: str, wfo_tf: str) -> None:
    settings = strategy_settings_from_mapping(config_mapping(timeframe=live_tf))
    artifact = load_artifact_from_mapping(artifact_payload(timeframe=wfo_tf))
    with pytest.raises(TimeframeMismatchError):
        validate_against_wfo_artifact(settings, artifact)


def test_matching_timeframe_passes(tmp_path: Path) -> None:
    cfg_path = write_pair(tmp_path)
    settings, artifact = load_validated_strategy(cfg_path, root=tmp_path)
    assert settings.timeframe == "4h"
    assert artifact.timeframe == "4h"
    assert settings.timeframe == artifact.timeframe


def test_quarantined_artifact_cannot_be_loaded_for_runtime(tmp_path: Path) -> None:
    cfg_path = write_pair(
        tmp_path, artifact=artifact_payload(deployment_status="QUARANTINED")
    )
    with pytest.raises(QuarantinedStrategyError, match="STRATEGY QUARANTINED"):
        load_validated_strategy(cfg_path, root=tmp_path)


def test_mismatch_is_an_exception_not_a_warning(recwarn: Any) -> None:
    """No warning path exists — the failure mode must be an exception."""
    settings = strategy_settings_from_mapping(config_mapping(timeframe="15m"))
    artifact = load_artifact_from_mapping(artifact_payload(timeframe="4h"))
    with pytest.raises(WfoContractError):
        validate_against_wfo_artifact(settings, artifact)
    assert len(recwarn) == 0


# ---------------------------------------------------------------------------
# Other contract fields
# ---------------------------------------------------------------------------


def load_artifact_from_mapping(payload: dict[str, Any]) -> Any:
    """Materialize an artifact through the real loader (validates required keys)."""
    import tempfile

    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    ) as fh:
        json.dump(payload, fh)
        path = fh.name
    return load_wfo_artifact(path)


def test_symbol_mismatch_is_fatal() -> None:
    settings = strategy_settings_from_mapping(config_mapping(symbol="BTC/USDT"))
    artifact = load_artifact_from_mapping(artifact_payload(symbol="ETH/USDT"))
    with pytest.raises(SymbolMismatchError):
        validate_against_wfo_artifact(settings, artifact)


def test_architecture_mismatch_is_fatal() -> None:
    settings = strategy_settings_from_mapping(
        config_mapping(architecture="regime_partial_tp")
    )
    artifact = load_artifact_from_mapping(
        artifact_payload(architecture="regime_chandelier")
    )
    with pytest.raises(ArchitectureMismatchError):
        validate_against_wfo_artifact(settings, artifact)


@pytest.mark.parametrize(
    "section,key,bad_value",
    [
        ("indicators", "donchian_period", 20),
        ("indicators", "atr_period", 14),
        ("entry", "adx_threshold", 30.0),
        ("entry", "vol_percentile_min", 0.5),
        ("exits", "atr_mult_sl", 2.0),
        ("exits", "rr", 2.5),
        ("exits", "atr_mult_trail", 2.0),
    ],
)
def test_silently_changed_wfo_parameter_is_rejected(
    section: str, key: str, bad_value: Any
) -> None:
    """"Do not silently change the validated WFO parameters" — enforced."""
    cfg = config_mapping()
    cfg[section] = dict(cfg[section])
    cfg[section][key] = bad_value
    settings = strategy_settings_from_mapping(cfg)
    artifact = load_artifact_from_mapping(artifact_payload())
    with pytest.raises(ParameterDriftError) as excinfo:
        validate_against_wfo_artifact(settings, artifact)
    assert key in str(excinfo.value)


def test_artifact_missing_a_critical_param_is_rejected() -> None:
    params = dict(VALIDATED_PARAMS)
    del params["vol_percentile_min"]
    settings = strategy_settings_from_mapping(config_mapping())
    artifact = load_artifact_from_mapping(artifact_payload(params=params))
    with pytest.raises(ParameterDriftError, match="not recorded in artifact"):
        validate_against_wfo_artifact(settings, artifact)


def test_wfo_critical_params_covers_the_donchian_parameter_set() -> None:
    for name in (
        "donchian_period",
        "atr_period",
        "atr_mult_sl",
        "rr",
        "side",
        "adx_threshold",
        "vol_percentile_min",
        "exit_mode",
        "atr_mult_trail",
    ):
        assert name in WFO_CRITICAL_PARAMS


def test_check_params_can_be_skipped_but_timeframe_cannot() -> None:
    """Parameter checking is optional for tooling; the timeframe check is not."""
    cfg = config_mapping()
    cfg["indicators"] = dict(cfg["indicators"], donchian_period=20)
    settings = strategy_settings_from_mapping(cfg)
    artifact = load_artifact_from_mapping(artifact_payload())
    validate_against_wfo_artifact(settings, artifact, check_params=False)

    settings_bad_tf = strategy_settings_from_mapping(config_mapping(timeframe="15m"))
    with pytest.raises(TimeframeMismatchError):
        validate_against_wfo_artifact(
            settings_bad_tf, artifact, check_params=False
        )


# ---------------------------------------------------------------------------
# Missing / malformed inputs
# ---------------------------------------------------------------------------


def test_missing_artifact_file_is_fatal(tmp_path: Path) -> None:
    import yaml

    cfg = config_mapping()
    cfg["wfo_artifact"] = "artifacts/wfo/does_not_exist.json"
    cfg_path = tmp_path / "s.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(StrategyConfigError, match="WFO artifact not found"):
        load_validated_strategy(cfg_path, root=tmp_path)


def test_config_without_wfo_artifact_is_rejected() -> None:
    cfg = config_mapping()
    del cfg["wfo_artifact"]
    with pytest.raises(StrategyConfigError, match="wfo_artifact"):
        strategy_settings_from_mapping(cfg)


def test_empty_wfo_artifact_string_is_rejected() -> None:
    with pytest.raises(StrategyConfigError, match="wfo_artifact is required"):
        strategy_settings_from_mapping(config_mapping(wfo_artifact="  "))


def test_missing_config_file_is_fatal(tmp_path: Path) -> None:
    with pytest.raises(StrategyConfigError, match="not found"):
        load_strategy_config(tmp_path / "nope.yaml")


def test_empty_config_file_is_fatal(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(StrategyConfigError, match="empty"):
        load_strategy_config(path)


def test_invalid_yaml_is_fatal(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("strategy_id: [unclosed", encoding="utf-8")
    with pytest.raises(StrategyConfigError, match="invalid YAML"):
        load_strategy_config(path)


def test_artifact_missing_required_key_is_fatal() -> None:
    payload = artifact_payload()
    del payload["timeframe"]
    with pytest.raises(StrategyConfigError, match="missing 'timeframe'"):
        load_artifact_from_mapping(payload)


@pytest.mark.parametrize("bad", ["", "4", "h", "4x", "0h", "-1h", "4 h", "four_h"])
def test_unparseable_timeframe_is_rejected(bad: str) -> None:
    with pytest.raises(StrategyConfigError):
        timeframe_seconds(bad)


def test_config_with_unparseable_timeframe_is_rejected() -> None:
    with pytest.raises(StrategyConfigError, match="unparseable timeframe"):
        strategy_settings_from_mapping(config_mapping(timeframe="4hours"))


@pytest.mark.parametrize(
    "timeframe,seconds",
    [("1m", 60), ("15m", 900), ("1h", 3600), ("4h", 14_400), ("1d", 86_400)],
)
def test_timeframe_seconds(timeframe: str, seconds: int) -> None:
    assert timeframe_seconds(timeframe) == seconds


def test_settings_expose_timeframe_seconds() -> None:
    settings = strategy_settings_from_mapping(config_mapping())
    assert settings.timeframe_seconds == 14_400


# ---------------------------------------------------------------------------
# Multi-strategy loading
# ---------------------------------------------------------------------------


def test_load_validated_strategies_fails_on_first_bad_config(tmp_path: Path) -> None:
    import yaml

    art_dir = tmp_path / "artifacts" / "wfo"
    art_dir.mkdir(parents=True)
    (art_dir / "good.json").write_text(
        json.dumps(artifact_payload()), encoding="utf-8"
    )
    (art_dir / "bad.json").write_text(
        json.dumps(
            artifact_payload(
                strategy_id="Architecture-D-ETH",
                architecture="regime_partial_tp",
                timeframe="4h",
            )
        ),
        encoding="utf-8",
    )

    good = config_mapping()
    good["wfo_artifact"] = "artifacts/wfo/good.json"
    good_path = tmp_path / "good.yaml"
    good_path.write_text(yaml.safe_dump(good), encoding="utf-8")

    bad = config_mapping(
        strategy_id="Architecture-D-ETH",
        architecture="regime_partial_tp",
        timeframe="15m",  # the bug
    )
    bad["wfo_artifact"] = "artifacts/wfo/bad.json"
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")

    with pytest.raises(TimeframeMismatchError):
        load_validated_strategies([good_path, bad_path], root=tmp_path)


def test_duplicate_strategy_ids_are_rejected(tmp_path: Path) -> None:
    import yaml

    art_dir = tmp_path / "artifacts" / "wfo"
    art_dir.mkdir(parents=True)
    (art_dir / "a.json").write_text(json.dumps(artifact_payload()), encoding="utf-8")
    paths = []
    for name in ("one.yaml", "two.yaml"):
        cfg = config_mapping()
        cfg["wfo_artifact"] = "artifacts/wfo/a.json"
        path = tmp_path / name
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        paths.append(path)
    with pytest.raises(StrategyConfigError, match="duplicate strategy_id"):
        load_validated_strategies(paths, root=tmp_path)


# ---------------------------------------------------------------------------
# Field validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_allocation_pct_must_be_a_valid_share(bad: float) -> None:
    with pytest.raises(StrategyConfigError, match="allocation_pct"):
        StrategyRiskSettings(allocation_pct=bad)


@pytest.mark.parametrize("bad", [0.0, -0.01, 1.01])
def test_risk_pct_must_be_a_valid_fraction(bad: float) -> None:
    with pytest.raises(StrategyConfigError, match="risk_pct"):
        StrategyRiskSettings(risk_pct=bad)


def test_trailing_exit_requires_a_trail_multiplier() -> None:
    cfg = config_mapping()
    cfg["exits"] = dict(cfg["exits"], atr_mult_trail=None)
    with pytest.raises(StrategyConfigError, match="atr_mult_trail"):
        strategy_settings_from_mapping(cfg)


def test_fixed_rr_tolerates_absent_trail_multiplier() -> None:
    cfg = config_mapping()
    cfg["exits"] = {
        "exit_mode": "fixed_rr",
        "atr_mult_sl": 2.0,
        "rr": 2.5,
        "atr_mult_trail": None,
    }
    settings = strategy_settings_from_mapping(cfg)
    assert settings.wfo_critical_params()["atr_mult_trail"] is None


def test_invalid_side_is_rejected() -> None:
    cfg = config_mapping()
    cfg["entry"] = dict(cfg["entry"], side="short_only")
    with pytest.raises(StrategyConfigError, match="side"):
        strategy_settings_from_mapping(cfg)


def test_invalid_exit_mode_is_rejected() -> None:
    cfg = config_mapping()
    cfg["exits"] = dict(cfg["exits"], exit_mode="martingale")
    with pytest.raises(StrategyConfigError, match="exit_mode"):
        strategy_settings_from_mapping(cfg)


def test_non_positive_poll_interval_is_rejected() -> None:
    with pytest.raises(StrategyConfigError, match="poll_interval_s"):
        ExecutionSettings(poll_interval_s=0.0)


def test_unknown_top_level_keys_are_preserved_not_dropped() -> None:
    settings = strategy_settings_from_mapping(config_mapping(notes="hand-tuned"))
    assert settings.extra["notes"] == "hand-tuned"


# ---------------------------------------------------------------------------
# The shipped configs
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIGS = sorted((REPO_ROOT / "configs").glob("*.yaml"))


@pytest.mark.skipif(not SHIPPED_CONFIGS, reason="no shipped configs yet")
@pytest.mark.parametrize(
    "config_path", SHIPPED_CONFIGS, ids=lambda p: Path(p).stem
)
def test_shipped_configs_satisfy_their_wfo_contract(config_path: Path) -> None:
    """Deployable configs validate; quarantined configs fail explicitly."""
    settings = load_strategy_config(config_path)
    artifact = load_wfo_artifact(resolve_artifact_path(settings, root=REPO_ROOT))
    if artifact.deployment_status.upper() != "VALIDATED":
        with pytest.raises(QuarantinedStrategyError):
            load_validated_strategy(config_path, root=REPO_ROOT)
        return
    settings, artifact = load_validated_strategy(config_path, root=REPO_ROOT)
    assert settings.timeframe == artifact.timeframe
    assert settings.symbol == artifact.symbol
    assert settings.architecture == artifact.architecture


@pytest.mark.skipif(not SHIPPED_CONFIGS, reason="no shipped configs yet")
def test_shipped_configs_are_validated_on_4h_not_15m() -> None:
    """Guard the specific regression: nothing shipped may run on 15m."""
    for config_path in SHIPPED_CONFIGS:
        settings = load_strategy_config(config_path)
        assert settings.timeframe == "4h", (
            f"{config_path.name} declares timeframe={settings.timeframe!r}; "
            f"architectures C and D were validated on 4h only"
        )


@pytest.mark.skipif(len(SHIPPED_CONFIGS) < 2, reason="needs 2+ configs")
def test_shipped_allocations_do_not_oversubscribe_the_portfolio() -> None:
    total = sum(
        load_strategy_config(p).risk.allocation_pct for p in SHIPPED_CONFIGS
    )
    assert total <= 1.0 + 1e-9, f"allocations sum to {total}"
