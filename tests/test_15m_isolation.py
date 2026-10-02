"""Enforced proof that the 15m track imports no 4h strategy code.

This is the mechanical half of the isolation contract in
``architectures_15m/README.md``. The prose there states the intent; these tests
fail the build if the intent is violated, which is the only version that survives
a future refactor.

Three independent checks, because each catches something the others miss:

1. **Static** — parse every module's AST and inspect its import statements. Catches
   an import that a lazy code path would never execute.
2. **Runtime** — import the whole package in a subprocess and diff ``sys.modules``.
   Catches an import performed dynamically (``importlib``, ``__import__``) that the
   AST walk cannot see.
3. **Path** — assert no 15m path resolves inside a 4h-owned path, and that no
   module string-references a 4h state file.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "architectures_15m"
SCRIPT_PATH = ROOT / "scripts" / "run_wfo_batch_15m.py"

#: Top-level packages the 15m track owns or may freely use. ``engine`` is absent
#: by design; so is ``data``.
ALLOWED_TOP_LEVEL = {
    "architectures_15m",
    # Third-party and stdlib.
    "numpy",
    "pandas",
    "numba",
    "pyarrow",
    "requests",
    "pytest",
}

#: Packages that must never appear. ``engine`` is the 4h system in its entirety.
#: ``data`` is listed because its symbol registry declares ``min_timeframe: 4h``
#: on every crypto entry — a timeframe-specific constant baked in from the 4h
#: system, which the isolation carve-out for "generic audited utilities"
#: explicitly does not cover.
FORBIDDEN_TOP_LEVEL = {"engine", "data", "configs"}


def _python_files() -> list[Path]:
    files = sorted(PACKAGE_DIR.rglob("*.py"))
    assert files, f"no modules found under {PACKAGE_DIR}"
    return files + [SCRIPT_PATH]


def _imported_top_levels(path: Path) -> set[str]:
    """Top-level module names imported by one file, from its AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            # `level > 0` is a relative import — inside this package by definition.
            if node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return found


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: p.name)
def test_no_forbidden_static_imports(path: Path) -> None:
    """No module imports the 4h engine, the shared data layer, or 4h configs."""
    offending = _imported_top_levels(path) & FORBIDDEN_TOP_LEVEL
    assert not offending, (
        f"{path.relative_to(ROOT)} imports {sorted(offending)}. The 15m track must "
        f"not depend on 4h strategy, signal, regime, or config code. If a genuinely "
        f"generic utility is needed, copy it in with an audit note confirming it "
        f"carries no timeframe-specific constant or lookback assumption."
    )


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: p.name)
def test_only_expected_third_party_imports(path: Path) -> None:
    """Flag any *new* first-party dependency, not just the known-bad ones.

    A blocklist only catches what it already knows about. This assertion fails on
    any import that is neither stdlib nor on the allow-list, so a future edge case
    (a new sibling package, a vendored 4h helper under another name) surfaces as a
    test failure that has to be justified rather than passing silently.
    """
    unexpected = {
        name
        for name in _imported_top_levels(path)
        if name not in ALLOWED_TOP_LEVEL and name not in sys.stdlib_module_names
    }
    assert not unexpected, (
        f"{path.relative_to(ROOT)} imports unrecognized top-level module(s) "
        f"{sorted(unexpected)}. Add it to ALLOWED_TOP_LEVEL only after confirming it "
        f"is not 4h strategy code."
    )


def test_no_engine_module_loaded_at_runtime() -> None:
    """Import the package in a clean subprocess; no ``engine.*`` may appear.

    Covers dynamic imports the AST walk cannot see. A subprocess is required
    because the pytest session itself imports the 4h engine for other tests, so
    ``sys.modules`` in-process is already polluted and would make this vacuous.
    """
    program = (
        "import sys, json;"
        "import architectures_15m, architectures_15m.paths, architectures_15m.params,"
        "architectures_15m.costs, architectures_15m.thresholds,"
        "architectures_15m.features, architectures_15m.metrics,"
        "architectures_15m.backtest, architectures_15m.wfo,"
        "architectures_15m.leakage, architectures_15m.quality,"
        "architectures_15m.data_access;"
        "print(json.dumps(sorted(m for m in sys.modules"
        " if m.split('.')[0] in ('engine', 'configs'))))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, (
        f"importing the 15m package failed:\n{completed.stderr}"
    )
    loaded = json.loads(completed.stdout.strip().splitlines()[-1])
    assert loaded == [], f"4h modules were loaded at runtime: {loaded}"


def test_paths_are_disjoint_from_4h_state() -> None:
    """Every 15m path lives outside every 4h-owned path."""
    from architectures_15m import paths

    # Raises on collision; call explicitly so the failure is attributed here.
    paths.assert_isolated_from_4h()

    for owned in paths._OWNED_PATHS:
        for forbidden in paths._FORBIDDEN_4H_PATHS:
            assert owned != forbidden
            assert forbidden not in owned.parents


def test_quarantined_legacy_run_is_forbidden() -> None:
    """``data/untested_15m_run`` must be on the forbidden list.

    It is named "15m" but is a quarantined artifact from a legacy paper path whose
    candle timeframe is not trusted, so a future "find the 15m data" glob could
    plausibly pick it up. Nothing in this track may read it, and no report may
    cite it as performance.
    """
    from architectures_15m import paths

    assert ROOT / "data" / "untested_15m_run" in paths._FORBIDDEN_4H_PATHS


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: p.name)
def test_no_hardcoded_4h_state_paths(path: Path) -> None:
    """No module string-references 4h state, even outside an import."""
    text = path.read_text(encoding="utf-8")
    for needle in ('"data/paper_state.json"', '"data/risk_state.json"', '"artifacts/wfo"'):
        assert needle not in text, (
            f"{path.relative_to(ROOT)} references 4h state {needle}"
        )


def test_thresholds_are_a_separate_object_from_4h() -> None:
    """The 15m gate must not be the same loaded instance as the 4h one.

    The requirement is a separate object, not merely separate numbers — sharing an
    instance would mean a change on either track silently moved the other's bar.
    """
    from engine import optimize as engine_optimize

    from architectures_15m.thresholds import GATE, LEAKAGE

    assert GATE is not getattr(engine_optimize, "GATE", None)
    assert LEAKAGE is not getattr(engine_optimize, "LEAKAGE", None)
    assert type(GATE).__module__ == "architectures_15m.thresholds"
    assert type(LEAKAGE).__module__ == "architectures_15m.thresholds"


def test_15m_gate_is_no_looser_than_4h() -> None:
    """Where the two gates overlap, 15m may be tighter but never looser.

    This is the automated form of the non-negotiable rule. It reads the 4h
    constants for comparison only — importing them into a *test* is not a
    production dependency, and this is the one place the comparison can be made.
    """
    from engine import optimize as engine_optimize

    from architectures_15m.thresholds import GATE

    assert GATE.effective_min_oos_trades >= engine_optimize.MIN_OOS_TRADES
    assert GATE.max_oos_drawdown_pct <= engine_optimize.MAX_OOS_DRAWDOWN_PCT
    assert GATE.min_stability_frac >= engine_optimize.MIN_STABILITY_FRAC
    assert GATE.min_expectancy_r >= 0.0
