#!/usr/bin/env bash
# Run optimize unit tests, stamp the pytest summary into reports/wfo_run.log,
# then execute the BTC/USDT 4h WFO architecture comparison.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

REPORT_DIR="${REPORT_DIR:-reports}"
LOG_FILE="${REPORT_DIR}/wfo_run.log"
mkdir -p "$REPORT_DIR"

PYTEST_OUT="$(mktemp)"
trap 'rm -f "$PYTEST_OUT"' EXIT

set +e
"$PYTHON" -m pytest tests/test_optimize.py -q --tb=line >"$PYTEST_OUT" 2>&1
PYTEST_RC=$?
set -e

# Prefer the session summary line (e.g. "31 passed in 2.13s"); fall back to last non-empty line.
SUMMARY="$(
  grep -E '[0-9]+ (passed|failed|error|skipped|xfailed|xpassed)' "$PYTEST_OUT" \
    | grep -E 'passed|failed|error|skipped' \
    | tail -n 1 \
    || true
)"
if [[ -z "$SUMMARY" ]]; then
  SUMMARY="$(grep -v '^[[:space:]]*$' "$PYTEST_OUT" | tail -n 1 || true)"
fi
SUMMARY="$(echo "$SUMMARY" | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//')"

{
  echo "======== WFO run preflight ========"
  echo "pytest: tests/test_optimize.py"
  echo "pytest_summary: ${SUMMARY}"
  echo "==================================="
  echo
  cat "$PYTEST_OUT"
  echo
} >"$LOG_FILE"

if [[ "$PYTEST_RC" -ne 0 ]]; then
  echo "pytest failed (exit ${PYTEST_RC}); see ${LOG_FILE}" >&2
  exit "$PYTEST_RC"
fi

echo "pytest_summary: ${SUMMARY}"

DEFAULT_ARGS=(
  optimize
  --strategy donchian_atr
  --symbol BTC/USDT
  --timeframe 4h
  --days 3000
  --wf-split 0.6
  --n-folds 5
  --stage-top 200
  --top 10
  --n-jobs 4
  --compare-architectures
  --report-dir "$REPORT_DIR"
  --parquet-dir data/parquet
)

# Extra args after -- replace/append onto the optimize CLI.
if [[ "${1:-}" == "--" ]]; then
  shift
  EXTRA=("$@")
else
  EXTRA=("$@")
fi

{
  echo "======== WFO optimize start ========"
  echo "cmd: $PYTHON -u -m engine.cli ${DEFAULT_ARGS[*]} ${EXTRA[*]:-}"
  echo "===================================="
  echo
} >>"$LOG_FILE"

set +e
"$PYTHON" -u -m engine.cli "${DEFAULT_ARGS[@]}" "${EXTRA[@]}" 2>&1 | tee -a "$LOG_FILE"
WFO_RC=${PIPESTATUS[0]}
set -e

exit "$WFO_RC"
