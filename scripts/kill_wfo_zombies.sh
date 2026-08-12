#!/usr/bin/env bash
# Hunt down and cleanly kill hung WFO / engine.cli optimize processes
# and orphaned multiprocessing fork workers left behind after OOM/deadlock.
set -euo pipefail

PATTERN_PARENTS='engine\.cli optimize|run_wfo_arch_compare'
PATTERN_WORKERS='multiprocessing\.(spawn|resource_tracker)'

echo "=== Matching processes (before) ==="
if pgrep -fl "$PATTERN_PARENTS|$PATTERN_WORKERS" >/dev/null 2>&1; then
  pgrep -fl "$PATTERN_PARENTS|$PATTERN_WORKERS" || true
else
  echo "(none)"
fi

echo
echo "=== TERM parents ==="
pkill -TERM -f 'engine\.cli optimize' 2>/dev/null || true
pkill -TERM -f 'run_wfo_arch_compare' 2>/dev/null || true
sleep 2

echo "=== TERM orphaned multiprocessing workers ==="
pkill -TERM -f 'multiprocessing\.spawn' 2>/dev/null || true
pkill -TERM -f 'multiprocessing\.resource_tracker' 2>/dev/null || true
sleep 2

echo "=== KILL anything still alive ==="
pkill -KILL -f 'engine\.cli optimize' 2>/dev/null || true
pkill -KILL -f 'run_wfo_arch_compare' 2>/dev/null || true
pkill -KILL -f 'multiprocessing\.spawn' 2>/dev/null || true
pkill -KILL -f 'multiprocessing\.resource_tracker' 2>/dev/null || true
sleep 1

echo
echo "=== Matching processes (after) ==="
if pgrep -fl "$PATTERN_PARENTS|$PATTERN_WORKERS" >/dev/null 2>&1; then
  pgrep -fl "$PATTERN_PARENTS|$PATTERN_WORKERS" || true
  echo "WARNING: some processes remain — inspect manually" >&2
  exit 1
fi
echo "(clean)"
