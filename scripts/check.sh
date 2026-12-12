#!/usr/bin/env bash
# Local check (Round 2 plan: "once per CI run" == run this before a commit).
#   1. the full pytest suite on the perception interpreter
#   2. the real-ntcore tests and a bridge-path smoke test on a Python with
#      pyntcore (the bridge's 3.12 environment): the bridge starts, sends
#      heartbeats over localhost UDP, and run.py --check sees it.
# Usage: scripts/check.sh [path/to/python-with-pyntcore]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
NTPY=${1:-${NT_PYTHON:-}}
if [[ -z "$NTPY" && -x nt_bridge/.venv/bin/python ]]; then NTPY=nt_bridge/.venv/bin/python; fi

echo "== pytest ($PY)"
"$PY" -m pytest -o addopts="" -q -p no:cacheprovider

if [[ -z "$NTPY" ]]; then
  echo "== SKIPPED bridge smoke test: no Python with pyntcore (run 'cd nt_bridge && uv sync' or pass its python)"
  exit 0
fi
echo "== real-ntcore tests ($NTPY)"
"$NTPY" -m pytest -o addopts="" -q -p no:cacheprovider tests/test_team_topics_ntcore.py tests/test_goal_output_ntcore.py

echo "== bridge smoke test"
PYTHONPATH="$PWD:$PWD/nt_bridge${PYTHONPATH:+:$PYTHONPATH}" "$NTPY" -m nt_bridge --profile frc_7447 --server 127.0.0.1 &
BRIDGE=$!
trap 'kill $BRIDGE 2>/dev/null || true' EXIT
sleep 2
OUT=$("$PY" run.py --profile frc_7447 --check --no-camera-probe 2>&1 || true)
if grep -qE "networktables.bridge .*bridge on udp [0-9]+ is alive" <<<"$OUT"; then
  echo "bridge reachable: OK (no robot is running, so its NT client is not connected; expected)"
else
  echo "$OUT" | grep -n "networktables" || true
  echo "bridge smoke test FAILED"; exit 1
fi
