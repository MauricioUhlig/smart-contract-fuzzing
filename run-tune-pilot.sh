#!/usr/bin/env bash
# Autonomous DivFuzz pilot tuning (24 h) for the homelab.
#
#   ssh divfuzz@192.168.15.21 \
#     'cd smart-contract-fuzzing && nohup setsid ./run-tune-pilot.sh \
#        > results/tuning/pilot-divfuzz/tune.log 2>&1 < /dev/null &'
#
# The script installs Optuna in a dedicated venv, starts the tuning dashboard on
# :8081, then runs utils/tune_divfuzz.py in the foreground (inside the detached
# shell).  It writes DONE/FAILED markers on exit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

STUDY="${STUDY:-pilot-divfuzz}"
STUDY_DIR="$ROOT/results/tuning/$STUDY"
VENV="${VENV:-$HOME/.venvs/divfuzz-tune}"
UV="${UV:-$HOME/.local/bin/uv}"
DASH_PORT="${DASH_PORT:-8081}"

mkdir -p "$STUDY_DIR" "$STUDY_DIR/dashboard" "$STUDY_DIR/logs" "$STUDY_DIR/runs"
rm -f "$STUDY_DIR/DONE" "$STUDY_DIR/FAILED" "$STUDY_DIR/error.txt"

LAUNCH_PID="$STUDY_DIR/launcher.pid"
if [[ -f "$LAUNCH_PID" ]]; then
  old="$(cat "$LAUNCH_PID" 2>/dev/null || true)"
  if [[ -n "${old:-}" ]] && kill -0 "$old" 2>/dev/null; then
    echo "already running (pid $old); refusing to start" >&2
    exit 2
  fi
fi
echo $$ > "$LAUNCH_PID"
trap 'rm -f "$LAUNCH_PID"' EXIT

exec >>"$STUDY_DIR/tune.log" 2>&1

echo "=================================================================="
echo "[$(date -Is)] launcher start  study=$STUDY  host=$(hostname)  nproc=$(nproc)"
echo "repo=$ROOT  venv=$VENV  dashboard=:$DASH_PORT"

fail() {
  echo "[$(date -Is)] FAILED: $*" >&2
  echo "$*" > "$STUDY_DIR/error.txt"
  touch "$STUDY_DIR/FAILED"
  exit 1
}

# --- preflight -------------------------------------------------------------
[[ -f utils/tune_divfuzz.py ]] || fail "utils/tune_divfuzz.py missing"
[[ -f utils/tuning_dashboard.py ]] || fail "utils/tuning_dashboard.py missing"
[[ -f utils/result-pilot-tune.json ]] || fail "utils/result-pilot-tune.json missing"
[[ -f utils/result-pilot-validate.json ]] || fail "utils/result-pilot-validate.json missing"
[[ -d dataset/pilot ]] || fail "dataset/pilot missing"
command -v docker >/dev/null || fail "docker not found"
docker info >/dev/null 2>&1 || fail "docker daemon not reachable"
docker image inspect divfuzz:latest >/dev/null 2>&1 || fail "divfuzz:latest image missing (run docker compose build)"
nproc | grep -qE '^[4-9][0-9]*$' || echo "WARNING: only $(nproc) CPU(s); 4 parallel runs may oversubscribe"
free_gb="$(df -Pk "$ROOT" | awk 'NR==2 {print int($4/1024/1024)}')"
(( free_gb >= 5 )) || fail "not enough disk space (${free_gb}G free, need >=5G)"
echo "[$(date -Is)] preflight ok (disk ${free_gb}G free)"

# --- python / optuna -------------------------------------------------------
ensure_uv() {
  if [[ -x "$UV" ]]; then return 0; fi
  if command -v uv >/dev/null 2>&1; then UV="$(command -v uv)"; return 0; fi
  echo "[$(date -Is)] uv not found; installing user-local uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh || return 1
  UV="$HOME/.local/bin/uv"
  [[ -x "$UV" ]]
}

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "[$(date -Is)] creating venv $VENV"
  if ! python3 -m venv "$VENV" >/dev/null 2>&1; then
    rm -rf "$VENV"
    ensure_uv || fail "uv unavailable and python3 -m venv failed (install python3-venv?)"
    "$UV" venv "$VENV" --python 3.12 || fail "uv venv failed"
  fi
fi
if ! "$VENV/bin/python" -c 'import optuna, numpy, scipy' >/dev/null 2>&1; then
  echo "[$(date -Is)] installing optuna numpy scipy into $VENV"
  if ensure_uv; then
    "$UV" pip install --python "$VENV/bin/python" --quiet optuna numpy scipy       || fail "uv pip install optuna/numpy/scipy failed (no network?)"
  else
    "$VENV/bin/python" -m pip install --quiet --upgrade pip || fail "pip upgrade failed (no network?)"
    "$VENV/bin/python" -m pip install --quiet optuna numpy scipy       || fail "pip install optuna/numpy/scipy failed (no network?)"
  fi
fi
"$VENV/bin/python" -c 'import optuna; print("optuna", optuna.__version__)' || fail "optuna import failed"

# --- dashboard -------------------------------------------------------------
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${DASH_PORT}$"; then
  echo "[$(date -Is)] dashboard port $DASH_PORT already in use; leaving it as is"
else
  echo "[$(date -Is)] starting tuning dashboard on :$DASH_PORT"
  nohup setsid "$VENV/bin/python" utils/tuning_dashboard.py \
    --study "$STUDY" --port "$DASH_PORT" \
    >>"$STUDY_DIR/dashboard/dashboard.log" 2>&1 < /dev/null &
  echo $! > "$STUDY_DIR/dashboard/dashboard.pid"
  sleep 2
fi

# --- tuning ----------------------------------------------------------------
echo "[$(date -Is)] starting tuner"
set +e
"$VENV/bin/python" utils/tune_divfuzz.py \
  --study "$STUDY" \
  --train-config utils/result-pilot-tune.json \
  --validation-config utils/result-pilot-validate.json \
  --base-path dataset/pilot/ \
  --processes 4 \
  --screening-trials 300 \
  --screening-hours 16 \
  --refine-top 10 \
  --refine-budget 300 \
  --refine-seeds 3 \
  --validate-top 3 \
  --validate-budget 600 \
  --validate-seeds 5 \
  --total-hours 24
rc=$?
set -e

if [[ $rc -eq 0 ]]; then
  echo "[$(date -Is)] tuner finished ok"
  touch "$STUDY_DIR/DONE"
else
  echo "[$(date -Is)] tuner exited rc=$rc" >&2
  echo "tune_divfuzz.py exited rc=$rc" > "$STUDY_DIR/error.txt"
  touch "$STUDY_DIR/FAILED"
fi
exit "$rc"
