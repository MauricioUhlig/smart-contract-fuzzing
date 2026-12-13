#!/usr/bin/env bash
# Second DivFuzz tuning round: variant=full, no zero weights.
# Reuses the round-1 screening, refines top full candidates + neighbours at 300 s,
# validates the top 3 at 600 s on the 3 large curated contracts.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

STUDY="${STUDY:-pilot-divfuzz-full}"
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
echo "[$(date -Is)] round2 launcher start  study=$STUDY  host=$(hostname)  nproc=$(nproc)"
echo "repo=$ROOT  venv=$VENV  dashboard=:$DASH_PORT  round1=results/tuning/pilot-divfuzz"

fail() {
  echo "[$(date -Is)] FAILED: $*" >&2
  echo "$*" > "$STUDY_DIR/error.txt"
  touch "$STUDY_DIR/FAILED"
  exit 1
}

[[ -f utils/tune_round2.py ]] || fail "utils/tune_round2.py missing"
[[ -f utils/result-pilot-tune.json ]] || fail "utils/result-pilot-tune.json missing"
[[ -f utils/result-large-check.json ]] || fail "utils/result-large-check.json missing"
[[ -f results/tuning/pilot-divfuzz/trials.csv ]] || fail "round-1 trials.csv missing"
[[ -d online-datasets/smartbugs-curated/dataset ]] || fail "curated dataset missing"
command -v docker >/dev/null || fail "docker not found"
docker info >/dev/null 2>&1 || fail "docker daemon not reachable"
docker image inspect divfuzz:latest >/dev/null 2>&1 || fail "divfuzz:latest image missing"
free_gb="$(df -Pk "$ROOT" | awk 'NR==2 {print int($4/1024/1024)}')"
(( free_gb >= 5 )) || fail "not enough disk space (${free_gb}G free)"
echo "[$(date -Is)] preflight ok (disk ${free_gb}G free)"

ensure_uv() {
  if [[ -x "$UV" ]]; then return 0; fi
  if command -v uv >/dev/null 2>&1; then UV="$(command -v uv)"; return 0; fi
  curl -LsSf https://astral.sh/uv/install.sh | sh || return 1
  UV="$HOME/.local/bin/uv"
  [[ -x "$UV" ]]
}

if [[ ! -x "$VENV/bin/python" ]]; then
  if ! python3 -m venv "$VENV" >/dev/null 2>&1; then
    rm -rf "$VENV"
    ensure_uv || fail "uv unavailable and python3 -m venv failed"
    "$UV" venv "$VENV" --python 3.12 || fail "uv venv failed"
  fi
fi
if ! "$VENV/bin/python" -c 'import optuna, numpy, scipy' >/dev/null 2>&1; then
  if ensure_uv; then
    "$UV" pip install --python "$VENV/bin/python" --quiet optuna numpy scipy || fail "uv pip install failed"
  else
    "$VENV/bin/python" -m pip install --quiet --upgrade pip || fail "pip upgrade failed"
    "$VENV/bin/python" -m pip install --quiet optuna numpy scipy || fail "pip install failed"
  fi
fi
"$VENV/bin/python" -c 'import optuna; print("optuna", optuna.__version__)' || fail "optuna import failed"

# Replace the tuning dashboard (keep round 1 state; selector will list both).
if command -v ss >/dev/null 2>&1; then
  pid="$(ss -ltnp 2>/dev/null | awk '/:'"$DASH_PORT"' / {print}' | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)"
else
  pid=""
fi
if [[ -n "${pid:-}" ]]; then
  echo "[$(date -Is)] stopping old dashboard pid=$pid on :$DASH_PORT"
  kill "$pid" 2>/dev/null || true
  sleep 2
fi
echo "[$(date -Is)] starting tuning dashboard on :$DASH_PORT (study $STUDY)"
nohup setsid "$VENV/bin/python" utils/tuning_dashboard.py \
  --study "$STUDY" --port "$DASH_PORT" \
  >>"$STUDY_DIR/dashboard/dashboard.log" 2>&1 < /dev/null &
echo $! > "$STUDY_DIR/dashboard/dashboard.pid"
sleep 2

echo "[$(date -Is)] starting round2 tuner"
set +e
"$VENV/bin/python" utils/tune_round2.py \
  --study "$STUDY" \
  --seed-csv results/tuning/pilot-divfuzz/trials.csv \
  --train-config utils/result-pilot-tune.json \
  --validation-config utils/result-large-check.json \
  --base-path dataset/pilot/ \
  --validation-base-path online-datasets/smartbugs-curated/dataset/ \
  --processes 4 \
  --refine-budget 300 \
  --refine-seeds 3 \
  --validate-top 3 \
  --validate-budget 600 \
  --validate-seeds 5 \
  --total-hours 9
rc=$?
set -e

if [[ $rc -eq 0 ]]; then
  echo "[$(date -Is)] round2 finished ok"
  touch "$STUDY_DIR/DONE"
else
  echo "[$(date -Is)] round2 exited rc=$rc" >&2
  echo "tune_round2.py exited rc=$rc" > "$STUDY_DIR/error.txt"
  touch "$STUDY_DIR/FAILED"
fi
exit "$rc"
