#!/usr/bin/env bash
# Queue of probe conditions (resumable: finished runs with final.pt are skipped,
# interrupted runs continue from last.pt). Runs ONE MPS training at a time and
# waits while another heavy training job (train*.py / realism) is running.
#
# Usage (repo root):
#   bash src/training/gen/probe/run_all.sh real                    # real-only baselines
#   GEN_CACHE=data/gen/probe/cache/tracks \
#     bash src/training/gen/probe/run_all.sh gen                   # transfer conditions
#   ... run_all.sh all                                                  # both phases
# Env: STEPS (default 10000), MINUTES (safety cap, default 45), SEED (default 1).
# Background: nohup bash .../run_all.sh real > data/gen/logs/probe-real.log 2>&1 &
set -euo pipefail

cd "$(dirname "$0")/../../../.."   # repo root
PY=data/.tools/venv/bin/python
P=src/training/gen/probe
RUNS=data/gen/probe/runs
STEPS=${STEPS:-10000}
MINUTES=${MINUTES:-45}
SEED=${SEED:-1}
PHASE=${1:-real}
GEN_CACHE=${GEN_CACHE:-}

# Wait while another heavy training / benchmark process runs (one MPS job at a time).
wait_for_gpu() {
  while pgrep -fl 'train[_a-z0-9]*\.py|realism' | grep -v -E 'pgrep|run_all' > /dev/null; do
    echo "[run_all] $(date +%H:%M) another heavy job is running, waiting 60 s:"
    pgrep -fl 'train[_a-z0-9]*\.py|realism' | grep -v -E 'pgrep|run_all' | cut -c1-160 || true
    sleep 60
  done
}

# run <name> <train_probe args...>: skips finished runs, otherwise trains.
run() {
  local name=$1; shift
  if [[ -f "$RUNS/$name/final.pt" ]]; then echo "[run_all] $name done, skipped"; return; fi
  wait_for_gpu
  echo "[run_all] $(date +%H:%M) start $name"
  $PY $P/train_probe.py --name "$name" --steps "$STEPS" --minutes "$MINUTES" --seed "$SEED" "$@"
}

if [[ "$PHASE" == real || "$PHASE" == all ]]; then
  run real-100 --train real
  run real-025 --train real --real-fraction 0.25
  run real-010 --train real --real-fraction 0.10
fi

GEN_ARGS=()
if [[ "$PHASE" == gen || "$PHASE" == all ]]; then
  if [[ -z "$GEN_CACHE" || ! -f "$GEN_CACHE/splits.json" ]]; then
    echo "[run_all] GEN_CACHE not set or not converted (build_gen_cache.py); skipping gen conditions"
  else
    G=$(basename "$GEN_CACHE")
    GEN_ARGS=(--gen-set "$GEN_CACHE")
    run "gen-$G" --train gen "${GEN_ARGS[@]}"
    run "both-100-$G" --train both --real-fraction 1.0 "${GEN_ARGS[@]}"
    run "g2r-100-$G" --train gen_then_real --real-fraction 1.0 --init "$RUNS/gen-$G/final.pt" "${GEN_ARGS[@]}"
    run "both-010-$G" --train both --real-fraction 0.10 "${GEN_ARGS[@]}"
    run "g2r-010-$G" --train gen_then_real --real-fraction 0.10 --init "$RUNS/gen-$G/final.pt" "${GEN_ARGS[@]}"
    run "both-025-$G" --train both --real-fraction 0.25 "${GEN_ARGS[@]}"
    run "g2r-025-$G" --train gen_then_real --real-fraction 0.25 --init "$RUNS/gen-$G/final.pt" "${GEN_ARGS[@]}"
  fi
fi

# Evaluate every finished run (Harmonix test + generated test split) and summarise.
$PY $P/eval_probe.py --all ${GEN_CACHE:+--gen-set "$GEN_CACHE"}
$PY $P/summarize.py > /dev/null
echo "[run_all] $(date +%H:%M) done -> data/gen/probe/summary.md"
