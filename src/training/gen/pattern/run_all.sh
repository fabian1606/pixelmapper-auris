#!/bin/bash
# Resumable queue of the pattern-model runs (one MPS job at a time):
#   gen-a   generated only
#   mix-b   from gen-a: every batch half Harmonix (beat/downbeat/boundary only) + half generated (all heads)
#   real-c  from gen-a: Harmonix only (control: how much do the new heads forget without generated batches)
#   look-d  generated only with 1 s of look-ahead (diagnostic upper bound, not a live model)
# Finished runs are skipped (final.pt), interrupted ones continue from last.pt; each run is evaluated.
# Usage (repo root): nohup bash src/training/gen/pattern/run_all.sh > data/gen/logs/pattern-queue.log 2>&1 &
set -u
cd "$(dirname "$0")/../../../.."
PY=data/.tools/venv/bin/python
P=src/training/gen/pattern
RUNS=data/gen/pattern/runs
STEPS=${STEPS:-10000}

# Wait while another training of this package or the probe is running.
wait_free() { while pgrep -f "train_pattern.py|train_probe.py" > /dev/null; do sleep 20; done; }

run() { # name, then train_pattern.py arguments
  local name=$1; shift
  wait_free
  $PY $P/train_pattern.py --name "$name" --steps "$STEPS" "$@" || return 1
  [ -f "$RUNS/$name/eval.json" ] || $PY $P/eval_pattern.py --name "$name"
}

run gen-a --train gen
run mix-b --train mix --init $RUNS/gen-a/final.pt
run real-c --train real --init $RUNS/gen-a/final.pt
run look-d --train gen --lookahead 21
echo "[queue] done"
