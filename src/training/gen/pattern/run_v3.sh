#!/bin/bash
# Round 2 queue (resumable, one MPS job at a time), set v3 = regenerated tracks with the composer's
# tension devices and measured layer loudness. All runs: room / phone-mic augmentation + the live
# model's level normalisation (--augment --agc).
#   prepare    mel cache (probe format) and targets of tracks_v3, tension report
#   v3-gen     generated only
#   v3-mix     from v3-gen: 8 of 16 chunks real, 10 000 steps        (= mix-b under the new conditions)
#   v3-mix-long  from v3-gen: 11 of 16 chunks real, 20 000 steps      (remedy: longer + more real music)
#   v3-base    larger trunk (0.9 M parameters), mixed from the start, 8 of 16 real, 12 000 steps (remedy: bigger model; 20 000 would take 2 h on this Mac)
# Usage (repo root): nohup bash src/training/gen/pattern/run_v3.sh > data/gen/logs/pattern-v3.log 2>&1 &
set -u
cd "$(dirname "$0")/../../../.."
export PATTERN_SET=v3
PY=data/.tools/venv/bin/python
P=src/training/gen/pattern
D=data/gen/pattern
RUNS=$D/runs

# Wait while the generator or another training is running.
wait_free() { while pgrep -f "gen/generate.py|train_pattern.py|train_probe.py" > /dev/null; do sleep 20; done; }

wait_free
if [ ! -f $D/targets_v3/stats.json ]; then
  $PY src/training/gen/probe/build_gen_cache.py --set data/gen/tracks_v3 --name tracks_v3 --out $D/cache --workers 4 || exit 1
  $PY $P/build_targets.py || exit 1
  $PY $P/tension_report.py
fi

run() { # name, minutes cap, then train_pattern.py arguments
  local name=$1 cap=$2; shift 2
  wait_free
  $PY $P/train_pattern.py --name "$name" --minutes "$cap" --augment --agc "$@" || return 1
  [ -f "$RUNS/$name/eval.json" ] || $PY $P/eval_pattern.py --name "$name"
  [ -f "$RUNS/$name/thresholds_real.json" ] || { $PY $P/infer.py --name "$name" --gen-test && $PY $P/calibrate_real.py --run "$name" \
    && $PY $P/real_checks.py --run "$name" --real-thresholds > /dev/null; }
}

run v3-gen 40 --train gen --steps 10000
run v3-mix 40 --train mix --init $RUNS/v3-gen/final.pt --steps 10000
run v3-mix-long 80 --train mix --init $RUNS/v3-gen/final.pt --steps 20000 --n-real 11
run v3-base 100 --train mix --mix-from-scratch --size base --steps 12000
echo "[queue] done"
