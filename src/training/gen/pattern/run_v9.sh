#!/bin/zsh
# Night run after v8, as the user laid it out: first made-up tracks, then real music; a big model that hears the whole song (t1), and the
# live network (v9) distilled from it.
#   1. t1: 35 % of the time mostly generated tracks, then mostly real music
#   2. t1 labels the songs of fma_more.py, but only if it clearly beats v8 on the validation songs (distill.py, gate)
#   3. v9: live network on generated + annotated + stem songs + RWC, and the songs t1 has labelled (without them when the gate says no)
# Starts on the charger from 20:00 on; NOW=1 starts at once (on the charger). Resumes when started again.
# Usage (repo root): nohup zsh src/training/gen/pattern/run_v9.sh > data/gen/logs/v9.log 2>&1 &
set -e
export PATTERN_SET=v4 PYTORCH_ENABLE_MPS_FALLBACK=1
PY=data/.tools/venv/bin/python; P=src/training/gen/pattern; FLAG=data/gen/logs/v9.now
[[ -n "$NOW" ]] && touch $FLAG
if [[ ! -f $FLAG ]]; then
  echo "[v9] waiting for 20:00"
  until [[ -f $FLAG || $(date +%H) -ge 20 ]]; do sleep 30; done
  touch $FLAG
fi
$PY $P/train_large.py --both-ways --name t1 --minutes 240 --steps 28000 --first-synthetic 0.35 --n-real 11 --rwc 0.2
TAUGHT=()
if $PY $P/distill.py --teacher t1 --against v8-pattern; then TAUGHT=(--taught t1 --n-real 11); fi
$PY $P/train_large.py --name v9-pattern --minutes 180 --teacher v8-pattern --first-synthetic 0.25 --rwc 0.15 $TAUGHT
$PY $P/make_duo.py --pattern v9-pattern --grid v8-grid --name v9
$PY $P/listener_eval.py --runs v8 v9 t1
$PY $P/multitrack_eval.py --runs v8 v9 t1
$PY $P/rwc.py --eval v8 v9 t1
echo "[v9] finished $(date)"
