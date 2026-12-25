#!/bin/zsh
# Night run of v8: beats of the real songs, then (after the last annotation round) the larger behaviour network and the
# beat network, then packing, evaluation and the viewer. Every step resumes or is skipped when run_v8.sh is started again.
# Usage (repo root): nohup zsh src/training/gen/pattern/run_v8.sh > data/gen/logs/v8.log 2>&1 &
set -e
export PATTERN_SET=v4 PYTORCH_ENABLE_MPS_FALLBACK=1
PY=data/.tools/venv/bin/python; P=src/training/gen/pattern; R=data/gen/pattern/runs
OUT=data/gen/astra-labels/out
ac() { until pmset -g batt | head -1 | grep -q "AC Power"; do sleep 20; done }
if [[ ! -f $R/v8-pattern/last.pt && ! -f $R/v8-pattern/final.pt ]]; then
  ac; $PY $P/beat_teacher.py
  # Training starts when every batch in small/ is annotated and the DJ sets (dj_set.py) are among them, or at 22:15.
  echo "[v8] waiting for the last annotation round"
  until $PY - <<'EOF'
import glob, json, os, sys, time
W = "data/gen/astra-labels/"
done = {os.path.basename(p)[:-5] for p in glob.glob(W + "out/*.json")}
left = [i for p in glob.glob(W + "small/*.json") for i in json.load(open(p)) if i not in done]
sets = bool(glob.glob(W + "small/00*.json"))
sys.exit(0 if (sets and not left) or not "1200" <= time.strftime("%H%M") < "2215" else 1)
EOF
  do sleep 30; done
  sleep 60; ls $OUT/*.json | wc -l
  ac; $PY $P/beat_teacher.py
fi
$PY $P/train_large.py --name v8-pattern --minutes 240
$PY $P/train_grid.py --name v8-grid --minutes 75
$PY $P/make_duo.py --pattern v8-pattern --grid v8-grid --name v8
$PY $P/make_duo.py --pattern v8-pattern --grid v8-grid --suspense --name v8-suspense
$PY $P/listener_eval.py --runs v6 v7 v8
$PY $P/multitrack_eval.py --runs v6 v7 v8
echo "[v8] finished $(date)"
