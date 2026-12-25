#!/bin/bash
# Prepares and labels songs while they are being downloaded; ends when no download runs any more and all is done.
# Every step skips finished songs, so it can be stopped and started at any time (repo root):
#   nohup bash src/training/gen/multitrack/run_all.sh > data/gen/logs/Y-run.log 2>&1 &
PY=data/.tools/venv/bin/python
M=src/training/gen/multitrack
export OMP_NUM_THREADS=1
while true; do
  last=0
  pgrep -f "multitrack/(fetch|archive_scan).py" > /dev/null || last=1 # asked before the pass: nothing new can come after it
  nice $PY $M/catalog.py
  nice $PY $M/prepare.py --workers "${WORKERS:-2}"
  [ $last = 1 ] && break
  sleep 60
done
nice $PY $M/make_labels.py && nice $PY $M/multitrack_data.py && echo "[run] all done"
