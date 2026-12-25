#!/bin/bash
# Every number of the paper that comes from trained models. Run from the repo root; reports go to data/gen/pattern/report and results/.
set -e
export PATTERN_SET=v4 PYTORCH_ENABLE_MPS_FALLBACK=1
PY=${PY:-data/.tools/venv/bin/python}; P=src/training/gen/pattern; V="v3-mix-long v4.1 v6 v7 v8 v9 t1"
$PY src/training/bench/versions.py                      # tension and changes on 76 real songs, noise ceiling
$PY $P/multitrack_eval.py --runs $V                     # joins and drop-outs on 75 songs with computed marks
$PY $P/rwc.py --eval $V                                 # changes on 21 RWC pieces with marks from the score
$PY $P/delft.py --runs $V                               # tension against expert marks on club music
cp data/gen/pattern/report/{multitrack,delft}.json results/
