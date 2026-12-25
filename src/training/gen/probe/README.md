# Transfer probe (workstream T)

Question: does a small **causal** model trained on generated music work on real
music with human labels? Measured as in Zehren et al. (2407.19823): train the
same probe on real only / generated only / real + generated / generated
pretrain → real fine-tune and evaluate all of them on the **Harmonix test
split** (91 tracks, human beat / downbeat / section annotations).

## Pieces

| file | purpose |
|---|---|
| `build_gen_cache.py` | generated set (`<set>/<track_id>/mix.flac + labels.json`) → Harmonix cache format (`data/gen/probe/cache/<set>/`), level calibration vs Harmonix |
| `gen_labels.py` | labels.json → beat / downbeat / boundary times → impulse frames |
| `make_fixture.py` | tiny click-track set in the generator layout (pipeline test) |
| `probe_model.py` | `ProbeNet`: train/model.py `LiveNet` "tiny" trunk (98 k params, 59.5 s receptive field), 3 heads |
| `probe_loss.py` | beat / downbeat / boundary terms of train/losses.py (same targets, pos weights, weights) |
| `probe_data.py` | cache loading (train/data.py), real-fraction subsets, multi-pool chunk sampler |
| `probe_metrics.py`, `probe_eval_core.py` | per-track counts with train/metrics.py functions, bootstrap CIs |
| `train_probe.py` | one condition (`--train real|gen|both|gen_then_real`) |
| `eval_probe.py` | Harmonix test + generated test split → `runs/<name>/eval_<target>.json` |
| `summarize.py` | `data/gen/probe/summary.md` |
| `run_all.sh` | resumable queue of all conditions |
| `test_probe.py` | causality, label parsing, metrics, subsets |

## Design decisions

- **Mel front end**: `features.audio_to_logmel` of train/features.py, i.e. the
  exact Harmonix pipeline (mono mean, resampy-kaiser_best resampling to 22050 Hz,
  centred STFT 2048 / hop 1024, Slaney mel 80, log1p), offline, **no AGC** and no
  per-track normalisation. A fixed gain for the whole set is possible
  (`--gain-db`); `--calibrate` measures the level offset vs Harmonix and suggests
  one when |offset| > 3 dB (see `cache/<set>/calibration.md`).
- **Labels**: beats / downbeats / sections from `score.json` (Score.to_dict(), authoritative while LABELS.md is in flux; falls back to `labels.json`) times, frame = round(t · FPS)
  (train/labels.py `_impulses`); boundaries = section starts with t > 0.25 s and
  < end − 0.25 s (Harmonix rule: excluding t=0 and `end`). The generator's
  `frames_hx.npz` is only cross-checked (`build.json: frames_hx_mismatch_tracks`).
  state / tension / energy / bars_to_drop are placeholders (not trained).
- **Splits**: Harmonix `train/cache/splits.json` exactly (test = held out, never
  loaded for training). Generated sets: train/data.py hash rule on the track id
  (80/10/10), stable as the set grows.
- **Equal budgets**: every condition runs `STEPS` optimiser steps (default
  10 000 ≈ 11 min on the M3 Pro, batch 16 × 1024–2048 frames), seed 1, AdamW lr
  2e-3, 300 warmup steps, cosine to 2 %. `gen_then_real` = the gen-only run's
  final weights + `STEPS` fine-tune steps on real (same real budget as the
  real-only baseline, plus the pretraining). `both` mixes per chunk 50 % real /
  50 % generated (`--gen-weight`), so it sees half as many real chunks as
  real-only.
- **No checkpoint selection**: final weights are evaluated. Selecting on
  Harmonix val would leak real labels into the gen-only condition. Harmonix val
  and generated val pooled F are logged every 1000 steps (`log.jsonl`) to see
  over-fitting (notably for 10 % real).
- **Augmentation**: no mic/room augmentation (clean domain on both sides);
  tempo ±8 % (train/augment.py `resample_time`) for every condition
  (`--tempo-range 0` disables).
- **Metrics** (train/metrics.py functions, same thresholds): beat F and
  downbeat F (±2 frames ≈ ±93 ms), boundary F at ±0.5 s and ±3 s (peaks ≥ 0.4,
  min distance 2 s). Reported: mean per-track F with 95 % percentile bootstrap
  CI over tracks (2000 resamples), pooled F in parentheses (= train.py
  numbers), and paired bootstrap deltas vs the real-only run of the same real
  fraction.

## Commands (repo root)

```bash
PY=data/.tools/venv/bin/python
# 1. real-only baselines (100 %, 25 %, 10 % of Harmonix train)
nohup bash src/training/gen/probe/run_all.sh real > data/gen/logs/probe-real.log 2>&1 &
# 2. convert a generated set (+ level calibration)
$PY src/training/gen/probe/build_gen_cache.py --set data/gen/tracks --workers 4 --calibrate
# 3. transfer conditions (gen, both, gen_then_real at 100 / 10 / 25 % real), eval, summary
GEN_CACHE=data/gen/probe/cache/tracks nohup bash src/training/gen/probe/run_all.sh gen \
  > data/gen/logs/probe-gen.log 2>&1 &
# single pieces
$PY src/training/gen/probe/train_probe.py --train real --real-fraction 0.1 --name real-010 --steps 10000
$PY src/training/gen/probe/eval_probe.py --all --gen-set data/gen/probe/cache/tracks
$PY src/training/gen/probe/summarize.py
$PY -m pytest src/training/gen/probe -q
# pipeline test without generated data
$PY src/training/gen/probe/make_fixture.py --n 12
$PY src/training/gen/probe/build_gen_cache.py --set data/gen/probe/fixture/tracks --name fixture --calibrate
```

`run_all.sh` is resumable (finished runs skipped, interrupted runs continue
from `last.pt`) and waits while another `train*.py` / `realism` job runs.
Env: `STEPS`, `MINUTES` (safety cap, default 45; the budget is the step count), `SEED`.

## Reading the results

`data/gen/probe/summary.md`:
1. **Harmonix test** table — the number that counts. Transfer gap =
   real-only minus gen-only. Downbeat F is the most pattern-dependent metric;
   beat F transfers most easily (onsets).
2. **Paired Δ vs real-only** — a CI that excludes 0 means generated data
   helped (> 0) or hurt (< 0) at that real-data amount. Expect help, if any,
   mainly at 10 % / 25 % real (low-data regime) and for gen_then_real.
3. **In-domain** (generated test split) — usually much higher than on
   Harmonix; a large in-domain/real gap with a small real-only gap means the
   generated music is easier / different, not that the probe is bad.

## Caveats

- Section boundaries are defined differently: Harmonix annotators mark
  functional sections (verse / chorus / bridge …), the generator marks its
  arrangement sections (often 8/16-bar blocks, intros, builds, drops). Boundary
  F mixes "detects changes" with "agrees on what counts as a section"; ±3 s is
  the more robust number.
- Harmonix is mostly pop / rock / hip-hop / EDM with mostly 4/4 meter, the
  generator's genre mix differs; per-genre breakdowns are not reported.
- One seed per condition; CIs cover test-track sampling, not training noise.
- Fixed thresholds (0.5 / 0.5 / 0.4) of metrics.py; a model trained on another
  domain may be mis-calibrated, so part of the gap can be threshold shift.
- Harmonix mels come from the dataset's own melspecs (librosa 0.7), generated
  mels from features.py, which reproduces that pipeline (EVAL.md: residual
  differences in the top bands from resampling).

## Results so far (2026-12-19)

Real-only baselines, Harmonix test (91 tracks), mean per-track F [95 % CI],
10 000 steps each (13–21 min wall clock on a shared M3 Pro):

| condition | beat F | downbeat F | bnd F ±0.5 s | bnd F ±3 s |
|---|---|---|---|---|
| real 100 % (730 tracks, 45 h) | 0.890 [0.863, 0.915] | 0.739 [0.691, 0.785] | 0.384 [0.353, 0.416] | 0.503 [0.478, 0.529] |
| real 25 % (182 tracks) | 0.876 [0.848, 0.904] | 0.655 [0.604, 0.706] | 0.266 [0.236, 0.297] | 0.477 [0.450, 0.503] |
| real 10 % (73 tracks, 4.8 h) | 0.847 [0.815, 0.878] | 0.549 [0.499, 0.602] | 0.188 [0.164, 0.214] | 0.408 [0.377, 0.438] |

Downbeat F and boundary F ±0.5 s depend most on the amount of real data, so
they are where generated data can show a benefit.

Smoke set (6 generated tracks, `cache/smoke`), real→generated direction: the
real-100 probe reaches beat 0.86 / downbeat 0.73 / bnd ±3 s 0.43 on generated
tracks (dnb weakest: beat 0.69, downbeat 0.47) — generated beats/downbeats are
recognisable to a model that has only heard real music.

Level calibration on the smoke set (`cache/smoke/calibration.md`): broadband
track level matches Harmonix (median −0.3 dB, AGC level measure), so no gain
is applied; the spectral shape is tilted (gen ≈ +5…10 dB more low end in bands
0–10 and ≈ −4…−6 dB in bands 50–70 relative to the frame mean; shape corr
0.97, residual rms 4.8 dB). The band-median "level offset" of −7.6 dB is this
tilt, not a gain difference.

Section-start convention: Harmonix (train/labels.py) counts every section
start with t > 0 as a boundary (23 % of Harmonix tracks have one in the first
2 s); the converter does the same for generated tracks (first section at the
first beat, 0.05–0.9 s), while the generator's `frames_hx.npz` omits the first
section start — this is the only `frames_hx` mismatch on the smoke set (beats
and downbeats agree exactly).
