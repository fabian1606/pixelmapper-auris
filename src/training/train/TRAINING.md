# Autopilot live model: model and training

Data locations, cache format and model I/O are fixed in `CONTRACT.md`. This
document covers the model, augmentation, losses, metrics and how to train.
All commands run from the repo root with
`PY=data/.tools/venv/bin/python`.

## Files

| file | purpose |
|---|---|
| `model.py` | `build_model(size)`, causal two-rate TCN with explicit streaming state |
| `data.py` | loads the cache into RAM, splits, random chunk batches, full-track eval batches, state class weights |
| `augment.py` | GPU mic/room/PA augmentation on log1p mel, tempo resampling of mel + labels |
| `losses.py` | multi-task loss (`LiveLoss`, `LossConfig`) |
| `metrics.py` | peak picking, event F-measures, state F1 / confusion, drop detection, MAEs, composite score |
| `train.py` | training loop, checkpoints, metrics.jsonl, test report |
| `test_model.py` | causality, receptive field, streaming equivalence, augmentation, losses, metrics, end-to-end smoke run on a synthetic cache |

Run the tests: `$PY src/training/train/test_model.py` (no pytest needed).

## Model

```
log1p mel (B, T, 80)
 -> BatchNorm over bands (folds into the next conv)
 -> 2D stem: 2 x [causal Conv2d 3(freq) x 3(time), ELU, MaxPool freq /2] -> (S, 20 bands)
 -> concat(stem, raw bands) -> 1x1 Conv1d -> C           (frame rate)
 -> fast TCN: 7 residual blocks, causal k=3, dilations 1..64   (beats, downbeats)
 -> causal block mean x8 (slow frame k = frames 8k..8k+7)
 -> slow TCN: 6 residual blocks, causal k=3, dilations 1..32   (state, tension, drop)
 -> sample-and-hold upsampling: frame t uses slow block (t+1)//8 - 1
 -> heads: concat(fast, slow) -> 1x1 conv -> ELU -> 1x1 conv -> 11 channels
```

Residual block: causal dilated Conv1d -> BatchNorm -> ELU -> Dropout1d -> 1x1
Conv1d -> + skip. Only Conv1d/Conv2d, BatchNorm, ELU, MaxPool2d (frequency),
mean over time blocks, `index_select` and sigmoid — no recurrence.

| size | params | C fast / slow | receptive field |
|---|---|---|---|
| tiny | 98 k | 40 / 40 | 1281 frames = 59.5 s |
| small | 303 k | 64 / 80 | 1281 frames = 59.5 s |
| base | 879 k | 112 / 136 | 1281 frames = 59.5 s |

The fast trunk alone sees 263 frames (12.2 s ≈ 6 bars at 120 BPM) for
beat/downbeat; the slow branch extends the field to ~60 s ≈ 30 bars at
120 BPM for state, tension, bars_to_drop. Receptive field formula
(`LiveNet.receptive_field`): `1 + 4 + 2·Σd_fast + 8·2·Σd_slow + 14`.

Outputs (`split_heads`): `beat`, `downbeat`, `boundary` logits (B, T);
`state` logits (B, T, 5); `tension`, `energy` sigmoid 0..1; `bars_to_drop`
`16 · sigmoid` in bars (meaningful only while in a build-up).

### Streaming

Every causal layer reads its left context from a state dict and writes the
new tail back (`model(x, state, return_state=True)`): conv buffers
(`(k-1)·d` frames per conv), the pooling remainder (< 8 frames), the newest
slow output and the absolute frame counter. `model(x)` starts from the zero
state; the zero buffers are the same zero padding a one-shot run uses, so
chunked streaming (any chunk sizes, down to 1 frame) equals one-shot
inference (`test_streaming_equivalence`, `stream_infer` helper). For Rust /
tract either reimplement these buffers (one step = 8 frames is convenient:
exactly one slow frame per step) or use tract's pulse transform.

Note: the stream state is not "silence history" exactly: the stem buffers hold
the *normalised* input and start at zero, as in training. Training chunks also
start from the zero state, so the cold start behaviour is trained.

## Data and batching

- All cache tracks are loaded into RAM (float16 mel, ~650 MB for 912 tracks).
  Corrupt / partial / missing tracks are skipped with a warning; tracks in the
  cache but not in `splits.json` are assigned by a name hash (80/10/10). With
  no val tracks the run validates on 16 train tracks (warning).
- Training batch: 16 chunks from random tracks (length weighted), one chunk
  length per batch from {1024, 1280, 1536, 1792, 2048} frames (few shapes:
  MPS compiles kernels per shape). With probability 0.25
  (`--drop-oversample`) a chunk is placed so that a drop onset lies in its
  later half (rare build-up -> drop transitions).
- Epoch = as many batches as cover the training frames once.
- Validation / test: full tracks, batched, padded at the end (causal model, so
  padding does not touch real outputs).

## Augmentation (`augment.py`, all toggleable in `AugmentConfig`)

Works on mel power (`expm1`) and returns `log1p`. Applied to 85 % of the
chunks (rest stays clean), in this order:

1. speaker/room EQ: ±6 dB tilt + 3 random gaussian bumps ±5 dB;
   band-limited roll-offs: low cut 40–140 Hz (p=0.5), high cut 3–9 kHz
   (p=0.4), 6–24 dB/oct;
2. reverb (p=0.6): causal exponential power decay, RT60 0.3–2 s, wet 10–60 %;
3. noise floor (p=0.7): pink-ish with random tilt, SNR 5–35 dB, log-normal
   per-frame flutter (crowd);
4. compression (p=0.5): frame loudness, ratio 1.5–6, threshold 3–20 dB below the
   chunk's p90 loudness;
5. gain ±20 dB, plus -10..-25 dB extra with p=0.1 (very quiet rooms);
6. dropouts: up to 3 spans of 2–12 frames at -30..-50 dB (p=0.3 each);
7. tempo ±8 % (in `ChunkSampler.sample` + `resample_time`): mel and
   continuous labels linearly, state nearest, beat/downbeat/boundary events
   moved to their rounded new frame (never lost or doubled), bars_to_drop
   values kept (bar counts are tempo invariant), the −1 mask kept.

`--no-augment` disables all of it (incl. tempo), `--no-tempo` only tempo.

## Losses (`losses.py`, weights in `LossConfig`)

| task | loss | default weight |
|---|---|---|
| beat | BCE, target 1 at the beat, 0.5 at ±1 frame, pos_weight 4 | 1.0 |
| downbeat | same, pos_weight 10 | 1.0 |
| boundary | BCE on a gaussian soft target (σ 0.25 s, cut at ±0.5 s), pos_weight 8 | 0.5 |
| state | cross entropy, class weights | 1.0 |
| tension | Huber (δ 0.1) | 1.0 |
| energy | Huber (δ 0.1) | 0.5 |
| bars_to_drop | Huber on bars/16, masked to frames with a target (≥ 0) | 0.5 |

State class weights: `stats.json` in the cache (`state_weights`, or
`state_counts` / `state_frames`) when present, else counted from the
training labels: `(1/freq)^0.5`, normalised to a frame-weighted mean of 1,
clipped at 10.

## Metrics (`metrics.py`)

- `beat_f`, `downbeat_f`: peaks above 0.5 (min distance 0.18 s / 0.8 s),
  one-to-one matching at ±2 frames (±93 ms; the frame grid cannot resolve
  ±70 ms).
- `bar_phase_acc`: of the predicted downbeats that land on any annotated
  beat, the share landing on a "1" (vs beats 2/3/4).
- `boundary_f_05s`, `boundary_f_3s`: peaks above 0.4, min distance 2 s.
- `state_macro_f1` (classes present in the reference), `state_f1` per class,
  `state_acc`, `state_confusion` (rows reference, cols prediction).
- `drop_f`: onsets of predicted drop runs (argmax; gaps < 1 bar merged,
  runs < 1 bar dropped) matched to labelled drop onsets within ±1 bar
  (bar length from the track BPM); `drop_lead_lag_s` (mean signed,
  negative = early) and `drop_abs_lead_lag_s`.
- `tension_mae_buildup` (frames labelled build-up), `energy_mae`,
  `bars_to_drop_mae` (frames with a target, in bars).

**Composite score** (best.pt selection): mean of `downbeat_f`,
`state_macro_f1` and `drop_f` (drop F only counted when the split has
labelled drops).

## Training

```bash
PY=data/.tools/venv/bin/python
$PY src/training/train/train.py --size tiny  --epochs 300 --minutes 75  --name tiny-v1
$PY src/training/train/train.py --size small --epochs 300 --minutes 90  --name small-v1
$PY src/training/train/train.py --size base  --epochs 200 --minutes 150 --name base-v1
```

Measured on an M3 Pro (16 GB, MPS, other jobs running), 730 train tracks
(56 h audio total), 141 steps/epoch of 16 x ~1536 frames:

| size | train frames/s | epoch (train) | val eval |
|---|---|---|---|
| tiny | 230–335 k | 10–15 s | ~1 s |
| small | 210–280 k | 12–16 s | ~1 s |
| base | 90–120 k | 30–39 s | ~4 s |

A 4-minute tiny smoke run (16 epochs) reached val score 0.49 (downbeat F
0.51, state macro-F1 0.53, drop F 0.41); runs share the GPU, so run them
one after the other (or at most two at a time) for the timings above.

- AdamW (lr 2e-3, wd 1e-2 on weights only), 300 warmup steps, cosine decay
  to 2 % over `max(step / total_steps, elapsed / budget)` — the schedule also
  ends cleanly when the `--minutes` budget stops the run first.
- Device: MPS when available, else CUDA, else CPU (`--device`). Unsupported
  MPS ops fall back to CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`).
- Deterministic seed (`--seed`), gradient clipping 1.0.
- Resumable: `--resume` continues from `last.pt` (model, optimiser, sampler
  RNG, elapsed clock, best score) and appends to `metrics.jsonl`.
- Throughput (frames/s and hours of audio per second) is printed every
  `--log-every` steps and per epoch.

Outputs in `data/train/runs/<name>/`: `best.pt`
(`{"model", "config", "metrics"}` per CONTRACT.md; `config` holds the model,
augmentation and loss configs, args, fps, receptive field, state weights,
epoch), `last.pt`, `metrics.jsonl`, `test_report.json`, `test_report.md`.

Load a checkpoint:

```python
ck = torch.load("data/train/runs/small-v1/best.pt", weights_only=False)
model = build_model(ck["config"]["model"]); model.load_state_dict(ck["model"]); model.eval()
```
