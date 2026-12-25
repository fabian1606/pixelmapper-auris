# Autopilot labels: how they are derived from the Harmonix Set

`labels.py` turns each Harmonix track (an 80-band mel power spectrogram plus human
beats, downbeats and sections) into the per-frame targets defined in `CONTRACT.md`.
`build_dataset.py` writes those targets to the cache. Labels are derived **offline**,
so the code is allowed to look ahead: a build-up only counts as one because a drop
follows it. All thresholds are named constants at the top of `labels.py`. Changing
any of them changes the constants hash, and the next build re-labels every track.

```bash
PY=data/.tools/venv/bin/python
$PY src/training/train/build_dataset.py              # incremental; --force, --limit N, --workers N
$PY src/training/train/build_dataset.py --calibrate  # prints the dataset-wide CALIB percentiles
$PY src/training/train/render_timeline.py 0388_gangnamstyle --out DIR
$PY src/training/train/render_timeline.py --sample 2 --seed 0 --out DIR   # N random tracks per genre (genres ≥ 10 tracks)
$PY -m pytest src/training/train/test_labels.py -q   # or: $PY src/training/train/test_labels.py
```

Outputs go to `data/train/cache/`:

| File | Contents |
|---|---|
| `<track>.npz` | Contract format |
| `splits.json` | Track splits |
| `stats.json` | Label statistics, failed tracks, suggested loss weights |
| `manifest.json` | Rebuild keys |
| `calibration.json` | Output of `--calibrate` |

## Input: mel band → Hz

`melspecs/info.json` gives librosa 0.7.0, SR 22050, N_FFT 2048, HOP 1024, 80 mels,
fmin 0 and fmax null (= 11025 Hz). With librosa defaults this means the **Slaney**
mel scale (htk=False: linear below 1 kHz, logarithmic above) with Slaney area
normalisation. `mel_band_centers()` reproduces the band centres: band 0 ≈ 41 Hz,
band 79 ≈ 10.6 kHz, spaced ≈ 41 Hz apart below 1 kHz. The frame rate is 22050 / 1024 ≈ 21.533 fps.

Band groups, assigned by band centre:
- **Bass**: 40–250 Hz, 6 bands (41–246 Hz).
- **Mid**: 250 Hz–4 kHz.
- **High**: 4–11.025 kHz.

## Features (`frame_features`)

All levels are measured relative to the track's **loud reference**, the 95th
percentile of the per-frame total level. This makes every feature gain-invariant.

- `bass_rel`, `high_rel`, `total_rel`: band-group level in dB relative to the loud reference.
- `perc`: percussive strength. It is the half-wave rectified frame-to-frame flux of the
  power-law compressed power (P/ref)^0.3, averaged per band group and weighted
  low 0.45, mid 0.2, high 0.35, so kick and hats count most and vocals least.
  - In round 2 this replaced a dB-domain flux. In Pop, dB flux *dropped* at chorus
    entries (median −0.10 to −0.13 calibrated) because a dense, loud mix masks
    relative changes. The compressed flux follows the size of the hits instead.
- `peaks` → `density`: onsets per beat, a proxy for the subdivision feel. Peaks are
  picked on the broadband dB flux: a local maximum within ±2 frames, above
  1.25 × the ±0.5 s local mean + 0.4 dB.
- All features are averaged over the **bar grid** for labelling and over the **beat
  grid** for energy. Both grids come from the human downbeats and beats and are
  extrapolated with the median period to cover the whole file.

**Calibration** (`CALIB`, track-independent): each bar feature is mapped linearly so
that its dataset-wide 5th percentile → 0 and 95th percentile → 1, then clipped. The
percentiles are measured over all non-silent bars of all 912 tracks with `--calibrate`.

```
drive = 0.45·bass + 0.40·perc + 0.15·density        (calibrated, 0..1)
```

## Labels

Each bar is labelled first, then bars are mapped to frames. The precedence is
**silence > drop > build-up > breakdown > groove**.

**silence (4)**
- Frames more than 45 dB below the loud reference, in runs of at least 0.3 s.
- Frames inside `silence` sections, and frames from the `end` label to the end of the file.
- Energy is 0 there; tension and bars_to_drop are reset.

**groove level**
- The 75th percentile of a track's live-bar drive (`GROOVE_PCT`). Drop scores are
  normalised by it: `dnorm = drive / groove`.

**breakdown (1)** — a bar is "low" when all of these hold:
- Its drive, median-filtered over 3 bars, is below `groove − max(0.18, 0.45·(p90−p10))`.
- Bass or drums really drop out. Either the smoothed bass is more than 0.25 below the
  groove bass level, or the smoothed perc is below 0.5 × the groove perc level. This
  keeps half-time or quieter full-beat sections out.
- Bars in `break` / `breakdown` / `bridge` / `quiet` / `quietchorus` / `slow` sections
  use a relaxed threshold, `groove − max(0.15, 0.3·range)`, but still need the dropout test.
- Single-bar gaps between low bars are filled. A run is kept if it lasts at least
  4 bars, or at least 2 bars when it is inside a break-labelled section.
- Calm intros without a beat therefore become breakdown. Intros with a full beat stay groove.

**drop (3)** — candidates are every downbeat bar `b` (breakdowns are computed first):

```
pre  = mean dnorm over bars b-2..b-1      post = mean dnorm over bars b..b+3
score = (post − pre) + 0.5 · (calibrated bass jump)
```

A candidate is accepted when all of the following hold:
- **Score threshold**, which depends on where the bar is:
  - 0.5 at an annotated boundary into a chorus-like section (`DROP_TARGET_LABELS`:
    chorus, postchorus, inst, instrumental, drop, solo, …).
  - 0.6 at any other boundary.
  - 0.85 at a downbeat that is not a boundary.
  - Right after a breakdown, each boundary threshold drops by 0.1, and a non-boundary
    downbeat only needs 0.6.
  - A boundary counts if it lies within 2 beats of the downbeat, or anywhere in the
    bar before it (pickups and vocal lead-ins, e.g. Gangnam Style).
- `post ≥ 0.75`: the music lands near the groove level.
- Calibrated drive jump ≥ 0.15 and bass jump ≥ 0.05. These are track-independent,
  so flat tracks get no drops.
- `post − median(dnorm over the 6 bars before b) ≥ 0.2`. This rejects 1–2 bar
  stop-time gaps followed by the same groove.
  - The check is waived for prechorus / build / transition → chorus-like entries,
    because their build-up often has a high drive itself (snare rolls, risers).
- At least 8 live bars come before it, so the first entry of the band is not a drop.
- Silent bars in `pre` are allowed (build → gap → drop).

Selection and labelling:
- Non-maximum suppression keeps the strongest candidate within 8 bars, with at most
  6 drops per track.
- `state = 3` covers the 4 bars from the drop downbeat.

**build-up (2)** — the bars before each drop:
- If a prechorus / build / buildup / transition / preverse section ends within one bar
  of the drop, the build-up starts at that section's start, capped to its last 8 bars.
- Otherwise it is at least 2 bars. It extends backwards, up to 8 bars, while tension
  is present in a bar. Tension means one of:
  - the bass is more than 0.12 below the groove bass level (counts only within 4 bars of the drop);
  - the calibrated highs rise by more than 0.06 over the next 2 bars;
  - the onset density rises by more than 0.25 per beat over the next 2 bars.
- A build-up never reaches back into the previous drop's 4 bars.
- `tension` ramps linearly from 0 to 1 across the build-up, and is 0 elsewhere,
  including on the drop itself.
- `bars_to_drop` is the remaining time to the drop in local bars, continuous and
  capped at 16. It is −1 outside build-ups.

**groove (0)**: everything else.

**energy** — perceived lighting energy, not vocal loudness or sustained highs:
- It is the same `drive` mix computed per beat, averaged over 4 beats, then
  median-filtered over 3 frames.
- It is divided by `ENERGY_FULL_SCALE = 0.88` and clipped to 0..1. That constant is the
  dataset-wide p99 of the unscaled energy over non-silent frames.
- Typical values: groove ≈ 0.7–0.9, breakdowns ≈ 0.1–0.4, the hottest choruses and drops reach 1.

**Impulses**:
- `beat` / `downbeat`: the frame nearest each annotated beat or downbeat.
- `boundary`: the frame nearest each section start, excluding t=0 and `end`.

## Statistics (full build, 912 tracks, LABEL_VERSION 4)

The build cached 912 of 912 tracks (56.1 h of audio) with 0 failures. A forced full
build takes about 6–12 s with 10 workers; the cache is 735 MB.

Splits: 730 train, 91 val, 91 test. Seed 0, stratified by genre (genres under 10
tracks are pooled as "Other"). The split is computed over all metadata tracks, so a
track keeps its split even if the set of cached tracks changes.

Frame shares by state, with suggested class weights (inverse square root of the frame share, normalised to mean 1):

| state | share | weight |
|---|---|---|
| groove | 75.9 % | 0.30 |
| breakdown | 11.3 % | 0.78 |
| buildup | 5.5 % | 1.13 |
| drop | 4.3 % | 1.27 |
| silence | 3.0 % | 1.52 |

Impulse shares: beat 8.7 %, downbeat 2.2 %, boundary 0.21 % of frames.

Energy histogram (deciles 0–0.1 … 0.9–1): 5.0, 2.6, 3.0, 3.5, 4.5, 6.8, 13.4, 25.1, 24.3, 11.8 %.

Drops per track:

| genre | tracks | mean | median | 0 drops | histogram (count: tracks) |
|---|---|---|---|---|---|
| all | 912 | 1.14 | 1 | 39 % | 0:356 1:260 2:160 3:97 4:31 5:5 6:3 |
| Pop | 422 | 1.16 | 1 | 35 % | 0:146 1:129 2:89 3:48 4:10 |
| Hip-Hop | 140 | 1.21 | 1 | 43 % | 0:60 1:30 2:25 3:15 4:7 5:2 6:1 |
| Dance/Electronic | 129 | 1.95 | 2 | 19 % | 0:25 1:28 2:29 3:30 4:12 5:3 6:2 |
| Country | 39 | 0.36 | 0 | 64 % | 0:25 1:14 |
| Rock | 36 | 0.83 | 1 | 44 % | 0:16 1:12 2:6 3:2 |
| Alternative | 33 | 0.61 | 0 | 58 % | 0:19 1:10 2:3 4:1 |
| Metal | 32 | 0.84 | 1 | 34 % | 0:11 1:17 2:3 4:1 |
| R&B | 25 | 0.56 | 0 | 60 % | 0:15 1:6 2:4 |
| Reggaeton | 15 | 0.40 | 0 | 67 % | 0:10 1:4 2:1 |
| Funk/Disco | 14 | 0.00 | 0 | 100 % | 0:14 |

Section label at the drop: chorus 486, verse 230, inst 71, bridge 54, prechorus 40,
intro 33, instrumental 21, postchorus 21, …. 66 % of drops lie on an annotated
boundary.

Build-up length in bars: median 5, p10–p90 4–8. Breakdown runs: median 5 bars, p10–p90 3–16.

**Pop drop rate versus the target.** The brief said many Pop tracks should have 2–4
drops. Only 35 % of Pop tracks reach 2 or more. This reflects the measurements, not a
threshold that is too strict. At Pop verse→chorus and prechorus→chorus boundaries the
*median* bass+percussive jump is about 0, with p75 around +0.15. Most Pop choruses
get louder through vocals, synths and highs, not through bass and drums. The
drive-based definition counts only the ~25 % of chorus entries that have a real
bass/drum payoff. If you want more drops, lower `DROP_SCORE_PREFERRED` and
`DROP_MIN_ABS_JUMP`; the timelines show the near-miss scores.

## Review loop (what changed)

Timelines were rendered for about 60 tracks across all genres with ≥ 10 tracks. I
reviewed them myself, plus three sub-agent passes over 40 tracks.

1. **Round 1** (dB flux, range-normalised score; mean 0.84 drops per track):
   - Drops fired at the track start and on 1-bar stop-time gaps.
   - Calm-but-beating verses were labelled breakdown.
   - Boundaries were missed because human section starts sit up to about 1 beat before the downbeat.
   - Changes: boundary snap 1 → 2 beats; lead ≥ 4 bars; 8-bar context check; larger breakdown margins; measured breakdown runs ≥ 3 bars.
2. **Round 2**:
   - dB flux falls at chorus entries, so `perc` was switched to compressed-power flux.
   - The score is now normalised by the groove level instead of the p10–p90 range. Tracks with a long quiet intro had a huge range, which hid real drops (Sexy and I Know It); flat tracks had a tiny range, which made noise look like drops (She Wolf).
   - Bass enters the score as an additive bonus.
3. **Round 3**:
   - Breakdowns now median-filter drive over 3 bars and need ≥ 4 bars. Rock stop-time bars had created 2–3-bar fragments.
   - The minimum post level was lowered from 0.85 to 0.75 (missed Boom Boom Guetta at 178 s).
4. **Round 4** (sub-agent review of 20 tracks):
   - Breakdowns now need a real bass or drum dropout (half-time Metal bridges had been labelled breakdown).
   - Bass absence extends a build-up only within the last 4 bars, so whole calm verses stopped becoming build-ups.
   - The lead requirement went from 4 to 8 bars.
   - Breakdowns are computed before drops, so a drop after a breakdown gets lower thresholds.
   - The context check now uses the median of 6 bars, not the mean of 8.
5. **Round 5**:
   - Prechorus → chorus entries skip the context check.
   - A boundary in the bar before the downbeat counts as at-boundary.
   - Silent `pre` bars are allowed. Gangnam Style's two build → gap → drop moments had been missed.
   - Labelled build-ups are capped to 8 bars.
   - In the last review (20 new tracks), the sub-agent rated 10 good, 10 minor and 0 wrong.

## Known weaknesses

- **Re-entries are sometimes missed** when the band comes back gradually or the bass
  returns 1–2 bars late. The drop then lands on the first rise, or there is none
  (e.g. 0967 at 136 s, 0050 at ~104 s, 0008 at 167 s). Off-boundary candidates need
  0.85, or 0.6 right after a breakdown.
- **Some build-ups are long**: up to 8 bars of labelled prechorus even when it has a
  full beat (0093). The rule follows section labels, not measured tension, by design.
- **Breakdown edges** are aligned to bars and smoothed over 3 bars, so they can be off
  by about a bar. Bar-by-bar pumping bass in Reggaeton and R&B can create short false
  breakdowns (0085). Short breakdowns under 4 bars outside break-labelled sections are
  dropped (0458 at 75–84 s).
- **Drops are defined by bass and drums.** Choruses that get bigger mainly through
  vocals or guitars are groove. That is intended for "hard cut" moments, but it
  undercounts Pop, Country and Rock relative to a human lighting operator.
- **Annotation alignment**: Harmonix section starts are sometimes 0.5–1.5 s before the
  downbeat. The bar-before rule handles most cases. Beat-annotation errors propagate
  into the bar grid.
- **Energy is gain-invariant per track** (relative to its p95 level), so a quiet
  ballad and a loud EDM track both reach their groove level near 0.7–0.9 when their
  bass and drums are full. Absolute loudness is not part of the target.
- **The cache stores absolute log-mel.** For live microphone input the training side
  should apply gain augmentation; the energy target is already gain-free.

## Notes for training

- **Class imbalance**: use the inverse-sqrt weights above for the state cross-entropy, or focal loss.
- **Drop onsets are rare**: 1038 drop events in 56 h. Oversample chunks that contain a
  drop onset; `data.py` already supports this.
- **Build-up targets are only defined inside build-ups.** Mask `bars_to_drop` where it is −1. `tension` is 0 outside build-ups, so regressing it everywhere works.
- **Boundary impulses are 0.2 % of frames.** Use a positive weight of about 20–50, or widen the target with a tolerance of about ±2 frames.
