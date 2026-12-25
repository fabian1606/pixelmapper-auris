# Realism benchmark (workstream B)

Compares generated tracks with real music **on patterns, not timbre**, per genre, and tells the
generator team which statistics give the generator away. Built to be re-run after every
generator change (features are cached per file; a re-run only analyses new or changed tracks).

## Commands (repo root)

```bash
PY=data/.tools/venv/bin/python
# THE command for a generated set (vs FMA + Harmonix, all genres); TAG names the output folder
TAG=v1; nohup $PY src/training/gen/realism.py --gen data/gen/tracks --tag $TAG \
  > data/gen/logs/B-$TAG.log 2>&1 &
# -> data/gen/bench/$TAG/findings_tracks.md (ranked give-aways with floors: read this first),
#    report.md (discriminators, distances), report.json
# only the ranked give-aways (seconds once the features are cached)
$PY src/training/gen/realism.py --gen data/gen/tracks --tag v1 --findings-only
# faster: 30 generated tracks per genre, optional CNN (auto = MPS only if no other training runs)
$PY src/training/gen/realism.py --gen data/gen/tracks --limit-gen 30 --tag v1 --cnn auto
# sanity checks without generated data (click-track fakes, shuffled / looped real tracks)
$PY src/training/gen/realism.py --real fma,harmonix --sanity --tag sanity
# status-page charts (outlier-share chart over several sets + detection rate of the last set) and a
# row-by-row before/after table of the first vs the last set
$PY src/training/gen/realism/showcase.py --sets data/gen/smoke,data/gen/tracks \
  --labels "erster Stand,60er-Set" --detect tracks60 --out data/gen/bench/showcase
# before / after
$PY src/training/gen/realism.py --compare v1 v2      # -> data/gen/bench/compare_v1__v2.md
# only fill the cache (e.g. while the generator is still writing)
$PY src/training/gen/realism.py --gen data/gen/tracks --extract-only --tag tmp
# tests
$PY -m pytest src/training/gen/realism -q
```

Outputs: `data/gen/bench/<tag>/findings_<set>.md` (ranked give-aways per genre with
real-vs-real floors, `<set>` = folder name of `--gen`), `report.md` (discriminators, distances) and
`report.json` (all numbers).
Cache: `data/gen/bench/cache/{front,feat,comp}/` (safe to delete). `front` / `feat` are
keyed by the SHA-1 of the file + front-end version / feature-registry version; `comp` holds finished
comparisons keyed by the tracks of all sides + the result code, so the real-vs-real baselines and
sanity fakes are computed once and a new generated set only pays for its own tracks and comparisons.

Runtime (M3 Pro, 4 workers; measured 2026-12-19 while the machine was heavily loaded by other
jobs, load average 40-50, so these are upper bounds): ~20-28 s CPU per uncached generated track of
3.5 min (two grids), i.e. ~6 s per track with 4 workers; comparisons of a generated set ~5-15 min;
baselines cached. 60 tracks: ~10-20 min. 500 tracks: ~1-1.5 h (extraction ~50 min). A re-run with
all features cached: comparisons only. Peak RAM ~1.1 GB per worker.

FMA dnb: `--fma-plausible dnb` (default) keeps only tracks whose tempo flag in
`real/fma/plausibility.csv` is ok / octave: 17 of 40 (the rest is trip-hop / breakbeat at
100-140 BPM labelled "Drum & Bass"). `--fma-plausible none` keeps all, `dnb,techno` filters both.

## Inputs

| source | what | grid used |
|---|---|---|
| `--gen DIR` | `DIR/<track_id>/mix.flac` + `labels.json` (generator layout) or a flat dir of audio files with optional `<stem>.json`; genre from labels or the `<genre>_<seed>` id | beat_this (variant `tracked`) **and** ground truth (variant `gt`) |
| `fma` | `data/gen/real/fma/audio/*.mp3` + `manifest.csv` (bucket = genre, split a/b, artist_id = CV group); partial downloads are fine | beat_this |
| `harmonix` | mel spectrograms only (no audio, licence) + human beats/downbeats | human annotation |
| `local` | the 8 mic recordings `data/0*.wav` (not used in comparisons yet) | beat_this |

Harmonix genre mapping: `realism/genres.py` (Dance/Electronic -> house AND techno below 160 BPM,
dnb 160-185 BPM; Hip-Hop, R&B -> hiphop; Pop -> pop; rock family + Country + Blues -> band;
Reggaeton, Funk/Disco, World and Dance/Electronic > 185 BPM are excluded).

## Representations (identical code for all sources)

* **Common mel** (`m.` features): the Harmonix front end of `train/features.py`
  (22050 Hz, 2048/1024, 80 mel, log1p power). Audio is resampled with the same FIR
  (bit-identical to the streaming implementation). Everything a Harmonix comparison uses comes
  from this representation (plus beats).
* **High-res onset bands** (`a.` features, audio only): spectral flux at ~172 fps in 5 bands —
  sub 20-120 Hz (kick), low 120-400 (bass), mid 400-2k (snare body, vocals), himid 2-6k
  (snare crack, claps), high 6-11k (hats). Onsets = local peaks >= 30 % of the band's running 4 s
  maximum.
* **Chroma** (audio only): librosa chroma_stft, beat-synchronous.
* **Grid**: beats + downbeats -> regular bars of P positions (4/4 -> 16, 3/4 and 6/8 -> 12). Every
  position integrates its signal over a window centred on the tatum. Tracked beats are refined
  to sub-frame precision (parabolic peak of the beat_this logits) and smoothed with a local line
  over +-4 beats.

## Statistics (registry: `realism/feats/`, add a function with `@register`)

All values are relative (per-band normalised, ranks, ratios), never absolute spectra.
Prefix `m.` = available for Harmonix too, `a.` = audio only. Histograms are compared with JS
divergence, scalars with Wasserstein-1.

| key | meaning |
|---|---|
| `m.tempo.bpm`, `.drift`, `.jitter` | tempo; bar-to-bar tempo CV; beat-to-beat IBI irregularity |
| `{m,a}.pos16.<band>` / `pos12` | where in the bar each band's onset energy falls (histogram over 16/12 positions) |
| `{m,a}.sync.<band>` | Longuet-Higgins & Lee syncopation per onset of the binarised bar patterns |
| `{m,a}.var.bar_change`, `.hamming` | share of bars whose binary pattern differs from the previous bar; mean Hamming distance |
| `{m,a}.ssim.lag{1,2,4,8}` | mean cosine similarity of bar pattern vectors L bars apart (mel view: onsets + band energies) |
| `{m,a}.ssim.copies` | share of bars that are near-exact copies (cos > 0.97) of a bar 1/2/4/8 bars earlier |
| `m.rep.spec`, `.peak_lag`, `.pow2_contrast` | repetition spectrum: similarity at lags 1..32 bars as a distribution; strongest lag; extra similarity at lags 4/8/16/32 |
| `m.nov.peak_rate`, `.height_mean`, `.height_cv`, `.contrast` | Foote novelty (8-bar checkerboard on the bar SSM): boundaries per 32 bars, how strong / uniform / sharp they are |
| `m.sec.len`, `.len_med`, `.mult4`, `.mult8` | section lengths in bars between novelty peaks; share that are multiples of 4 / 8 bars |
| `m.layers.hist`, `.mean`, `.change`, `.run_med`, `.change_mod4` | number of active octave groups (within 15 dB of their own p95) per bar, how often it changes, run length, alignment of changes to 4-bar boundaries |
| `m.loud.range`, `.std`, `.diff_std`, `.drops`, `.ac8`, `.dec0..9` | per-bar level relative to the median: dynamic range, bar-to-bar changes, drops > 6 dB per 32 bars, 8-bar periodicity, contour over the 10 tenths of the track |
| `a.chord.per_bar`, `.dist_mean`, `.db_ratio` | chroma changes per bar (cos distance > 0.15), mean change, changes on the bar line vs inside the bar |
| `a.density.<band>`, `.bar_cv` | onsets per beat; bar-to-bar variation of the onset count |
| `a.accent.<band>` | CV of onset strengths (velocity / accent spread) |
| `a.mt.spread.<band>` | micro-timing: robust spread (ms) of onset deviations from the tatum grid after removing each bar's median phase (the tracker's own bar-level phase errors are 5-25 ms) |
| `a.mt.hist`, `a.mt.swing` | pooled deviation histogram (tatum fractions); odd-minus-even 16th median deviation |

Segment-level variants: every feature flagged `segment=True` is also computed on consecutive
16-bar segments (structure features over whole tracks are not).

## Comparisons, distances, discriminators

* `<set>|fma`: generated (tracked grid) vs FMA (tracked grid), all features.
* `<set>|harmonix`: generated (ground-truth grid) vs Harmonix (human grid), `m.` features only.
* Baselines: `fma_a|fma_b`, `harmonix_a|harmonix_b` (real vs real, should be ~0.5),
  `fma|harmonix` (source gap on mel features).
* Sanity (`--sanity`): `click|*` (numpy click/loop tracks, should be ~1.0),
  `fma~shuffle0|fma`, `harmonix~shuffle0|harmonix` (bars in random order),
  `harmonix~loop4|harmonix` (4 bars repeated over the whole track).

Per genre: **distances** of the side to a reference (FMA split a / Harmonix half a) and of a
second real sample (FMA split b / Harmonix half b) to the same reference at the same n
(bootstrap mean + 95 % CI). **Ratio** = distance / real-vs-real distance: ~1 = as close as two
real samples. Frechet distance on a standardised, PCA-reduced track embedding of all statistics.

**Discriminators**: logistic regression + gradient boosting, classes balanced per genre,
StratifiedGroupKFold by artist / track (all segments and transforms of a track share a group),
held-out balanced accuracy (0.5 = indistinguishable), plus a chance level from 12 label
permutations at group level (4 for segments; a coarse 95th percentile) (`*` in the summary = above its 95th percentile). With few tracks
per genre the chance level is high (0.65-0.75 with ~10 per class) — trust only starred values.
Segment-level discriminators use 16-bar segments (<= 8 evenly spaced per track).
**Give-aways**: per statistic, the cross-validated AUC of a classifier on that statistic alone
(1.0 = it alone separates the sets), the permutation importance in the full model, and the
direction (`higher (0.91 vs 0.45, d=+1.9)` = side A, e.g. generated, has a higher mean; for
histograms the bin with the largest difference).

**Findings** (`findings.py`, written for every generated set, also with ONE track per genre):
every statistic of the generated tracks is placed inside the real distribution of its genre:
median robust z, the 95th percentile of |z| among the real tracks (floor), the share of real
tracks at least as extreme, and from 3 tracks per genre an AUC next to the AUC a random real
sample of the same size reaches (per-statistic and family-wise floor). Per track: the share of
statistics outside the real 5-95 % band next to the same share for every real track. Over all
genres: mean percentile per statistic tested against uniform (Bonferroni) and a Fisher combination
of the per-track outlier shares. Tables are split into pattern (composition) and production
(renderer / mix).

**CNN** (`--cnn auto|cpu|mps`): small CNN on 4-bar x 16-position x 80-band beat-synchronous mel
patches, each band z-normalised within the patch (spectral envelope removed); split 80/20 by
group; patch- and track-level held-out balanced accuracy, <= 8 min per run.

## Feature groups and the real-vs-real ceiling

`groups.py` assigns every statistic to **pattern** (positions, syncopation, variation,
self-similarity, repetition, novelty / sections, tempo, density, micro-timing, chords),
**production** (loudness contour, layers from band levels, accent spread: arrangement mixed with
mixing / mastering) or **grid** (`m.tempo.jitter`, `m.tempo.drift`: properties of whoever made the
beat grid). The report gives track-level accuracies per group. Grid features are dropped whenever
the two sides use different grid sources (`*|harmonix`, `fma|harmonix`, shuffle / loop
transforms). Measured: in the FMA-vs-Harmonix gap the single strongest statistic was
`m.tempo.jitter` (AUC 0.93-0.98 alone: beat_this grid vs human annotation), i.e. a grid artefact,
not music. FMA (same tracker on both sides) is therefore the primary reference for the generator
verdict, Harmonix the second. Per-track profiles (`profile.py`) place every generated track inside
the real distribution of its genre and also work for a single smoke-test track.

## How to read the report

1. Summary table: for each generated comparison the cell is `track acc / segment acc / Frechet
   ratio`. Compare with the baseline rows: real-vs-real accuracies are the floor you can reach.
2. Per genre, the give-away table is the to-do list for the generator: the top rows are the
   statistics that alone separate generated from real, with the direction to fix.
3. The distance table (sorted by ratio) shows which distributions are furthest from real data
   relative to real-vs-real variation.
4. Beat-tracker table: beat F < 0.9 on generated tracks means the tracked grid is unreliable
   for that genre (tracked-grid statistics then partly measure the tracker).
5. `--compare A B` lists accuracy / ratio changes and the feature ratios that moved most.

## Limitations

* Tracks for which the tracker finds no regular bar grid have no pattern statistics and drop out of
  the tracked-grid comparison; if most generated tracks of a genre are affected (techno in the
  60-track set: 7 of 10) the genre cannot be compared against FMA at all — check the beat-tracker
  table first.
* Generated song forms copied from Harmonix songs (`score.json` `meta.form.source == "harmonix"`):
  the source songs are removed from the Harmonix side and the form statistics of those genres are
  only compared against FMA (`findings.FORM_PREFIXES`).
* Small real samples per genre (FMA ~40-100, Harmonix house/techno share one EDM pool; dnb only a
  few Harmonix tracks) -> wide CIs and high chance levels.
* Tracked grids differ from human / ground-truth grids; the Harmonix comparison mixes human
  (Harmonix) and exact (generator) grids, so `m.tempo.jitter` / `drift` there partly measure
  annotation style.
* FMA genres are artist-chosen (label noise); FMA is mostly independent productions, Harmonix
  mostly commercial pop: the `fma|harmonix` row quantifies this source gap.
* Timbre robustness is approximate: band flux / onset detection still depends on attack shapes;
  the CNN's per-band normalisation removes the spectral envelope but not spectro-temporal texture.
* Micro-timing is measured against a tracked grid; spreads below ~3 ms are not resolvable.
