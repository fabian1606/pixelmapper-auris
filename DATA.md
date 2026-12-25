# Data: what, from where, how

No audio is part of this repository. Everything below lies in `data/` (about 280 GB; the released model needs none of it). Run commands from the repository root:

```bash
export PATTERN_SET=v4 PYTORCH_ENABLE_MPS_FALLBACK=1; PY=python; G=src/training/gen; P=$G/pattern
```

All downloads resume, check sums where the source offers them, and skip finished files. Licences: [DATA_LICENSES.md](DATA_LICENSES.md).

## Training data

| source | in `data/` | songs trained on | size |
|---|---|---:|---:|
| Generated tracks | `gen/tracks_v3` (405), `gen/tracks_v4x` (163), `gen/tracks` (197) | 765 | 53 GB |
| Sound library for them | `gen/sounds` | – | 10 GB |
| Harmonix Set | `train/harmonix` | 730 | 2.6 GB |
| FMA, annotated by a language model | `gen/real/fma`, `gen/real/fma_extra`, `gen/astra-labels` | 467 (`pattern`), 538 (`grid`) | 14 GB with the next row |
| FMA, labelled by the teacher | `gen/real/fma_more` | 947 | |
| Songs with stems | `gen/multitrack` | 292 (`pattern`), 296 (`grid`) | 107 GB |
| RWC Music Database | `gen/melody-sets/rwc` | 139 (`pattern`), 72 (`grid`) | 8 GB |

### 1. Generated tracks

```bash
$PY $G/sounds/fetch.py --all                    # 29 packs of single sounds, each licence checked on its page
$PY $G/compose/gmd_extract.py                   # drum grooves played by people (Groove MIDI)
$PY $G/compose/form_extract.py                  # section orders of Harmonix training songs
$PY $G/generate.py --out data/gen/tracks_v3 --per-genre 84 --no-stems           # compose + render + labels; 504 tracks took 64 minutes
$PY $G/generate.py --out data/gen/tracks_v4x --per-genre 36 --seed-base 4 --no-stems --scenario $P/scenarios_v4x.json   # difficult cases
for s in tracks_v3 tracks_v4x; do $PY $G/probe/build_gen_cache.py --set data/gen/$s --name $s --out data/gen/pattern/cache; done
$PY $P/merge_v4.py                              # joins the sets, corrected targets
$PY $P/build_targets.py
```

The set `gen/tracks` is the first one, made with an earlier state of the composer; 197 of its pop, hip-hop and band tracks were added. It cannot be rebuilt exactly with the present code.

A track is a folder with `mix.flac`, `score.json`, `labels.json` and the loudness of every layer. The label format is described in [src/training/gen/LABELS.md](src/training/gen/LABELS.md). The same seed gives the same track.
How real the tracks look to a classifier: `$PY $G/realism.py --gen data/gen/tracks_v3 --tag mine`.

### 2. Harmonix Set

Mel spectrograms, beats and sections of 912 songs from <https://github.com/urinieto/harmonixset>. The audio is not available, so our input format was matched to theirs: librosa 0.7 with the resampler of that time. A newer resampler would shift the top bands by
up to 10.8 dB. `src/training/train/build_dataset.py` builds the cache; split 730 / 91 / 91 by song.

### 3. FMA

Single songs are read out of the 944 GB archive by HTTP range requests, so only the chosen ones are downloaded.

```bash
$PY $G/realdata/fetch_fma.py --build-index                       # list of files in the archive
$PY $G/realdata/select_fma.py && $PY $G/realdata/fetch_fma.py    # 503 songs in six styles
$PY $P/listener_extra.py                                         # 84 quiet, slowly building and vocal-heavy songs
$PY $P/fma_more.py                                               # 947 club songs for the teacher
```

Licences with ND ("no derivatives") and unclear ones are filtered out before downloading. At most two songs per artist in the first set. The style labels come from the archive and are unreliable (drum and bass above all).

### 4. Annotations by a language model

`astra_prep.py` cuts every song into anonymous 18 s excerpts (mono, 11 kHz) and hides generated tracks with known answers among them. The model was used through a coding agent, seven songs per session, because with a long history every further
song cost about eight times as much. `astra_score.py` compares the hidden controls and the repeated songs ([results/annotator.txt](results/annotator.txt)); `listener_data.py` turns the marks into weighted targets.

### 5. Songs with stems

```bash
$PY $G/multitrack/fetch.py                      # MUSDB18-HQ (Creative Commons part), JazzSAMBA, mshoxxDB, AlbumDB, archive.org
bash $G/multitrack/run_all.sh                   # features, beats, joins and drop-outs, split by artist
```

The large Cambridge-MT library, and with it 100 of the 150 MUSDB songs, was left out: its FAQ does not allow AI training. On real songs the rules agree only partly with other annotations (PAPER.md, 3.5). Rules and checks: [src/training/gen/multitrack/README.md](src/training/gen/multitrack/README.md).

### 6. RWC Music Database

Audio (parts G, P, R) from <https://zenodo.org/records/18656623>, annotations from <https://github.com/rwc-music/rwc-annotations>, unpacked in `data/gen/melody-sets/rwc`. `rwc.py` computes joins, drop-outs, switches and fills from the aligned MIDI files of every instrument. For the
beat network only part P is used; **part G is the test of section 7.4 and is never trained on by `grid`**. (`pattern` does train on part of G, but it outputs no beats.)

### 7. Beats from Beat This

```bash
$PY $P/beat_wide.py                             # beats of 964 songs, trusted moment by moment
```

A stretch counts when the plain output and a second decoder that assumes regular bars agree in the nine beats around it.

## Training

```bash
$PY $P/train_large.py --both-ways --name t1 --minutes 240 --steps 28000 --first-synthetic 0.35 --n-real 11 --rwc 0.2     # teacher
$PY $P/distill.py --teacher t1 --against v8-pattern                                                                       # labels new songs, if good enough
$PY $P/train_large.py --name v9-pattern --minutes 180 --teacher v8-pattern --first-synthetic 0.25 --rwc 0.15 --taught t1 --n-real 11
$PY $P/train_grid.py --name v10-grid --wide --minutes 90 --steps 30000
$PY $P/make_duo.py --pattern v9-pattern --grid v10-grid --name v9.1
$PY src/training/export_release.py --run v9.1 --out model
```

The chain of teachers starts with `v3-mix-long` (`run_v3.sh`) and leads through v4, v6, v7 (`finetune_listener.py`) and v8 (`run_v8.sh`). Every step resumes after an interruption and waits while the laptop is on battery.

## Only for evaluation, never trained on

| | what |
|---|---|
| TU Delft (SSME) | 339 club tracks with expert marks for builds, drops and breaks, <https://osf.io/eydxk/> |
| MusiLux | 45 light shows by designers, without audio, <https://huggingface.co/datasets/JoeyyyD/MusiLux> |
| Slakh, ADTOS examples | comparison for the realism of the generator |
| own recordings | 8 room and loopback recordings of commercial songs; private, not published |
| held-out parts | 76 annotated FMA songs, 75 songs with stems, 21 RWC pieces, 87 generated tracks, 91 Harmonix songs |

Known overlap: the beat network was trained on 32 of the 76 annotated songs that `pattern` holds out (with beats only). No beat result in the paper uses them.
