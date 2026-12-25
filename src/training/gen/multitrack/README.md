# Multitrack labels (workstream Y)

Real songs whose instruments exist as separate files ("stems"). From them "something joins" and "something drops
out" are **computed** instead of heard. Sources and licences: `data/gen/multitrack/SOURCES.md`.

| file | purpose |
|---|---|
| `fetch.py` | resumable, checksum-verified downloads (Zenodo zips entry by entry, archive.org), 60 GB limit |
| `archive_scan.py`, `archive_pick.py`, `archive_items.json` | finds stem sets on archive.org (metadata only); allow-list of artists who released their own stems |
| `names.py` | instrument group, left / right halves and "this is a mix or a buss" from file names |
| `catalog.py` | all downloads -> one song list `catalog.json` |
| `stem_features.py`, `prepare.py` | per stem: level, band levels, onsets, pitch classes; per song: mix, beats (beat_this), mel |
| `activity.py`, `joins.py`, `salience_audio.py`, `label.py` | the label rules |
| `patterns.py` | pattern switches and drum fills: **candidates only**, not reliable, never handed to training |
| `make_labels.py`, `multitrack_data.py`, `multitrack_loss.py` | labels + statistics; split and loader; masked loss |
| `check_generated.py`, `check_medleydb.py`, `check_jazzsamba.py` | how right the rules are |
| `plots.py`, `test_multitrack.py` | pictures of songs; tests |

## Label rules

1. **Sounding / heard**: a stem sounds from 22 dB below its own loud level on (it stays sounding down to 24 dB). It is *heard*
   while it also holds at least 10 % of the power of some frequency band of the mix. Masking by louder parts never ends a stretch, but
   a stretch only begins as a join (ends as a drop-out) when the stem is heard around that moment; bleed and breaths are not.
2. **Playing**: pauses are bridged up to 1.6 bars (voices, winds and solo parts 3.1 bars: phrases are not entries; parts that otherwise never
   pause 0.85 bars: a riff that stops for a bar is heard; parts that are silent more than they play: 1.3 x their usual
   pause), always at least 1.6 s. Stretches under 1.5 bars (drums 2.6, effects and crashes 8) are one-offs.
3. **Join** = first audible moment of a stretch. **Drop-out** = last moment at about the playing level (12 dB), not the end
   of the reverb. Not snapped to bar lines (a pick-up starts where it starts); median distance to the bar line in the check: 0 ms.
4. Stems that change within two beats are one event; **salience** = their share of the loudness in the bar after / before,
   the formula of `pattern/salience.py`. Below 0.08: no event; 0.06-0.08: masked. Voices that hand over to each other
   (one singer on many tracks) count only with their net change.
5. **Masked** (neither event nor "nothing"): slow swells (still +12 dB over two bars) and, for drop-outs, everything
   from the final fade or ending on.

## How right they are

Generated tracks rendered with stems have exact answers. The rules were set on 6 of them; numbers below are the
other 12 (45 min, all 6 genres), with beats tracked by beat_this as on real songs (`check_generated.py --part test`).

| | found | marks that are right | time error (median, 10–90 %) | salience r |
|---|---|---|---|---|
| joins, all | 84 % | 81 % | 0.00 s (−0.02 … +0.37) | 0.95 |
| joins, salience >= 0.2 | 100 % | 97 % | 0.00 s | |
| drop-outs, all | 80 % | 79 % | −0.04 s (−0.40 … +0.29) | 0.83 |
| drop-outs, salience >= 0.2 | 96 % | 86 % | 0.00 s | |
| pattern switches | 36 % | 48 % (never above 56 % at any setting) | – | – |
| drum fills | 9 % | 52 % | – | – |

What is left at small salience is mostly definition: the generator calls an open hi-hat "arranged" while it is silent for
bars, and counts a voice that pauses two bars as leaving. => joins and drop-outs are labels; switches and fills are not.
(The test tracks were run after every change of the rules, so they are not perfectly blind; the last constant, `OFF_DB`, was
chosen on the 6 tuning tracks.)

On real music, against annotations by others (`check_medleydb.py`, 46 songs; `check_jazzsamba.py`, 50 songs):

| | agreement |
|---|---|
| "does this part sound now" vs MedleyDB's activation curves | drums 88 %, bass 94 %, other 97 %, voices 93 % of the time |
| joins MedleyDB's curves show that we have, too | voices 95 %, bass 94 %, drums 90 %, other 71 % |
| ... and our joins that MedleyDB has, too | voices 84 %, drums 70 %, bass 64 %, other 42 % (its curves are smoothed over 1-3 s pauses; in the two bass parts looked at our pauses were real silence) |
| "who plays" written down per section vs our stretches (JazzSAMBA) | 97 % of the time |
| annotated section joins / drop-outs that we have | 74 % / 83 % |
| our events that are section changes | 38 % / 37 %: the rest are breaks and phrases inside sections, which that annotation does not cover |
| bars of beat_this vs annotated bars | F 0.95 |

## What the set cannot show

* MUSDB has four stems: in "other" (and "drums") single instruments come and go unseen. MedleyDB's per-instrument curves show about
  5 more changes per minute inside a group than the 1.7 that are visible. So a quiet frame of a MUSDB song is a weaker "nothing
  happens" than one of a song with ten stems; if in doubt give those 48 songs `neg` < 1.
* Songs with 40-90 tracks (Cosmoose, SpinScissor, Overclock) reach 14-22 events per minute; many are parts of one idea on several tracks.
* 231 of 377 mixes are the plain sum of the stems (no mastering, balance as exported); 146 are the released mix, checked against
  the stems (loudness curves r >= 0.55, mostly > 0.85, offsets corrected).
* Gradual entries (filter, fade-in) are masked, not labelled. The end of a song is masked for drop-outs.
* 50 songs are by one producer (Stellar Art Wars), 50 by one jazz group, 48 by Nine Inch Nails. All are in training, none held out.

## Use

```python
from gen.multitrack.multitrack_data import load_multitrack, LABELLED, frame_mask
train, held_out = load_multitrack()                 # PTracks like listener_data.load_listener()
train, held_out = load_multitrack(licences="open")  # without NonCommercial songs
# in the loss of the real rows: lab is what PatternSampler returns
m = frame_mask(lab)                                 # (B, len(EVENTS), L), 1 where the type is labelled at that frame
from gen.multitrack.multitrack_loss import multitrack_loss
loss = multitrack_loss(z_real, lab_real)            # joins + drop-outs + their salience, masked
```

These songs need their own pool and loss next to the listening model's songs (one `PatternSampler` each, or a third pool):
`finetune_listener.listener_loss` would teach them "Tension 0, no switch".

`frame_mask` reads bits stored in the `state` column, which real songs do not use, so `PatternSampler` needs no change. Do not
feed these rows to a loss that trains `state`, `tension` or the grid heads: those columns are not labels here.
Frames with mask 1 and no event are real negatives (use `neg` = 1, unlike the listening model's 0.4).

## Commands (repo root)

```bash
PY=data/.tools/venv/bin/python; M=src/training/gen/multitrack
nohup nice $PY $M/fetch.py > data/gen/logs/Y-fetch.log 2>&1 &
nohup bash $M/run_all.sh > data/gen/logs/Y-run.log 2>&1 &      # catalogue, features, beats, mel, labels, split
$PY $M/check_generated.py --part test; $PY $M/check_medleydb.py; $PY $M/check_jazzsamba.py
$PY $M/plots.py [song ids]; $PY -m pytest $M -q
```
