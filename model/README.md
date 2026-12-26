---
license: cc-by-nc-sa-4.0
language: en
tags:
- music
- audio
- music-information-retrieval
- beat-tracking
- real-time
- stage-lighting
library_name: pixelmapper-auris
---

# Pixelmapper Auris v9.1

> Research model with a technical report, not peer reviewed. For the training data see "Licence" below.

A causal network with 2.9 million parameters that listens to music and outputs, 21.5 times per second: a **tension** curve (is something building up), moments of **change** (pattern switch, fill, something joins or drops out, release, section) with their size, a coarse song state, and
**beat and downbeat**.

## Intended use

Light, visuals or other installations that react to live or recorded music. Non-commercial.

Not intended for: judging or ranking music, exact transcription, identifying songs or artists, structure analysis where the whole song is available (offline models are better).

## Use

```python
from pixelmapper_auris import Auris        # package in the repository of this model

model = Auris.load("path/to/this/folder")
result = model.analyze("song.wav")    # result.curves, result.events, result.beats
live = model.stream(48000)            # live.push(samples) for live audio
```

`config.json` holds the names of the 24 outputs and the threshold of each event type; `model.safetensors` the weights.
`pace.json` and `pace.safetensors` are a separate network for the pace of the music (hits per second; see `src/training/gen/pace/README.md` in the repository), trained on
generated tracks, songs with stems and RWC pieces from the list in `ATTRIBUTION.csv`. `app/` holds all weights as float16 for the Pixelmapper app. Same licence.

| output | range | meaning |
|---|---|---|
| `tension` | 0..1 | rises while the music signals that something is coming, falls when it comes; a loud steady groove is 0. Most of the time it stays below 0.2 |
| `switch`, `fill`, `enter`, `leave`, `release`, `section` | probability | peaks at moments of change; use `result.events` for single events |
| `size.*` | 0..1 | how much of the music changed |
| `state.*` | probability | groove, breakdown, buildup, drop, silence |
| `beat`, `downbeat` | probability | use `result.beats` for a steady count |
| `energy`, `fade`, `same1`, `same4`, `age` | 0..1 | intended energy, fading out, how much repeats the bar 1 / 4 bars ago, time since the last change; trained on generated music only, not evaluated |

## Training data

2 671 real songs (730 Harmonix, 1 489 Free Music Archive, 302 with stems, 150 RWC) and 765 generated tracks. Tension and change were labelled without people: by construction, by calculation from stems and scores, by an audio language model (GPT-6.3 Astra), and by an offline teacher. Credits: `ATTRIBUTION.csv`.

## Results

| measure (unseen songs) | value | comparison |
|---|---:|---|
| tension, correlation with the annotations of the language model, 76 songs | 0.39 | offline teacher 0.59 |
| drops with raised tension before them, expert marks, 112 club tracks | 97 % | chance 47 % |
| any change, F at ±1 s | 0.49 | perfect model against this reference about 0.61 |
| beat / downbeat F, 20 songs, mostly pop (Harmonix) | 0.96 / 0.93 | Beat This! Live 0.96 / 0.90 |
| beat / downbeat F, 15 dance pieces (RWC) | 0.95 / 0.86 | Beat This! Live 0.95 / 0.85 |
| beat / downbeat F, 43 rock, pop, latin, jazz, world pieces (RWC) | 0.85 / 0.69 | Beat This! Live 0.88 / 0.82 |

## Limits

* The tension curve is flat: before strong releases it averages 0.23 where the reference has 0.45. Scale it to taste.
* Event types are often confused. "Something changes" is reliable for large changes, the type is a hint.
* Weak on slow suspense, quiet pop, latin and jazz. Not tested on classical or non-Western music.
* The main reference is a language model that also labelled part of the training songs.
* Even where no build is running, tension is not quite zero (about 0.1 on average).
* Behaviour with a microphone in a loud room was simulated in training but not measured.

## Licence

Weights: CC BY-NC-SA 4.0 (`LICENSE` in this folder), because about two thirds of the Creative Commons songs require it. The code is Apache 2.0. Two points about the training data stay uncertain; they and all sources are described in `DATA_LICENSES.md`.
