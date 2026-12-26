# Pixelmapper Auris

A small model that listens to music live and says what stage light needs to know: **is tension building, does something change now, where
is the beat.** *Auris* is Latin for ear. It is the audio model of [Pixelmapper](https://github.com/fabian1606/pixelmapper), an open-source app for stage light, and works without the app.

* **Live:** the result at any moment depends on the past only. 21.5 values per second.
* **Small:** 2.9 million parameters, 11.6 MB, about 2 % of one CPU core for a file, more when used live.
* **Trained without human labels** for tension and change: generated music, songs with stems, aligned scores, an audio language model and an offline teacher.

![A held-out song: reference, teacher and live model](figures/example.png)

## Results in short

| on songs the model has not seen | this model | for comparison |
|---|---:|---|
| tension, correlation with the reference | 0.39 | teacher that hears the whole song 0.59 |
| drops in club music with raised tension before them (expert marks) | 97 % | by chance 47 % |
| any change, F | 0.49 | a perfect model would reach about 0.61 against this reference |
| downbeat F, Harmonix songs / RWC dance | 0.93 / 0.86 | Beat This! Live 0.90 / 0.85 |
| downbeat F, RWC rock, pop, latin, jazz, world | 0.69 | Beat This! Live 0.82 |

The full story is in **[PAPER.md](PAPER.md)**.

## Use

```bash
git clone https://github.com/fabian1606/pixelmapper-auris && cd pixelmapper-auris
pip install -e .
python -m pixelmapper_auris song.wav                 # prints changes with time and tension
python -m pixelmapper_auris song.wav --json out.json # curves, events, beats
```

```python
from pixelmapper_auris import Auris

model = Auris.load("model")
result = model.analyze("song.wav")
result.curves["tension"]     # numpy array, result.fps values per second
result.events[0]             # Event(time=12.4, type='enter', probability=0.71, size=0.35)
result.beats[0]              # Beat(time=0.51, in_bar=1, bar=1, meter=4)

live = model.stream(48000)   # sample rate of the input
part = live.push(samples)    # mono blocks of about 100 ms, gives new curve values, events and beats
```

**Advice for light:** use tension as a slow control. Treat every event as "something changes" with its `size`, and its type as a hint; types are often confused.
The thresholds in `model/config.json` set how many events you get. In the first seconds the beat is still searching.

## Pace, a third network

`model/pace.safetensors` hears how fast music *feels* at the same tempo: hits per second of everything that plays a rhythm, singers left out, and when that doubles or
halves. 0.44 M parameters, 86 values per second. It is newer than the paper and not yet part of the Python package; Pixelmapper uses it. How it was made and measured:
[src/training/gen/pace](src/training/gen/pace/README.md).

## What is where

| | |
|---|---|
| [PAPER.md](PAPER.md) | the report: task, data, model, evaluation, results, failures, limits |
| [HISTORY.md](HISTORY.md) | what was done when and why, version by version |
| [AI_COLLABORATION.md](AI_COLLABORATION.md) | who had which idea, how the agents were set up and prompted, with quotes and dates |
| [DATA.md](DATA.md) | how every data source was obtained and prepared, with commands |
| [DATA_LICENSES.md](DATA_LICENSES.md) | licences of the training data, open points |
| [ATTRIBUTION.csv](ATTRIBUTION.csv) | credits for all 2 671 real songs |
| `model/` | weights, settings, [model card](model/README.md); `model/app/` the same in the format Pixelmapper reads (`src/app/`) |
| `src/pixelmapper_auris/` | the package for using the model (numpy, scipy, torch) |
| `src/training/` | everything that produced it: generator (`gen/compose`, `gen/render`), labels, training, viewer (`gen/pattern`), evaluations (`bench`) |
| `results/`, `figures/` | numbers and pictures of the paper |
| `data/` | not in the repository: a link to the data folder (about 280 GB) |

```bash
python -m pytest tests                 # released package = training code, live = file
PATTERN_SET=v4 python -m pytest src/training --import-mode=importlib   # 590 tests, needs the data folder, 6 minutes
```

## Licence

| part | licence | text |
|---|---|---|
| code (`src/`, `tests/`) | Apache 2.0 | [LICENSE](LICENSE) |
| weights (`model/`) | CC BY-NC-SA 4.0, non-commercial | [model/LICENSE](model/LICENSE) |
| paper, documentation, figures, results | CC BY 4.0 | [LICENSE-DOCS](LICENSE-DOCS) |

The weights are non-commercial because much of the training music is licensed that way. What is certain and what is not about the training data is written in [DATA_LICENSES.md](DATA_LICENSES.md).
The training data itself is not part of this repository and keeps its own licences.
