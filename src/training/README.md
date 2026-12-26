# Training code

Everything that produced the model. It grew in eight days inside another project and was copied here unchanged apart from paths and names, so that the published numbers can be reproduced; it is
research code, not a library. To *use* the model you only need `src/pixelmapper_auris`.

| folder | what | start reading at |
|---|---|---|
| `train/` | input features, microphone augmentation, the building blocks of the networks, Harmonix data | `features.py`, `model.py` |
| `gen/compose/`, `gen/labels.py`, `gen/score.py` | composer of the generated tracks and their exact labels | `gen/LABELS.md` |
| `gen/render/`, `gen/sounds/` | instruments, effects, mix; sound library with licences | `gen/sounds/SOURCES.md` |
| `gen/realism/`, `gen/probe/` | how real the tracks look; whether they help on real music (paper 3.3) | `gen/probe/README.md` |
| `gen/realdata/`, `gen/multitrack/`, `gen/extref/` | download and labels of FMA songs, songs with stems, evaluation sets | the README in each |
| **`gen/pattern/`** | **targets, networks, training, teacher, decoding, viewer with live mode** | `train_large.py`, `train_grid.py`, `lag_model.py` |
| `analyze/` | parts of an offline song analyser that are still in use (beats, stems, structure) | `grid.py` |
| `bench/` | evaluations and figures of the paper | `versions.py`, `beat.py` |

`evaluate_all.sh` recomputes the tables, `export_release.py` packs a run into `model/`.

**Names.** In the code *deviation* means fill, *boundary* means section, *salience* means size, *Astra* or *listener* means the language model that annotated songs, *taught* means songs labelled by the
teacher. `astra_*.py` and `listener_*.py` handle the annotations.

**Viewer.** `PATTERN_SET=v4 $PY src/training/gen/pattern/serve.py` serves the page that was used for listening and for the live tests (macOS for system audio; needs `bun` to rebuild).

**Left out:** the melody and special-sound experiments (paper, section 8), and the first rule engine.

Some READMEs in subfolders are working notes from the time of development and mention files or numbers that were replaced later. Where they differ from [PAPER.md](../../PAPER.md), the paper is right.
