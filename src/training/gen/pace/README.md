# Pace

How fast music feels at the same tempo ("bam … bam" against "babababam"), and the moments at which that doubles, halves or goes back.
A light that follows only the tempo misses this, and it often builds up tension before a drop.

**Pace = hits per beat of everything that plays a rhythm.** Voices, solo instruments, pads, crashes and effects do not count: they move in
phrases. A singer alone has no pace. Labels show that the pace does not drift: it has levels, and the median jump is close to one octave (a
doubling or halving) in all three sources.

| file | what |
|---|---|
| `labels.py` | hits from notes (generated tracks, RWC) or stems, hits per beat, best piecewise constant fit |
| `features.py` | input: 48 bands, 86 frames per second; every song also through a random room and microphone; "voice" and "bare" versions of songs with stems |
| `trust.py` | labels of real songs count little where a first network clearly hears another level |
| `data.py`, `net.py`, `train.py` | frame targets, network (0.44 M parameters, 11.7 s of memory), training and test |
| `decode.py` | from the curves to a pace that holds its level, live |

```bash
PY=data/.tools/venv/bin/python; P=src/training/gen/pace; export PATTERN_SET=v4
$PY $P/labels.py && $PY $P/features.py && $PY $P/labels.py   # labels, spectra (20 min), labels of the extra versions
$PY $P/train.py --name first --minutes 15 && $PY $P/trust.py --run first
$PY $P/train.py --name p3 --minutes 60 && $PY $P/train.py --name p3 --test
```

Result (`p3`, 26 December, 60 minutes on an Apple M3; songs that were never trained on):

| level within half an octave | from the file | in a room with a microphone |
|---|---:|---:|
| spectral rises without a network (its constant bias removed) | 72 % | 67 % |
| **pace network** | **94 %** | **92 %** |

30 songs, 10 of each source, measured where the label is trusted (80 % of the stem songs, 94 % of RWC). "Only a voice, so no pace" is right 96 % of the
time. On generated tracks, whose steps are exact, 87 % of the steps of 0.8 octaves and more are followed. On songs with stems and on RWC only a fifth of the computed
steps is; how many of the others are errors of the label is open. The separate outputs for "it steps now" are weak (F 0.2 to 0.35): most steps are found through the
level, within 0.3 to 0.6 s.

Lessons:

* **The labels from stems were the weak point.** Checked on generated tracks with stems (truth known), the first rule put 71 to 74 % of the
  beats within half an octave of the truth; onset strength against its own surroundings, and a drum stem read as lows, middle and highs, gave
  83 to 87 %.
* **Compare the training input with the live input.** The first spectra were clipped at +17 dB, below the level of loud music. Nothing failed;
  only the comparison of the Rust version with Python on the same recording showed it.
