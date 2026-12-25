"""Shared constants of the pattern model: paths, the head layout (which output
channel predicts what) and, per event type, the detection delay the causal
model is allowed.

The model is instrument-agnostic on purpose: it reports that the BEHAVIOUR of
the music changes (a pattern switches, a bar deviates, something joins or
drops out, tension builds), never which instrument does it. Everything else in
this package (targets, loss, decoding, evaluation, viewer) reads the channel
order and the delays from here.
"""

from __future__ import annotations

import os
from pathlib import Path

from gen.probe.common import FPS, HARMONIX_CACHE, REPO  # noqa: F401  (also puts train/ on sys.path)

# ── Paths ────────────────────────────────────────────────────────────────────

SAMPLES = REPO / "data"
DATA = SAMPLES / "gen" / "pattern"
# Generated sets: (tracks, mel cache in the probe's format, targets of this package). Track ids
# (and so the train / val / test split) are the same in both; pick with the env var PATTERN_SET.
#   v1  the first 504 tracks (role-prior salience, tension from club devices and fills only)
#   v3  regenerated with the composer's tension devices for pop / hip-hop / band and measured layer loudness
GEN_SETS = {
    "v1": (SAMPLES / "gen" / "tracks", SAMPLES / "gen" / "probe" / "cache" / "tracks500", DATA / "targets"),
    "v3": (SAMPLES / "gen" / "tracks_v3", DATA / "cache" / "tracks_v3", DATA / "targets_v3"),
    # v4: v3 with corrected targets + 200 scenario tracks (tracks_v4x: what the v3 model missed, decoys); links, see merge_v4.py
    "v4": (DATA / "v4" / "tracks", DATA / "v4" / "mel", DATA / "v4" / "targets"),
}
SET = os.environ.get("PATTERN_SET", "v3")
GEN_TRACKS, GEN_MEL_CACHE, TARGETS = GEN_SETS[SET]  # mix.flac + labels | mel + beat/downbeat/boundary | <track>.npz targets
HARMONIX_LEVEL_FILE = GEN_SETS["v1"][1] / "calibration.json"  # Harmonix level statistics measured by the probe
RUNS = DATA / "runs"
REAL = DATA / "real"  # mel cache + predictions of real audio
VIEW = DATA / "view"
FEEDBACK = DATA / "feedback"
LOGS = SAMPLES / "gen" / "logs"

# ── Head layout ──────────────────────────────────────────────────────────────
# Output channels of the model, in order. Kinds:
#   grid   impulse heads shared with the probe (beat, downbeat, boundary; real labels exist)
#   event  behaviour-change detectors, trained on a soft "a bit later is fine" target
#   sal    salience 0..1 of the event of the same name (how much of the music changed)
#   frame  per-frame yes/no (is it happening now)
#   state  5-way softmax; reg = regression 0..1 (sigmoid)

GRID = ("beat", "downbeat", "boundary")
EVENTS = ("switch", "deviation", "enter", "leave", "release")
FRAMES = ("fade",)
STATES = ("groove", "breakdown", "buildup", "drop", "silence")
REGS = ("energy", "tension", "same1", "same4", "age")

CHANNELS = (GRID + EVENTS + tuple(f"sal.{e}" for e in EVENTS) + FRAMES
            + tuple(f"state.{s}" for s in STATES) + REGS)
N_OUT = len(CHANNELS)
SL_GRID = slice(0, 3)
SL_EVENT = slice(3, 3 + len(EVENTS))
SL_SAL = slice(SL_EVENT.stop, SL_EVENT.stop + len(EVENTS))
SL_FRAME = slice(SL_SAL.stop, SL_SAL.stop + len(FRAMES))
SL_STATE = slice(SL_FRAME.stop, SL_FRAME.stop + len(STATES))
SL_REG = slice(SL_STATE.stop, SL_STATE.stop + len(REGS))

MIN_SALIENCE = 0.08  # changes smaller than this are not events (one extra hi-hat hit)
AGE_CAP_BARS = 16  # "how long has the pattern been running" saturates here
AGE_MIN_SALIENCE = 0.2  # a change at least this big restarts the age

# ── Allowed detection delay (seconds) ────────────────────────────────────────
# A causal model can only know an event after it started. `late` is how long
# after the true time a detection still counts (and how long the soft training
# target stays up), `early` how much before (anticipation at bar lines).
# enter: one beat of the new sound; leave / switch: about one bar (you only know
# something dropped out or changed its pattern once the expected notes did not
# come); deviation: from its first deviating note to about the end of its bar;
# release: one beat after the resolution point.

EARLY_S = 0.15
LATE_S = {"switch": 2.0, "deviation": 1.5, "enter": 0.5, "leave": 2.0, "release": 0.5, "fade": 4.0}


def late_frames(channel: str) -> int:
    """Allowed lateness of an event channel in frames."""
    return int(round(LATE_S[channel] * FPS))


EARLY_FRAMES = int(round(EARLY_S * FPS))
