"""Hand-built Scores for renderer tests and demos (not the real composer).

`make_test_score(seed, style, roles, bars, bpm)` writes simple, role-typical
patterns (four-on-the-floor kick, backbeat snare, 8th/16th hats, a bass
line, chord stabs/pads, arps, a lead melody, strums, risers ...) with mild
humanisation, so every engine and the fx/master chain get exercised.
"""

from __future__ import annotations

import numpy as np

from gen.render.presets import make_preset
from gen.score import DRUM_ROLES, Layer, Note, Score, Section

# A-minor-ish progression: Am - F - C - G (root MIDI pitches + triads).
PROG = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [48, 52, 55]), (55, [55, 59, 62])]


def _pattern(role: str, bar: int, beat_s: float, rng: np.random.Generator):
    """(offset_s, pitch, vel, dur_s, tags) tuples for one 4/4 bar of `role`."""
    ev = []
    root, triad = PROG[bar % len(PROG)]
    s16 = beat_s / 4
    if role == "kick":
        ev = [(b * beat_s, 36, 0.9, 0.2, []) for b in range(4)]
    elif role in ("snare", "clap", "rim"):
        ev = [(b * beat_s, 38, 0.85, 0.2, []) for b in (1, 3)] + [(3.75 * beat_s, 38, 0.3, 0.1, ["ghost"])]
    elif role in ("hat_closed", "shaker", "tambourine"):
        ev = [(i * s16, 42, 0.5 + 0.3 * (i % 2 == 0), 0.05, []) for i in range(16)]
    elif role in ("hat_open", "ride"):
        ev = [((b + 0.5) * beat_s, 46, 0.7, 0.3, []) for b in range(4)]
    elif role == "crash":
        ev = [(0.0, 49, 0.9, 2.0, [])] if bar % 4 == 0 else []
    elif role.startswith("tom"):
        ev = [((12 + i) * s16, 45, 0.8, 0.3, ["fill"]) for i in range(4)] if bar % 4 == 3 else []
    elif role == "perc":
        ev = [(i * s16, 60, 0.6, 0.1, []) for i in (3, 6, 10, 13)]
    elif role in ("bass", "sub_bass"):
        ev = [(i * 2 * s16, root - 12 + (12 if i % 4 == 3 else 0), 0.8, 1.6 * s16, []) for i in range(8)]
    elif role in ("pad", "organ"):
        ev = [(0.0, p, 0.6, 4 * beat_s, []) for p in triad]
    elif role in ("chords", "piano"):
        ev = [(b * beat_s + 0.5 * beat_s, p, 0.7, 0.4 * beat_s, []) for b in range(4) for p in triad]
    elif role in ("arp", "pluck"):
        ev = [(i * s16, triad[i % 3] + 12, 0.7, 0.9 * s16, []) for i in range(16)]
    elif role in ("lead", "vocal"):
        mel = [0, 3, 7, 5, 3, 0, -2, 0]
        ev = [(i * beat_s / 2, triad[0] + 12 + mel[i], 0.8, 0.45 * beat_s, []) for i in range(8)]
    elif role in ("guitar_strum",):
        for b in range(4):
            down = b % 2 == 0
            strings = [triad[0] - 12, triad[1] - 12, triad[2] - 12, triad[0], triad[1], triad[2]]
            order = strings if down else strings[::-1]
            for k, p in enumerate(order):
                ev.append((b * beat_s + k * 0.012, p, 0.75, 0.9 * beat_s, ["strum", "down" if down else "up"]))
    elif role == "guitar_riff":
        ev = [(i * 2 * s16, root - 12 + (7 if i % 3 == 2 else 0), 0.8, 1.5 * s16, ["palm_mute"] if i % 2 else [])
              for i in range(8)]
    elif role == "fx_riser":
        ev = [(0.0, 60, 0.8, 4 * beat_s * 2, [])] if bar % 4 == 2 else []
    elif role == "fx_noise_sweep":
        ev = [(0.0, 60, 0.7, 4 * beat_s * 2, [])] if bar % 4 == 2 else []
    elif role in ("fx_impact", "fx_downlifter"):
        ev = [(0.0, 36, 0.9, 4 * beat_s, [])] if bar % 4 == 0 else []
    return ev


def make_test_score(seed: int = 1, style: str = "house", roles=None, bars: int = 8, bpm: float = 124.0,
                    sr: int = 44100, humanise_ms: float = 8.0) -> Score:
    """Small Score with one layer per role (default: a typical band/edm set)."""
    rng = np.random.default_rng(seed)
    roles = roles or ["kick", "snare", "hat_closed", "hat_open", "bass", "chords", "pad", "lead", "fx_riser"]
    beat_s = 60.0 / bpm
    bar_s = 4 * beat_s
    dur = bars * bar_s + 2.0
    layers = []
    for role in roles:
        grp = "drums" if role in DRUM_ROLES else role.split("_")[0]
        lid = f"{grp}.{role}"
        preset = make_preset(role, style, np.random.default_rng([seed, len(layers)]))
        notes = []
        for bar in range(bars):
            for off, p, v, d, tags in _pattern(role, bar, beat_s, rng):
                g = bar * bar_s + off
                t = max(0.0, g + rng.normal(0, humanise_ms / 1000.0))
                vel = float(np.clip(v + rng.normal(0, 0.08), 0.05, 1.0))
                notes.append(Note(t=float(t), dur=float(d), pitch=int(p), vel=vel, grid_t=float(g), tags=list(tags)))
        layers.append(Layer(id=lid, role=role, instrument={"role": role, "preset": preset}, notes=notes))
    beats = [i * beat_s for i in range(bars * 4)]
    return Score(seed=seed, genre=style, sr=sr, duration_s=dur, time_signature=(4, 4), beat_times=beats,
                 beat_in_bar=[i % 4 + 1 for i in range(bars * 4)], downbeat_times=beats[::4], tempo_bpm=bpm,
                 tatum_per_beat=4, key={"tonic": 9, "mode": "minor", "name": "A minor"}, chords=[],
                 sections=[Section("main", "groove", 0, bars, 0.0, bars * bar_s, 0.8)], layers=layers)
