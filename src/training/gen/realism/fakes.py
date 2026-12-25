"""Obviously fake material for sanity checks (and test fixtures).

1. `make_click_set`: numpy-synthesised, perfectly quantised loop tracks
   (sine kick, noise snare / hats, saw bass, sine pads; constant velocity;
   16-bar sections switching layers) written in the generator layout
   <out>/<genre>_<seed>/mix.flac + labels.json, so they also exercise the
   generated-set adapter. A good benchmark must separate them ~100 %.
2. Transforms of real tracks (applied to TrackData, so they work on Harmonix
   mel too):
     shuffle<seed>  regular bars in random order (destroys phrase / section
                    structure, keeps every bar's content and timing)
     loop4          the first 4 regular bars after 25 % of the track repeated
                    over the whole length (the "copy-paste loop" failure mode)
"""

from __future__ import annotations

import json
import os

import numpy as np

from gen.realism import frontend as fe
from gen.realism.genres import GENRES
from gen.realism.trackdata import TrackData

# ── Transforms ───────────────────────────────────────────────────────────────


def concat_spans(td: TrackData, spans: list[tuple[float, float]]) -> TrackData:
    """New TrackData made of the source time spans in the given order. Frame
    counts follow the exact cumulative output time, so rounding never drifts."""
    durs = np.array([b - a for a, b in spans])
    T = np.concatenate([[0.0], np.cumsum(durs)])

    def cat(x, fps):
        if x is None:
            return None
        parts = []
        for k, (a, _) in enumerate(spans):
            n = int(round(T[k + 1] * fps)) - int(round(T[k] * fps))
            s = int(round(a * fps))
            p = x[s : s + n]
            if len(p) < n:  # pad at the track end
                p = np.concatenate([p, np.repeat(x[-1:], n - len(p), axis=0)])
            parts.append(p)
        return np.concatenate(parts, axis=0)

    def shift(ev):
        if ev is None:
            return None
        out = [ev[(ev >= a - 1e-6) & (ev < b - 1e-6)] - a + T[k] for k, (a, b) in enumerate(spans)]
        return np.concatenate(out)

    return TrackData(
        mel=cat(td.mel, fe.MEL_FPS), beats=shift(td.beats), downbeats=shift(td.downbeats),
        beat_source="gt" if td.beat_source == "tracked" else td.beat_source,  # grid is exact after the cut
        hr=cat(td.hr, fe.HR_FPS), chroma=cat(td.chroma, fe.CHROMA_FPS), meta=dict(td.meta),
    )


def apply_transform(td: TrackData, name: str) -> TrackData | None:
    """Applies a named transform (see module doc); None if not applicable."""
    g = td.grid
    if g is None or g.n_bars < 16:
        return None
    # Use the (smoothed) grid's bars; beats inside are taken from that grid too.
    base = TrackData(td.mel, g.beats, g.beats[g.bar_beat], td.beat_source, td.hr, td.chroma, meta=td.meta)
    bars = list(zip(g.bar_t0, g.bar_t1))
    if name.startswith("shuffle"):
        rng = np.random.default_rng(int(name[7:] or 0))
        order = rng.permutation(len(bars))
        return concat_spans(base, [bars[i] for i in order])
    if name == "loop4":
        s = len(bars) // 4
        loop = bars[s : s + 4]
        return concat_spans(base, [loop[i % 4] for i in range(len(bars))])
    raise ValueError(f"unknown transform {name}")


# ── Synthesised click / loop tracks ──────────────────────────────────────────

SR_OUT = 44100
_TEMPO = {"house": 124, "techno": 130, "dnb": 174, "hiphop": 90, "pop": 110, "band": 120}
# 16-step patterns per genre: kick, snare, hat (1 = hit).
_PATTERNS = {
    "house": ("1000100010001000", "0000100000001000", "0010001000100010"),
    "techno": ("1000100010001000", "0000000000001000", "1111111111111111"),
    "dnb": ("1000000000100000", "0000100000001000", "1010101010101010"),
    "hiphop": ("1000001000100000", "0000100000001000", "1010101010101010"),
    "pop": ("1000000010000000", "0000100000001000", "1010101010101010"),
    "band": ("1000000010100000", "0000100000001000", "1010101010101010"),
}


def _env(n: int, tau: float) -> np.ndarray:
    """Exponential decay envelope of n samples, time constant tau (s)."""
    return np.exp(-np.arange(n) / (tau * SR_OUT))


def _drums() -> dict[str, np.ndarray]:
    """One-shot kick / snare / hat."""
    rng = np.random.default_rng(1)
    n = int(0.3 * SR_OUT)
    t = np.arange(n) / SR_OUT
    kick = np.sin(2 * np.pi * (50 * t + 60 * (1 - np.exp(-t / 0.03)) * 0.03)) * _env(n, 0.12)
    snare = (0.6 * rng.standard_normal(n) * _env(n, 0.06) + 0.4 * np.sin(2 * np.pi * 190 * t) * _env(n, 0.05))
    hat = np.diff(rng.standard_normal(n + 1)) * _env(n, 0.015) * 0.3
    return {"kick": kick, "snare": snare, "hat": hat}


def synth_track(genre: str, seed: int, dur: float = 90.0, jitter_ms: float = 0.0) -> tuple[np.ndarray, dict]:
    """One quantised loop track and its labels (beats, downbeats, genre).
    `jitter_ms`: Gaussian timing noise per drum hit (0 = perfectly quantised)."""
    rng = np.random.default_rng(seed)
    bpm = _TEMPO[genre] * rng.uniform(0.97, 1.03)
    step = 60.0 / bpm / 4
    n_bars = int(dur / (16 * step))
    total = int((n_bars * 16 * step + 1.0) * SR_OUT)
    y = np.zeros(total)
    oneshots = _drums()
    pats = _PATTERNS[genre]
    roots = rng.choice([45, 47, 48, 50, 52, 53, 55], size=4)  # 4-bar chord loop (MIDI)
    for bar in range(n_bars):
        section = (bar // 16) % 3  # 0 = full, 1 = no kick, 2 = drums only
        for s in range(16):
            for name, pat in zip(("kick", "snare", "hat"), pats):
                jit = rng.normal(0.0, jitter_ms / 1000.0) if jitter_ms > 0 else 0.0
                t0 = max(0, int(round(((bar * 16 + s) * step + jit) * SR_OUT)))
                if pat[s] == "1" and not (name == "kick" and section == 1):
                    o = oneshots[name]
                    y[t0 : t0 + len(o)] += o[: len(y) - t0]
        if section != 2:  # pad + bass per bar
            f = 440.0 * 2 ** ((roots[bar % 4] - 69) / 12)
            t0 = int(round(bar * 16 * step * SR_OUT))
            n = int(16 * step * SR_OUT)
            t = np.arange(n) / SR_OUT
            pad = sum(np.sin(2 * np.pi * f * r * 2 * t) for r in (1.0, 1.26, 1.5)) * 0.05
            gate = ((t / (2 * step)) % 1.0) < 0.6  # bass retriggered on every 8th (grid-exact)
            bass = 0.15 * (2 * ((f / 2 * t) % 1.0) - 1) * gate
            y[t0 : t0 + n] += (pad + bass)[: len(y) - t0]
    y = 0.8 * y / (np.abs(y).max() + 1e-9)
    beats = [round(k * 4 * step, 6) for k in range(n_bars * 4)]
    labels = {"genre": genre, "bpm": bpm, "beats": [[b, k % 4 + 1] for k, b in enumerate(beats)],
              "downbeats": beats[::4], "source": "realism.fakes.synth_track"}
    return y.astype(np.float32), labels


def make_click_set(out_dir: str, per_genre: int = 8, seed: int = 0, dur: float = 90.0,
                   genres: tuple[str, ...] = GENRES) -> list[str]:
    """Writes a fake generated set (skips existing tracks); returns track dirs."""
    import soundfile as sf

    dirs = []
    for genre in genres:
        gi = GENRES.index(genre)  # stable ids whatever subset of genres is requested
        for i in range(per_genre):
            s = seed * 10_000 + gi * 1000 + i
            d = os.path.join(out_dir, f"{genre}_{s:09d}")
            dirs.append(d)
            if os.path.exists(os.path.join(d, "labels.json")):
                continue
            y, lab = synth_track(genre, s, dur)
            os.makedirs(d, exist_ok=True)
            sf.write(os.path.join(d, "mix.flac"), np.stack([y, y], axis=1), SR_OUT, subtype="PCM_16")
            with open(os.path.join(d, "labels.json.tmp"), "w") as fh:
                json.dump(lab, fh)
            os.replace(os.path.join(d, "labels.json.tmp"), os.path.join(d, "labels.json"))
    return dirs
