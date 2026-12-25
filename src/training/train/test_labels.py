"""Tests for the offline label derivation (`labels.py`) on synthetic tracks.

Run (from the repo root):
    data/.tools/venv/bin/python -m pytest src/training/train/test_labels.py -q

The synthetic track is a mel power spectrogram with a known structure:
groove (kick + bass + hats + pad) → breakdown (pad only) → build-up (pad +
rising hats / snare roll, no bass) → drop (everything, louder) → silence.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as L  # noqa: E402

# ── Synthetic track ─────────────────────────────────────────────────────────

BPM = 120.0
BEAT_S = 60.0 / BPM  # 0.5 s
BAR_S = 4 * BEAT_S  # 2 s
# Section plan in bars: (label, bars, kind).
PLAN = [
    ('intro', 2, 'groove'),
    ('verse', 16, 'groove'),
    ('break', 8, 'breakdown'),
    ('build', 4, 'build'),
    ('chorus', 16, 'drop'),
    ('outro', 4, 'groove'),
]
SILENCE_BARS = 2  # digital silence after the music (`end` label)


def _bands(lo: float, hi: float) -> np.ndarray:
    """Indices of the mel bands with centre in [lo, hi)."""
    return np.nonzero(L.band_mask(lo, hi))[0]


def synth_track(seed: int = 0) -> tuple[np.ndarray, L.Annotations, dict[str, float]]:
    """Build an (80, T) mel power track + annotations; returns section start times too."""
    rng = np.random.default_rng(seed)
    n_bars = sum(b for _, b, _ in PLAN) + SILENCE_BARS
    n = int(round(n_bars * BAR_S * L.FPS))
    p = np.full((L.N_MELS, n), 1e-9)
    bass, mid, high = _bands(40, 250), _bands(250, 4000), _bands(4000, 11025)
    decay = np.exp(-np.arange(8) / 2.0)  # hit envelope (frames)

    def hit(f: int, bands: np.ndarray, level: float) -> None:
        """Add a decaying percussive hit at frame f."""
        seg = decay[: max(0, min(len(decay), n - f))]
        p[np.ix_(bands, np.arange(f, f + len(seg)))] += level * seg[None, :]

    starts: dict[str, float] = {}
    t = 0.0
    for label, bars, kind in PLAN:
        starts[label] = t
        a, b = int(round(t * L.FPS)), int(round((t + bars * BAR_S) * L.FPS))
        # Sustained pad in the mids everywhere (vocals / keys).
        p[mid, a:b] += 0.05 * (1 + 0.1 * rng.random((len(mid), b - a)))
        gain = 1.6 if kind == 'drop' else 1.0
        for k in range(int(bars * 4)):
            bt = t + k * BEAT_S
            f = int(round(bt * L.FPS))
            if kind in ('groove', 'drop'):
                hit(f, bass, 4.0 * gain)  # kick
                p[bass, f:f + int(BEAT_S * L.FPS)] += 0.8 * gain  # bass line
                hit(f + int(BEAT_S * L.FPS / 2), high, 0.05 * gain)  # off-beat hat
            if kind == 'build':
                # Rising snare roll: 2 → 4 hits per beat, louder towards the drop.
                prog = k / (bars * 4)
                sub = 2 if prog < 0.5 else 4
                for s in range(sub):
                    hit(f + int(s * BEAT_S * L.FPS / sub), high, 0.02 + 0.1 * prog)
        t += bars * BAR_S
    starts['end'] = t
    # Annotations: beats over the music part only, 4/4.
    n_beats = int(round(t / BEAT_S))
    beats = np.arange(n_beats) * BEAT_S
    ann = L.Annotations(
        track='synthetic',
        beats=beats,
        beat_in_bar=(np.arange(n_beats) % 4) + 1,
        segments=[(starts[lab], lab) for lab, _, _ in PLAN] + [(t, 'end')],
        bpm=BPM,
        genre='Test',
    )
    return p, ann, starts


def _frames(t0: float, t1: float) -> slice:
    """Frame slice for a time range."""
    return slice(int(round(t0 * L.FPS)), int(round(t1 * L.FPS)))


# ── Tests ───────────────────────────────────────────────────────────────────

def test_mel_band_centers() -> None:
    """Slaney mel centres: increasing, inside (0, 11025), linear spacing below 1 kHz."""
    c = L.mel_band_centers()
    assert c.shape == (80,)
    assert np.all(np.diff(c) > 0)
    assert 0 < c[0] < 150 and 10000 < c[-1] < 11025
    lin = c[c < 1000]
    assert np.allclose(np.diff(lin), np.diff(lin)[0], rtol=1e-6)
    assert 2 <= L.band_mask(*L.BASS_HZ).sum() <= 6
    assert L.band_mask(*L.HIGH_HZ).sum() >= 10


def test_normalize_label() -> None:
    """Numeric / underscore suffixes are stripped, case folded."""
    assert L.normalize_label('chorus2') == 'chorus'
    assert L.normalize_label('Verse_1') == 'verse'
    assert L.normalize_label('chorus_instrumental') == 'chorus_instrumental'
    assert L.normalize_label('end') == 'end'


def test_synthetic_track_states() -> None:
    """Breakdown, build-up, drop and silence land where the synthetic structure puts them."""
    p, ann, st = synth_track()
    lab = L.derive_labels(p, ann)
    n = p.shape[1]
    for arr in (lab.beat, lab.downbeat, lab.boundary, lab.state, lab.tension, lab.bars_to_drop, lab.energy):
        assert arr.shape == (n,)
    assert lab.state.dtype == np.uint8 and lab.tension.dtype == np.float32

    state = lab.state
    # Drop: exactly one, at the chorus start, lasting DROP_BARS bars.
    drop_t = np.array(lab.debug['drops']) / L.FPS
    assert len(drop_t) == 1, drop_t
    assert abs(drop_t[0] - st['chorus']) < BEAT_S
    drop_seg = state[_frames(st['chorus'] + 0.1, st['chorus'] + L.DROP_BARS * BAR_S - 0.1)]
    assert np.all(drop_seg == L.DROP)
    assert np.all(state[_frames(st['chorus'] + L.DROP_BARS * BAR_S + 0.1, st['outro'] - 0.1)] == L.GROOVE)
    # Build-up: the labelled build section, tension ramps 0 → 1, countdown in bars.
    build = _frames(st['build'] + 0.05, st['chorus'] - 0.05)
    assert np.all(state[build] == L.BUILDUP)
    ten = lab.tension[build]
    assert np.all(np.diff(ten) >= 0) and ten[0] < 0.1 and ten[-1] > 0.95
    btd = lab.bars_to_drop[build]
    assert abs(btd[0] - 4) < 0.2 and btd[-1] < 0.1 and np.all(np.diff(btd) < 0)
    assert np.all(lab.bars_to_drop[state != L.BUILDUP] == -1)
    assert np.all(lab.tension[state != L.BUILDUP] == 0)
    # Breakdown: most of the break section.
    brk = state[_frames(st['break'] + BAR_S, st['build'] - 0.1)]
    assert (brk == L.BREAKDOWN).mean() > 0.9
    # Verse is groove.
    assert np.all(state[_frames(st['verse'] + 0.1, st['break'] - 0.1)] == L.GROOVE)
    # Silence after `end`.
    assert np.all(state[_frames(st['end'] + 0.1, n / L.FPS)] == L.SILENCE)


def test_synthetic_energy_and_impulses() -> None:
    """Energy is ordered drop > groove > breakdown > silence; impulses match the annotation."""
    p, ann, st = synth_track()
    lab = L.derive_labels(p, ann)
    e = lab.energy
    assert e.min() >= 0 and e.max() <= 1
    verse = e[_frames(st['verse'] + 2, st['break'] - 1)].mean()
    brk = e[_frames(st['break'] + 2, st['build'] - 1)].mean()
    drop = e[_frames(st['chorus'] + 2, st['outro'] - 1)].mean()
    assert drop > verse > brk + 0.2
    assert e[_frames(st['end'] + 0.5, p.shape[1] / L.FPS)].max() == 0
    assert lab.beat.sum() == len(ann.beats)
    assert lab.downbeat.sum() == (ann.beat_in_bar == 1).sum()
    # Boundaries: every section start except t=0 and `end`.
    assert lab.boundary.sum() == len(PLAN) - 1


def test_flat_track_has_no_drops() -> None:
    """A track with a constant groove gets no drop and no breakdown."""
    p, ann, _ = synth_track()
    # Overwrite everything with a copy of the verse texture (one bar tiled).
    bar_f = int(round(BAR_S * L.FPS))
    src = p[:, int(round(4 * BAR_S * L.FPS)):int(round(4 * BAR_S * L.FPS)) + bar_f]
    music_f = int(round(sum(b for _, b, _ in PLAN) * BAR_S * L.FPS))
    reps = int(np.ceil(music_f / bar_f))
    p2 = p.copy()
    p2[:, :music_f] = np.tile(src, reps)[:, :music_f]
    lab = L.derive_labels(p2, ann)
    assert len(lab.debug['drops']) == 0
    assert not np.any(lab.state == L.BREAKDOWN)
    assert not np.any(lab.state == L.BUILDUP)


def test_digital_silence_mid_track() -> None:
    """A run of digital silence inside the music is labelled silence."""
    p, ann, st = synth_track()
    a = _frames(st['verse'] + 4 * BAR_S, st['verse'] + 4 * BAR_S + 1.0)
    p[:, a] = 0.0
    lab = L.derive_labels(p, ann)
    assert np.all(lab.state[a] == L.SILENCE)
    assert np.all(lab.energy[a] == 0)


if __name__ == '__main__':
    # Plain-assert runner (no pytest needed).
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'ok {name}')
