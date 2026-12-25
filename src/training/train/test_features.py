"""Tests for features.py (run: python -m pytest test_features.py, or
python test_features.py).

- the resampler equals scipy.signal.upfirdn with the same filter
- the offline features equal librosa.feature.melspectrogram (librosa 0.7
  defaults: reflect padding, Slaney mel, power 2) + log1p
- chunked streaming (random block sizes, 44.1 / 48 / 22.05 kHz) equals the
  one-shot computation
- the resampler choice (ours vs resampy kaiser_best used by Harmonix' librosa
  0.7 `load`) changes the bands by less than a small tolerance (if resampy is
  installed)
- the causal AGC equalises levels
"""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.signal import upfirdn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as fx  # noqa: E402

RNG = np.random.default_rng(7)


def _music_like(sr: int, seconds: float) -> np.ndarray:
    """Test signal: kick-like bursts, a few tones and noise (broadband)."""
    t = np.arange(int(sr * seconds)) / sr
    kick = np.sin(2 * np.pi * 55 * t) * np.exp(-((t % 0.5) * 20))
    tones = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (220, 1760, 7000, 10500))
    noise = 0.05 * RNG.standard_normal(len(t))
    return 0.5 * kick + tones + noise


def _recording_slice(seconds: float = 20.0) -> tuple[np.ndarray, int] | None:
    """First seconds of a real recording (None when the samples are missing)."""
    path = os.path.join(fx.RECORDINGS, "01-techno.wav")
    if not os.path.exists(path):
        return None
    x, sr = fx.load_mono(path)
    return x[: int(sr * seconds)], sr


def test_resampler_matches_upfirdn() -> None:
    """Streaming polyphase resampler == scipy upfirdn (all rates)."""
    for sr in (44100, 48000, 16000):
        x = _music_like(sr, 3.0)
        r = fx.StreamingResampler(sr)
        y = np.concatenate([r.push(x), r.flush()])
        # Reference: scipy's polyphase upfirdn with the same filter, trimmed
        # like resample_poly (delay compensation, ceil(n*up/down) samples).
        full = upfirdn(r.h, x, r.up, r.down)
        n_out = -(-len(x) * r.up // r.down)
        ref = full[r.half // r.down : r.half // r.down + n_out] if r.half % r.down == 0 else None
        if ref is None:
            # Delay not a multiple of `down`: evaluate the definition directly.
            ref = np.array([sum(r.h[j * r.down + r.half - n * r.up] * x[n] for n in range(max(0, (j * r.down + r.half - len(r.h)) // r.up + 1), min(len(x), (j * r.down + r.half) // r.up + 1))) for j in range(0, n_out, 997)])
            y = y[::997]
        assert len(y) == len(ref), (sr, len(y), len(ref))
        assert np.max(np.abs(y - ref)) < 1e-9, (sr, np.max(np.abs(y - ref)))


def test_offline_matches_librosa() -> None:
    """features == librosa.feature.melspectrogram (0.7 defaults) + log1p."""
    import librosa

    for x, sr in [(_music_like(44100, 6.0), 44100), _recording_slice() or (_music_like(48000, 4.0), 48000)]:
        ours = fx.audio_to_logmel(x, sr, log=False)
        r = fx.StreamingResampler(sr)
        y = np.concatenate([r.push(x), r.flush()])  # resampler tested separately
        ref = librosa.feature.melspectrogram(
            y=y, sr=fx.SR, n_fft=fx.N_FFT, hop_length=fx.HOP, n_mels=fx.N_MELS, pad_mode="reflect", power=2.0
        ).T
        assert ours.shape == ref.shape, (ours.shape, ref.shape)
        rel = np.abs(ours - ref) / (ref + 1e-3)
        assert np.max(rel) < 1e-3, np.max(rel)
        # And in the model domain (log1p).
        assert np.max(np.abs(np.log1p(ours) - np.log1p(ref))) < 1e-4


def test_streaming_equals_offline() -> None:
    """Random-size chunks give the same frames as one call (up to float32)."""
    for sr in (44100, 48000, 22050):
        x = _music_like(sr, 5.0)
        full = fx.audio_to_logmel(x, sr)
        s = fx.StreamingLogMel(sr)
        out, i = [], 0
        while i < len(x):
            n = int(RNG.integers(1, 3000))
            out.append(s.push(x[i : i + n]))
            i += n
        out.append(s.flush())
        streamed = np.concatenate(out, axis=0)
        assert streamed.shape == full.shape, (sr, streamed.shape, full.shape)
        assert np.max(np.abs(streamed - full)) < 1e-5, (sr, np.max(np.abs(streamed - full)))


def test_streaming_is_causal() -> None:
    """Frame i is emitted once sample ~ i*HOP + N_FFT/2 (+ resampler
    look-ahead) is in, and earlier frames do not change with later audio."""
    sr = 44100
    x = _music_like(sr, 4.0)
    s = fx.StreamingLogMel(sr)
    got = 0
    for i in range(0, len(x), 128):
        got += len(s.push(x[i : i + 128]))
        n_in_22k = (i + 128) * fx.SR / sr
        # Frames whose right edge (center + N_FFT/2 + 1 for the reflect pad)
        # plus 65 samples of resampler look-ahead (64 zero crossings at 2:1)
        # are covered must have been emitted.
        expected = int((n_in_22k - 65 - fx.N_FFT // 2 - 1) // fx.HOP) + 1
        assert got >= max(expected, 0), (i, got, expected)


def test_resampy_difference_small() -> None:
    """Harmonix used librosa 0.7 `load` -> resampy (0.2.x) 'kaiser_best'
    (64 zero crossings, roll-off 0.9476, Kaiser beta 14.77). resampy 0.4
    ships a regenerated table (roll-off 0.917), so the reference here is
    resampy's 'sinc_window' filter with the 0.2.x parameters. Bound the
    band-wise difference (dB) on a real recording."""
    try:
        import librosa
        import resampy
        from scipy.signal.windows import kaiser
    except ImportError:
        print("resampy not installed: skipped")
        return
    x, sr = _recording_slice() or (_music_like(44100, 10.0), 44100)
    ours = fx.audio_to_logmel(x, sr, log=False)
    y = resampy.resample(
        x, sr, fx.SR, filter="sinc_window", num_zeros=fx.RS_ZEROS, precision=9,
        rolloff=fx.RS_ROLLOFF, window=lambda n: kaiser(n, fx.RS_BETA),
    )
    ref = librosa.feature.melspectrogram(
        y=y, sr=fx.SR, n_fft=fx.N_FFT, hop_length=fx.HOP, n_mels=fx.N_MELS, pad_mode="reflect"
    ).T
    n = min(len(ours), len(ref))
    db = 10 * np.log10((ours[:n].mean(0) + 1e-10) / (ref[:n].mean(0) + 1e-10))
    print("mean band diff dB (ours - resampy 0.2-style), bands 0,20,40,60,70,75,78,79:", np.round(db[[0, 20, 40, 60, 70, 75, 78, 79]], 3))
    assert np.max(np.abs(db)) < 0.2, db
    lg = np.abs(np.log1p(ours[:n]) - np.log1p(ref[:n]))
    print("max |log1p diff|:", lg.max())
    # Informational: the resampy 0.4 'kaiser_best' table (roll-off 0.917).
    y4 = resampy.resample(x, sr, fx.SR, filter="kaiser_best")
    ref4 = librosa.feature.melspectrogram(y=y4, sr=fx.SR, n_fft=fx.N_FFT, hop_length=fx.HOP, n_mels=fx.N_MELS, pad_mode="reflect").T
    db4 = 10 * np.log10((ours[:n].mean(0) + 1e-10) / (ref4[:n].mean(0) + 1e-10))
    print("vs resampy 0.4 kaiser_best, bands 75..79 dB:", np.round(db4[75:], 2), "max |log1p diff|:", np.abs(np.log1p(ours[:n]) - np.log1p(ref4[:n])).max())


def test_agc_normalises_level() -> None:
    """The causal AGC brings a quiet (-30 dB) and a loud signal to the same
    tracked level (within 1 dB after the warm-up) and never looks ahead."""
    x = _music_like(44100, 30.0)
    p = fx.audio_to_logmel(x, 44100, log=False)
    levels = []
    for gain_db in (-30.0, 0.0):
        agc = fx.StreamingAGC()
        out = agc.push(p * 10 ** (gain_db / 10))
        lv = fx.frame_levels(np.expm1(out.astype(np.float64)))
        levels.append(np.median(lv[int(10 * fx.FPS) :]))
        # Causality: the first half alone gives the same frames.
        half = fx.StreamingAGC().push(p[: len(p) // 2] * 10 ** (gain_db / 10))
        assert np.allclose(half, out[: len(p) // 2])
    assert abs(levels[0] - levels[1]) < 1.0, levels


if __name__ == "__main__":
    # Minimal runner without pytest.
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
