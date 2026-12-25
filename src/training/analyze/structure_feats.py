"""
Bar-synchronous feature groups for `structure.py`.

Two sources share one output shape (dict: group name → array (n_bars, dim)):
* `audio_features(y, sr, bars, stems)`: real audio (+ separated stems when cached).
* `mel_features(mel_power, sr, hop, bars)`: a precomputed mel power spectrogram
  (the Harmonix Set only ships 80-band mels), used by `eval_harmonix.py`.

Groups:
* `timbre`  : mean MFCC 1..19 per bar (spectral envelope),
* `chroma`  : mean chroma per bar (harmony; audio only),
* `bands`   : log energy in 6 broad bands per bar (the mel stand-in for stems),
* `stems`   : level dB per stem per bar (only with stems),
* `energy`  : [loudness dB, brightness (spectral centroid, log), onset density] per bar.
"""
import numpy as np

#: Analysis rate for audio features.
SR = 22050
HOP = 512
#: Broad band edges in Hz for the `bands` group (sub, bass, low-mid, mid, presence, air).
BAND_EDGES = (20, 90, 250, 800, 2500, 6000, 11025)


def _bar_index(frame_times: np.ndarray, bars: list[tuple[float, float]]) -> list[tuple[int, int]]:
    """Frame index range per bar (at least one frame)."""
    out = []
    for start, end in bars:
        lo, hi = np.searchsorted(frame_times, [start, end])
        lo = min(lo, len(frame_times) - 1)
        out.append((lo, max(hi, lo + 1)))
    return out


def _pool(x: np.ndarray, idx: list[tuple[int, int]]) -> np.ndarray:
    """Mean over frames per bar of a (dim, frames) matrix → (n_bars, dim)."""
    return np.stack([x[:, lo:hi].mean(axis=1) for lo, hi in idx])


def _from_mel(mel: np.ndarray, mel_freqs: np.ndarray, frame_times: np.ndarray, bars) -> dict[str, np.ndarray]:
    """Groups computable from a mel power spectrogram (shared by audio and Harmonix)."""
    import scipy.fftpack

    log_mel = np.log10(mel + 1e-10)
    mfcc = scipy.fftpack.dct(log_mel, axis=0, norm="ortho")[1:20]
    idx = _bar_index(frame_times, bars)
    bands = []
    for lo_hz, hi_hz in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        sel = (mel_freqs >= lo_hz) & (mel_freqs < hi_hz)
        bands.append(10 * np.log10(mel[sel].sum(axis=0) + 1e-10))
    bands = np.stack(bands)
    loud = 10 * np.log10(mel.sum(axis=0) + 1e-10)
    centroid = np.log((mel * mel_freqs[:, None]).sum(axis=0) / (mel.sum(axis=0) + 1e-10) + 1.0)
    # Onset strength: positive log-mel flux; density = mean flux per bar.
    flux = np.maximum(np.diff(log_mel, axis=1, prepend=log_mel[:, :1]), 0).mean(axis=0)
    energy = np.stack([loud, centroid, flux])
    return {"timbre": _pool(mfcc, idx), "bands": _pool(bands, idx), "energy": _pool(energy, idx)}


def audio_features(y: np.ndarray, sr: int, bars: list[tuple[float, float]], stems: dict | None = None) -> dict[str, np.ndarray]:
    """Feature groups of a mono signal (+ optional stems at 44.1 kHz)."""
    import librosa

    if sr != SR:
        import soxr

        y = soxr.resample(y, sr, SR).astype(np.float32)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=HOP, n_mels=80, power=2.0)
    freqs = librosa.mel_frequencies(n_mels=82, fmin=0, fmax=SR / 2)[1:-1]  # filter centres
    times = np.arange(mel.shape[1]) * HOP / SR
    feats = _from_mel(mel, freqs, times, bars)
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    feats["chroma"] = _pool(chroma[:, : len(times)], _bar_index(times[: chroma.shape[1]], bars))
    if stems:
        levels = []
        for name in sorted(stems):
            s = stems[name]
            s = s if s.ndim == 1 else s.mean(axis=1)
            rms = librosa.feature.rms(y=s, frame_length=4096, hop_length=2048)[0]
            st = np.arange(len(rms)) * 2048 / 44100
            levels.append(20 * np.log10(_pool(rms[None, :], _bar_index(st, bars))[:, 0] + 1e-6))
        feats["stems"] = np.stack(levels, axis=1)
        feats["stem_names"] = np.array(sorted(stems))
    return feats


def mel_features(mel_power: np.ndarray, sr: int, hop: int, bars: list[tuple[float, float]]) -> dict[str, np.ndarray]:
    """Feature groups of a mel power spectrogram (n_mels × frames, Slaney mel, fmin 0, fmax sr/2)."""
    import librosa

    freqs = librosa.mel_frequencies(n_mels=mel_power.shape[0] + 2, fmin=0, fmax=sr / 2)[1:-1]  # filter centres
    times = np.arange(mel_power.shape[1]) * hop / sr
    return _from_mel(mel_power, freqs, times, bars)
