"""Audio preprocessing of one source file into the uniform library format.

Steps (`prepare`): read -> float32 (n, ch) -> keep <= 2 channels -> resample
to 44.1 kHz -> find the onset (first sample above -40 dB re peak and above
the absolute floor) -> cut at the last zero crossing before it, so the
transient starts at sample 0 (the cut position is stored as
`onset_offset_s`) -> trim the silent tail (-60 dB re peak) with a short
fade-out, cap the length -> measure peak / loudness / spectral features.
Levels are NOT normalised (velocity layers keep their relative level); the
renderer normalises with `peak_db` / `loudness`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from scipy import signal

from gen.sounds.paths import TARGET_SR

# ── Thresholds ──────────────────────────────────────────────────────────────

ONSET_REL_DB = -40.0  # onset = first sample above this level re peak
ABS_FLOOR = 10 ** (-80 / 20)  # ... and above this absolute level (dBFS)
TAIL_REL_DB = -60.0  # tail cut: last sample above this level re peak
ZC_LOOKBACK_S = 0.002  # search a zero crossing at most this far before the onset
FADE_OUT_S = 0.01


@dataclass
class Prepared:
    """A preprocessed sound plus its measurements."""

    audio: np.ndarray  # float32 (n, ch), 44.1 kHz, onset at sample 0
    sr: int
    onset_offset_s: float  # time of the cut in the ORIGINAL file
    peak_db: float
    loudness: float  # max momentary loudness (400 ms, K-weighted), LUFS
    rms_db: float
    centroid_hz: float  # spectral centroid of the first 200 ms
    decay_s: float  # time from the peak until the envelope is 30 dB lower
    low_ratio: float  # share of spectral energy below 150 Hz (first 200 ms)
    flatness: float  # spectral flatness 0..1 (noise-like = high)


# ── IO ──────────────────────────────────────────────────────────────────────


def read_audio(path: str) -> tuple[np.ndarray, int]:
    """Read any soundfile-supported file as float32 (n, ch)."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x, int(sr)


def resample(x: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    """Polyphase resampling of (n, ch) audio to `target` Hz."""
    if sr == target:
        return x
    g = math.gcd(sr, target)
    return signal.resample_poly(x, target // g, sr // g, axis=0).astype(np.float32)


def write_flac(path: str, x: np.ndarray, sr: int = TARGET_SR) -> None:
    """Atomic 24-bit FLAC write (tmp file + rename)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.flac"
    sf.write(tmp, x, sr, subtype="PCM_24", format="FLAC")
    os.replace(tmp, path)


# ── Trimming ────────────────────────────────────────────────────────────────


def find_onset(mono: np.ndarray) -> int:
    """Index where the sound starts: threshold crossing moved back to a zero crossing."""
    a = np.abs(mono)
    peak = float(a.max()) if a.size else 0.0
    thr = max(peak * 10 ** (ONSET_REL_DB / 20), ABS_FLOOR)
    above = np.flatnonzero(a >= thr)
    if above.size == 0:
        return 0
    i = int(above[0])
    lo = max(0, i - int(ZC_LOOKBACK_S * TARGET_SR))
    seg = mono[lo : i + 1]
    # Last sign change before the crossing (or the lookback start).
    zc = np.flatnonzero(np.signbit(seg[:-1]) != np.signbit(seg[1:]))
    return lo + int(zc[-1]) + 1 if zc.size else lo


def trim_tail(x: np.ndarray, max_s: float) -> np.ndarray:
    """Cut the silent tail (and anything beyond `max_s`), with a fade-out."""
    a = np.abs(x).max(axis=1)
    peak = float(a.max())
    thr = max(peak * 10 ** (TAIL_REL_DB / 20), ABS_FLOOR)
    above = np.flatnonzero(a >= thr)
    end = int(above[-1]) + 1 if above.size else len(x)
    end = min(len(x), end + int(FADE_OUT_S * TARGET_SR), int(max_s * TARGET_SR))
    y = x[:end].copy()
    nf = min(len(y), int(FADE_OUT_S * TARGET_SR) if end < len(x) else 0)
    if end >= int(max_s * TARGET_SR):
        nf = min(len(y), int(0.05 * TARGET_SR))  # longer fade when truncated
    if nf > 0:
        y[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, None]
    return y


# ── Measurements ────────────────────────────────────────────────────────────


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770 K-weighting (shelf + RLB high-pass) via bilinear transform."""
    # Stage 1: high shelf (+4 dB above ~1.5 kHz).
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10 ** (g / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    b1 = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    a1 = [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    # Stage 2: RLB high-pass at ~38 Hz.
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    y = signal.lfilter(b1, a1, x, axis=0)
    return signal.lfilter(b2, a2, y, axis=0)


def loudness_momentary_max(x: np.ndarray, sr: int = TARGET_SR) -> float:
    """Maximum 400 ms momentary loudness (LUFS) of (n, ch) audio."""
    y = _k_weight(x.astype(np.float64), sr)
    win, hop = int(0.4 * sr), int(0.1 * sr)
    if len(y) < win:
        y = np.pad(y, ((0, win - len(y)), (0, 0)))
    p = np.cumsum(np.concatenate([np.zeros((1, y.shape[1])), y**2]), axis=0)
    starts = np.arange(0, len(y) - win + 1, hop)
    ms = ((p[starts + win] - p[starts]) / win).sum(axis=1)  # channel sum (G=1)
    return float(-0.691 + 10 * np.log10(max(ms.max(), 1e-12)))


def _spectral(mono: np.ndarray, sr: int) -> tuple[float, float, float]:
    """(centroid Hz, low-energy ratio < 150 Hz, flatness) of the first 200 ms."""
    seg = mono[: int(0.2 * sr)]
    n = max(2048, 1 << int(math.ceil(math.log2(max(len(seg), 2)))))
    # Decaying half-Hann window: keeps the attack (a full Hann window would
    # suppress the transient at sample 0 and measure only the tail / noise).
    win = np.hanning(2 * len(seg))[len(seg) :]
    spec = np.abs(np.fft.rfft(seg * win, n)) ** 2 + 1e-20
    freqs = np.fft.rfftfreq(n, 1 / sr)
    total = spec.sum()
    centroid = float((freqs * spec).sum() / total)
    low = float(spec[freqs < 150].sum() / total)
    band = spec[(freqs > 40) & (freqs < 16000)]
    flat = float(np.exp(np.mean(np.log(band))) / np.mean(band))
    return centroid, low, flat


def _decay(mono: np.ndarray, sr: int) -> float:
    """Seconds from the envelope peak until it is 30 dB below it (or the end)."""
    hop = 256
    n = len(mono) // hop
    if n < 2:
        return len(mono) / sr
    env = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-12
    ip = int(env.argmax())
    below = np.flatnonzero(env[ip:] < env[ip] * 10 ** (-30 / 20))
    return float((below[0] if below.size else n - ip) * hop / sr)


# ── Pipeline ────────────────────────────────────────────────────────────────


def mix_sources(mix: list[tuple[str, int | None, float, float]]) -> np.ndarray:
    """Stereo 44.1 kHz sum of several sources (multi-mic drum layers).

    Each entry is (path, channel or None = all channels, linear gain,
    pan -1..1). Mono sources / single channels are panned (equal power);
    stereo sources keep their image. Sources are aligned at sample 0.
    """
    parts, cache = [], {}
    for path, ch, gain, pan in mix:
        if path not in cache:  # multichannel files are read once per mix
            cache[path] = read_audio(path)
        x, sr = cache[path]
        if ch is not None:
            x = x[:, ch : ch + 1]
        elif x.shape[1] > 2:
            x = x.mean(axis=1, keepdims=True)
        x = resample(x, sr)
        if x.shape[1] == 1:
            ang = (np.clip(pan, -1, 1) + 1) * np.pi / 4
            x = x * np.array([np.cos(ang), np.sin(ang)], dtype=np.float32) * np.sqrt(2)
        parts.append(x * gain)
    n = max(len(p) for p in parts)
    out = np.zeros((n, 2), dtype=np.float32)
    for part in parts:
        out[: len(part)] += part
    return out


def prepare(
    path: str, max_s: float = 8.0, mono: bool = False, mix: list | None = None
) -> Prepared | None:
    """Preprocess one file (or a `mix` of sources); None when silent / unreadable / too short."""
    try:
        if mix:
            x, sr = mix_sources(mix), TARGET_SR
        else:
            x, sr = read_audio(path)
    except Exception as exc:  # unreadable / unsupported container
        print(f"[prep] cannot read {path}: {exc}")
        return None
    if x.size == 0 or not np.isfinite(x).all():
        return None
    if x.shape[1] > 2:
        x = x[:, :2]  # first two channels (multi-mic sources use `mix`)
    if mono and x.shape[1] == 2:
        x = x.mean(axis=1, keepdims=True)
    x = resample(x, sr)
    # Onset search on the loudest channel (a channel mean could cancel).
    loud = int(np.abs(x).max(axis=0).argmax())
    m = x[:, loud]
    if np.abs(m).max() < 10 ** (-70 / 20):
        return None
    on = find_onset(m)
    y = trim_tail(x[on:], max_s)
    if len(y) < int(0.02 * TARGET_SR):
        return None
    peak = float(np.abs(y).max())
    if peak > 0.999:  # clip guard for FLAC (rare: resampling overshoot)
        y *= 0.999 / peak
        peak = 0.999
    ym = y.mean(axis=1)
    centroid, low, flat = _spectral(ym, TARGET_SR)
    return Prepared(
        audio=y.astype(np.float32),
        sr=TARGET_SR,
        onset_offset_s=on / TARGET_SR,
        peak_db=float(20 * np.log10(peak)),
        loudness=loudness_momentary_max(y),
        rms_db=float(10 * np.log10(np.mean(ym**2) + 1e-20)),
        centroid_hz=centroid,
        decay_s=_decay(ym, TARGET_SR),
        low_ratio=low,
        flatness=flat,
    )


def estimate_midi(audio: np.ndarray, sr: int = TARGET_SR, expected: int | None = None) -> float | None:
    """Median YIN pitch (fractional MIDI) of 50 ms..1.5 s; None when unpitched."""
    import librosa  # lazy: heavy import, only needed for pitched packs

    m = audio.mean(axis=1) if audio.ndim == 2 else audio
    seg = m[int(0.05 * sr) : int(1.5 * sr)]
    if len(seg) < 4096:
        seg = m[: int(1.5 * sr)]
    if len(seg) < 2048:
        return None
    if expected is not None:  # search +-2 octaves (names may be off by octaves)
        fmin = librosa.midi_to_hz(max(expected - 24, 12))
        fmax = min(librosa.midi_to_hz(expected + 24), sr / 2.5)
    else:
        fmin, fmax = 27.5, 4200.0
    frame = int(2 ** math.ceil(math.log2(max(2048, 4 * sr / fmin))))
    if len(seg) < frame:
        seg = np.pad(seg, (0, frame - len(seg)))
    f0 = librosa.yin(seg, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame)
    f0 = f0[np.isfinite(f0)]
    if f0.size == 0:
        return None
    return float(librosa.hz_to_midi(np.median(f0)))
