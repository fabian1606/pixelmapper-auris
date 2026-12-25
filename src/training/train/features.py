"""Microphone features for the live model: log1p mel power frames
that reproduce the Harmonix Set mel pipeline (see EVAL.md for the evidence).

Pipeline (Harmonix `melspecs/info.json`: librosa 0.7.0, SR 22050, N_FFT 2048,
HOP 1024, N_MELS 80, fmin 0, fmax None; i.e. librosa.feature.melspectrogram
defaults of 0.7.0):
    mono -> resample to 22050 Hz (polyphase windowed sinc with the parameters of
            resampy 'kaiser_best', librosa 0.7's `load` default; see EVAL.md)
         -> centred STFT, n_fft 2048, hop 1024, periodic Hann window,
            REFLECT padding of n_fft/2 at both ends (librosa 0.7 default)
         -> |X|^2 (power 2)
         -> Slaney mel filterbank, 80 bands, 0..11025 Hz, Slaney area norm
         -> log1p  (model input, CONTRACT.md)

Frame i is centred on resampled sample i * 1024, i.e. time i / FPS, exactly like
the cache. `StreamingLogMel` computes the same numbers incrementally: frame i is
emitted as soon as sample i * 1024 + 1024 (+ ~20 resampler samples) has arrived,
so the live latency of the features is one hop (46 ms) plus the push block.
`wav_to_logmel` runs the streaming class over the whole file, so offline and
streaming share one code path; test_features.py checks chunked == one-shot and
one-shot == librosa.

`StreamingAGC` (optional, `wav_to_logmel(path, "auto")`) normalises the
level of quiet microphone input to the Harmonix level, causally.

CLI:  python features.py --verify          # band profile comparison with Harmonix
      python features.py --calibrate-agc   # AGC target level on Harmonix
"""

from __future__ import annotations

import argparse
import glob
import math
import os
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import firwin

# ── Constants (Harmonix mel parameters) ──────────────────────────────────────

SR = 22050  # target sample rate
N_FFT = 2048  # STFT size
HOP = 1024  # hop size
N_MELS = 80  # mel bands
FMIN = 0.0  # lowest mel edge (Hz)
FMAX = SR / 2  # highest mel edge (Hz)
FPS = SR / HOP  # frames per second (~21.533)

# resampy 'kaiser_best' filter parameters (librosa 0.7 default res_type).
RS_ZEROS = 64  # zero crossings per side
RS_ROLLOFF = 0.9475937167399596  # cutoff relative to the output Nyquist
RS_BETA = 14.769656459379492  # Kaiser window beta

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HARMONIX_MELS = os.path.join(ROOT, "data", "train", "harmonix", "melspecs")
RECORDINGS = os.path.join(ROOT, "data")


# ── Filterbank / window ──────────────────────────────────────────────────────


@lru_cache(maxsize=4)
def mel_filterbank(htk: bool = False, norm: str | None = "slaney") -> np.ndarray:
    """(80, 1025) mel filterbank; default = librosa.filters.mel defaults
    (Slaney mel scale, Slaney area normalisation)."""
    import librosa  # imported lazily: only the filterbank needs it

    return librosa.filters.mel(
        sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX, htk=htk, norm=norm
    ).astype(np.float64)


@lru_cache(maxsize=1)
def hann_window() -> np.ndarray:
    """Periodic Hann window of length N_FFT (librosa / scipy 'hann', fftbins=True)."""
    n = np.arange(N_FFT)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / N_FFT)


# ── Streaming resampler ──────────────────────────────────────────────────────


class StreamingResampler:
    """Rational polyphase resampler (up/down), zero-phase windowed-sinc FIR
    with resampy 'kaiser_best' parameters, computed like
    scipy.signal.resample_poly / upfirdn. Output sample j is aligned with
    input time j * down / up; it is emitted once 64*max(up,down)/up input
    samples of look-ahead have arrived (128 at 44.1 kHz = 3 ms) or on `flush`."""

    def __init__(self, sr_in: int, sr_out: int = SR) -> None:
        g = math.gcd(int(sr_in), int(sr_out))
        self.up = int(sr_out) // g  # upsampling factor
        self.down = int(sr_in) // g  # downsampling factor
        self.identity = self.up == self.down
        self.buf = np.zeros(0)  # input history (absolute index `buf_start`)
        self.buf_start = 0  # absolute input index of buf[0]
        self.n_in = 0  # input samples received
        self.n_out = 0  # output samples emitted
        if self.identity:
            return  # pass-through, no filter
        max_rate = max(self.up, self.down)
        # Windowed-sinc low-pass with resampy 'kaiser_best' parameters (the
        # resampler of librosa 0.7 `load`, used for Harmonix): 64 zero
        # crossings per side, roll-off 0.9476, Kaiser beta 14.77.
        self.half = RS_ZEROS * max_rate  # FIR half length (upsampled domain)
        h = firwin(2 * self.half + 1, RS_ROLLOFF / max_rate, window=("kaiser", RS_BETA)) * self.up
        self.h = h  # kept for tests (upfirdn reference)
        # Pad the FIR to a multiple of `up` so every phase has K taps.
        self.k = -(-len(h) // self.up)  # taps per phase
        hp = np.zeros(self.k * self.up)
        hp[: len(h)] = h
        # phases[r, m] = h[r + m*up]: tap m of phase r multiplies x[n0 - m].
        self.phases = hp.reshape(self.k, self.up).T.copy()
        self.buf = np.zeros(0)  # input history (absolute index `buf_start`)
        self.buf_start = 0  # absolute input index of buf[0]
        self.n_in = 0  # input samples received
        self.n_out = 0  # output samples emitted

    def _emit(self, limit_in: int, max_out: int | None) -> np.ndarray:
        """Emits every output whose newest input index is < `limit_in`
        (samples at or beyond `n_in` read as zeros)."""
        # Output j needs input n0 = (j*down + half) // up and n0-K+1..n0.
        j_end = (limit_in * self.up - self.half - 1) // self.down + 1  # first j that is not ready
        if max_out is not None:
            j_end = min(j_end, max_out)
        if j_end <= self.n_out:
            return np.zeros(0)
        # Blocks of outputs keep the (n, K) tap matrix small (memory).
        ys = [self._block(j0, min(j0 + 8192, j_end)) for j0 in range(self.n_out, j_end, 8192)]
        y = np.concatenate(ys)
        self.n_out = j_end
        # Drop history no future output needs (oldest needed: n0 of next j minus K).
        keep_from = ((j_end * self.down + self.half) // self.up) - self.k + 1
        drop = max(0, min(keep_from - self.buf_start, len(self.buf)))
        self.buf = self.buf[drop:]
        self.buf_start += drop
        return y

    def _block(self, j0: int, j1: int) -> np.ndarray:
        """Computes outputs j0..j1-1 from the buffered input."""
        j = np.arange(j0, j1)
        p = j * self.down + self.half  # position in the upsampled domain
        n0 = p // self.up  # newest contributing input sample
        r = p % self.up  # polyphase index
        # Gather x[n0 - m] for m = 0..K-1 (zeros before 0 and after n_in).
        idx = n0[:, None] - np.arange(self.k)[None, :]
        rel = idx - self.buf_start
        valid = (idx >= 0) & (idx < self.n_in) & (rel >= 0) & (rel < len(self.buf))
        taps = np.where(valid, self.buf[np.clip(rel, 0, max(len(self.buf) - 1, 0))] if len(self.buf) else 0.0, 0.0)
        return np.einsum("nk,nk->n", taps, self.phases[r])

    def push(self, x: np.ndarray) -> np.ndarray:
        """Feeds input samples, returns the newly available output samples."""
        x = np.asarray(x, dtype=np.float64)
        if self.identity:
            return x
        self.buf = np.concatenate([self.buf, x])
        self.n_in += len(x)
        return self._emit(self.n_in, None)

    def flush(self) -> np.ndarray:
        """Emits the remaining outputs (zeros after the end), total length
        ceil(n_in * up / down) like resample_poly."""
        if self.identity:
            return np.zeros(0)
        total = -(-self.n_in * self.up // self.down)
        return self._emit(self.n_in + self.k + self.half // self.up + 1, total)


# ── Streaming log-mel ────────────────────────────────────────────────────────


class StreamingLogMel:
    """Causal, incremental log1p mel frames (T, 80) identical to the offline
    `wav_to_logmel` (which uses this class). Push mono float samples at
    `sr_in`; each call returns the frames completed by those samples."""

    def __init__(self, sr_in: int, log: bool = True) -> None:
        self.resampler = StreamingResampler(sr_in, SR)
        self.log = log  # False returns the raw mel power (for statistics)
        self.fb = mel_filterbank()
        self.win = hann_window()
        # Centred STFT with reflect padding: the first n_fft/2 + 1 resampled
        # samples are held back until the mirrored left pad can be built.
        self.buf = np.zeros(0)
        self.started = False  # left reflect pad prepended
        self.tail = np.zeros(0)  # newest n_fft/2 + 1 samples (right reflect pad)
        self.frames_out = 0  # frames emitted
        self.n_resampled = 0  # resampled samples received

    def _frames(self, total: int | None) -> np.ndarray:
        """Computes every complete frame in the buffer (up to `total` frames)."""
        n = (len(self.buf) - N_FFT) // HOP + 1 if len(self.buf) >= N_FFT else 0
        if total is not None:
            n = min(n, total - self.frames_out)
        if n <= 0:
            return np.zeros((0, N_MELS), dtype=np.float32)
        # (n, N_FFT) strided view of the frames, windowed power spectrum, mel.
        idx = np.arange(n)[:, None] * HOP + np.arange(N_FFT)[None, :]
        spec = np.fft.rfft(self.buf[idx] * self.win, axis=1)
        power = spec.real**2 + spec.imag**2
        mel = power @ self.fb.T
        self.buf = self.buf[n * HOP :]
        self.frames_out += n
        out = np.log1p(mel) if self.log else mel
        return out.astype(np.float32)

    def push(self, x: np.ndarray) -> np.ndarray:
        """Feeds samples at the input rate, returns new frames (k, 80)."""
        self._append(self.resampler.push(x))
        if not self.started:
            return np.zeros((0, N_MELS), dtype=np.float32)
        return self._frames(None)

    def _append(self, y: np.ndarray) -> None:
        """Appends resampled samples; prepends the left reflect pad
        (y[1:1025] mirrored, like np.pad mode='reflect') once possible."""
        pad = N_FFT // 2
        self.n_resampled += len(y)
        self.buf = np.concatenate([self.buf, y])
        self.tail = np.concatenate([self.tail, y])[-(pad + 1) :]
        if not self.started and len(self.buf) > pad:
            self.buf = np.concatenate([self.buf[1 : pad + 1][::-1], self.buf])
            self.started = True

    def flush(self) -> np.ndarray:
        """End of stream: right reflect pad of n_fft/2 like the centred
        STFT; total frame count 1 + n // HOP."""
        pad = N_FFT // 2
        self._append(self.resampler.flush())
        if not self.started:
            # Shorter than n_fft/2 + 1 samples: zero pad (librosa would fail).
            self.buf = np.concatenate([np.zeros(pad), self.buf])
            self.started = True
        right = self.tail[:-1][::-1] if len(self.tail) > pad else np.zeros(pad)
        self.buf = np.concatenate([self.buf, right])
        return self._frames(1 + self.n_resampled // HOP)


# ── Level normalisation (AGC) ────────────────────────────────────────────────

# Level of a frame: 10*log10 of the mean mel power over bands 5..59 (~110 Hz -
# 4.5 kHz, robust to sub-bass rumble and the top-band resampler roll-off).
LEVEL_BANDS = slice(5, 60)
# Target for the tracked level: median over the 912 Harmonix tracks of the
# time-averaged `LevelTracker` estimate (measured with `--calibrate-agc`).
AGC_TARGET_DB = 8.95
AGC_ATTACK_S = 3.0  # time constant when the level rises
AGC_RELEASE_S = 20.0  # time constant when the level falls (keeps breakdowns quiet)
AGC_MIN_DB, AGC_MAX_DB = -10.0, 45.0  # gain clamp
AGC_SILENT_DB = -60.0  # frames below this level do not move the tracker


class LevelTracker:
    """Causal loudness tracker: rises with ~3 s, falls with ~20 s, so it sits
    near the level of the loud parts and a breakdown stays quieter than a
    drop after normalisation."""

    def __init__(self) -> None:
        self.est: float | None = None  # tracked level (dB), None until audio
        self.n = 0  # active frames seen (warm-up)

    def update(self, level_db: float) -> float | None:
        """Feeds one frame level, returns the current estimate."""
        if level_db < AGC_SILENT_DB:
            return self.est
        if self.est is None:
            self.est = level_db
        # Warm-up: the time constants grow with the audio seen so far (at
        # least 0.5 s), so a quiet first frame does not set the gain for
        # the next 20 s; afterwards 3 s attack / 20 s release.
        self.n += 1
        seen = max(0.5, self.n / FPS)
        tau = min(AGC_ATTACK_S if level_db > self.est else AGC_RELEASE_S, seen)
        a = 1.0 - math.exp(-1.0 / (tau * FPS))
        self.est += a * (level_db - self.est)
        return self.est


def frame_levels(power: np.ndarray) -> np.ndarray:
    """(T, 80) mel power -> (T,) frame level in dB."""
    return 10 * np.log10(power[:, LEVEL_BANDS].mean(axis=1) + 1e-10)


class StreamingAGC:
    """Causal automatic gain on mel power frames: scales each frame by
    target - tracked level (dB), then log1p. Mic recordings are 17-37 dB
    quieter than the mastered Harmonix tracks (EVAL.md), more than the
    +-20 dB training augmentation covers."""

    def __init__(self, target_db: float = AGC_TARGET_DB) -> None:
        self.tracker = LevelTracker()
        self.target = target_db
        self.gains_db: list[float] = []  # applied gain per frame (diagnostics)

    def push(self, power: np.ndarray) -> np.ndarray:
        """(k, 80) mel power -> (k, 80) float32 normalised log1p mel."""
        out = np.empty(power.shape, dtype=np.float32)
        for i, lv in enumerate(frame_levels(power)):
            est = self.tracker.update(float(lv))
            g = 0.0 if est is None else float(np.clip(self.target - est, AGC_MIN_DB, AGC_MAX_DB))
            self.gains_db.append(g)
            out[i] = np.log1p(power[i] * 10 ** (g / 10))
        return out


def calibrate_agc(n: int = 912) -> float:
    """Median over Harmonix tracks of the time-averaged tracker estimate
    (dB): the AGC target that leaves a typical Harmonix track unchanged."""
    files = sorted(glob.glob(os.path.join(HARMONIX_MELS, "*-mel.npy")))[:n]
    means = []
    for f in files:
        tr = LevelTracker()
        est = [tr.update(float(v)) for v in frame_levels(np.load(f).T)]
        est = [e for e in est if e is not None]
        if est:
            means.append(float(np.mean(est)))
    target = float(np.median(means))
    print(f"AGC target over {len(means)} Harmonix tracks: median {target:.2f} dB (p5 {np.percentile(means, 5):.2f}, p95 {np.percentile(means, 95):.2f})")
    return target


# ── Offline API ──────────────────────────────────────────────────────────────


def load_mono(path: str) -> tuple[np.ndarray, int]:
    """Reads an audio file as mono float64 in -1..1 and its sample rate."""
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    return x.mean(axis=1), int(sr)


def audio_to_logmel(x: np.ndarray, sr: int, log: bool = True) -> np.ndarray:
    """Mono samples -> (T, 80) float32 log1p mel power (or raw power)."""
    s = StreamingLogMel(sr, log=log)
    return np.concatenate([s.push(x), s.flush()], axis=0)


def wav_to_logmel(path: str, gain_db: float | str = 0.0) -> np.ndarray:
    """Audio file -> (T, 80) float32 log1p mel power in the Harmonix scaling
    (frame i at time i / FPS). `gain_db`: fixed gain (dB) applied to the
    samples, or "auto" for the causal `StreamingAGC`."""
    x, sr = load_mono(path)
    if gain_db == "auto":
        return StreamingAGC().push(audio_to_logmel(x, sr, log=False))
    return audio_to_logmel(x * 10 ** (float(gain_db) / 20), sr)


# ── Verification against Harmonix (statistics) ───────────────────────────────


def _profile(log_mels: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Per-band statistics of log1p mels, each (80,): mean, p10/p50/p90/p99 of
    the active (non-silent) frames, and the spectral shape (band dB minus
    the frame's mean dB, median over frames) which is gain independent."""
    a = np.concatenate(log_mels, axis=0)  # (T, 80)
    a = a[a.sum(axis=1) > 1.0]  # drop digital silence
    db = 10 * np.log10(np.expm1(a.astype(np.float64)) + 1e-10)
    shape = np.median(db - db.mean(axis=1, keepdims=True), axis=0)
    return {
        "mean": a.mean(0),
        "p10": np.percentile(a, 10, 0),
        "p50": np.percentile(a, 50, 0),
        "p90": np.percentile(a, 90, 0),
        "p99": np.percentile(a, 99, 0),
        "db50": np.median(db, 0),
        "shape": shape,
    }


def verify(n_harmonix: int = 300) -> None:
    """Prints band profiles of Harmonix vs our recordings for the candidate
    filterbanks (Slaney norm vs none vs HTK) and the implied level offset."""
    files = sorted(glob.glob(os.path.join(HARMONIX_MELS, "*-mel.npy")))[:n_harmonix]
    # Every 4th frame keeps memory bounded (912 tracks ~ 4.5 M frames).
    hx = _profile([np.log1p(np.load(f).T[::4]) for f in files])
    print(f"Harmonix: {len(files)} tracks")
    wavs = sorted(glob.glob(os.path.join(RECORDINGS, "*.wav")))
    candidates = {
        "slaney+norm (librosa default)": dict(htk=False, norm="slaney"),
        "slaney, no norm": dict(htk=False, norm=None),
        "htk+norm": dict(htk=True, norm="slaney"),
    }
    bands = [0, 5, 10, 20, 30, 40, 50, 60, 70, 79]
    print("band idx      " + " ".join(f"{b:6d}" for b in bands))
    print("HX shape dB   " + " ".join(f"{hx['shape'][b]:6.1f}" for b in bands))
    print("HX p50 log1p  " + " ".join(f"{hx['p50'][b]:6.2f}" for b in bands))
    print("HX p99 log1p  " + " ".join(f"{hx['p99'][b]:6.2f}" for b in bands))
    audio = [load_mono(w) for w in wavs]
    for name, kw in candidates.items():
        fb = mel_filterbank(**kw)
        mels = []
        for x, sr in audio:
            s = StreamingLogMel(sr, log=False)
            s.fb = fb
            p = np.concatenate([s.push(x), s.flush()], axis=0)
            mels.append(np.log1p(p))
        ours = _profile(mels)
        diff = ours["shape"] - hx["shape"]
        # Shape agreement: correlation of the per-band spectral shapes and the
        # RMS of the difference after removing a constant.
        corr = np.corrcoef(ours["shape"], hx["shape"])[0, 1]
        rms = np.sqrt(np.mean((diff - diff.mean()) ** 2))
        # Slope of the residual over band index: a filterbank-normalisation
        # mismatch shows up as a systematic tilt (Slaney norm ~ 1/bandwidth).
        slope = np.polyfit(np.arange(N_MELS), diff, 1)[0] * N_MELS
        level = np.median(ours["db50"][5:60] - hx["db50"][5:60])
        print(f"\n[{name}] shape corr {corr:.3f}, residual rms {rms:.2f} dB, residual tilt {slope:+.1f} dB over 80 bands, median level {level:+.1f} dB vs Harmonix")
        print("ours shape dB " + " ".join(f"{ours['shape'][b]:6.1f}" for b in bands))
        print("ours p50      " + " ".join(f"{ours['p50'][b]:6.2f}" for b in bands))
        print("ours p99      " + " ".join(f"{ours['p99'][b]:6.2f}" for b in bands))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="compare band profiles with Harmonix")
    ap.add_argument("--calibrate-agc", action="store_true", help="measure the AGC target on Harmonix")
    ap.add_argument("--n", type=int, default=912, help="Harmonix tracks for --verify / --calibrate-agc")
    args = ap.parse_args()
    if args.verify:
        verify(args.n)
    if args.calibrate_agc:
        calibrate_agc(args.n)
