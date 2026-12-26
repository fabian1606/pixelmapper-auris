"""Audio -> level-normalised log mel frames, causal and incremental.

22050 Hz mono, centred STFT (2048 / hop 1024, periodic Hann, reflect padding), 80 Slaney mel bands of the power, automatic gain,
log1p. Frame i sits at i * 1024 / 22050 s and is ready about 50 ms later. These are the parameters of the mel spectrograms of the
Harmonix Set (librosa 0.7 defaults with resampy `kaiser_best`), the only form in which that training set is published.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import firwin

SR, N_FFT, HOP, N_MELS = 22050, 2048, 1024, 80
FPS = SR / HOP
_ZEROS, _ROLLOFF, _BETA = 64, 0.9475937167399596, 14.769656459379492  # resampy "kaiser_best"


def mel_filterbank() -> np.ndarray:
    """(80, 1025) Slaney mel filterbank with area normalisation, equal to librosa.filters.mel's defaults."""
    def hz(m: np.ndarray) -> np.ndarray:
        return np.where(m < 15, 200 / 3 * m, 1000 * np.exp(np.log(6.4) / 27 * (m - 15)))

    top = 15 + np.log(SR / 2 / 1000) / (np.log(6.4) / 27)
    edges = hz(np.linspace(0, top, N_MELS + 2))
    freq = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    up = (freq - edges[:-2, None]) / np.diff(edges)[:-1, None]
    down = (edges[2:, None] - freq) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(up, down)) * (2 / (edges[2:] - edges[:-2]))[:, None]


class Resampler:
    """Streaming polyphase windowed-sinc resampler to 22050 Hz (3 ms look-ahead at 44.1 kHz)."""

    def __init__(self, rate: int) -> None:
        g = math.gcd(int(rate), SR)
        self.up, self.down = SR // g, int(rate) // g
        self.same = self.up == self.down
        self.buf, self.start, self.n_in, self.n_out = np.zeros(0), 0, 0, 0
        if self.same:
            return
        fast = max(self.up, self.down)
        self.half = _ZEROS * fast
        h = firwin(2 * self.half + 1, _ROLLOFF / fast, window=("kaiser", _BETA)) * self.up
        self.taps = -(-len(h) // self.up)
        padded = np.zeros(self.taps * self.up)
        padded[: len(h)] = h
        self.phases = padded.reshape(self.taps, self.up).T.copy()

    def _emit(self, newest: int, most: int | None) -> np.ndarray:
        """All outputs whose newest input sample is before `newest` (samples not yet received count as zero)."""
        end = (newest * self.up - self.half - 1) // self.down + 1
        end = end if most is None else min(end, most)
        if end <= self.n_out:
            return np.zeros(0)
        out = []
        for a in range(self.n_out, end, 8192):
            p = np.arange(a, min(a + 8192, end)) * self.down + self.half
            idx = (p // self.up)[:, None] - np.arange(self.taps)[None]
            rel = idx - self.start
            ok = (idx >= 0) & (idx < self.n_in) & (rel >= 0) & (rel < len(self.buf))
            x = np.where(ok, self.buf[np.clip(rel, 0, max(len(self.buf) - 1, 0))] if len(self.buf) else 0.0, 0.0)
            out.append(np.einsum("nk,nk->n", x, self.phases[p % self.up]))
        self.n_out = end
        drop = max(0, min((end * self.down + self.half) // self.up - self.taps + 1 - self.start, len(self.buf)))
        self.buf, self.start = self.buf[drop:], self.start + drop
        return np.concatenate(out)

    def push(self, x: np.ndarray) -> np.ndarray:
        """New input samples -> new output samples."""
        x = np.asarray(x, np.float64)
        if self.same:
            return x
        self.buf, self.n_in = np.concatenate([self.buf, x]), self.n_in + len(x)
        return self._emit(self.n_in, None)

    def flush(self) -> np.ndarray:
        """The rest at the end of a file."""
        if self.same:
            return np.zeros(0)
        return self._emit(self.n_in + self.taps + self.half // self.up + 1, -(-self.n_in * self.up // self.down))


class MelStream:
    """Mono samples at any rate -> mel power frames (k, 80)."""

    def __init__(self, rate: int) -> None:
        self.resampler, self.bank = Resampler(rate), mel_filterbank().T
        self.window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
        self.buf, self.tail = np.zeros(0), np.zeros(0)
        self.started, self.frames, self.samples = False, 0, 0

    def _append(self, y: np.ndarray) -> None:
        pad = N_FFT // 2
        self.samples += len(y)
        self.buf = np.concatenate([self.buf, y])
        self.tail = np.concatenate([self.tail, y])[-(pad + 1) :]
        if not self.started and len(self.buf) > pad:
            self.buf, self.started = np.concatenate([self.buf[1 : pad + 1][::-1], self.buf]), True

    def _take(self, total: int | None = None) -> np.ndarray:
        n = (len(self.buf) - N_FFT) // HOP + 1 if self.started and len(self.buf) >= N_FFT else 0
        n = n if total is None else min(n, total - self.frames)
        if n <= 0:
            return np.zeros((0, N_MELS), np.float32)
        spec = np.fft.rfft(self.buf[np.arange(n)[:, None] * HOP + np.arange(N_FFT)] * self.window, axis=1)
        self.buf, self.frames = self.buf[n * HOP :], self.frames + n
        return ((spec.real**2 + spec.imag**2) @ self.bank).astype(np.float32)

    def push(self, x: np.ndarray) -> np.ndarray:
        """New samples -> new frames."""
        self._append(self.resampler.push(x))
        return self._take()

    def flush(self) -> np.ndarray:
        """The last frames of a file."""
        pad = N_FFT // 2
        self._append(self.resampler.flush())
        if not self.started:
            self.buf, self.started = np.concatenate([np.zeros(pad), self.buf]), True
        self.buf = np.concatenate([self.buf, self.tail[:-1][::-1] if len(self.tail) > pad else np.zeros(pad)])
        return self._take(1 + self.samples // HOP)


class AutoGain:
    """Level normalisation that only knows the past: follows the loud parts (3 s up, 20 s down), so a breakdown stays quieter
    than a drop while a phone recording and a mastered track reach the network at the same level. Returns log1p mel."""

    TARGET, UP, DOWN, LOWEST, HIGHEST, SILENT = 8.95, 3.0, 20.0, -10.0, 45.0, -60.0

    def __init__(self) -> None:
        self.level: float | None = None
        self.heard = 0

    def push(self, power: np.ndarray) -> np.ndarray:
        """(k, 80) mel power -> (k, 80) normalised log1p mel."""
        out = np.empty(power.shape, np.float32)
        for i, now in enumerate(10 * np.log10(power[:, 5:60].mean(axis=1) + 1e-10)):
            now = float(now)
            if now >= self.SILENT:
                self.level = now if self.level is None else self.level
                self.heard += 1
                tau = min(self.UP if now > self.level else self.DOWN, max(0.5, self.heard / FPS))
                self.level += (1 - math.exp(-1 / (tau * FPS))) * (now - self.level)
            gain = 0.0 if self.level is None else min(max(self.TARGET - self.level, self.LOWEST), self.HIGHEST)
            out[i] = np.log1p(power[i] * 10 ** (gain / 10))
        return out
