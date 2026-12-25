"""Salience of a change from measured stem loudness: the same formula as pattern/salience.py.

weight = 10 ** (0.03 * (rms_db + peak_db) / 2) of a stem over one bar; salience = weight of the stems that
changed / weight of everything playing in the bar before or after the change (the louder one), with a floor of
35 % of the song's usual full texture. The bar is measured from the event, not from the bar line.
"""

from __future__ import annotations

import numpy as np

from gen.multitrack.stem_features import FPS_S
from gen.pattern.salience import FLOOR_SHARE

SILENT_DB = -70.0


class Loudness:
    """Fast window measurements of all stems of a song."""

    def __init__(self, rms: np.ndarray, peak: np.ndarray, playing: np.ndarray, bar_s: float) -> None:
        self.cum = np.concatenate([np.zeros((len(rms), 1)), np.cumsum(10 ** (rms.astype(np.float64) / 10), axis=1)], axis=1)
        self.peak = peak.astype(np.float32)
        self.playing = playing  # (n, T) bool: inside a stretch of playing
        self.bar = max(1, int(round(bar_s * FPS_S)))
        self.n = rms.shape[1]
        sums = [self.weights(a, a + self.bar).sum() for a in range(0, max(self.n - self.bar, 1), self.bar)]
        self.floor = max(FLOOR_SHARE * float(np.quantile(sums, 0.9)), 1e-6)

    def weights(self, a: int, b: int) -> np.ndarray:
        """Loudness weight of every stem in frames [a, b); 0 where it does not play."""
        a, b = max(a, 0), min(max(b, 1), self.n)
        if b - a < 2:
            return np.zeros(len(self.cum))
        r = 10 * np.log10((self.cum[:, b] - self.cum[:, a]) / (b - a) + 1e-10)
        p = self.peak[:, a:b].max(1)
        w = 10 ** (0.03 * (r + p) / 2)
        return np.where((r > SILENT_DB) & self.playing[:, a:b].any(1), w, 0.0)

    def share(self, stems: dict[int, float], f: int, joins: bool) -> float:
        """Salience of stems {index: factor} joining (or leaving) at frame f."""
        before, after = self.weights(f - self.bar, f), self.weights(f, f + self.bar)
        side = after if joins else before
        changed = sum(side[i] * k for i, k in stems.items())
        return float(min(1.0, changed / max(before.sum(), after.sum(), self.floor)))
