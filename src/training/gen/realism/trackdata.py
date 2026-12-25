"""Per-track signal bundle (`TrackData`) and its metrical grid (`Grid`).

The grid turns beats + downbeats into bars of P tatum positions (P = beats per
bar x tatums per beat; 4/4 -> 16, 3/4 -> 12, 6/8 annotated as 6 beats -> 12).
Only "regular" bars (beat count = dominant meter) enter bar statistics. Every
position owns a window centred on its tatum (edges at the tatum midpoints), so
frame-rate signals can be integrated per position with `window_mean`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from gen.realism import frontend as fe
from gen.realism.beats import smooth_beats

# ── Grid ─────────────────────────────────────────────────────────────────────


@dataclass
class Grid:
    """Metrical grid of one track (only regular bars)."""

    beats: np.ndarray  # beat times used for the grid (smoothed if tracked)
    bpb: int  # dominant beats per bar
    tpb: int  # tatums per beat
    bar_beat: np.ndarray  # (n_bars,) beat index of each regular bar's downbeat
    tatum: np.ndarray  # (n_bars, P) tatum times
    lo: np.ndarray  # (n_bars, P) window start per position
    hi: np.ndarray  # (n_bars, P) window end per position
    bar_t0: np.ndarray  # (n_bars,) bar start
    bar_t1: np.ndarray  # (n_bars,) bar end

    @property
    def P(self) -> int:  # noqa: N802 - conventional name
        """Positions per bar."""
        return self.bpb * self.tpb

    @property
    def n_bars(self) -> int:
        """Number of regular bars."""
        return len(self.bar_beat)


def tatums_per_beat(bpb: int) -> int:
    """Subdivision per beat: 16ths for simple meters, 8ths for 6-beat bars."""
    return 2 if bpb in (6, 9, 12) else 4


def build_grid(beats: np.ndarray, downbeats: np.ndarray | None, smooth: bool) -> Grid | None:
    """Beats (+ downbeats) -> Grid, or None when there are fewer than 2 bars."""
    if beats is None or len(beats) < 9:
        return None
    b = smooth_beats(beats) if smooth else np.asarray(beats, dtype=np.float64)
    ibi = float(np.median(np.diff(b)))
    # Downbeats -> beat indices (nearest beat within 35 % of a beat).
    if downbeats is not None and len(downbeats) >= 2:
        j = np.clip(np.searchsorted(beats, downbeats), 1, len(beats) - 1)
        j = np.where(np.abs(beats[j - 1] - downbeats) < np.abs(beats[j] - downbeats), j - 1, j)
        ok = np.abs(beats[j] - downbeats) < 0.35 * ibi
        dbi = np.unique(j[ok])
    else:
        dbi = np.arange(0, len(b), 4)
    if len(dbi) < 2:
        return None
    nb = np.diff(dbi)
    vals, cnt = np.unique(nb, return_counts=True)
    bpb = int(vals[np.argmax(cnt)])
    if bpb < 2 or bpb > 12:
        return None
    tpb = tatums_per_beat(bpb)
    # Regular bars: consecutive downbeats exactly bpb beats apart, plus a last
    # bar after the final downbeat when enough beats follow.
    starts = [int(k) for k, n in zip(dbi[:-1], nb) if n == bpb]
    if dbi[-1] + bpb < len(b):
        starts.append(int(dbi[-1]))
    if len(starts) < 2:
        return None
    starts_a = np.array(starts)
    P = bpb * tpb
    frac = np.arange(tpb) / tpb
    tat = np.empty((len(starts_a), P + 2))  # positions -1 .. P
    for i, k in enumerate(starts_a):
        bt = b[k : k + bpb + 1]  # bpb + 1 beat times (incl. next downbeat)
        d = np.diff(bt)
        tat[i, 1 : P + 1] = (bt[:-1, None] + d[:, None] * frac[None, :]).ravel()
        tat[i, P + 1] = bt[-1]
        tat[i, 0] = bt[0] - d[0] / tpb
    mid = 0.5 * (tat[:, :-1] + tat[:, 1:])  # (n, P+1) midpoints
    return Grid(
        beats=b, bpb=bpb, tpb=tpb, bar_beat=starts_a, tatum=tat[:, 1 : P + 1].copy(),
        lo=mid[:, :-1].copy(), hi=mid[:, 1:].copy(), bar_t0=b[starts_a], bar_t1=b[starts_a + bpb],
    )


# ── Window integration ───────────────────────────────────────────────────────


def window_mean(x: np.ndarray, fps: float, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Exact mean of a frame signal (T, D) over time windows [lo, hi) of any shape S.
    Frame i is treated as constant over [(i - 0.5) / fps, (i + 0.5) / fps).
    Returns S + (D,)."""
    x = np.asarray(x, dtype=np.float64)
    T, D = x.shape
    c = np.vstack([np.zeros((1, D)), np.cumsum(x, axis=0)])  # c[k] = sum of frames < k
    grid = np.arange(T + 1, dtype=np.float64)
    pl = np.clip(lo.ravel() * fps + 0.5, 0, T)
    ph = np.clip(hi.ravel() * fps + 0.5, 0, T)
    out = np.empty((pl.size, D))
    for d in range(D):
        out[:, d] = np.interp(ph, grid, c[:, d]) - np.interp(pl, grid, c[:, d])
    out /= np.maximum(ph - pl, 1e-6)[:, None]
    return out.reshape(lo.shape + (D,))


# ── Track data ───────────────────────────────────────────────────────────────


@dataclass
class TrackData:
    """Signals of one track (or segment). `hr` / `chroma` are None without audio."""

    mel: np.ndarray  # (T, 80) log1p mel at fe.MEL_FPS
    beats: np.ndarray
    downbeats: np.ndarray | None
    beat_source: str  # "tracked" | "gt" | "human"
    hr: np.ndarray | None = None  # (T, 5) onset flux at fe.HR_FPS
    chroma: np.ndarray | None = None  # (T, 12) at fe.CHROMA_FPS
    is_segment: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        """Length in seconds (from the mel frames)."""
        return len(self.mel) / fe.MEL_FPS

    @cached_property
    def grid(self) -> Grid | None:
        """Metrical grid (tracked beats are smoothed first)."""
        return build_grid(self.beats, self.downbeats, smooth=self.beat_source == "tracked")

    @cached_property
    def band_db(self) -> np.ndarray:
        """(T, 5) mel band power in dB."""
        return fe.mel_band_db(self.mel)

    @cached_property
    def layer_db(self) -> np.ndarray:
        """(T, 8) mel power in dB of the octave-ish layer groups."""
        return fe.mel_band_db(self.mel, fe.MEL_LAYER_GROUPS)

    @cached_property
    def mflux(self) -> np.ndarray:
        """(T, 5) mel band flux."""
        return fe.mel_flux(self.mel)

    def crop(self, t0: float, t1: float) -> "TrackData":
        """Segment [t0, t1) with times re-based to 0 (no audio re-analysis)."""

        # New time origin = the mel frame nearest t0; every stream is cut at
        # that origin so the streams stay aligned (hr error < half an hr hop).
        t0r = int(round(t0 * fe.MEL_FPS)) / fe.MEL_FPS

        def cut(x, fps):
            return None if x is None else x[int(round(t0r * fps)) : int(round(t1 * fps))]

        sel = (self.beats >= t0 - 1e-6) & (self.beats < t1 + 1e-6)
        db = None
        if self.downbeats is not None:
            db = self.downbeats[(self.downbeats >= t0 - 1e-6) & (self.downbeats < t1 + 1e-6)] - t0r
        return TrackData(
            mel=cut(self.mel, fe.MEL_FPS), beats=self.beats[sel] - t0r, downbeats=db,
            beat_source=self.beat_source, hr=cut(self.hr, fe.HR_FPS), chroma=cut(self.chroma, fe.CHROMA_FPS),
            is_segment=True, meta=dict(self.meta),
        )
