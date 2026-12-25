"""Structure statistics on bar pattern vectors: bar-to-bar self-similarity,
repetition-period spectrum, Foote novelty and section lengths."""

from __future__ import annotations

import numpy as np
import scipy.signal

from gen.realism.feats.common import bar_vectors, cosine_rows, has_grid, lag_similarity, norm_hist
from gen.realism.feats.registry import register
from gen.realism.trackdata import TrackData

SSIM_LAGS = (1, 2, 4, 8)
REP_LAGS = np.arange(1, 33)
COPY_THR = 0.97  # cosine above which a bar counts as a (near-)exact copy
NOVELTY_HALF = 4  # Foote kernel half width in bars
SEC_BINS = np.array([1, 3, 5, 7, 9, 12, 15, 17, 24, 33, 10_000])  # section length bins (bars)

# ── Self-similarity ──────────────────────────────────────────────────────────


def _ssim(td: TrackData, view: str) -> dict:
    """Mean bar-to-bar cosine at lags 1, 2, 4, 8 and the share of near-copies."""
    if not has_grid(td, 6):
        return {}
    v = bar_vectors(td, view)
    out = {f"{view}.ssim.lag{L}": lag_similarity(v, L) for L in SSIM_LAGS}
    best = np.full(len(v), -1.0)
    for L in SSIM_LAGS:
        if len(v) > L:
            best[L:] = np.maximum(best[L:], cosine_rows(v[L:], v[:-L]))
    out[f"{view}.ssim.copies"] = float((best[1:] > COPY_THR).mean())
    return out


@register("ssim_mel")
def ssim_mel(td: TrackData) -> dict:
    """Bar self-similarity of mel onset + energy patterns."""
    return _ssim(td, "m")


@register("ssim_audio", needs=("hr",))
def ssim_audio(td: TrackData) -> dict:
    """Bar self-similarity of high-res onset patterns."""
    return _ssim(td, "a")


# ── Repetition-period spectrum ───────────────────────────────────────────────


@register("repetition", segment=False)
def repetition(td: TrackData) -> dict:
    """Mean bar similarity at lags 1..32 as a distribution (clipped at 0), the
    lag of its maximum (>= 2) and the contrast of power-of-two lags (4, 8, 16, 32)
    against the other lags >= 3."""
    if not has_grid(td, REP_LAGS[-1] + 8):
        return {}
    v = bar_vectors(td, "m")
    r = np.array([lag_similarity(v, int(L)) for L in REP_LAGS])
    pow2 = np.isin(REP_LAGS, (4, 8, 16, 32))
    other = (REP_LAGS >= 3) & ~pow2
    return {
        "m.rep.spec": norm_hist(r),
        "m.rep.peak_lag": float(REP_LAGS[1:][np.argmax(r[1:])]),
        "m.rep.pow2_contrast": float(r[pow2].mean() - r[other].mean()),
    }


# ── Novelty and sections ─────────────────────────────────────────────────────


def foote_novelty(v: np.ndarray, half: int = NOVELTY_HALF) -> np.ndarray:
    """Foote novelty at each bar boundary from a cosine SSM, Gaussian-tapered
    checkerboard kernel of 2*half bars; boundaries closer than `half` to an
    edge are 0. Returned unnormalised."""
    vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    ssm = vn @ vn.T
    n = len(v)
    k = np.arange(-half, half) + 0.5
    taper = np.exp(-0.5 * (k / (0.5 * half)) ** 2)
    kern = np.outer(taper, taper) * np.sign(k)[:, None] * np.sign(k)[None, :]
    nov = np.zeros(n)
    for i in range(half, n - half + 1):
        nov[i] = (ssm[i - half : i + half, i - half : i + half] * kern).sum()
    return np.maximum(nov, 0.0)


@register("novelty", segment=False)
def novelty(td: TrackData) -> dict:
    """Foote novelty peaks (boundaries): rate per 32 bars, mean height and CV,
    peak/median contrast; section lengths (spacing of boundaries in bars) as a
    histogram, their median and the share that are multiples of 4 / 8 bars."""
    if not has_grid(td, 3 * NOVELTY_HALF):
        return {}
    v = bar_vectors(td, "m")
    nov = foote_novelty(v)
    if nov.max() <= 0:
        return {}
    nov = nov / nov.max()
    pk, props = scipy.signal.find_peaks(nov, prominence=0.15, distance=2)
    out: dict = {"m.nov.peak_rate": 32.0 * len(pk) / len(v)}
    if len(pk) == 0:
        return out
    h = nov[pk]
    out["m.nov.height_mean"] = float(h.mean())
    out["m.nov.height_cv"] = float(h.std() / (h.mean() + 1e-9))
    out["m.nov.contrast"] = float(h.mean() / (np.median(nov[NOVELTY_HALF:-NOVELTY_HALF]) + 1e-3))
    if len(pk) >= 2:
        sp = np.diff(pk)
        out["m.sec.len"] = norm_hist(np.histogram(sp, SEC_BINS)[0])
        out["m.sec.len_med"] = float(np.median(sp))
        out["m.sec.mult4"] = float((sp % 4 == 0).mean())
        out["m.sec.mult8"] = float((sp % 8 == 0).mean())
    return out
