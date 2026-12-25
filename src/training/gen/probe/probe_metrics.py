"""Per-track event metrics of the probe and bootstrap confidence intervals.

Peak picking, matching and F-measure are the functions of
src/training/train/metrics.py with the same parameters as
`MetricAccumulator.add_track`:
- beat: peaks >= 0.5, min distance max(2, int(0.18 fps)), match +-2 frames
- downbeat: peaks >= 0.5, min distance max(4, int(0.8 fps)), match +-2 frames
- boundary: peaks >= 0.4, min distance int(2 fps), match +-0.5 s and +-3 s
Per track we keep tp / n_ref / n_est, so both the pooled F (= metrics.py)
and the mean per-track F with a bootstrap CI over tracks can be reported.
"""

from __future__ import annotations

import numpy as np

from gen.probe.common import FPS  # also puts train/ on sys.path

from metrics import f_measure, match_events, pick_peaks  # noqa: E402  (train/metrics.py)

METRICS = ("beat_f", "downbeat_f", "boundary_f_05s", "boundary_f_3s")
THRESHOLDS = {"beat": 0.5, "downbeat": 0.5, "boundary": 0.4}


# ── Per track ────────────────────────────────────────────────────────────────


def track_counts(prob: dict[str, np.ndarray], ref: dict[str, np.ndarray], fps: float = FPS) -> dict[str, list[int]]:
    """prob: per-frame probabilities per head, ref: 0/1 labels.
    Returns {metric: [tp, n_ref, n_est]}."""
    out = {}
    beat_ref, down_ref, bnd_ref = (np.nonzero(ref[k])[0] for k in ("beat", "downbeat", "boundary"))
    beat_est = pick_peaks(prob["beat"], THRESHOLDS["beat"], max(2, int(0.18 * fps)))
    down_est = pick_peaks(prob["downbeat"], THRESHOLDS["downbeat"], max(4, int(0.8 * fps)))
    bnd_est = pick_peaks(prob["boundary"], THRESHOLDS["boundary"], int(2.0 * fps))
    for name, r, e, tol in (("beat_f", beat_ref, beat_est, 2), ("downbeat_f", down_ref, down_est, 2),
                            ("boundary_f_05s", bnd_ref, bnd_est, int(round(0.5 * fps))),
                            ("boundary_f_3s", bnd_ref, bnd_est, int(round(3.0 * fps)))):
        out[name] = [len(match_events(r, e, tol)), int(r.size), int(e.size)]
    return out


# ── Aggregation ──────────────────────────────────────────────────────────────


def per_track_f(counts: list[dict[str, list[int]]], metric: str) -> np.ndarray:
    """F-measure of every track for one metric."""
    return np.array([f_measure(*c[metric]) for c in counts], dtype=np.float64)


def pooled_f(counts: list[dict[str, list[int]]], metric: str) -> float:
    """F from counts summed over tracks (what metrics.py reports)."""
    tp, nr, ne = np.sum([c[metric] for c in counts], axis=0)
    return f_measure(float(tp), float(nr), float(ne))


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over tracks."""
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(n_boot, values.size))].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def summarize(counts: list[dict[str, list[int]]], n_boot: int = 2000) -> dict:
    """{metric: {mean, ci_lo, ci_hi, pooled}} plus n_tracks."""
    res: dict = {"n_tracks": len(counts)}
    for m in METRICS:
        v = per_track_f(counts, m)
        lo, hi = bootstrap_ci(v, n_boot)
        res[m] = {"mean": float(v.mean()) if v.size else float("nan"), "ci_lo": lo, "ci_hi": hi,
                  "pooled": pooled_f(counts, m) if counts else float("nan")}
    return res


def paired_diff(a: dict[str, dict], b: dict[str, dict], metric: str, n_boot: int = 2000,
                seed: int = 0) -> dict | None:
    """Paired bootstrap of mean(F_a - F_b) over the tracks both evaluated
    (a, b: {track: counts}). None when they share no tracks."""
    common = sorted(set(a) & set(b))
    if not common:
        return None
    d = np.array([f_measure(*a[t][metric]) - f_measure(*b[t][metric]) for t in common])
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return {"mean": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "n": len(common)}
