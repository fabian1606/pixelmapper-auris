"""
Section boundaries and labels from bar-synchronous features (offline, whole track).

Two novelty curves per feature group are combined:
* Foote novelty: a Gaussian checkerboard kernel slid along the diagonal of the
  bar self-similarity matrix (several widths: local and phrase-level contrast),
* structure features (Serrà et al. 2014): the time-lag recurrence matrix,
  smoothed along time; its row-to-row change marks where repetitions start/stop.
Peaks are picked on the combined curve with a phrase prior (boundaries on the
track's dominant 4-bar phase are favoured), then segments are clustered into
repeated parts (A, B, ...) and given functional labels by simple rules
(intro / verse / chorus / break / buildup / drop / outro).

All tunables live in `PARAMS` (tuned on Harmonix fold 2, see eval_harmonix.py --tune).
"""
import numpy as np

#: Tuned on 30 Harmonix tracks of beat_this fold 2 (disjoint from the 100 test tracks, folds 0/1),
#: oracle bars, mel-only features: grid over threshold × weight_lag × min_gap × phrase_bonus
#: (logs/d1-harmonix-tune.log). Best: F0.5 (trim) 0.48, F3 (trim) 0.70.
PARAMS = {
    "foote_widths": (2, 4, 8),  # checkerboard half-widths in bars
    "lag_k": 0.12,               # recurrence: k nearest neighbours as share of bars
    "lag_smooth": 4,             # Gaussian smoothing (bars) of the lag matrix along time
    "weight_lag": 0.25,          # share of the structure-feature novelty in the mix
    "min_gap": 4,                # minimum section length in bars
    "threshold": 0.2,            # peak threshold: median + threshold × (max - median)
    "phrase_bonus": 0.25,        # relative bonus for boundaries on the dominant 4-bar phase
    "cluster_dist": 0.6,         # agglomerative distance threshold for repeated parts
}


# ── Similarity and novelty ───────────────────────────────────────────────────


def zscore(x: np.ndarray) -> np.ndarray:
    """Column-wise z-score (constant columns → 0)."""
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


def cosine_ssm(x: np.ndarray) -> np.ndarray:
    """Cosine self-similarity of the rows of x (after z-scoring the columns)."""
    z = zscore(x)
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    return z @ z.T


def foote(ssm: np.ndarray, half: int) -> np.ndarray:
    """Checkerboard-kernel novelty along the diagonal (zero-padded at the edges)."""
    n = len(ssm)
    k = np.arange(-half, half) + 0.5
    gauss = np.exp(-0.5 * (k / (0.5 * half)) ** 2)
    kernel = np.outer(gauss, gauss) * np.sign(np.outer(k, k))
    padded = np.pad(ssm, half, mode="constant")
    out = np.zeros(n)
    for i in range(n):
        out[i] = (padded[i:i + 2 * half, i:i + 2 * half] * kernel).sum()
    return np.maximum(out, 0)


def lag_novelty(x: np.ndarray, k_share: float, smooth: int) -> np.ndarray:
    """Structure-feature novelty (Serrà): change of the smoothed time-lag recurrence rows."""
    from scipy.ndimage import gaussian_filter1d

    n = len(x)
    if n < 6:
        return np.zeros(n)
    # Stack two consecutive bars so recurrence compares short sequences, not single bars.
    emb = zscore(np.concatenate([x, np.roll(x, -1, axis=0)], axis=1))
    d = ((emb[:, None, :] - emb[None, :, :]) ** 2).sum(-1)
    k = max(2, int(k_share * n))
    nn = np.argsort(d, axis=1)[:, 1:k + 1]
    rec = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k)
    rec[rows, nn.ravel()] = 1
    rec = rec * rec.T  # mutual neighbours only
    lag = np.zeros((n, n))
    for i in range(n):
        lag[i] = np.roll(rec[i], -i)  # lag[i, l] = rec[i, i + l]
    lag = gaussian_filter1d(lag, smooth, axis=0)
    nov = np.zeros(n)
    nov[1:] = np.linalg.norm(np.diff(lag, axis=0), axis=1)
    return nov


def _norm(v: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] by the maximum."""
    m = v.max() if len(v) else 0
    return v / m if m > 0 else v


def combined_novelty(groups: dict[str, np.ndarray], params: dict | None = None,
                     weights: dict[str, float] | None = None) -> np.ndarray:
    """Weighted mean over feature groups of (Foote + structure-feature) novelty, in [0, 1]."""
    p = {**PARAMS, **(params or {})}
    total, wsum = None, 0.0
    for name, x in groups.items():
        w = (weights or {}).get(name, 1.0)
        if w <= 0 or x.ndim != 2 or len(x) < 4:
            continue
        ssm = cosine_ssm(x)
        f = np.mean([_norm(foote(ssm, h)) for h in p["foote_widths"] if 2 * h < len(x)] or [np.zeros(len(x))], axis=0)
        lagn = _norm(lag_novelty(x, p["lag_k"], p["lag_smooth"]))
        nov = (1 - p["weight_lag"]) * _norm(f) + p["weight_lag"] * lagn
        total = w * nov if total is None else total + w * nov
        wsum += w
    return _norm(total / wsum) if total is not None else np.zeros(0)


# ── Boundaries ───────────────────────────────────────────────────────────────


def pick_boundaries(nov: np.ndarray, params: dict | None = None) -> list[tuple[int, float]]:
    """Bars where a new section starts (bar 0 excluded) with their strength in [0, 1]."""
    p = {**PARAMS, **(params or {})}
    n = len(nov)
    if n < 2 * p["min_gap"]:
        return []
    # Phrase prior: the 4-bar phase that collects the most novelty gets a bonus.
    phase = int(np.argmax([nov[ph::4].sum() for ph in range(4)]))
    score = nov * np.where((np.arange(n) - phase) % 4 == 0, 1 + p["phrase_bonus"], 1.0)
    med = np.median(score)
    thr = med + p["threshold"] * (score.max() - med)
    half = p["min_gap"] // 2
    cand = [i for i in range(1, n) if score[i] >= thr and score[i] == score[max(0, i - half):i + half + 1].max()]
    # Enforce the minimum gap greedily by strength.
    chosen: list[int] = []
    for i in sorted(cand, key=lambda j: -score[j]):
        if all(abs(i - c) >= p["min_gap"] for c in chosen):
            chosen.append(i)
    top = score.max() or 1.0
    return [(i, float(min(1.0, score[i] / top))) for i in sorted(chosen)]


# ── Labels ───────────────────────────────────────────────────────────────────


def cluster_segments(groups: dict[str, np.ndarray], bounds: list[int], params: dict | None = None) -> list[int]:
    """Repeated-part id per segment (agglomerative clustering of segment means)."""
    from scipy.cluster.hierarchy import fcluster, linkage

    p = {**PARAMS, **(params or {})}
    x = np.concatenate([zscore(v) for k, v in groups.items() if k in ("timbre", "chroma", "bands", "stems")], axis=1)
    edges = [0, *bounds, len(x)]
    means = np.stack([x[a:b].mean(axis=0) for a, b in zip(edges[:-1], edges[1:])])
    if len(means) < 2:
        return [0] * len(means)
    means = means / (np.linalg.norm(means, axis=1, keepdims=True) + 1e-8)
    ids = fcluster(linkage(means, "average", metric="cosine"), p["cluster_dist"], criterion="distance")
    # Renumber by first appearance (A = first part heard).
    order: dict[int, int] = {}
    return [order.setdefault(int(c), len(order)) for c in ids]


def functional_labels(seg_energy: np.ndarray, seg_rhythm: np.ndarray, clusters: list[int], drop_segments: set[int],
                      buildup_segments: set[int]) -> list[str]:
    """Rule-based names from energy, rhythm-section level, repetition and position.

    seg_energy / seg_rhythm: per segment, relative to the track (0 = quietest, 1 = loudest).
    """
    n = len(clusters)
    counts = np.bincount(clusters)
    # The loudest repeated cluster is the chorus (or the drop in electronic tracks).
    rep = [c for c in range(len(counts)) if counts[c] >= 2]
    loud_cluster = max(rep, key=lambda c: seg_energy[np.array(clusters) == c].mean()) if rep else None
    labels = []
    for i in range(n):
        if i in drop_segments:
            labels.append("drop")
        elif i in buildup_segments:
            labels.append("buildup")
        elif i == 0 and n > 1 and seg_energy[i] < 0.5:
            labels.append("intro")
        elif i == n - 1 and n > 1 and seg_energy[i] < 0.5:
            labels.append("outro")
        elif seg_rhythm[i] < 0.3 and 0 < i < n - 1:
            labels.append("break")
        elif clusters[i] == loud_cluster:
            labels.append("chorus")
        else:
            labels.append("verse")
    return labels
