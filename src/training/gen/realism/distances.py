"""Distribution distances between two sides, per feature, with bootstrap CIs.

  scalar  Wasserstein-1 of the values standardised by the REFERENCE side's
          robust scale (IQR / 1.349): 1.0 = distributions shifted by one
          reference standard deviation.
  hist    Jensen-Shannon divergence (base 2, 0..1) between the sides' mean
          histograms.
  frechet Frechet distance between Gaussians fitted to a standardised track
          embedding (scalars robust-z, histograms as sqrt (Hellinger) bins),
          PCA (fitted on the reference) to <= 12 dims.
Every number is the mean over bootstrap replicates that draw the SAME number
of tracks (n = min of the sizes involved) from both sides, so a comparison and
its real-vs-real baseline are measured at equal sample size.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
import scipy.stats

from gen.realism.dataset import Side, matrix

N_BOOT = 100
PCA_DIMS = 12

# ── Elementary distances ─────────────────────────────────────────────────────


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits."""
    p = np.asarray(p, float) + 1e-12
    q = np.asarray(q, float) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum())


def robust_scale(x: np.ndarray) -> float:
    """IQR / 1.349 (falls back to std, then 1)."""
    s = float(np.subtract(*np.percentile(x, [75, 25]))) / 1.349
    if s <= 1e-9:
        s = float(np.std(x))
    return s if s > 1e-9 else 1.0


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to the rows of a and b."""
    mu1, mu2 = a.mean(0), b.mean(0)
    s1 = np.atleast_2d(np.cov(a, rowvar=False)) + 1e-6 * np.eye(a.shape[1])
    s2 = np.atleast_2d(np.cov(b, rowvar=False)) + 1e-6 * np.eye(a.shape[1])
    cs = scipy.linalg.sqrtm(s1 @ s2)
    cs = cs.real if np.iscomplexobj(cs) else cs
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs))


# ── Embedding ────────────────────────────────────────────────────────────────


class Embedding:
    """Standardised track embedding fitted on a reference side."""

    def __init__(self, ref: Side, space: dict, n: int | None = None):
        """`n`: tracks per bootstrap draw; the PCA keeps <= n // 2 dims so the
        Gaussian fit stays well-posed at that sample size."""
        self.space = space
        X, _, _ = matrix([r.feats for r in ref.rows], space)
        X = self._raw(X)
        self.med = np.nanmedian(X, axis=0)
        self.scale = np.array([robust_scale(c[np.isfinite(c)]) if np.isfinite(c).sum() > 2 else 1.0 for c in X.T])
        Z = self._std(X)
        k = int(max(1, min(PCA_DIMS, Z.shape[1], len(Z) // 3, (n or len(Z)) // 2)))
        mu = Z.mean(0)
        _, _, vt = np.linalg.svd(Z - mu, full_matrices=False)
        self.mu, self.comp = mu, vt[:k]

    def _raw(self, X: np.ndarray) -> np.ndarray:
        """Histogram bins -> sqrt (Hellinger geometry)."""
        X = X.copy()
        j = 0
        for _, (kd, n) in self.space.items():
            if kd == "hist":
                X[:, j : j + n] = np.sqrt(np.maximum(X[:, j : j + n], 0))
            j += n
        return X

    def _std(self, X: np.ndarray) -> np.ndarray:
        """Robust z, NaN -> 0 (= reference median), clipped to +-8."""
        Z = (X - self.med) / self.scale
        return np.clip(np.nan_to_num(Z, nan=0.0), -8, 8)

    def __call__(self, side: Side) -> np.ndarray:
        X, _, _ = matrix([r.feats for r in side.rows], self.space)
        return (self._std(self._raw(X)) - self.mu) @ self.comp.T


# ── Comparison ───────────────────────────────────────────────────────────────


def _ci(vals: list[float]) -> dict:
    """Mean and 95 % percentile interval of bootstrap values."""
    v = np.asarray([x for x in vals if np.isfinite(x)])
    if len(v) == 0:
        return {"mean": None, "lo": None, "hi": None}
    return {"mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}


def compare(a: Side, ref: Side, space: dict, n: int | None = None, emb: Embedding | None = None,
            n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Distances of side `a` to the reference side `ref` (per feature + Frechet).
    `n`: tracks drawn per side and replicate (default min of the two sizes)."""
    rng = np.random.default_rng(seed)
    if len(a) < 3 or len(ref) < 3:
        return {}
    n = int(min(n or 10**9, len(a), len(ref)))
    out: dict = {"n": n, "n_a": len(a), "n_ref": len(ref), "features": {}}
    ia_all = [rng.integers(0, len(a), n) for _ in range(n_boot)]
    ir_all = [rng.integers(0, len(ref), n) for _ in range(n_boot)]
    for k, (kd, _) in space.items():
        va = [r.feats.get(k) for r in a.rows]
        vr = [r.feats.get(k) for r in ref.rows]
        if kd == "scalar":
            fa = np.array([np.nan if v is None else v for v in va], float)
            fr = np.array([np.nan if v is None else v for v in vr], float)
            okr = fr[np.isfinite(fr)]
            if len(okr) < 3 or np.isfinite(fa).sum() < 3:
                continue
            sc = robust_scale(okr)
            vals = []
            for ia, ir in zip(ia_all, ir_all):
                x, y = fa[ia], fr[ir]
                x, y = x[np.isfinite(x)], y[np.isfinite(y)]
                if len(x) >= 2 and len(y) >= 2:
                    vals.append(scipy.stats.wasserstein_distance(x / sc, y / sc))
            out["features"][k] = {"kind": "w1", **_ci(vals), "median_a": float(np.nanmedian(fa)), "median_ref": float(np.median(okr))}
        else:
            ha = [v for v in va]
            hr = [v for v in vr]
            vals = []
            for ia, ir in zip(ia_all, ir_all):
                x = [ha[i] for i in ia if ha[i] is not None]
                y = [hr[i] for i in ir if hr[i] is not None]
                if x and y:
                    vals.append(js_divergence(np.mean(x, 0), np.mean(y, 0)))
            ma = [h for h in ha if h is not None]
            mr = [h for h in hr if h is not None]
            if not ma or not mr:
                continue
            out["features"][k] = {"kind": "js", **_ci(vals), "mean_a": np.mean(ma, 0).round(4).tolist(),
                                  "mean_ref": np.mean(mr, 0).round(4).tolist()}
    if emb is not None:
        ea, er = emb(a), emb(ref)
        vals = []
        for ia, ir in zip(ia_all, ir_all):
            if n > ea.shape[1] + 1:
                vals.append(frechet(ea[ia], er[ir]))
        out["frechet"] = _ci(vals)
    return out
