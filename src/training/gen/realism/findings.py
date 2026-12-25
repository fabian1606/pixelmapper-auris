"""Ranked give-aways of a generated set, each with its real-vs-real floor.

Works with ANY number of generated tracks per genre (also one), because every
number is the position of the generated tracks inside the real distribution of
their genre, and the floor is what real tracks reach against the same
distribution:

  z          median robust z of the generated tracks (real median / real IQR
             scale); for histograms the z of the JS distance to the real mean
             shape (leave-one-out for the real tracks)
  z95        floor: 95th percentile of |z| among the real tracks themselves
  tail       share of real tracks at least as extreme as the (median)
             generated track; with n real tracks it cannot go below 1/(n+1)
  auc        P(generated > real), folded to >= 0.5 for scalars
  auc_floor  95th percentile of the same AUC for random real subsets of the
             generated sample size (per statistic), and `auc_fw` the 95th
             percentile of the maximum over all statistics (family-wise)
  outliers   per track: share of statistics outside the real 5-95 % band,
             next to the same share for every real track (a valid test even
             for a single generated track)
  pooled     over all genres: mean percentile of the generated tracks inside
             their genre's real distribution, tested against uniform with a
             Bonferroni correction (the only family-wise test that has power
             with one track per genre)
"""

from __future__ import annotations

import math

import numpy as np

from gen.realism.dataset import Side, feature_space, select
from gen.realism.discrim import bin_label
from gen.realism.distances import js_divergence, robust_scale
from gen.realism.groups import feature_group, restrict

N_NULL = 300  # random real subsets for the AUC floors
BAND = (5.0, 95.0)  # real percentile band counted as "inside"

# ── Reference statistics of one genre ────────────────────────────────────────


class Reference:
    """Real distribution of every statistic of one genre and reference source."""

    def __init__(self, ref: Side, space: dict):
        self.space, self.n = space, len(ref)
        self.keys = list(space)
        self.hist_mean: dict[str, np.ndarray] = {}
        cols = []
        for k, (kd, _) in space.items():
            vals = [r.feats.get(k) for r in ref.rows]
            if kd == "scalar":
                cols.append(np.array([np.nan if v is None else v for v in vals], float))
                continue
            ok = [v for v in vals if v is not None]
            total = np.sum(ok, axis=0)
            self.hist_mean[k] = total / max(len(ok), 1)
            # Leave-one-out JS distance of every real track to the mean of the others.
            cols.append(np.array([np.nan if v is None else js_divergence(v, (total - v) / max(len(ok) - 1, 1))
                                  for v in vals], float))
        self.V = np.stack(cols, axis=1) if cols else np.zeros((len(ref), 0))  # real tracks x statistics
        self.med = np.nanmedian(self.V, axis=0)
        self.scale = np.array([robust_scale(c[np.isfinite(c)]) if np.isfinite(c).sum() > 2 else 1.0 for c in self.V.T])
        self.lo, self.hi = np.nanpercentile(self.V, BAND[0], axis=0), np.nanpercentile(self.V, BAND[1], axis=0)
        self.is_hist = np.array([space[k][0] == "hist" for k in self.keys])
        self.Z = (self.V - self.med) / self.scale
        self.z95 = np.nanpercentile(np.abs(self.Z), 95, axis=0)

    def project(self, side: Side) -> np.ndarray:
        """Tracks of `side` in the same columns (scalars, JS distance for histograms)."""
        out = np.full((len(side), len(self.keys)), np.nan)
        for i, r in enumerate(side.rows):
            for j, k in enumerate(self.keys):
                v = r.feats.get(k)
                if v is not None:
                    out[i, j] = js_divergence(v, self.hist_mean[k]) if self.is_hist[j] else v
        return out

    def outside(self, X: np.ndarray) -> np.ndarray:
        """Boolean matrix: value outside the real band (histograms: only above)."""
        return np.where(self.is_hist, X > self.hi, (X < self.lo) | (X > self.hi)) & np.isfinite(X)


def _auc(G: np.ndarray, R: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Per column P(g > r) + 0.5 P(g == r) over finite pairs; folded where `fold`."""
    ok = np.isfinite(G)[:, None, :] & np.isfinite(R)[None, :, :]
    gt = (G[:, None, :] > R[None, :, :]) & ok
    eq = (G[:, None, :] == R[None, :, :]) & ok
    a = (gt.sum((0, 1)) + 0.5 * eq.sum((0, 1))) / np.maximum(ok.sum((0, 1)), 1)
    return np.where(fold, np.maximum(a, 1 - a), a)


def _percentile(ref_col: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Mid-rank percentile of every v inside the finite reference values."""
    r = ref_col[np.isfinite(ref_col)]
    return np.array([np.nan if not np.isfinite(x) else (np.sum(r < x) + 0.5 * np.sum(r == x)) / max(len(r), 1) for x in v])


# ── One genre against one reference ──────────────────────────────────────────


def genre_findings(gen: Side, ref: Side, space: dict, seed: int = 0) -> dict:
    """All per-statistic numbers of the generated tracks of one genre."""
    R = Reference(ref, space)
    G = R.project(gen)
    n = len(gen)
    rng = np.random.default_rng(seed)
    fold = ~R.is_hist
    auc = _auc(G, R.V, fold)
    # AUC floors: random real subsets of size n against the remaining real tracks.
    null = np.zeros((N_NULL, len(R.keys)))
    for b in range(N_NULL):
        pick = rng.permutation(R.n)
        null[b] = _auc(R.V[pick[:n]], R.V[pick[n:]], fold)
    auc_floor = np.percentile(null, 95, axis=0)
    auc_fw = float(np.percentile(null.max(axis=1), 95)) if null.size else 1.0
    Zg = (G - R.med) / R.scale
    with np.errstate(all="ignore"):
        zmed, vmed = np.nanmedian(Zg, axis=0), np.nanmedian(G, axis=0)
    feats = []
    for j, k in enumerate(R.keys):
        if not np.isfinite(zmed[j]):
            continue
        absz = np.abs(R.Z[:, j][np.isfinite(R.Z[:, j])])
        ext = np.sum(R.Z[:, j] >= zmed[j]) if R.is_hist[j] else np.sum(absz >= abs(zmed[j]))
        item = {
            "feature": k, "group": feature_group(k), "kind": space[k][0], "gen": float(vmed[j]),
            "real_med": float(R.med[j]), "real_lo": float(R.lo[j]), "real_hi": float(R.hi[j]),
            "z": float(zmed[j]), "z95": float(R.z95[j]), "tail": float((ext + 1) / (len(absz) + 1)),
            "pct": float(np.nanmedian(_percentile(R.V[:, j], G[:, j]))),
            "auc": float(auc[j]), "auc_floor": float(auc_floor[j]),
            "outside": float(np.mean(R.outside(G)[:, j][np.isfinite(G[:, j])])),
        }
        if R.is_hist[j]:  # where the shape differs most
            hs = [r.feats[k] for r in gen.rows if r.feats.get(k) is not None]
            m, rm = np.mean(hs, axis=0), R.hist_mean[k]
            b = int(np.argmax(np.abs(m - rm)))
            item["shape"] = f"{'more' if m[b] > rm[b] else 'less'} in {bin_label(k, b)} ({m[b]:.3f} vs {rm[b]:.3f})"
        feats.append(item)
    feats.sort(key=lambda t: (t["tail"], -abs(t["z"]) / max(t["z95"], 1e-6)))
    # Per-track share of statistics outside the real band, per group.
    counts = {}
    for grp in sorted({feature_group(k) for k in R.keys}):
        m = np.array([feature_group(k) == grp for k in R.keys])
        real = R.outside(R.V)[:, m].sum(1) / np.maximum(np.isfinite(R.V[:, m]).sum(1), 1)
        mine = R.outside(G)[:, m].sum(1) / np.maximum(np.isfinite(G[:, m]).sum(1), 1)
        counts[grp] = {
            "n_features": int(m.sum()), "gen": [float(x) for x in mine], "gen_median": float(np.median(mine)),
            "real_median": float(np.median(real)), "real_p95": float(np.percentile(real, 95)), "real_max": float(real.max()),
            "p": [float((np.sum(real >= x) + 1) / (len(real) + 1)) for x in mine],
        }
    pcts = {k: _percentile(R.V[:, j], G[:, j]).tolist() for j, k in enumerate(R.keys)}
    return {"n_gen": n, "n_ref": R.n, "auc_fw": auc_fw, "features": feats, "outliers": counts,
            "tracks": [r.key for r in gen.rows], "_pcts": pcts}


# ── All genres ───────────────────────────────────────────────────────────────


def pooled_test(per_genre: dict[str, dict]) -> list[dict]:
    """Mean percentile of all generated tracks (each inside its own genre's real
    distribution) per statistic, z-test against uniform, Bonferroni-corrected."""
    acc: dict[str, list[float]] = {}
    for g in per_genre.values():
        for k, ps in g["_pcts"].items():
            acc.setdefault(k, []).extend(p for p in ps if np.isfinite(p))
    out = []
    m = max(len(acc), 1)
    for k, ps in acc.items():
        if len(ps) < 3:
            continue
        z = (float(np.mean(ps)) - 0.5) * math.sqrt(12 * len(ps))
        p = math.erfc(abs(z) / math.sqrt(2))
        out.append({"feature": k, "group": feature_group(k), "n": len(ps), "mean_pct": float(np.mean(ps)),
                    "pcts": [round(x, 2) for x in ps] if len(ps) <= 12 else None, "z": z, "p": p,
                    "p_bonferroni": min(1.0, p * m)})
    return sorted(out, key=lambda t: t["p"])


def outlier_fisher(per_genre: dict[str, dict]) -> dict:
    """Fisher combination of the per-track outlier-share p-values over all
    generated tracks, per feature group: is the set as a whole further outside
    the real bands than real tracks are?"""
    import scipy.stats

    out = {}
    for grp in ("pattern", "production", "grid"):
        ps = [p for g in per_genre.values() for p in g["outliers"].get(grp, {}).get("p", [])]
        if ps:
            stat = -2.0 * float(np.sum(np.log(ps)))
            out[grp] = {"n": len(ps), "p": float(scipy.stats.chi2.sf(stat, 2 * len(ps)))}
    return out


# Statistics that describe the song form. When the generator copies forms from
# Harmonix songs they are not independent of the Harmonix reference.
FORM_PREFIXES = ("m.sec.", "m.nov.", "m.rep.", "m.loud.dec", "m.loud.ac8", "m.loud.drops", "m.layers.run_med", "m.layers.change")


def build(rows: list, gen_set: str, genres: list[str], hx_sources: set[str] | None = None,
          hx_form_genres: set[str] | None = None) -> dict:
    """Findings of one generated set against FMA (tracked grids on both sides, all
    statistics) and Harmonix (generator ground truth vs human grid, mel statistics
    without the grid group). `hx_sources`: Harmonix file ids whose form the
    generator copied; if given, those songs leave the Harmonix reference AND the
    form statistics (FORM_PREFIXES) are not compared against Harmonix in the
    genres `hx_form_genres` (default: all) — FMA stays the independent
    reference for them."""
    out: dict = {}
    hx_sources = hx_sources or set()
    refs = {
        "fma": (select(rows, gen_set, f"gen:{gen_set}", "tracked"), select(rows, "fma", "fma", "tracked"),
                ("m.", "a."), ("pattern", "production", "grid")),
        "harmonix": (select(rows, gen_set + "(gt)", f"gen:{gen_set}", "gt"), select(rows, "harmonix", "harmonix", "human"),
                     ("m.",), ("pattern", "production")),
    }
    for name, (gen, ref, prefixes, groups) in refs.items():
        per_genre = {}
        for g in genres:
            a, b = gen.genre(g), ref.genre(g)
            if len(a) < 1 or len(b) < 8:
                continue
            space = restrict(feature_space([a, b], prefixes), groups)
            if name == "harmonix" and hx_sources:
                b = Side(b.name, [r for r in b.rows if r.key.split("/", 1)[1] not in hx_sources])
                if hx_form_genres is None or g in hx_form_genres:
                    space = {k: v for k, v in space.items() if not k.startswith(FORM_PREFIXES)}
            if space:
                per_genre[g] = genre_findings(a, b, space)
        if per_genre:
            out[name] = {"genres": per_genre, "pooled": pooled_test(per_genre), "outlier_fisher": outlier_fisher(per_genre)}
            if name == "harmonix" and hx_sources:
                out[name]["form_excluded"] = sorted(hx_sources)
                out[name]["form_genres"] = sorted(hx_form_genres) if hx_form_genres is not None else list(per_genre)
            for g in per_genre.values():
                del g["_pcts"]
    return out
