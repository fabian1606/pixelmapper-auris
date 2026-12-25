"""Per-track outlier profiles: where does each generated track sit inside the
real distribution of its genre? Works with ANY number of generated tracks
(also a single smoke-test track, where discriminators cannot run).

  scalar  percentile of the track's value among the real tracks and its
          robust z-score ((value - real median) / (IQR / 1.349));
  hist    Jensen-Shannon divergence of the track's histogram to the real mean
          histogram, as a percentile among the real tracks' own divergences
          (> 0.95 = more atypical than 95 % of real tracks), plus the bin with the
          largest difference.
The genre summary lists, per statistic, the median percentile over the
generated tracks; values near 0 or 1 mean the generator is systematically off.
"""

from __future__ import annotations

import numpy as np

from gen.realism.dataset import Side
from gen.realism.discrim import bin_label
from gen.realism.distances import js_divergence, robust_scale

EXTREME = 0.05  # percentile tail counted as an outlier


def _pct(ref: np.ndarray, v: float) -> float:
    """Mid-rank percentile of v within ref (0..1)."""
    return float((np.sum(ref < v) + 0.5 * np.sum(ref == v)) / len(ref))


def profile(a: Side, ref: Side, space: dict, top: int = 12) -> dict:
    """Outlier statistics of every track in `a` against the reference side."""
    stats: dict[str, dict] = {}
    for k, (kd, _) in space.items():
        vals = [r.feats[k] for r in ref.rows if k in r.feats]
        if len(vals) < 5:
            continue
        if kd == "scalar":
            rv = np.asarray(vals, float)
            stats[k] = {"kind": kd, "ref": rv, "med": float(np.median(rv)), "scale": robust_scale(rv)}
        else:
            m = np.mean(vals, axis=0)
            dref = np.array([js_divergence(h, m) for h in vals])
            stats[k] = {"kind": kd, "ref": dref, "mean": m, "med": float(np.median(dref)), "scale": robust_scale(dref)}
    tracks, pcts = {}, {k: [] for k in stats}
    for r in a.rows:
        items = []
        for k, st in stats.items():
            if k not in r.feats:
                continue
            v = r.feats[k]
            if st["kind"] == "scalar":
                p = _pct(st["ref"], v)
                z = (v - st["med"]) / st["scale"]
                desc = f"{v:.3g} vs real median {st['med']:.3g} ({'higher' if z > 0 else 'lower'})"
                ext = abs(p - 0.5)
            else:
                d = js_divergence(v, st["mean"])
                p = _pct(st["ref"], d)
                z = (d - st["med"]) / st["scale"]
                j = int(np.argmax(np.abs(v - st["mean"])))
                desc = (f"atypical shape: {'more' if v[j] > st['mean'][j] else 'less'} mass in {bin_label(k, j)} "
                        f"({v[j]:.3f} vs {st['mean'][j]:.3f})")
                ext = max(p - 0.5, 0.0)  # only "more atypical than real" counts
            pcts[k].append(p)
            items.append({"feature": k, "percentile": p, "z": float(z), "desc": desc, "_ext": ext, "_z": abs(z)})
        items.sort(key=lambda t: (-t["_ext"], -t["_z"]))
        tracks[r.key] = [{kk: vv for kk, vv in it.items() if not kk.startswith("_")} for it in items[:top]]
    summary = []
    for k, ps in pcts.items():
        if ps:
            med = float(np.median(ps))
            out = (med < EXTREME or med > 1 - EXTREME) if stats[k]["kind"] == "scalar" else med > 1 - EXTREME
            summary.append({"feature": k, "median_percentile": med, "outlier": bool(out), "n": len(ps)})
    summary.sort(key=lambda t: -abs(t["median_percentile"] - 0.5))
    return {"n_ref": len(ref), "tracks": tracks, "summary": summary}
