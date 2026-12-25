"""Feature-based discriminators: can a classifier tell side A (e.g. generated)
from side B (real) using only the pattern statistics?

  * classes balanced by subsampling the larger side inside each genre;
  * StratifiedGroupKFold (<= 5 folds) by group (artist / track; segments of one
    track and transforms of one track share the group);
  * models: logistic regression (median imputation + standardisation, L2)
    and histogram gradient boosting (leaf size adapted to small n);
  * held-out balanced accuracy (0.5 = indistinguishable) and ROC AUC;
  * a NULL distribution: labels permuted between groups (group structure
    kept), logistic regression re-run -> 95th percentile of chance accuracy.
    With few tracks, chance accuracies of 0.65+ are common; only accuracies
    above `null_p95` mean something;
  * give-away ranking: cross-validated AUC of a logistic regression on ONE
    feature (all bins of a histogram jointly) = how much that statistic alone
    reveals side A. (Permutation importance of the full model is reported too,
    but is ~0 when many redundant features separate perfectly.)
  * direction: standardised mean difference (A - B) for scalars, the histogram
    bin with the largest mean difference.
"""

from __future__ import annotations

import warnings

import numpy as np

from gen.realism.dataset import Side, matrix

N_FOLDS = 5
PERM_REPEATS = 3
N_NULL = 12

# ── Data ─────────────────────────────────────────────────────────────────────


MAX_SEGMENTS = 8  # per track (evenly spaced), keeps segment-level runs fast


def _items(side: Side, segments: bool) -> tuple[list[dict], list[str], list[str]]:
    """(feature dicts, groups, genre of each item)."""
    feats, groups, genres = [], [], []
    for r in side.rows:
        its = r.segments if segments else [r.feats]
        if segments and len(its) > MAX_SEGMENTS:
            its = [its[i] for i in np.linspace(0, len(its) - 1, MAX_SEGMENTS).astype(int)]
        feats += its
        groups += [r.group] * len(its)
        genres += [r.genres[0] if r.genres else ""] * len(its)
    return feats, groups, genres


def _balance(y: np.ndarray, strata: list[str], rng) -> np.ndarray:
    """Indices with equal class counts inside each stratum (genre)."""
    keep = []
    st = np.asarray(strata)
    for s in np.unique(st):
        i0 = np.where((y == 0) & (st == s))[0]
        i1 = np.where((y == 1) & (st == s))[0]
        m = min(len(i0), len(i1))
        if m == 0:
            continue
        keep += list(rng.choice(i0, m, replace=False)) + list(rng.choice(i1, m, replace=False))
    return np.sort(np.array(keep, dtype=int))


def _model(name: str, n_train: int):
    """Fresh classifier."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "logreg":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             LogisticRegression(C=0.3, max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.08, random_state=0,
                                          min_samples_leaf=int(np.clip(n_train // 10, 2, 20)))


def _cv_predict(name: str, X, y, splits) -> np.ndarray:
    """Out-of-fold probabilities."""
    pred = np.full(len(y), 0.5)
    for tr, te in splits:
        m = _model(name, len(tr))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[tr], y[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


def _bacc(y, p) -> float:
    """Balanced accuracy at threshold 0.5."""
    return float(0.5 * ((p[y == 1] > 0.5).mean() + (p[y == 0] <= 0.5).mean()))


def _auc(y, p) -> float:
    """ROC AUC (0.5 if undefined)."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else 0.5


# ── Main entry ───────────────────────────────────────────────────────────────


def discriminate(a: Side, b: Side, space: dict, segments: bool = False, importance: bool = True,
                 seed: int = 0, min_per_class: int = 8, n_null: int = N_NULL, genre: str | None = None) -> dict:
    """Cross-validated discrimination of side a (label 1) vs side b (label 0).
    `genre`: per-genre run (one balancing stratum); None = pooled, balanced
    inside each track's first genre key."""
    from sklearn.model_selection import StratifiedGroupKFold

    rng = np.random.default_rng(seed)
    fa, ga, sa = _items(a, segments)
    fb, gb, sb = _items(b, segments)
    if not space or len(fa) < min_per_class or len(fb) < min_per_class:
        return {"skipped": f"too few items ({len(fa)} vs {len(fb)})"}
    X, cols, owners = matrix(fa + fb, space)
    y = np.array([1] * len(fa) + [0] * len(fb))
    groups = np.array(ga + gb)
    keep = _balance(y, [genre] * len(y) if genre else sa + sb, rng)
    X, y, groups = X[keep], y[keep], groups[keep]
    n_groups = min(len(np.unique(groups[y == 1])), len(np.unique(groups[y == 0])))
    folds = min(N_FOLDS, n_groups)
    if folds < 2 or (y == 1).sum() < min_per_class:
        return {"skipped": f"too few groups ({n_groups})"}
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = [s for s in cv.split(X, y, groups) if len(np.unique(y[s[1]])) == 2]
    if not splits:
        return {"skipped": "no fold with both classes"}
    out: dict = {"n_per_class": int((y == 1).sum()), "n_groups": int(len(np.unique(groups))), "folds": len(splits),
                 "n_features": len(space), "models": {}}
    for name in ("logreg", "gboost"):
        p = _cv_predict(name, X, y, splits)
        out["models"][name] = {"balanced_accuracy": _bacc(y, p), "auc": _auc(y, p)}
    out["best_accuracy"] = max(m["balanced_accuracy"] for m in out["models"].values())
    out["null"] = _null(X, y, groups, splits, rng, n_null if not segments else max(1, n_null // 3)) if n_null else None
    if importance:
        out["giveaways"] = giveaways(X, y, groups, splits, cols, owners, space, rng)
    return out


def _null(X, y, groups, splits, rng, n: int) -> dict:
    """Chance accuracy (max over both models, like `best_accuracy`) with labels
    permuted at group level (groups keep one label). For paired designs
    (a transformed track shares the group of its original), labels are
    shuffled inside each group instead."""
    ug = np.unique(groups)
    paired = any(len(np.unique(y[groups == g])) > 1 for g in ug)
    accs = []
    for _ in range(n):
        if paired:
            yp = y.copy()
            for g in ug:
                k = np.where(groups == g)[0]
                yp[k] = rng.permutation(y[k])
        else:
            labs = np.array([y[groups == g][0] for g in ug])
            perm = dict(zip(ug, rng.permutation(labs)))
            yp = np.array([perm[g] for g in groups])
        sp = [(tr, te) for tr, te in splits if len(np.unique(yp[tr])) == 2 and len(np.unique(yp[te])) == 2]
        if not sp:
            continue
        idx = np.concatenate([te for _, te in sp])
        accs.append(max(_bacc(yp[idx], _cv_predict(m, X, yp, sp)[idx]) for m in ("logreg", "gboost")))
    if not accs:
        return {}
    return {"mean": float(np.mean(accs)), "p95": float(np.percentile(accs, 95)), "n": len(accs)}


# ── Ranked give-away features ────────────────────────────────────────────────


def giveaways(X, y, groups, splits, cols, owners, space, rng, top: int = 15) -> list[dict]:
    """Per feature: cross-validated AUC of a one-feature logistic regression
    (folded to >= 0.5), permutation importance in the full logistic model,
    and the direction of the difference (label 1 = side a)."""
    owner_keys = list(dict.fromkeys(owners))
    idx = {k: [i for i, o in enumerate(owners) if o == k] for k in owner_keys}
    # Permutation importance of the full logistic regression (AUC drop).
    perm_imp = {k: [] for k in owner_keys}
    for tr, te in splits:
        m = _model("logreg", len(tr))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[tr], y[tr])
            base = _auc(y[te], m.predict_proba(X[te])[:, 1])
            for k in owner_keys:
                drops = []
                for _ in range(PERM_REPEATS):
                    Xp = X[te].copy()
                    Xp[:, idx[k]] = Xp[rng.permutation(len(te))][:, idx[k]]
                    drops.append(base - _auc(y[te], m.predict_proba(Xp)[:, 1]))
                perm_imp[k].append(float(np.mean(drops)))
    rows = []
    for k in owner_keys:
        Xi = X[:, idx[k]]
        if np.isfinite(Xi).sum() < 4:
            continue
        auc = _auc(y, _cv_predict("logreg", Xi, y, splits))
        rows.append((k, max(auc, 1 - auc) if space[k][0] == "scalar" else auc))
    rows.sort(key=lambda t: -t[1])
    out = []
    for k, auc in rows[:top]:
        xa, xb = X[y == 1][:, idx[k]], X[y == 0][:, idx[k]]
        item = {"feature": k, "single_auc": float(auc), "perm_importance": float(np.mean(perm_imp[k]))}
        if space[k][0] == "scalar":
            ma, mb = float(np.nanmean(xa)), float(np.nanmean(xb))
            sd = float(np.nanstd(np.concatenate([xa, xb]).ravel())) + 1e-9
            d = (ma - mb) / sd
            item.update({"effect_size": d, "mean_a": ma, "mean_b": mb,
                         "direction": f"{'higher' if d > 0 else 'lower'} ({ma:.3g} vs {mb:.3g}, d={d:+.2f})"})
        else:
            ma, mb = np.nanmean(xa, 0), np.nanmean(xb, 0)
            j = int(np.argmax(np.abs(ma - mb)))
            item.update({"bin": j, "mean_a": ma.round(4).tolist(), "mean_b": mb.round(4).tolist(),
                         "direction": f"{'more' if ma[j] > mb[j] else 'less'} mass in {bin_label(k, j)} ({ma[j]:.3f} vs {mb[j]:.3f})"})
        out.append(item)
    return out


def bin_label(key: str, j: int) -> str:
    """Human-readable name of histogram bin j of feature `key`."""
    if ".pos16." in key or ".pos12." in key:
        return f"bar position {j + 1}/{16 if '.pos16.' in key else 12}"
    if key == "m.rep.spec":
        return f"lag {j + 1} bars"
    if key == "m.layers.hist":
        return f"{j} active layers"
    if key == "a.mt.hist":
        lo = -0.5 + 0.1 * j
        return f"deviation {lo:+.1f}..{lo + 0.1:+.1f} tatum"
    if key == "m.sec.len":
        edges = [1, 3, 5, 7, 9, 12, 15, 17, 24, 33, 10_000]
        return f"section length {edges[j]}-{edges[j + 1] - 1} bars"
    return f"bin {j}"
