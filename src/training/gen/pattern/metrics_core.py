"""In-domain metrics of the pattern model on generated tracks with exact truth.

Every number comes with its chance level:
* events: F at the allowed delay; chance = the same detections shifted by a
  random time (circular) and, stricter, by a random whole number of bars
  (keeps "fires on bar lines", destroys "knows which bar")
* frame detectors: ROC AUC (chance 0.5); regressions: correlation and mean
  absolute error next to the error of always predicting the mean
* state: accuracy next to the share of the most frequent state
"""

from __future__ import annotations

import numpy as np

from gen.pattern.common import CHANNELS, EVENTS, FPS, REGS, SL_STATE, STATES
from gen.pattern.decode import event_frames, f1, match_event

N_SHIFT = 20  # random shifts per track for the chance levels


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


def event_counts(name: str, prob: np.ndarray, sal_prob: np.ndarray, imp: np.ndarray, thr: float, bar_frames: float,
                 rng: np.random.Generator | None) -> dict:
    """Counts of one event type on one track: tp / n_ref / n_est, matched
    (true salience, predicted salience, delay frames), and tp under random shifts."""
    ref = np.nonzero(imp)[0]
    est = event_frames(prob, thr)
    pairs = match_event(name, ref, est)
    out = {"tp": len(pairs), "n_ref": int(ref.size), "n_est": int(est.size),
           "pairs": [(float(imp[ref[r]]) / 255.0, float(sal_prob[est[e]]), int(est[e] - ref[r])) for r, e in pairs],
           "ref_sal": (imp[ref] / 255.0).tolist(), "hit": [False] * ref.size,
           # Every detection with its predicted salience, matched or not: precision by predicted size needs the false ones too.
           "est_sal": sal_prob[est].astype(float).tolist(), "est_matched": [False] * est.size}
    for r, e in pairs:
        out["hit"][r] = True
        out["est_matched"][e] = True
    if rng is not None and est.size:
        n = prob.size
        tp_c = tp_b = 0
        for _ in range(N_SHIFT):
            tp_c += len(match_event(name, ref, np.sort((est + rng.integers(1, n)) % n)))
            k = rng.integers(1, max(2, int(n / bar_frames)))
            tp_b += len(match_event(name, ref, np.sort(np.round(est + k * bar_frames).astype(np.int64) % n)))
        out["tp_shift"], out["tp_barshift"] = tp_c / N_SHIFT, tp_b / N_SHIFT
    return out


def pool_events(rows: list[dict]) -> dict:
    """Pooled F, chance F, salience agreement and delay over tracks."""
    tp, nr, ne = (sum(r[k] for r in rows) for k in ("tp", "n_ref", "n_est"))
    res = {"f": f1(tp, nr, ne), "precision": tp / ne if ne else 0.0, "recall": tp / nr if nr else 0.0,
           "n_ref": nr, "n_est": ne}
    if any("tp_shift" in r for r in rows):
        res["chance_f"] = f1(sum(r.get("tp_shift", 0) for r in rows), nr, ne)
        res["chance_f_bars"] = f1(sum(r.get("tp_barshift", 0) for r in rows), nr, ne)
    pairs = np.array([p for r in rows for p in r["pairs"]], np.float64).reshape(-1, 3)
    if pairs.shape[0] > 5:
        res["salience_r"] = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
        res["salience_mae"] = float(np.abs(pairs[:, 0] - pairs[:, 1]).mean())
        res["delay_s_median"] = float(np.median(pairs[:, 2]) / FPS)
        res["delay_s_p90"] = float(np.percentile(pairs[:, 2], 90) / FPS)
    es = np.array([s for r in rows for s in r["est_sal"]])
    em = np.array([m for r in rows for m in r["est_matched"]], bool)
    res["precision_by_predicted_salience"] = {
        name: {"n": int(m.sum()), "precision": round(float(em[m].mean()), 3) if m.any() else None}
        for name, m in (("<0.2", es < 0.2), ("0.2-0.3", (es >= 0.2) & (es < 0.3)), ("0.3-0.5", (es >= 0.3) & (es < 0.5)), (">=0.5", es >= 0.5))}
    sal = np.array([s for r in rows for s in r["ref_sal"]])
    hit = np.array([h for r in rows for h in r["hit"]], bool)
    for tag, m in (("small", sal < 0.2), ("mid", (sal >= 0.2) & (sal < 0.5)), ("big", sal >= 0.5)):
        res[f"recall_{tag}"] = float(hit[m].mean()) if m.any() else None
        res[f"n_{tag}"] = int(m.sum())
    return res


def bar_values(x: np.ndarray, downbeats: np.ndarray) -> np.ndarray:
    """Mean of x over the second half of every bar (between successive downbeat frames)."""
    out = []
    for a, b in zip(downbeats[:-1], downbeats[1:]):
        if b - a >= 4:
            out.append(float(x[(a + b) // 2 : b].mean()))
    return np.asarray(out)


def reg_summary(pred: np.ndarray, true: np.ndarray, const: float | None = None) -> dict:
    """Correlation and MAE of a regression, with the MAE of predicting a constant (default: the true mean)."""
    if pred.size < 3:
        return {}
    c = float(true.mean()) if const is None else const
    r = float(np.corrcoef(pred, true)[0, 1]) if pred.std() > 0 and true.std() > 0 else float("nan")
    return {"r": r, "mae": float(np.abs(pred - true).mean()), "mae_const": float(np.abs(c - true).mean()), "n": int(pred.size)}


def state_summary(pred: np.ndarray, true: np.ndarray) -> dict:
    """Accuracy, majority share and per-class F1 of the state argmax."""
    conf = np.zeros((5, 5), np.int64)
    np.add.at(conf, (true, pred), 1)
    tp = np.diag(conf).astype(float)
    f = {s: (2 * tp[i] / (conf[i].sum() + conf[:, i].sum()) if conf[i].sum() else None) for i, s in enumerate(STATES)}
    present = [v for v in f.values() if v is not None]
    return {"acc": float(tp.sum() / conf.sum()), "majority_share": float(conf.sum(1).max() / conf.sum()),
            "macro_f1": float(np.mean(present)), "f1": f}


def tension_leads(pred: np.ndarray, true: np.ndarray, release_imp: np.ndarray, bar_frames: float, margin: float = 0.15) -> list[dict]:
    """For every big release (tension >= 0.5 just before): was the predicted
    tension clearly above its track baseline (median + margin) right before,
    and since how long (contiguous)? Same rule on the true curve for reference."""
    out = []
    thr = float(np.median(pred)) + margin
    for f in np.nonzero(release_imp >= 128)[0]:
        if f < 8:
            continue
        up = pred[f - 3 : f].max() > thr
        lead = lead_true = 0
        while f - 1 - lead >= 0 and pred[f - 1 - lead] > thr:
            lead += 1
        while f - 1 - lead_true >= 0 and true[f - 1 - lead_true] > margin:
            lead_true += 1
        out.append({"detected": bool(up), "lead_bars": lead / bar_frames, "lead_s": lead / FPS,
                    "true_lead_bars": lead_true / bar_frames, "peak_pred": float(pred[max(0, f - 8) : f].max())})
    return out


def frame_views(prob: np.ndarray, lab: np.ndarray, col: dict) -> dict:
    """Helper: named views of one track's predictions (C, T) and labels (T, K)."""
    return {"state_pred": prob[SL_STATE].argmax(0), "state_true": lab[:, col["state"]][:, 0].astype(np.int64),
            "reg_pred": {r: prob[ch(r)] for r in REGS},
            "reg_true": {r: lab[:, col["reg"]][:, i] / 255.0 for i, r in enumerate(REGS)}}


__all__ = ["EVENTS", "bar_values", "ch", "event_counts", "frame_views", "pool_events", "reg_summary", "state_summary",
           "tension_leads"]
