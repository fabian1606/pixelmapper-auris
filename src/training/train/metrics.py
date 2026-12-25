"""Evaluation metrics of the model (numpy, per full track,
accumulated over a split by `MetricAccumulator`).

- beat / downbeat F-measure: peak picking on the probabilities, greedy
  one-to-one matching within +-2 frames (~+-93 ms at 21.5 fps; the frame grid
  cannot express +-70 ms more precisely).
- bar-phase accuracy: of the predicted downbeat peaks that land on any
  annotated beat (+-2 frames), the share that land on a downbeat ("1")
  instead of beats 2/3/4.
- boundary F at +-0.5 s and +-3 s.
- state: frame accuracy, macro-F1 over classes present in the references,
  per-class F1, confusion matrix (rows = reference, cols = prediction).
- drop detection F: predicted drop onsets (debounced state argmax) within
  +-1 bar of a labelled drop onset; mean lead/lag in seconds
  (negative = predicted early).
- tension MAE inside labelled build-ups, energy MAE over all frames,
  bars_to_drop MAE where labelled.
"""

from __future__ import annotations

import numpy as np

from model import N_STATES, STATE_NAMES

STATE_DROP = 3

# ── Peak picking & matching ──────────────────────────────────────────────────


def pick_peaks(prob: np.ndarray, threshold: float, min_dist: int) -> np.ndarray:
    """Local maxima above `threshold`, greedily thinned to `min_dist` frames
    (highest first)."""
    if prob.size == 0:
        return np.zeros(0, dtype=np.int64)
    # Pad with -inf so peaks at the first / last frame count too.
    q = np.concatenate([[-np.inf], prob, [-np.inf]])
    p = prob
    cand = np.nonzero((q[1:-1] >= q[:-2]) & (q[1:-1] > q[2:]) & (q[1:-1] >= threshold))[0]
    if cand.size == 0 or min_dist <= 1:
        return cand
    order = cand[np.argsort(-p[cand])]
    taken = np.zeros(p.size, dtype=bool)
    keep = []
    for c in order:
        lo, hi = max(0, c - min_dist + 1), min(p.size, c + min_dist)
        if not taken[lo:hi].any():
            keep.append(c)
            taken[c] = True
    return np.sort(np.asarray(keep, dtype=np.int64))


def match_events(ref: np.ndarray, est: np.ndarray, tol: int) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of sorted event frames within +-tol,
    closest pairs first. Returns matched (ref_idx, est_idx) pairs."""
    if ref.size == 0 or est.size == 0:
        return []
    d = np.abs(ref[:, None] - est[None, :])
    ri, ei = np.nonzero(d <= tol)
    if ri.size == 0:
        return []
    order = np.argsort(d[ri, ei], kind="stable")
    used_r, used_e, pairs = set(), set(), []
    for k in order:
        r, e = int(ri[k]), int(ei[k])
        if r in used_r or e in used_e:
            continue
        used_r.add(r)
        used_e.add(e)
        pairs.append((r, e))
    return pairs


def f_measure(tp: float, n_ref: float, n_est: float) -> float:
    """F1 from counts (1.0 when there is nothing to find and nothing found)."""
    if n_ref == 0 and n_est == 0:
        return 1.0
    p = tp / n_est if n_est else 0.0
    r = tp / n_ref if n_ref else 0.0
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def drop_onsets_from_states(states: np.ndarray, min_frames: int, merge_gap: int) -> np.ndarray:
    """Onsets of drop runs after debouncing: gaps shorter than `merge_gap`
    are merged, runs shorter than `min_frames` are discarded."""
    is_drop = states == STATE_DROP
    if not is_drop.any():
        return np.zeros(0, dtype=np.int64)
    edges = np.diff(np.concatenate([[0], is_drop.astype(np.int8), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    runs: list[list[int]] = []
    for s, e in zip(starts, ends):
        if runs and s - runs[-1][1] < merge_gap:
            runs[-1][1] = e
        else:
            runs.append([s, e])
    return np.asarray([s for s, e in runs if e - s >= min_frames], dtype=np.int64)


# ── Accumulator ──────────────────────────────────────────────────────────────


class MetricAccumulator:
    """Accumulates counts over tracks and reports split-level metrics."""

    def __init__(self, fps: float = 22050 / 1024, thresholds: dict[str, float] | None = None) -> None:
        self.fps = fps
        self.thr = {"beat": 0.5, "downbeat": 0.5, "boundary": 0.4, **(thresholds or {})}
        self.c: dict[str, float] = {}
        self.conf = np.zeros((N_STATES, N_STATES), dtype=np.int64)
        self.lead_lag: list[float] = []
        self.n_tracks = 0

    def _add(self, key: str, val: float) -> None:
        """Adds `val` to counter `key`."""
        self.c[key] = self.c.get(key, 0.0) + float(val)

    def _events(self, key: str, ref: np.ndarray, est: np.ndarray, tol: int) -> None:
        """Counts tp / n_ref / n_est for one event type."""
        pairs = match_events(ref, est, tol)
        self._add(f"{key}_tp", len(pairs))
        self._add(f"{key}_nref", ref.size)
        self._add(f"{key}_nest", est.size)

    def add_track(self, pred: dict[str, np.ndarray], ref: dict[str, np.ndarray], bpm: float = 120.0) -> None:
        """pred: per-frame `beat`/`downbeat`/`boundary` probabilities, `state`
        (T, 5) probabilities or logits, `tension`, `energy`, `bars_to_drop`;
        ref: cache labels of the same length."""
        self.n_tracks += 1
        fps = self.fps
        tol = 2  # +-2 frames ~ +-93 ms
        beat_ref = np.nonzero(ref["beat"])[0]
        down_ref = np.nonzero(ref["downbeat"])[0]
        beat_min = max(2, int(0.18 * fps))  # max ~330 BPM
        beat_est = pick_peaks(pred["beat"], self.thr["beat"], beat_min)
        down_est = pick_peaks(pred["downbeat"], self.thr["downbeat"], max(4, int(0.8 * fps)))
        self._events("beat", beat_ref, beat_est, tol)
        self._events("downbeat", down_ref, down_est, tol)
        # Bar phase: predicted downbeats on any beat -> share on a downbeat.
        all_beats = np.union1d(beat_ref, down_ref)
        on_beat = len(match_events(all_beats, down_est, tol))
        on_down = len(match_events(down_ref, down_est, tol))
        self._add("phase_on_beat", on_beat)
        self._add("phase_on_down", on_down)

        # Boundaries.
        bnd_ref = np.nonzero(ref["boundary"])[0]
        bnd_est = pick_peaks(pred["boundary"], self.thr["boundary"], int(2.0 * fps))
        self._events("bnd05", bnd_ref, bnd_est, int(round(0.5 * fps)))
        self._events("bnd3", bnd_ref, bnd_est, int(round(3.0 * fps)))

        # State.
        st_ref = ref["state"].astype(np.int64)
        st_est = np.argmax(pred["state"], axis=-1)
        np.add.at(self.conf, (st_ref, st_est), 1)

        # Drop detection.
        bar = 4 * 60.0 / max(bpm, 40.0) * fps
        ref_on = drop_onsets_from_states(st_ref, 1, 1)
        est_on = drop_onsets_from_states(st_est, int(bar), int(bar))
        pairs = match_events(ref_on, est_on, int(round(bar)))
        self._add("drop_tp", len(pairs))
        self._add("drop_nref", ref_on.size)
        self._add("drop_nest", est_on.size)
        self.lead_lag.extend((est_on[e] - ref_on[r]) / fps for r, e in pairs)

        # Regression.
        inb = st_ref == 2
        if inb.any():
            self._add("tension_abs", np.abs(pred["tension"][inb] - ref["tension"][inb]).sum())
            self._add("tension_n", inb.sum())
        self._add("energy_abs", np.abs(pred["energy"] - ref["energy"]).sum())
        self._add("energy_n", ref["energy"].size)
        m = ref["bars_to_drop"] >= 0
        if m.any():
            self._add("bars_abs", np.abs(pred["bars_to_drop"][m] - ref["bars_to_drop"][m]).sum())
            self._add("bars_n", m.sum())

    def result(self) -> dict:
        """Split-level metrics (floats; NaN where undefined) incl. the
        composite selection score."""
        c = self.c
        g = lambda k: c.get(k, 0.0)  # noqa: E731 - short counter getter
        r: dict = {"n_tracks": self.n_tracks}
        for key, name in (("beat", "beat_f"), ("downbeat", "downbeat_f"), ("bnd05", "boundary_f_05s"),
                          ("bnd3", "boundary_f_3s"), ("drop", "drop_f")):
            r[name] = f_measure(g(f"{key}_tp"), g(f"{key}_nref"), g(f"{key}_nest"))
        r["drop_n_ref"] = int(g("drop_nref"))
        r["drop_n_est"] = int(g("drop_nest"))
        r["bar_phase_acc"] = g("phase_on_down") / g("phase_on_beat") if g("phase_on_beat") else float("nan")
        r["drop_lead_lag_s"] = float(np.mean(self.lead_lag)) if self.lead_lag else float("nan")
        r["drop_abs_lead_lag_s"] = float(np.mean(np.abs(self.lead_lag))) if self.lead_lag else float("nan")
        # State F1 per class from the confusion matrix.
        conf = self.conf
        tp = np.diag(conf).astype(np.float64)
        n_ref, n_est = conf.sum(1), conf.sum(0)
        f1 = {}
        for i, name in enumerate(STATE_NAMES):
            f1[name] = f_measure(tp[i], n_ref[i], n_est[i]) if n_ref[i] > 0 else float("nan")
        present = [v for v in f1.values() if not np.isnan(v)]
        r["state_f1"] = f1
        r["state_macro_f1"] = float(np.mean(present)) if present else float("nan")
        r["state_acc"] = float(tp.sum() / max(conf.sum(), 1))
        r["state_confusion"] = conf.tolist()
        r["tension_mae_buildup"] = g("tension_abs") / g("tension_n") if g("tension_n") else float("nan")
        r["energy_mae"] = g("energy_abs") / g("energy_n") if g("energy_n") else float("nan")
        r["bars_to_drop_mae"] = g("bars_abs") / g("bars_n") if g("bars_n") else float("nan")
        r["score"] = composite_score(r)
        return r


def composite_score(r: dict) -> float:
    """Checkpoint selection score: mean of downbeat F, state macro-F1 and drop
    F (drop F only when the split has labelled drops)."""
    vals = [r["downbeat_f"], r["state_macro_f1"]]
    if r.get("drop_n_ref", 0) > 0:
        vals.append(r["drop_f"])
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else 0.0
