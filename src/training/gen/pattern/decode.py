"""From per-frame probabilities to events, and matching events to a reference.

Shared by the evaluation, the real-music checks and (re-implemented 1:1 in
JavaScript) the viewer, so that "an event" means the same everywhere:
a local maximum of the detector at or above the threshold, at least
MIN_DIST_S after/before a stronger one. A reference event is hit when a
detection lies in [-EARLY, +LATE(type)] around it (common.LATE_S).
"""

from __future__ import annotations

import numpy as np

from gen.pattern.common import EARLY_FRAMES, EVENTS, FPS, late_frames

from metrics import pick_peaks  # noqa: E402  (train/metrics.py)

MIN_DIST_S = 1.0  # two events of one type are at least this far apart
DEFAULT_THRESHOLD = 0.5


def event_frames(prob: np.ndarray, threshold: float) -> np.ndarray:
    """Detector probabilities (T,) -> sorted event frames."""
    return pick_peaks(np.asarray(prob, np.float32), threshold, int(round(MIN_DIST_S * FPS)))


def match_window(ref: np.ndarray, est: np.ndarray, early: int, late: int) -> list[tuple[int, int]]:
    """Greedy one-to-one matching: est e may match ref r when -early <= e - r <= late;
    closest pairs first. Returns (ref_idx, est_idx) pairs."""
    if ref.size == 0 or est.size == 0:
        return []
    d = est[None, :].astype(np.int64) - ref[:, None].astype(np.int64)
    ri, ei = np.nonzero((d >= -early) & (d <= late))
    order = np.argsort(np.abs(d[ri, ei]), kind="stable")
    used_r, used_e, pairs = set(), set(), []
    for k in order:
        r, e = int(ri[k]), int(ei[k])
        if r not in used_r and e not in used_e:
            used_r.add(r)
            used_e.add(e)
            pairs.append((r, e))
    return pairs


def match_event(name: str, ref: np.ndarray, est: np.ndarray) -> list[tuple[int, int]]:
    """match_window with the allowed delay of event type `name`."""
    return match_window(ref, est, EARLY_FRAMES, late_frames(name))


def runs(mask: np.ndarray, min_len: int = 1, merge_gap: int = 0) -> list[tuple[int, int]]:
    """Runs [start, end) of a boolean frame mask; gaps <= merge_gap are closed, runs < min_len dropped."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    out: list[list[int]] = []
    for s, e in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
        if out and s - out[-1][1] <= merge_gap:
            out[-1][1] = int(e)
        else:
            out.append([int(s), int(e)])
    return [(s, e) for s, e in out if e - s >= min_len]


def f1(tp: float, n_ref: float, n_est: float) -> float:
    """F1 from counts (0 when nothing matches)."""
    return 2 * tp / (n_ref + n_est) if n_ref + n_est > 0 else 0.0


# ── Causal streaming decoder ─────────────────────────────────────────────────

COOLDOWN_S = 1.0  # after a cue of one type, no further cue of that type for this long
FALL = 0.6  # ... and not before the curve has fallen below this share of its height: one hump = one cue


def stream_events(prob: np.ndarray, threshold: float, cooldown_s: float = COOLDOWN_S, fall: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """What a live system can actually deliver, replayed on stored probabilities.

    Frame by frame: when frame t arrives, frame t - 1 is a qualifying peak if it is at or above the
    threshold, not below frame t - 2 and above frame t (the peak is confirmed one frame later). The
    cue is emitted AT FRAME t — the moment it can really be sent, never back-dated to the peak — unless
    a cue of the same type was emitted less than `cooldown_s` ago. The first qualifying peak wins; a
    stronger peak shortly after cannot replace it (the offline picker `event_frames` lets it).
    `fall` > 0 (event types: FALL): after a cue the curve must fall below fall x its highest value since then
    before the next cue; without it a broad hump after a drop gives two cues (31 % of the switches of v9).
    Returns (emission frames, peak frames). The output for the first N frames never changes when more
    audio arrives (prefix invariant by construction; tested)."""
    p = np.asarray(prob, np.float32)
    cool = int(round(cooldown_s * FPS))
    emit: list[int] = []
    peak: list[int] = []
    last = -10**9
    armed, top = True, 0.0
    for t in range(1, p.size):
        c = t - 1
        if fall and not armed:
            top = max(top, p[c])
            armed = bool(p[c] < fall * top)
        if armed and p[c] >= threshold and p[c] > p[t] and (c == 0 or p[c] >= p[c - 1]) and t - last >= cool:
            emit.append(t)
            peak.append(c)
            last = t
            armed, top = not fall, p[c]
    return np.asarray(emit, np.int64), np.asarray(peak, np.int64)


def decode_type(prob: np.ndarray, threshold: float, decoder: str = "strongest", min_dist_s: float = MIN_DIST_S) -> np.ndarray:
    """Event frames of one detector with the named decoder: "strongest" (offline, strongest peak first,
    time of the peak) or "stream" (causal replay, time of the emission)."""
    if decoder == "stream":
        return stream_events(prob, threshold, min_dist_s)[0]
    return pick_peaks(np.asarray(prob, np.float32), threshold, int(round(min_dist_s * FPS)))


def match_times(ref: np.ndarray, est: np.ndarray, tol_s: float) -> list[tuple[int, int]]:
    """One-to-one matching of two lists of times (seconds) within +-tol_s, closest pairs first."""
    r = np.round(np.asarray(ref, np.float64) * 1000).astype(np.int64)
    e = np.round(np.asarray(est, np.float64) * 1000).astype(np.int64)
    return match_window(r, e, int(round(tol_s * 1000)), int(round(tol_s * 1000)))


def cue_counts(ref: np.ndarray, est: np.ndarray, tol_s: float) -> dict:
    """Distinct cues against references, one-to-one: unique references hit, redundant triggers (further
    detections within the tolerance of a reference that is already taken), detections away from any
    reference, and the signed delays (detection - reference, seconds) of the matched pairs."""
    ref, est = np.asarray(ref, np.float64), np.asarray(est, np.float64)
    pairs = match_times(ref, est, tol_s)
    used = {e for _, e in pairs}
    near_any = np.array([bool(ref.size and np.abs(ref - t).min() <= tol_s) for t in est], bool)
    redundant = int(sum(1 for i in range(est.size) if near_any[i] and i not in used))
    return {"hit": len(pairs), "n_ref": int(ref.size), "n_est": int(est.size), "redundant": redundant,
            "off": int(est.size - len(pairs) - redundant), "delays": [float(est[e] - ref[r]) for r, e in pairs]}


def decode_events(prob: np.ndarray, channels: tuple[str, ...], thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    """(C, T) probabilities in common.CHANNELS order -> {event: frames} for all event types."""
    return {e: event_frames(prob[channels.index(e)], thresholds.get(e, DEFAULT_THRESHOLD)) for e in EVENTS}
