"""Beat / downbeat tracking (one tracker for every audio source) and helpers.

beat_this (final0, CPU, minimal post-processing) is the primary tracker; it is
loaded once per worker process. If it fails, librosa's beat tracker is used and
downbeats are guessed (every 4th beat, phase with the strongest low-band flux).
The tracker's output is quantised to its 50 fps frame grid, so `smooth_beats`
fits a local line through the beat times before tatum grids are built
(otherwise the +-10 ms quantisation would masquerade as micro-timing).
"""

from __future__ import annotations

import numpy as np

TRACKER_NAME = "beat_this-final0-minimal-refined"
_MODEL = None  # per-process beat_this instance


def _beat_this():
    """Lazily loaded beat_this Audio2Beats on CPU (2 threads per worker)."""
    global _MODEL
    if _MODEL is None:
        import torch
        from beat_this.inference import Audio2Beats

        torch.set_num_threads(2)
        _MODEL = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    return _MODEL


BT_FPS = 50.0  # beat_this frame rate


def refine_peaks(times: np.ndarray, logits: np.ndarray, fps: float = BT_FPS) -> np.ndarray:
    """Sub-frame refinement: parabolic interpolation of the logit peak around
    each frame-quantised time (removes the +-10 ms frame quantisation)."""
    out = np.asarray(times, dtype=np.float64).copy()
    for i, t in enumerate(out):
        f = int(round(t * fps))
        if 1 <= f < len(logits) - 1:
            a, b, c = logits[f - 1], logits[f], logits[f + 1]
            den = a - 2 * b + c
            if den < 0:
                out[i] = (f + float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))) / fps
    return out


def track_beats(y22: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Audio -> (beats, downbeats, tracker name); beat_this peaks refined to sub-frame."""
    try:
        from beat_this.inference import Audio2Frames

        m = _beat_this()
        bl, dl = Audio2Frames.__call__(m, y22.astype(np.float32), sr)
        b, d = m.frames2beats(bl, dl)
        bl_np = bl.detach().cpu().numpy().astype(np.float64)
        b = refine_peaks(np.asarray(b), bl_np)
        # Downbeats sit on beats: snap them to the refined beat times.
        d = np.asarray(d, dtype=np.float64)
        if len(b) and len(d):
            d = np.unique(b[np.argmin(np.abs(b[None, :] - d[:, None]), axis=1)])
        return b, d, TRACKER_NAME
    except Exception as e:  # noqa: BLE001 - fall back to librosa
        print(f"[beats] beat_this failed ({e}); using librosa")
        return (*_librosa_beats(y22, sr), "librosa")


def _librosa_beats(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """librosa beats; downbeats = every 4th beat with the strongest low onset phase."""
    import librosa

    _, bf = librosa.beat.beat_track(y=y.astype(np.float32), sr=sr, hop_length=512)
    beats = librosa.frames_to_time(bf, sr=sr, hop_length=512)
    if len(beats) < 8:
        return beats, beats[::4]
    low = librosa.onset.onset_strength(y=y.astype(np.float32), sr=sr, hop_length=512, fmax=150.0, n_mels=32)
    s = low[np.clip(bf, 0, len(low) - 1)]
    phase = int(np.argmax([s[k::4].mean() for k in range(4)]))
    return beats, beats[phase::4]


# ── Grid smoothing ───────────────────────────────────────────────────────────


def smooth_beats(beats: np.ndarray, half: int = 4) -> np.ndarray:
    """Local linear regression of beat time over beat index (window +-half beats).
    Removes frame quantisation / jitter of a tracker while following tempo drift."""
    n = len(beats)
    if n < 3:
        return beats.copy()
    idx = np.arange(n, dtype=np.float64)
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        x, y = idx[lo:hi], beats[lo:hi]
        a, b = np.polyfit(x, y, 1)
        out[i] = a * i + b
    return out


# ── Evaluation (tracker sanity on generated tracks) ──────────────────────────


def f_measure(ref: np.ndarray, est: np.ndarray, tol: float = 0.07) -> float:
    """Beat F-measure with +-tol s window and one-to-one matching (mir_eval style)."""
    ref, est = np.sort(ref), np.sort(est)
    if len(ref) == 0 and len(est) == 0:
        return 1.0
    if len(ref) == 0 or len(est) == 0:
        return 0.0
    used = np.zeros(len(est), dtype=bool)
    hits = 0
    for r in ref:
        j = np.searchsorted(est, r)
        best, bd = -1, tol + 1e-9
        for k in (j - 1, j):
            if 0 <= k < len(est) and not used[k] and abs(est[k] - r) <= bd:
                best, bd = k, abs(est[k] - r)
        if best >= 0:
            used[best] = True
            hits += 1
    p, r = hits / len(est), hits / len(ref)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def tracker_accuracy(gt_b, gt_d, est_b, est_d) -> dict[str, float]:
    """Beat / downbeat F-measure and tempo ratio of a tracked vs ground-truth grid."""
    out = {"beat_f": f_measure(gt_b, est_b), "downbeat_f": f_measure(gt_d, est_d)}
    if len(gt_b) > 2 and len(est_b) > 2:
        out["tempo_ratio"] = float(np.median(np.diff(gt_b)) / np.median(np.diff(est_b)))
    return out
