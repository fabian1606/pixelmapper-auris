"""
Beat / bar grid of a whole track (offline): beats, downbeats, tempo curve,
meter and bars with per-bar confidence.

Pipeline:
1. beat_this activations of the mix (`beat_act.py`, 50 fps logits).
2. Beats = activation peaks with sub-frame refinement; gaps (breaks without
   rhythm) are filled at the local tempo, doubled beats are dropped.
3. Bar positions from a meter HMM (`meter.py`) over the per-beat downbeat
   probabilities: 3/4, odd meters, meter switches and truncated bars.
4. Second estimator (when stems are cached): beat_this on drums + bass; the
   agreement of both feeds the per-bar confidence.
5. Bars before the first downbeat are extrapolated (low confidence) so the
   grid covers the whole intro.

Cache: `cache/<track>/grid.json` (+ `beat_act.npz` with the raw logits).
API: `compute_grid(audio_path, track_id) -> dict` (the `grid` block of SCHEMA.md
plus extra keys: bpm, duration, beat_pos, beat_interp, bar `agree` / `extrapolated`).

CLI:  python src/training/analyze/grid.py data/07-spotify-playlist.wav [...]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import beat_act  # noqa: E402
from audio_io import duration_of, load_audio, merge_json, read_json, rounded, write_json  # noqa: E402
from common import track_cache  # noqa: E402
from meter import bar_positions  # noqa: E402

#: Bump when the post-processing changes; cached grids of another version are recomputed (logits are reused).
GRID_VERSION = 5
#: Matching tolerance for the agreement of the two estimators (MIREX ±70 ms).
AGREE_TOL = 0.07
#: Gaps longer than this many local beat periods are filled with interpolated beats.
GAP_FACTOR = 1.6
#: Beats closer than this many local beat periods to their predecessor are doubles.
DOUBLE_FACTOR = 0.55
#: Half-width (s) of the window for the reference beat period of the double check.
REF_WINDOW = 6.0
#: Confidence of an interpolated beat / an extrapolated bar.
INTERP_CONF = 0.1
EXTRAP_CONF = 0.1


# ── Beats ────────────────────────────────────────────────────────────────────


def _local_ibi(beats: np.ndarray, width: int = 9) -> np.ndarray:
    """Running median of the inter-beat interval around each beat (length = len(beats))."""
    ibi = np.diff(beats)
    if len(ibi) == 0:
        return np.full(len(beats), 0.5)
    out = np.empty(len(beats))
    half = width // 2
    for i in range(len(beats)):
        lo, hi = max(0, i - half), min(len(ibi), i + half + 1)
        out[i] = np.median(ibi[lo:hi])
    return out


def clean_beats(beats: np.ndarray, strength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop doubled beats and fill gaps at the local tempo.

    Args:
        beats: peak times (s), sorted.
        strength: beat logit at each peak (higher = surer).
    Returns:
        (beat times, interpolated flag per beat)
    """
    beats, strength = np.asarray(beats, float), np.asarray(strength, float)
    if len(beats) < 3:
        return beats, np.zeros(len(beats), bool)
    # Doubles: one pass against a reference period fixed from the raw peaks (median IBI
    # within ±REF_WINDOW s). Recomputing it after each removal cascades: every removal
    # lengthens the local median until every other true beat looks like a double.
    ibi = np.diff(beats)
    mids = beats[:-1] + ibi / 2
    ref = np.array([np.median(ibi[np.abs(mids - t) <= REF_WINDOW]) if np.any(np.abs(mids - t) <= REF_WINDOW)
                    else np.median(ibi) for t in beats])
    kept_t, kept_s = [beats[0]], [strength[0]]
    for t, st, r in zip(beats[1:], strength[1:], ref[1:]):
        if t - kept_t[-1] < DOUBLE_FACTOR * r:
            if st > kept_s[-1]:  # keep the stronger of the two
                kept_t[-1], kept_s[-1] = t, st
            continue
        kept_t.append(t)
        kept_s.append(st)
    beats = kept_t
    beats_arr = np.asarray(beats)
    if len(beats_arr) < 4:
        return beats_arr, np.zeros(len(beats_arr), bool)
    ibi = _local_ibi(beats_arr)
    out, interp = [beats_arr[0]], [False]
    for i in range(1, len(beats_arr)):
        gap = beats_arr[i] - beats_arr[i - 1]
        # Local period from the beats on both sides of the gap.
        period = 0.5 * (ibi[i - 1] + ibi[i])
        if gap > GAP_FACTOR * period:
            n = int(round(gap / period))
            for t in np.linspace(beats_arr[i - 1], beats_arr[i], n + 1)[1:-1]:
                out.append(float(t))
                interp.append(True)
        out.append(beats_arr[i])
        interp.append(False)
    return np.asarray(out), np.asarray(interp)


def beat_confidence(beats: np.ndarray, interp: np.ndarray, beat_logits: np.ndarray) -> np.ndarray:
    """Activation strength × timing regularity (distance from the neighbours' midpoint)."""
    prob = beat_act.sigmoid(beat_act.value_at(beat_logits, beats))
    reg = np.ones(len(beats))
    for i in range(1, len(beats) - 1):
        span = beats[i + 1] - beats[i - 1]
        dev = abs(beats[i] - 0.5 * (beats[i + 1] + beats[i - 1])) / max(span / 2, 1e-3)
        reg[i] = np.exp(-((dev / 0.15) ** 2))
    conf = prob * (0.5 + 0.5 * reg)
    conf[interp] = np.minimum(conf[interp], INTERP_CONF)
    return conf


# ── Tempo ────────────────────────────────────────────────────────────────────


def tempo_curve(beats: np.ndarray) -> dict:
    """Smoothed local BPM at the beat-interval midpoints (median 7 → mean 5)."""
    if len(beats) < 3:
        return {"times": [], "bpm": []}
    ibi = np.diff(beats)
    bpm = 60.0 / ibi
    med = np.array([np.median(bpm[max(0, i - 3):i + 4]) for i in range(len(bpm))])
    kernel = np.ones(5) / 5
    smooth = np.convolve(np.pad(med, 2, mode="edge"), kernel, mode="valid")
    return {"times": rounded(beats[:-1] + ibi / 2), "bpm": rounded(smooth, 2)}


# ── Bars ─────────────────────────────────────────────────────────────────────


def _match_frac(times: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per time: 1 when a reference time lies within AGREE_TOL, else 0."""
    if len(ref) == 0:
        return np.zeros(len(times))
    idx = np.clip(np.searchsorted(ref, times), 1, len(ref) - 1)
    near = np.minimum(np.abs(ref[idx] - times), np.abs(ref[idx - 1] - times))
    return (near <= AGREE_TOL).astype(float)


def build_bars(beats, pos, meters, beat_conf, down_prob, duration, other=None) -> list[dict]:
    """Bars from the decoded positions (+ extrapolated intro bars).

    Args:
        other: optional (beats, downbeats) of a second estimator for the agreement.
    """
    downs = np.flatnonzero(pos == 0)
    if len(downs) == 0:
        return []
    ibi = _local_ibi(beats)
    bars = []
    for j, d in enumerate(downs):
        nxt = downs[j + 1] if j + 1 < len(downs) else None
        m = int(meters[d])
        if nxt is not None:
            end, members = beats[nxt], np.arange(d, nxt)
        else:
            end = min(duration, beats[d] + m * ibi[d])
            members = np.arange(d, len(beats))
            if end - beats[d] < 0.5 * m * ibi[d]:
                continue  # a stub of less than half a bar at the very end
        n_beats = len(members)
        expected = n_beats * ibi[d]
        reg = float(np.exp(-abs(np.log(max(end - beats[d], 1e-3) / expected)) / 0.08))
        # Downbeat certainty: strong at the bar start, weak elsewhere in the bar.
        inner = down_prob[members[1:]].max() if n_beats > 1 else 0.0
        db_conf = float(down_prob[d] * (1 - 0.5 * inner))
        conf = 0.35 * float(beat_conf[members].mean()) + 0.35 * db_conf + 0.3 * reg
        bar = {"start": round(float(beats[d]), 3), "end": round(float(end), 3), "beats": n_beats}
        if other is not None:
            o_beats, o_downs = other
            if len(o_beats) and ((o_beats >= beats[d]) & (o_beats < end)).sum() >= max(1, n_beats // 2):
                agree = 0.5 * _match_frac(beats[members], o_beats).mean() + 0.5 * _match_frac(beats[d:d + 1], o_downs)[0]
                bar["agree"] = round(float(agree), 3)
                conf = 0.75 * conf + 0.25 * agree
        bar["conf"] = round(float(np.clip(conf, 0, 1)), 3)
        bars.append(bar)
    # Intro bars before the first downbeat: extrapolated at the first bar's length.
    first = bars[0]
    length = first["end"] - first["start"]
    t = first["start"] - length
    while t >= -0.05 * length and length > 0:
        bars.insert(0, {"start": round(max(t, 0.0), 3), "end": round(t + length, 3), "beats": first["beats"],
                        "conf": EXTRAP_CONF, "extrapolated": True})
        t -= length
    # A bar whose beat count differs from the global meter is less certain.
    common_m = int(np.bincount([b["beats"] for b in bars]).argmax())
    for b in bars:
        if b["beats"] != common_m and not b.get("extrapolated"):
            b["conf"] = round(b["conf"] * 0.7, 3)
    return bars


def meter_summary(bars: list[dict]) -> dict:
    """Global beats per bar (confidence-weighted mode) and its share."""
    real = [b for b in bars if not b.get("extrapolated")] or bars
    if not real:
        return {"beats_per_bar": 4, "conf": 0.0}
    weights: dict[int, float] = {}
    for b in real:
        weights[b["beats"]] = weights.get(b["beats"], 0.0) + b["conf"] + 1e-3
    best = max(weights, key=weights.get)
    return {"beats_per_bar": int(best), "conf": round(weights[best] / sum(weights.values()), 3)}


def fallback_grid(duration: float) -> dict:
    """A 120 BPM 4/4 grid with confidence 0 for tracks without any detectable beat."""
    beats = np.arange(0, duration, 0.5)
    bars = [{"start": round(float(t), 3), "end": round(float(min(t + 2, duration)), 3), "beats": 4, "conf": 0.0}
            for t in beats[::4] if t + 1 < duration]
    return {"beats": rounded(beats), "beat_conf": [0.0] * len(beats), "downbeats": [b["start"] for b in bars],
            "tempo": {"times": [], "bpm": []}, "meter": {"beats_per_bar": 4, "conf": 0.0}, "bars": bars, "bpm": 120.0}


# ── Main entry ───────────────────────────────────────────────────────────────


def grid_from_logits(beat_logits, down_logits, duration, other=None, meter_prior=None) -> dict:
    """The full grid from beat_this logits (shared by audio tracks and the Harmonix evaluation)."""
    peaks = beat_act.pick_peaks(beat_logits)
    if len(peaks) < 8:
        return fallback_grid(duration)
    beats, interp = clean_beats(peaks, beat_act.value_at(beat_logits, peaks))
    conf = beat_confidence(beats, interp, beat_logits)
    down_prob = beat_act.sigmoid(beat_act.value_at(down_logits, beats))
    pos, meters = bar_positions(down_prob, meter_prior)
    bars = build_bars(beats, pos, meters, conf, down_prob, duration, other)
    real_downs = [b["start"] for b in bars if not b.get("extrapolated")]
    return {
        "beats": rounded(beats), "beat_conf": rounded(conf),
        "downbeats": real_downs,
        "tempo": tempo_curve(beats),
        "meter": meter_summary(bars),
        "bars": bars,
        # Extras beyond the SCHEMA grid block:
        "bpm": round(float(60.0 / np.median(np.diff(beats))), 2),
        "beat_pos": [int(p) for p in pos],
        "beat_interp": [int(v) for v in interp],
    }


def _stem_activations(track_id: str, act: dict) -> dict:
    """Add beat_this logits of drums + bass (from cached htdemucs_6s stems) when available."""
    if "stems_beat" in act:
        return act
    try:
        import separate

        stems = separate.cached_stems(track_id, "htdemucs_6s")
    except Exception as exc:  # separation module or stems missing: single estimator only
        print(f"[grid] no stem estimator for {track_id}: {exc}", flush=True)
        return act
    if not stems:
        return act
    rhythm = stems["drums"] + stems["bass"]
    b, d, took = beat_act.activations(rhythm, 44100, "beat_this stems")
    act.update({"stems_beat": b, "stems_down": d, "stems_seconds": took})
    return act


def compute_grid(audio_path: str, track_id: str, force: bool = False, use_stems: bool = True) -> dict:
    """Beat / bar grid of one track, cached in cache/<track>/grid.json.

    Args:
        audio_path: input audio.
        track_id: cache key (file stem).
        force: recompute even when a grid of the current version is cached.
        use_stems: add the drums+bass estimator when htdemucs_6s stems are cached
            (a cached grid without it is upgraded once the stems exist).
    """
    cache = track_cache(track_id)
    path = os.path.join(cache, "grid.json")
    cached = read_json(path)
    stems_ready = use_stems and _stems_cached(track_id)
    if cached and not force and cached.get("version") == GRID_VERSION and (cached.get("estimators", 1) >= 2 or not stems_ready):
        return cached["grid"]

    duration = duration_of(audio_path)
    act_path = os.path.join(cache, "beat_act.npz")
    act = dict(np.load(act_path)) if os.path.exists(act_path) else {}
    if "mix_beat" not in act:
        signal, sr = load_audio(audio_path, sr=None, mono=True)
        b, d, took = beat_act.activations(signal, sr, "beat_this mix")
        act.update({"mix_beat": b, "mix_down": d, "mix_seconds": took})
        merge_json(os.path.join(cache, "timing.json"), "beat_this_mix",
                   {"seconds": round(took, 2), "audio_seconds": round(duration, 2), "rtf": round(took / duration, 4),
                    "device": beat_act._device(), "date": time.strftime("%Y-%m-%d %H:%M")})
    if stems_ready:
        n_before = len(act)
        act = _stem_activations(track_id, act)
        if len(act) > n_before:
            merge_json(os.path.join(cache, "timing.json"), "beat_this_stems",
                       {"seconds": round(float(act["stems_seconds"]), 2), "audio_seconds": round(duration, 2),
                        "rtf": round(float(act["stems_seconds"]) / duration, 4), "device": beat_act._device()})
    np.savez_compressed(act_path, **act)

    other = None
    if "stems_beat" in act:
        other = (beat_act.pick_peaks(act["stems_beat"]), beat_act.pick_peaks(act["stems_down"]))
    grid = grid_from_logits(act["mix_beat"], act["mix_down"], duration, other)
    grid["duration"] = round(duration, 3)
    write_json(path, {"version": GRID_VERSION, "track_id": track_id, "tool": f"beat_this {beat_act.CHECKPOINT} + meter HMM",
                      "estimators": 2 if other else 1, "grid": grid})
    return grid


def _stems_cached(track_id: str) -> bool:
    """True when the htdemucs_6s drums and bass stems exist on disk."""
    try:
        import separate

        return separate.stems_exist(track_id, "htdemucs_6s")
    except ImportError:
        return False


if __name__ == "__main__":
    for arg in [a for a in sys.argv[1:] if not a.startswith("--")]:
        tid = os.path.splitext(os.path.basename(arg))[0]
        g = compute_grid(arg, tid, force="--force" in sys.argv)
        confs = [b["conf"] for b in g["bars"]]
        print(f"{tid}: {g['bpm']} BPM, meter {g['meter']}, {len(g['bars'])} bars, "
              f"mean bar conf {np.mean(confs):.2f}, beats {len(g['beats'])}")
