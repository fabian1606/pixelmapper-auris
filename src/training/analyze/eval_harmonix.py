"""
Evaluate the grid (beats / downbeats) and the structure (section boundaries)
against the Harmonix Set's human annotations.

Harmonix only ships 80-band mel power spectrograms, so beat_this runs on a
bridged spectrogram (`harmonix_mel.nnls_spect`): the numbers are a **lower
bound** of what the grid reaches on real audio. beat_this was trained on
Harmonix, so a fair test uses its 8-fold cross-validation checkpoints: each
track is tracked with the `fold<k>` model whose held-out fold contains it
(split file from CPJKU/beat_this_annotations, `harmonix/8-folds.split`).
`--final0` additionally runs the default checkpoint (seen these tracks in
training → optimistic) to show the contamination.

Structure runs directly on the mel (`structure_feats.mel_features`) with
(a) oracle bars from the human downbeats and (b) our estimated grid.

Metrics (mir_eval): beat / downbeat F-measure ±70 ms (first 5 s trimmed, as in
the beat_this paper), boundary hit-rate F at ±0.5 s and ±3 s (with and without
the trivial first / last boundary).

Usage (repo root):
    PY=data/.tools/venv/bin/python
    $PY src/training/analyze/eval_harmonix.py --n 100 --seed 0            # resumable (per-track JSON)
    $PY src/training/analyze/eval_harmonix.py --check-bridge             # bridge vs real audio on local wavs
    $PY src/training/analyze/eval_harmonix.py --tune                     # structure params on a disjoint fold
    $PY src/training/analyze/eval_harmonix.py --redo-structure           # re-score structure only (new PARAMS)
Writes data/analyze/harmonix_eval/{results/<track>.json, summary.json}.
"""
import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import beat_act  # noqa: E402
import harmonix_mel as hm  # noqa: E402
import segment  # noqa: E402
from audio_io import read_json, write_json  # noqa: E402
from common import OUT, SAMPLES  # noqa: E402
from grid import grid_from_logits  # noqa: E402
from structure import structure_from_features  # noqa: E402
from structure_feats import mel_features  # noqa: E402

HARMONIX = os.path.join(SAMPLES, "train", "harmonix")
EVAL = os.path.join(OUT, "harmonix_eval")
SPLIT = os.path.join(EVAL, "beat_this_harmonix_8folds.split")
#: Folds the test sample is drawn from (each needs one ~78 MB fold checkpoint).
TEST_FOLDS = (0, 1)
#: Fold used to tune the structure parameters (disjoint from TEST_FOLDS).
TUNE_FOLD = 2


# ── Data ─────────────────────────────────────────────────────────────────────


def folds() -> dict[str, int]:
    """Track → beat_this cross-validation fold."""
    out = {}
    for line in open(SPLIT):
        name, fold = line.split()
        out[name] = int(fold)
    return out


def load_truth(track: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Human beats, downbeats, section boundaries (incl. end) and labels."""
    rows = np.loadtxt(os.path.join(HARMONIX, "annotations", "beats_and_downbeats", f"{track}.txt"), ndmin=2)
    beats = rows[:, 0]
    downs = rows[rows[:, 1] == 1, 0]
    bounds, labels = [], []
    for line in open(os.path.join(HARMONIX, "annotations", "segments", f"{track}.txt")):
        parts = line.split()
        if len(parts) >= 2:
            bounds.append(float(parts[0]))
            labels.append(parts[1])
    return beats, downs, np.asarray(bounds), labels


def load_mel(track: str) -> np.ndarray:
    """The Harmonix mel power spectrogram (80 × frames)."""
    return np.load(os.path.join(HARMONIX, "melspecs", f"{track}-mel.npy"))


# ── Metrics ──────────────────────────────────────────────────────────────────


def beat_f(ref: np.ndarray, est) -> float:
    """mir_eval beat F-measure (±70 ms, first 5 s trimmed)."""
    import mir_eval

    return float(mir_eval.beat.f_measure(mir_eval.beat.trim_beats(np.asarray(ref)),
                                         mir_eval.beat.trim_beats(np.asarray(est, float))))


def boundary_f(ref_bounds: np.ndarray, est_starts: list[float], duration: float) -> dict:
    """Hit-rate F at ±0.5 / ±3 s, with (trim) and without excluding the first / last boundary."""
    import mir_eval

    ref_end = float(ref_bounds[-1])
    ref_iv = np.stack([ref_bounds[:-1], ref_bounds[1:]], axis=1)
    est = sorted({0.0, *[t for t in est_starts if 0 < t < ref_end]})
    est_iv = np.stack([est, [*est[1:], ref_end]], axis=1)
    out = {}
    for win in (0.5, 3.0):
        for trim in (False, True):
            _, _, f = mir_eval.segment.detection(ref_iv, est_iv, window=win, trim=trim)
            out[f"F{win:g}{'_trim' if trim else ''}"] = round(float(f), 4)
    return out


# ── One track ────────────────────────────────────────────────────────────────


def bars_from_downbeats(downs: np.ndarray, duration: float) -> tuple[list[float], list[float]]:
    """Bar starts / ends from downbeat times (last bar until the end)."""
    starts = list(map(float, downs))
    ends = starts[1:] + [duration]
    return starts, ends


def structure_eval(mel: np.ndarray, starts, ends, ref_bounds, duration, params=None) -> dict:
    """Boundary scores of our segmentation on the mel with the given bar grid."""
    feats = mel_features(mel, hm.SR, hm.HOP, list(zip(starts, ends)))
    st = structure_from_features(feats, starts, ends, params=params)
    return boundary_f(ref_bounds, [s["start"] for s in st["sections"]], duration)


def eval_track(track: str, fold: int, with_final0: bool) -> dict:
    """All metrics of one track (beats with fold and optionally final0, structure)."""
    mel = load_mel(track)
    duration = mel.shape[1] * hm.HOP / hm.SR
    beats, downs, ref_bounds, _ = load_truth(track)
    spect = hm.nnls_spect(mel)
    res = {"track": track, "fold": fold, "duration": round(duration, 2)}
    ckpts = [f"fold{fold}"] + (["final0"] if with_final0 else [])
    est_grid = None
    for ck in ckpts:
        beat_act.set_checkpoint(ck)
        b, d = beat_act.spect_activations(spect, f"harmonix eval {ck}")
        raw_b, raw_d = beat_act.pick_peaks(b), beat_act.pick_peaks(d)
        g = grid_from_logits(b, d, duration)
        # "heldout" = the fold model that never saw this track; "final0" saw it in training.
        key = "heldout" if ck.startswith("fold") else ck
        res[key] = {"beat_F_raw": beat_f(beats, raw_b), "down_F_raw": beat_f(downs, raw_d),
                    "beat_F": beat_f(beats, g["beats"]), "down_F": beat_f(downs, g["downbeats"]),
                    "meter": g["meter"]["beats_per_bar"], "checkpoint": ck}
        if key == "heldout":
            est_grid = g
    res["est_bars"] = [[b["start"], b["end"]] for b in est_grid["bars"]]
    res.update(structure_part(track, mel, res["est_bars"]))
    return res


def structure_part(track: str, mel: np.ndarray, est_bars: list, params: dict | None = None) -> dict:
    """Boundary scores with oracle bars, estimated bars and the every-8-bars baseline."""
    duration = mel.shape[1] * hm.HOP / hm.SR
    _, downs, ref_bounds, _ = load_truth(track)
    o_starts, o_ends = bars_from_downbeats(downs, duration)
    out = {"struct_oracle_bars": structure_eval(mel, o_starts, o_ends, ref_bounds, duration, params),
           "baseline_8bars": boundary_f(ref_bounds, o_starts[::8], duration)}
    if len(est_bars) >= 8:
        out["struct_est_bars"] = structure_eval(mel, [b[0] for b in est_bars], [b[1] for b in est_bars],
                                                ref_bounds, duration, params)
    return out


# ── Aggregation ──────────────────────────────────────────────────────────────


def summarize(results: list[dict]) -> dict:
    """Mean of every numeric metric over tracks."""
    out: dict = {"n_tracks": len(results)}
    for key in sorted({k for r in results for k, v in r.items() if isinstance(v, dict)}):
        vals: dict[str, list] = {}
        for r in results:
            for m, v in r.get(key, {}).items():
                if isinstance(v, float):
                    vals.setdefault(m, []).append(v)
        out[key] = {m: round(float(np.mean(v)), 4) for m, v in vals.items()}
        out[key]["n"] = max((len(v) for v in vals.values()), default=0)
    return out


def sample_tracks(n: int, seed: int, fold_set) -> list[tuple[str, int]]:
    """Seeded random tracks from the given folds that have a mel and annotations."""
    have = {f[:-8] for f in os.listdir(os.path.join(HARMONIX, "melspecs")) if f.endswith("-mel.npy")}
    pool = sorted((t, k) for t, k in folds().items() if k in fold_set and t in have)
    random.Random(seed).shuffle(pool)
    return pool[:n]


def run(n: int, seed: int, with_final0: bool, redo_structure: bool = False) -> None:
    """Evaluate (resumable) and write summary.json."""
    res_dir = os.path.join(EVAL, "results")
    os.makedirs(res_dir, exist_ok=True)
    results = []
    for i, (track, fold) in enumerate(sample_tracks(n, seed, TEST_FOLDS)):
        path = os.path.join(res_dir, f"{track}.json")
        r = read_json(path)
        if r is None or (with_final0 and "final0" not in r):
            try:
                r = eval_track(track, fold, with_final0)
            except Exception as exc:  # noqa: BLE001 - one broken track must not stop the run
                print(f"[harmonix] {track} failed: {exc}", flush=True)
                continue
            write_json(path, r)
        elif redo_structure:
            # Re-score only the structure (cheap) with the current segment.PARAMS.
            r.update(structure_part(track, load_mel(track), r["est_bars"]))
            write_json(path, r)
        results.append(r)
        f = r["heldout"]
        print(f"{i + 1:3d} {track:32s} beat {f['beat_F']:.3f} down {f['down_F']:.3f} "
              f"bound3 {r['struct_oracle_bars']['F3']:.3f}", flush=True)
    summary = summarize(results)
    summary["setup"] = {"n": n, "seed": seed, "folds": TEST_FOLDS, "bridge": "nnls", "gain": hm.GAIN,
                        "structure_params": segment.PARAMS}
    write_json(os.path.join(EVAL, "summary.json"), summary)
    print(json.dumps(summary, indent=1))


def tune(n: int, seed: int) -> None:
    """Grid search of segment.PARAMS (threshold, weight_lag, min_gap) on fold TUNE_FOLD, oracle bars."""
    tracks = sample_tracks(n, seed, (TUNE_FOLD,))
    data = []
    for track, _ in tracks:
        mel = load_mel(track)
        duration = mel.shape[1] * hm.HOP / hm.SR
        _, downs, ref_bounds, _ = load_truth(track)
        starts, ends = bars_from_downbeats(downs, duration)
        data.append((mel_features(mel, hm.SR, hm.HOP, list(zip(starts, ends))), starts, ends, ref_bounds, duration))
    best = []
    for thr in (0.2, 0.3, 0.4, 0.5):
        for wl in (0.0, 0.5, 0.8):
            for gap in (2, 4, 6):
                for bonus in (0.0, 0.25, 0.5):
                    params = {"threshold": thr, "weight_lag": wl, "min_gap": gap, "phrase_bonus": bonus}
                    f05, f3 = [], []
                    for feats, s, e, ref, dur in data:
                        st = structure_from_features(feats, s, e, params=params)
                        sc = boundary_f(ref, [x["start"] for x in st["sections"]], dur)
                        f05.append(sc["F0.5_trim"])
                        f3.append(sc["F3_trim"])
                    best.append((np.mean(f05) + np.mean(f3), np.mean(f05), np.mean(f3), params))
                    print(f"{params} F0.5 {np.mean(f05):.3f} F3 {np.mean(f3):.3f}", flush=True)
    best.sort(key=lambda b: -b[0])
    print("best:", best[:3])
    write_json(os.path.join(EVAL, "tune.json"), {"n": len(data), "fold": TUNE_FOLD,
                                                 "top": [{"F0.5_trim": b[1], "F3_trim": b[2], "params": b[3]} for b in best[:10]]})


def check_bridge() -> None:
    """Beat agreement of beat_this on bridged mels vs on the real audio of the local recordings."""
    import glob

    import torch
    from beat_this.preprocessing import LogMelSpect

    from audio_io import load_audio

    lm = LogMelSpect()
    for path in sorted(glob.glob(os.path.join(SAMPLES, "0*.wav"))):
        y, _ = load_audio(path, sr=hm.SR)
        b_true, d_true = beat_act.spect_activations(lm(torch.tensor(y)).numpy())
        b_br, d_br = beat_act.spect_activations(hm.nnls_spect(hm.harmonix_style_mel(y)))
        fb = beat_f(beat_act.pick_peaks(b_true), beat_act.pick_peaks(b_br))
        fd = beat_f(beat_act.pick_peaks(d_true), beat_act.pick_peaks(d_br))
        print(f"{os.path.basename(path):40s} bridge vs audio: beat F {fb:.3f}, downbeat F {fd:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Harmonix evaluation of grid.py and structure.py")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final0", action="store_true", help="also run the (contaminated) final0 checkpoint")
    ap.add_argument("--check-bridge", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--redo-structure", action="store_true", help="re-score structure on cached results")
    a = ap.parse_args()
    if a.check_bridge:
        check_bridge()
    elif a.tune:
        tune(min(a.n, 40), a.seed)
    else:
        run(a.n, a.seed, a.final0, a.redo_structure)
