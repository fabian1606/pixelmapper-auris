"""SSME: check by measurement that the annotations fit the audio.

A drop is where "the full bassline is re-introduced" (dataset definition). So around every
annotated drop the bass level (below 150 Hz) should step UP, and at the start of a break
(bass drum removed) it should step DOWN. For every such mark we search the strongest step
of the expected sign within +-10 s and note how far from the mark it lies. A track whose
steps sit consistently more than 2 s away from its marks looks misaligned.

Usage (repo root): $PY src/training/gen/extref/ssme_sync.py [--limit N] [--workers 4]
Writes ssme/sync_check.json (per track) and prints the summary.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
from scipy.signal import stft

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.common import DATA_ROOT, write_json_atomic  # noqa: E402

ROOT = os.path.join(DATA_ROOT, "ssme")
BASS_HZ = 150.0
SEARCH_S = 10.0  # search window around a mark
WINDOW_S = 4.0  # level is averaged over this long before / after a candidate step
TOLERANCE_S = 2.0  # marks are whole seconds; a step within +-2 s counts as "at the mark"
MIN_STEP_DB = 3.0  # weaker steps are not evidence


def bass_level_db(path: str) -> tuple[np.ndarray, float]:
    """Bass level in dB per frame and the frame rate (frames per second)."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    nper, hop = 4096, 2048
    freqs, _, spec = stft(mono, fs=sr, nperseg=nper, noverlap=nper - hop, padded=False, boundary=None)
    power = (np.abs(spec[freqs <= BASS_HZ]) ** 2).sum(axis=0)
    return 10.0 * np.log10(power + 1e-10), sr / hop


def step_curve(level: np.ndarray, fps: float) -> np.ndarray:
    """For every frame: mean level of the next WINDOW_S minus mean level of the previous WINDOW_S (dB)."""
    w = max(1, int(round(WINDOW_S * fps)))
    csum = np.concatenate([[0.0], np.cumsum(level)])
    n = len(level)
    idx = np.arange(n)
    after = (csum[np.minimum(idx + w, n)] - csum[idx]) / np.maximum(1, np.minimum(idx + w, n) - idx)
    before = (csum[idx] - csum[np.maximum(idx - w, 0)]) / np.maximum(1, idx - np.maximum(idx - w, 0))
    return after - before


def best_step(step: np.ndarray, fps: float, t: float, sign: float) -> dict | None:
    """Strongest step of the wanted sign within +-SEARCH_S of time t."""
    a, b = int((t - SEARCH_S) * fps), int((t + SEARCH_S) * fps) + 1
    a, b = max(a, int(WINDOW_S * fps)), min(b, len(step) - int(WINDOW_S * fps))
    if b - a < 3:
        return None
    seg = step[a:b] * sign
    k = int(seg.argmax())
    at_mark = step[min(len(step) - 1, max(0, int(round(t * fps))))] * sign
    return {"t": t, "offset_s": round((a + k) / fps - t, 2), "step_db": round(float(seg[k]), 2),
            "step_at_mark_db": round(float(at_mark), 2)}


def check_track(row: dict) -> dict:
    """All drop and break-start marks of one track against the bass level."""
    with open(os.path.join(ROOT, row["annotation"]), encoding="utf-8") as f:
        events = json.load(f)["events"]
    level, fps = bass_level_db(os.path.join(ROOT, row["audio"]))
    step = step_curve(level, fps)
    duration = len(level) / fps
    marks = []
    for e in events:
        if e["type"] == "drop":
            res = best_step(step, fps, e["time"], +1.0)
        elif e["type"] == "break":
            res = best_step(step, fps, e["time"], -1.0)
        else:
            continue
        if res:
            marks.append(dict(res, type=e["type"]))
    # Control: the same search around times that carry no mark (20 s grid, at least 15 s from any mark).
    taken = [e["time"] for e in events if e["type"] in ("drop", "break")]
    control = []
    for t in np.arange(20.0, duration - 20.0, 20.0):
        if all(abs(t - m) > 15.0 for m in taken):
            res = best_step(step, fps, float(t), +1.0)
            if res:
                control.append(res)
    beyond = [e["type"] for e in events
              if not e["type"].endswith("_comment") and max(e["time"], e["end"] or 0) > duration + 1.0]
    clear = [m for m in marks if m["step_db"] >= MIN_STEP_DB]
    offsets = np.array([m["offset_s"] for m in clear])
    if beyond:
        verdict = "misaligned"  # an expert mark lies after the end of the audio
    elif len(clear) == 0:
        verdict = "no evidence"  # no clear bass step near any mark (or no drop / break marked)
    elif np.mean(np.abs(offsets) <= TOLERANCE_S) >= 0.5:
        verdict = "in sync"
    elif len(offsets) >= 2 and np.ptp(offsets) <= 2 * TOLERANCE_S:
        verdict = "misaligned"  # all steps are off by a similar amount: a constant shift
    else:
        verdict = "doubtful"  # steps exist but not at the marks and not by a constant shift
    return {"id": row["id"], "verdict": verdict, "n_marks": len(marks), "n_clear": len(clear),
            "median_offset_s": round(float(np.median(offsets)), 2) if len(offsets) else None,
            "marks_beyond_audio": beyond, "marks": marks,
            "control_hits": int(sum(1 for c in control if c["step_db"] >= MIN_STEP_DB and abs(c["offset_s"]) <= TOLERANCE_S)),
            "control_n": len(control)}


def main() -> None:
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 4
    with open(os.path.join(ROOT, "manifest.json"), encoding="utf-8") as f:
        rows = json.load(f)["tracks"]
    if limit:
        # A spread-out sample: every k-th track of the id-sorted list.
        rows = rows[::max(1, len(rows) // limit)][:limit]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(check_track, rows, chunksize=4))
    marks = [m for r in results for m in r["marks"]]
    summary = {"tracks_checked": len(results)}
    for v in ("in sync", "misaligned", "doubtful", "no evidence"):
        summary[v] = sum(1 for r in results if r["verdict"] == v)
    for kind in ("drop", "break"):
        ms = [m for m in marks if m["type"] == kind]
        if ms:
            summary[f"{kind}_marks"] = len(ms)
            summary[f"{kind}_step_within_2s"] = round(float(np.mean(
                [m["step_db"] >= MIN_STEP_DB and abs(m["offset_s"]) <= TOLERANCE_S for m in ms])), 3)
            summary[f"{kind}_median_abs_offset_s"] = round(float(np.median([abs(m["offset_s"]) for m in ms])), 2)
            summary[f"{kind}_median_step_at_mark_db"] = round(float(np.median([m["step_at_mark_db"] for m in ms])), 2)
    cn = sum(r["control_n"] for r in results)
    summary["control_step_within_2s"] = round(sum(r["control_hits"] for r in results) / cn, 3) if cn else None
    write_json_atomic(os.path.join(ROOT, "sync_check.json"), {
        "method": "bass (<150 Hz) level step within +-10 s of each drop (up) and break start (down); "
                  "tolerance 2 s, steps under 3 dB ignored", "summary": summary, "tracks": results})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
