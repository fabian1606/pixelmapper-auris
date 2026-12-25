"""Statistics of the MusiLux shows that need no audio: tempo from the cue grid, spacing, holds.

For every timecode program: cues per minute, spacing between changes, how long a look
stays, and - when the cue times themselves reveal a constant tempo - the spacing in beats
and the share of cues on the beat grid. Writes musilux/stats.json (read by the report).

Usage (repo root): $PY src/training/gen/extref/musilux_stats.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.common import DATA_ROOT, write_json_atomic  # noqa: E402

ROOT = os.path.join(DATA_ROOT, "musilux")
# Event kinds that count as "the designer changes something now".
CHANGE_KINDS = ("cue", "bump_on")
BPM_GRID = np.arange(70.0, 180.0, 0.01)
# One console tick is 33 ms; a cue within two ticks of a grid line counts as "on the grid".
GRID_TOLERANCE_S = 2.0 / 30.0 + 1e-6
BEAT_BINS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]


def change_times(program: dict, kinds=CHANGE_KINDS) -> np.ndarray:
    """Unique times (s) at which a program changes something."""
    return np.unique(np.array([e["t"] for e in program["events"] if e["kind"] in kinds], dtype=float))


def _resultant(times: np.ndarray, bpm: np.ndarray) -> np.ndarray:
    """Length of the mean phase vector of the times on a beat grid, per candidate tempo (1 = all on one phase)."""
    phase = np.outer(bpm / 60.0, times) * (2 * np.pi)
    return np.abs(np.exp(1j * phase).mean(axis=1))


def infer_tempo(times: np.ndarray, rng: np.random.Generator, n_null: int = 30) -> dict | None:
    """Constant tempo (70-180 BPM) that puts the cue times best on one beat phase.

    `null95` is the 95th percentile of the best score of equally many random times in the same
    span: a grid is only reported as found when the real score is clearly above it.
    Double / half tempo cannot be told apart this way; spacing in beats inherits that.
    """
    if len(times) < 12:
        return None
    score = _resultant(times, BPM_GRID)
    best = int(score.argmax())
    lo, hi = times.min(), times.max()
    null = [float(_resultant(np.sort(rng.uniform(lo, hi, len(times))), BPM_GRID).max()) for _ in range(n_null)]
    bpm = float(BPM_GRID[best])
    period = 60.0 / bpm
    # Phase of the grid: the circular mean of the cue phases.
    ang = np.angle(np.exp(1j * 2 * np.pi * times / period).mean())
    offset = (ang / (2 * np.pi)) * period
    beat_pos = (times - offset) / period
    dist_beat = np.abs(beat_pos - np.round(beat_pos)) * period
    dist_half = np.abs(beat_pos * 2 - np.round(beat_pos * 2)) * period / 2
    # Bars: the phase of four beats that collects most cues (4/4 assumed).
    on_beat = dist_beat <= GRID_TOLERANCE_S
    beat_idx = np.round(beat_pos).astype(int)
    bar_share = max(float(np.mean(on_beat & (beat_idx % 4 == k))) for k in range(4))
    return {"bpm": round(bpm, 2), "score": round(float(score[best]), 3), "null95": round(float(np.percentile(null, 95)), 3),
            "grid_offset_s": round(float(offset % period), 4),
            "share_on_beat": round(float(np.mean(on_beat)), 3),
            "share_on_half_beat": round(float(np.mean(dist_half <= GRID_TOLERANCE_S)), 3),
            "share_on_bar_start": round(bar_share, 3),
            # Expected share of random times inside the tolerance window, for comparison.
            "chance_on_beat": round(min(1.0, 2 * GRID_TOLERANCE_S / period), 3)}


def _quantiles(x: np.ndarray) -> dict:
    """Median and spread of a list of durations."""
    if len(x) == 0:
        return {}
    q = np.percentile(x, [10, 25, 50, 75, 90])
    return {"p10": round(float(q[0]), 2), "p25": round(float(q[1]), 2), "median": round(float(q[2]), 2),
            "p75": round(float(q[3]), 2), "p90": round(float(q[4]), 2)}


def program_stats(program: dict, rng: np.random.Generator) -> dict:
    """All audio-free statistics of one program."""
    times = change_times(program)
    cue_t = change_times(program, ("cue",))
    out = {"id": program["id"], "n_changes": int(len(times)), "n_cue_events": int(len(cue_t)),
           "n_bumps": int(sum(1 for e in program["events"] if e["kind"] == "bump_on"))}
    if len(times) < 2:
        return out
    span = float(times.max() - times.min())
    gaps = np.diff(times)
    out["span_s"] = round(span, 1)
    out["changes_per_min"] = round(60.0 * (len(times) - 1) / span, 2) if span > 0 else None
    out["gap_s"] = _quantiles(gaps)
    out["share_gaps_under_1s"] = round(float(np.mean(gaps < 1.0)), 3)
    # How long a look stays: gaps between lasting cue changes only (bumps do not end a look).
    out["hold_s"] = _quantiles(np.diff(cue_t)) if len(cue_t) > 1 else {}
    # How unevenly the changes are spread: changes per 15 s window.
    edges = np.arange(times.min(), times.max() + 15.0, 15.0)
    if len(edges) > 2:
        counts = np.histogram(times, edges)[0]
        out["window15_min"], out["window15_max"] = int(counts.min()), int(counts.max())
        out["share_windows_without_change"] = round(float(np.mean(counts == 0)), 3)
    strengths = np.array([e["strength"] for e in program["events"] if e.get("strength") is not None], dtype=float)
    if len(strengths):
        out["strength"] = _quantiles(strengths)
        out["share_strong_cues"] = round(float(np.mean(strengths >= 0.5)), 3)
    tempo = infer_tempo(times, rng)
    if tempo:
        out["tempo"] = tempo
        out["grid_found"] = bool(tempo["score"] > max(0.3, 1.25 * tempo["null95"]))
        if out["grid_found"]:
            gaps_beats = gaps / (60.0 / tempo["bpm"])
            out["gap_beats"] = _quantiles(gaps_beats)
            # Histogram of the spacing rounded to the nearest power-of-two number of beats.
            bins = np.array(BEAT_BINS)
            nearest = bins[np.abs(np.log2(gaps_beats[:, None] / bins[None, :])).argmin(axis=1)]
            out["gap_beats_hist"] = {str(b): int(np.sum(nearest == b)) for b in BEAT_BINS}
            if len(cue_t) > 1:
                out["hold_beats"] = _quantiles(np.diff(cue_t) / (60.0 / tempo["bpm"]))
    return out


def main() -> None:
    rng = np.random.default_rng(7)
    result = {}
    shows_dir = os.path.join(ROOT, "shows")
    for name in sorted(os.listdir(shows_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(shows_dir, name), encoding="utf-8") as f:
            show = json.load(f)
        for program in show["programs"]:
            if program["duplicate_of"]:
                continue
            result[program["id"]] = program_stats(program, rng)
            t = result[program["id"]].get("tempo")
            print(program["id"], result[program["id"]].get("changes_per_min"),
                  (t["bpm"], t["score"], t["null95"], t["share_on_beat"]) if t else None, flush=True)
    write_json_atomic(os.path.join(ROOT, "stats.json"), result)


if __name__ == "__main__":
    main()
