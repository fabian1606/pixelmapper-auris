"""Score model versions against the user's judgements from the viewer.

For every run given, the stored predictions (real/pred/<run>/<track>.npz, made
by infer.py) are decoded with that run's thresholds (runs/<run>/thresholds.json
or the viewer's saved ones with --view-thresholds) and compared with every
feedback file (feedback.py explains the rules). Prints one table per run and
writes report/feedback_scores.json.

Usage (repo root):
    $PY src/training/gen/pattern/score_feedback.py --runs gen-a mix-b
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np

from gen.pattern import feedback as FB
from gen.pattern.common import CHANNELS, DATA, EVENTS, FEEDBACK, FPS, RUNS
from gen.pattern.decode import DEFAULT_THRESHOLD, event_frames, runs
from gen.pattern.infer import load_pred, pred_path


def events_of(prob: np.ndarray, thr: dict[str, float]) -> dict[str, np.ndarray]:
    """All event types the viewer shows -> times in seconds (fade: starts of its runs)."""
    out = {e: event_frames(prob[CHANNELS.index(e)], thr.get(e, DEFAULT_THRESHOLD)) / FPS for e in EVENTS + ("boundary",)}
    fade = runs(prob[CHANNELS.index("fade")] >= thr.get("fade", DEFAULT_THRESHOLD), int(FPS), int(FPS))
    out["fade"] = np.array([a / FPS for a, _ in fade])
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args(argv)
    docs = [json.loads(p.read_text()) for p in sorted(FEEDBACK.glob("*.json"))]
    docs = [d for d in docs if d.get("items")]
    if not docs:
        print(f"[feedback] no judgements yet in {FEEDBACK}")
        return 0
    report = {}
    for run in args.runs:
        # The viewer's defaults for that run: rate-matched thresholds when present, else the generated-tuned ones.
        tp = next((p for p in (RUNS / run / "thresholds_real.json", RUNS / run / "thresholds.json") if p.exists()), None)
        thr = {"boundary": 0.4, **(json.loads(tp.read_text()) if tp else {})}
        rows, skipped = [], []
        for d in docs:
            if not pred_path(run, d["track"]).exists():
                skipped.append(d["track"])
                continue
            prob = load_pred(run, d["track"])
            rows += FB.score_track(d, events_of(prob, thr), prob[CHANNELS.index("tension")], FPS)
        report[run] = {"summary": FB.summarize(rows), "skipped_tracks": skipped}
        print(f"== {run}: {len(rows)} judgements on {len(docs) - len(skipped)} tracks"
              + (f" (no predictions for {skipped}; run infer.py --name {run})" if skipped else ""))
        for key, s in report[run]["summary"].items():
            print(f"  {key:28s} {s['agree']:3d}/{s['n']:3d} = {s['rate']:.2f}")
    ratings = {d["track"]: d["rating"] for d in json.loads("[]") or [json.loads(p.read_text()) for p in sorted(FEEDBACK.glob("*.json"))]
               if d.get("rating")}
    report["ratings"] = ratings
    (DATA / "report").mkdir(parents=True, exist_ok=True)
    (DATA / "report" / "feedback_scores.json").write_text(json.dumps(report, indent=1))
    if ratings:
        print(f"ratings (1-5): {ratings} mean {np.mean(list(ratings.values())):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
