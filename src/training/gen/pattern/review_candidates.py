"""Review mode: find the spots on real music that are worth a question.

For every track of the pool (the user's recordings + FMA tracks of all
genres) and every question type, candidate spots are collected from ALL model
versions given:
    * every event any version detects at its own default threshold
      (clustered within 0.75 s), plus peaks just below the best version's threshold
    * for tension: 6 s windows (hop 3 s) in which any version sees tension, or
      the best one is close to its decision margin
    * RANDOM spots: bar lines of the best version's own grid / random windows / random pairs,
      a fixed number per track and type, drawn from the whole frame independently of the ranking
      (never filtered by priority) — the frame for unbiased estimates
Each candidate stores what every version answers there (review_rules.vote),
the disagreement between versions (0 = all agree, 1 = split in half) and the
best version's uncertainty (1 = right at its threshold). The server samples
sessions from this table (review_store.py).

Writes data/gen/pattern/review/candidates.json.

Usage (repo root):
    $PY src/training/gen/pattern/review_candidates.py --runs v3-mix-long gen-a mix-b v3-gen v3-mix   # first = best
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import random

import numpy as np

from gen.pattern.common import DATA, FPS, REAL, RUNS
from gen.pattern.decode import event_frames, stream_events
from gen.pattern.infer import load_pred, pred_path
from gen.pattern.review_rules import EVENT_QUESTIONS, LIGHT_TYPES, QUESTIONS, ch, vote

REVIEW = DATA / "review"
RANDOM_PER_TRACK = 2  # random spots per track and question type
KEEP_PER_TRACK = 6  # non-random candidates kept per track and type (highest priority)
UNSURE_BAND = 0.25  # "close to the threshold" = within this probability distance
SEED = 20261221


def thresholds(run: str) -> dict:
    """The viewer's default thresholds of a run."""
    tp = next((p for p in (RUNS / run / "thresholds_real.json", RUNS / run / "thresholds.json") if p.exists()), None)
    return {"boundary": 0.4, **(json.loads(tp.read_text()) if tp else {})}


def summarize(question: str, probs: dict, thrs: dict, mark: dict, best: str) -> dict:
    """Votes of all runs at a mark + disagreement and the best run's uncertainty."""
    votes = {r: vote(question, p, thrs[r], mark) for r, p in probs.items()}
    first = votes[best]["answer"]
    same = np.mean([v["answer"] == first for v in votes.values()])
    share = np.mean([v["answer"] in ("yes", "a") for v in votes.values()])
    band = 0.15 if question in ("tension", "salience") else UNSURE_BAND
    # Margin of the best run to its own decision point: lets the server re-rank after recalibrating a threshold.
    return {"votes": {r: {"answer": v["answer"], "score": round(v["score"], 3)} for r, v in votes.items()},
            "disagreement": round(float(1 - abs(2 * share - 1)), 3), "agree_with_best": round(float(same), 3),
            "uncertainty": round(float(max(0.0, 1 - votes[best]["margin"] / band)), 3)}


def cluster(times: list[float], tol: float = 0.75) -> list[float]:
    """Merges times closer than tol (keeps the first of each cluster)."""
    out: list[float] = []
    for t in sorted(times):
        if not out or t - out[-1] > tol:
            out.append(t)
    return out


def track_candidates(track: dict, runs: list[str], thrs: dict, rng: random.Random) -> list[dict]:
    """All candidates of one track."""
    probs = {r: load_pred(r, track["id"]) for r in runs if pred_path(r, track["id"]).exists()}
    best = runs[0]
    if best not in probs:
        return []
    dur = probs[best].shape[1] / FPS
    down = event_frames(probs[best][ch("downbeat")], 0.5) / FPS
    bar = float(np.median(np.diff(down))) if down.size > 3 else 2.0
    bar = min(max(bar, 1.0), 4.0)
    out: list[dict] = []

    def add(question: str, mark: dict, is_random: bool, frame_p: float | None = None) -> None:
        out.append({"track": track["id"], "genre": track.get("genre") or "recording", "group": track["group"], "question": question,
                    "mark": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in mark.items()}, "random": is_random,
                    "frame_p": frame_p, **summarize(question, probs, thrs, mark, best)})

    def keep_top(items_from: int) -> None:
        part = sorted(out[items_from:], key=lambda c: -max(c["disagreement"], 0.7 * c["uncertainty"]))
        del out[items_from:]
        out.extend(part[:KEEP_PER_TRACK])

    lo, hi = 12.0, dur - 7.0  # room for lead-in and tail
    if hi <= lo:
        return []
    # Events.
    for q in EVENT_QUESTIONS:
        start = len(out)
        times = [t for r, p in probs.items() for t in event_frames(p[ch(q)], thrs[r].get(q, 0.5)) / FPS]
        times += list(event_frames(probs[best][ch(q)], max(0.05, thrs[best].get(q, 0.5) - UNSURE_BAND)) / FPS)
        for t in cluster([t for t in times if lo < t < hi]):
            add(q, {"t0": float(t), "t1": float(t + bar)} if q == "deviation" else {"t": float(t)}, False)
        keep_top(start)
        frame = [float(t) for t in down if lo < t < hi]
        for t in rng.sample(frame, min(RANDOM_PER_TRACK, len(frame))):
            add(q, {"t0": t, "t1": t + bar} if q == "deviation" else {"t": t}, True, min(RANDOM_PER_TRACK, len(frame)) / len(frame))
    # The light question: every spot where any version detects any behaviour change, plus random bar lines.
    start = len(out)
    times = [t for r, p in probs.items() for e in LIGHT_TYPES for t in event_frames(p[ch(e)], thrs[r].get(e, 0.5)) / FPS]
    for t in cluster([t for t in times if lo < t < hi], 1.5):
        add("light", {"t": float(t)}, False)
    keep_top(start)
    frame = [float(t) for t in down if lo < t < hi]
    for t in rng.sample(frame, min(RANDOM_PER_TRACK + 1, len(frame))):
        add("light", {"t": t}, True, min(RANDOM_PER_TRACK + 1, len(frame)) / len(frame))
        out[-1]["frame"] = "bar"
    # Uniformly sampled DISTINCT CUES of the reference version (causal decoder, cues of different heads
    # within 0.5 s are one cue), drawn before and independently of any ranking: "is a cue of the frozen
    # model a moment he would change the light?" — the baseline usefulness of the reference.
    ref_cues: list[float] = []
    for t in sorted(float(f) / FPS for e in LIGHT_TYPES
                    for f in stream_events(probs[best][ch(e)], thrs[best].get(e, 0.5), 2.0 if e == "boundary" else 1.0)[0]):
        if lo < t < hi and (not ref_cues or t - ref_cues[-1] >= 0.5):
            ref_cues.append(t)
    for t in rng.sample(ref_cues, min(RANDOM_PER_TRACK + 1, len(ref_cues))):
        add("light", {"t": t}, True, min(RANDOM_PER_TRACK + 1, len(ref_cues)) / len(ref_cues))
        out[-1]["frame"] = "cue"
    # Tension windows.
    span = QUESTIONS["tension"]["span"]
    start = len(out)
    wins = [float(t) for t in np.arange(lo, hi - span, 3.0)]
    for t in wins:
        mark = {"t0": t, "t1": t + span}
        s = summarize("tension", probs, thrs, mark, best)
        if s["disagreement"] > 0 or s["uncertainty"] > 0.3 or s["votes"][best]["answer"] == "yes":
            add("tension", mark, False)
    keep_top(start)
    for t in rng.sample(wins, min(RANDOM_PER_TRACK, len(wins))):
        add("tension", {"t0": t, "t1": t + span}, True, min(RANDOM_PER_TRACK, len(wins)) / len(wins))
    # Salience pairs: two events of one type the best run detects, at least 10 s apart. The RANDOM pairs are
    # drawn first, from all pairs, before any ranking (as for every other type: the random part never passes
    # the top-KEEP_PER_TRACK filter); the remaining pairs are then ranked by disagreement.
    pairs = []
    for q in ("switch", "enter", "leave"):
        ev = [float(t) for t in event_frames(probs[best][ch(q)], thrs[best].get(q, 0.5)) / FPS if lo < t < hi]
        rng.shuffle(ev)
        pairs += [(a, b, q) for a, b in zip(ev[::2], ev[1::2]) if abs(a - b) >= 10.0]
    rng.shuffle(pairs)
    n_rand = min(RANDOM_PER_TRACK, len(pairs))
    for a, b, q in pairs[:n_rand]:
        add("salience", {"a": a, "b": b, "type": q}, True, n_rand / len(pairs))
    start = len(out)
    for a, b, q in pairs[n_rand:]:
        add("salience", {"a": a, "b": b, "type": q}, False)
    keep_top(start)
    return out


def freeze_reference(run: str, thr: dict, cands: list[dict]) -> dict:
    """Record of the frozen reference version (review/reference.json): which checkpoint, thresholds and
    decoder produced the cues that the review questions are about, with counts and exclusions."""
    import hashlib
    import time

    from gen.pattern import review_split as SP
    ckpt = RUNS / run / "final.pt"
    cfg = json.loads((RUNS / run / "config.json").read_text())
    split = SP.load_split()
    ref = {"run": run, "frozen": time.strftime("%Y-%m-%dT%H:%M:%S"), "checkpoint": str(ckpt.relative_to(DATA)),
           "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(), "trained_on_set": cfg.get("set"), "agc": cfg.get("agc"),
           "augment": cfg.get("augment"), "steps": cfg.get("steps_done"), "thresholds": thr, "thresholds_source": "thresholds_real.json (rate-matched on FMA)",
           "decoder": "decode.stream_events: confirmed one frame later, 1 s same-type cooldown (section change 2 s), emission time",
           "candidates": {"total": len(cands), "tracks": len({c["track"] for c in cands}),
                          "light_reference_cues": sum(1 for c in cands if c.get("frame") == "cue"),
                          "light_random_bars": sum(1 for c in cands if c.get("frame") == "bar")},
           "exclusions": {"test_songs": len(split["test_songs"]), "test_tracks": split["test_tracks"],
                          "rule": "test songs: never trained on, refitted on, mined or used in consistency training (review_split.assert_trainable)"},
           "numbers": "report/summary.md, report/causal.md, report/cue_policy_<run>.md, report/harmonix_sections.md, report/real_<run>_real.md"}
    REVIEW.mkdir(parents=True, exist_ok=True)
    (REVIEW / "reference.json").write_text(json.dumps(ref, indent=1))
    return {k: ref[k] for k in ("run", "frozen", "sha256")}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="model versions; the first is the frozen reference")
    args = ap.parse_args(argv)
    tracks = [t for t in json.loads((REAL / "tracks.json").read_text()) if t["group"] in ("rec", "fma", "fma2")]
    thrs = {r: thresholds(r) for r in args.runs}
    rng = random.Random(SEED)
    cands = []
    for t in tracks:
        cands += track_candidates(t, args.runs, thrs, rng)
    for i, c in enumerate(cands):
        c["id"] = f"c{i:05d}"
    REVIEW.mkdir(parents=True, exist_ok=True)
    reference = freeze_reference(args.runs[0], thrs[args.runs[0]], cands)
    out = {"runs": args.runs, "best": args.runs[0], "reference": reference, "thresholds": thrs, "n_tracks": len({c["track"] for c in cands}), "candidates": cands}
    tmp = REVIEW / "candidates.json.tmp"
    tmp.write_text(json.dumps(out, separators=(",", ":")))
    os.replace(tmp, REVIEW / "candidates.json")
    by = {}
    for c in cands:
        k = (c["question"], "random" if c["random"] else "picked")
        by.setdefault(k, []).append(c["disagreement"])
    print(f"[review] {len(cands)} candidates on {out['n_tracks']} tracks, runs {args.runs}")
    for (q, kind), d in sorted(by.items()):
        print(f"  {q:10s} {kind:7s} n {len(d):5d}  versions disagree on {100 * np.mean(np.array(d) > 0):.0f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
