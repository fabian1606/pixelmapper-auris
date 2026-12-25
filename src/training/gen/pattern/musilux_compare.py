"""MusiLux as a plausibility reference: what does a lighting designer's cue stream look like, and
what do our cue policies emit on real music?

MusiLux = 45 real grandMA2 timecode shows without audio (gen/extref). Its statistics (rate, share of
changes on a beat, spacing in beats, share of big changes) are compared with the causal cue streams
of a model on the 102 FMA tracks — a reference for what a designer's stream looks like, NOT a target:
other genres, one community of designers. Same on-beat tolerance as extref/musilux_stats.py.

Second part: the one show whose song the user also recorded ("Viva La Vida (Live)", 14 cues over the
first 70 s of the song; his recording 02-live-viva-la-vida.wav is 75 s of a live version). The offset
between show time and recording time is unknown, so every offset is tried and the best agreement of
the designer's cues with the model's cues is compared with what randomly spaced cue lists reach at
THEIR best offset. Reported honestly: with 14 cues this can easily be chance.

Writes report/musilux_compare.json / .md.

Usage (repo root):
    $PY src/training/gen/pattern/musilux_compare.py --run v3-mix-long
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np

from gen.extref.load import load_musilux
from gen.extref.musilux_stats import GRID_TOLERANCE_S
from gen.pattern.common import CHANNELS, DATA, FPS, REAL, RUNS, SAMPLES
from gen.pattern.decode import cue_counts, stream_events
from gen.pattern.infer import load_pred

POLICIES = {
    "enter + release, salience gate 0.3": (("enter", "release"), 0.3),
    "four heads": (("switch", "enter", "leave", "release"), None),
    "four heads + boundary": (("switch", "enter", "leave", "release", "boundary"), None),
}
BEAT_BINS = (1, 2, 4, 8, 16)
BIG = 0.5


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


def policy_cues(prob: np.ndarray, thr: dict, heads: tuple[str, ...], gate: float | None) -> tuple[np.ndarray, np.ndarray]:
    """(cue times s, predicted salience) of a policy; cues of different heads within 0.5 s are one."""
    rows = []
    for e in heads:
        emit, peak = stream_events(prob[ch(e)], thr.get(e, 0.5), 2.0 if e == "boundary" else 1.0)
        sal = prob[ch(f"sal.{e}")][peak] if e != "boundary" else np.full(emit.size, 0.5)
        rows += [(f / FPS, float(s)) for f, s in zip(emit, sal) if gate is None or e not in ("enter", "release") or s >= gate]
    rows.sort()
    keep: list[tuple[float, float]] = []
    for t, s in rows:
        if keep and t - keep[-1][0] < 0.5:
            keep[-1] = (keep[-1][0], max(keep[-1][1], s))
        else:
            keep.append((t, s))
    return np.array([t for t, _ in keep]), np.array([s for _, s in keep])


def stream_stats(run: str, thr: dict, tracks: list[dict], heads: tuple[str, ...], gate: float | None) -> dict:
    """Rate, on-beat share, spacing in beats and share of big cues of a policy on real tracks."""
    per_min, on_beat, gaps, big, chance = [], [], [], [], []
    for t in tracks:
        prob = load_pred(run, t["id"])
        cues, sal = policy_cues(prob, thr, heads, gate)
        beats = stream_events(prob[ch("beat")], 0.5, 0.18)[0] / FPS
        per_min.append(cues.size / (prob.shape[1] / FPS / 60))
        if beats.size < 8 or cues.size < 2:
            continue
        period = float(np.median(np.diff(beats)))
        on_beat += (np.abs(beats[None, :] - cues[:, None]).min(axis=1) <= GRID_TOLERANCE_S).tolist()
        chance.append(min(1.0, 2 * GRID_TOLERANCE_S / period))
        gaps += (np.diff(cues) / period).tolist()
        big += (sal >= BIG).tolist()
    g = np.array(gaps)
    nearest = np.array([min(BEAT_BINS, key=lambda b: abs(np.log2(x / b))) for x in g]) if g.size else np.array([])
    close = np.abs(np.log2(g / nearest)) <= 0.25 if g.size else np.array([])
    return {"cues_per_min_median": round(float(np.median(per_min)), 1), "cues_per_min_p10_p90": [round(float(np.percentile(per_min, q)), 1) for q in (10, 90)],
            "share_on_beat": round(float(np.mean(on_beat)), 3), "chance_on_beat": round(float(np.mean(chance)), 3),
            "gap_beats_median": round(float(np.median(g)), 1) if g.size else None,
            "gap_share": {str(b): round(float(np.mean((nearest == b) & close)), 3) for b in BEAT_BINS[:4]},
            "share_big": round(float(np.mean(big)), 3)}


def designer_stats() -> dict:
    """The MusiLux side, from the reference agent's per-show statistics."""
    shows = load_musilux()
    st = [s.meta["stats"] for s in shows if s.meta.get("stats")]
    grid = [s for s in st if s.get("grid_found") and s.get("tempo")]
    hist = np.sum([[s.get("gap_beats_hist", {}).get(str(b), 0) for b in BEAT_BINS[:4]] for s in grid], axis=0) if grid else np.zeros(4)
    total = sum(sum(s.get("gap_beats_hist", {}).values()) for s in grid) or 1
    return {"shows": len(st), "shows_with_tempo": len(grid),
            "cues_per_min_median": round(float(np.median([s["changes_per_min"] for s in st])), 1),
            "cues_per_min_p10_p90": [round(float(np.percentile([s["changes_per_min"] for s in st], q)), 1) for q in (10, 90)],
            "share_on_beat": round(float(np.mean([s["tempo"]["share_on_beat"] for s in grid])), 3) if grid else None,
            "chance_on_beat": round(float(np.mean([s["tempo"]["chance_on_beat"] for s in grid])), 3) if grid else None,
            "gap_share": {str(b): round(float(h / total), 3) for b, h in zip(BEAT_BINS[:4], hist)},
            "share_big": round(float(np.mean([s["share_strong_cues"] for s in st if s.get("share_strong_cues") is not None])), 3)}


def viva(run: str, thr: dict) -> dict:
    """Designer cues of the Viva show against the model's cues on the user's live recording, at the best offset."""
    show = next(s for s in load_musilux() if s.id.startswith("viva"))
    cues = np.array([e.time for e in show.events_of("cue")])
    prob = load_pred(run, "02-live-viva-la-vida")
    dur = prob.shape[1] / FPS
    model, _ = policy_cues(prob, thr, POLICIES["four heads + boundary"][0], None)
    offsets = np.arange(-cues.max(), dur, 0.25)

    def best(c: np.ndarray) -> tuple[int, float, int]:
        top = (-1, 0.0, 0)
        for o in offsets:
            inside = c + o
            inside = inside[(inside >= 0) & (inside <= dur)]
            if inside.size >= 5:
                hit = cue_counts(inside, model, 0.5)["hit"]
                if hit > top[0]:
                    top = (hit, float(o), int(inside.size))
        return top

    hit, off, n_in = best(cues)
    rng = np.random.default_rng(0)
    gaps = np.diff(cues)
    null = [best(np.concatenate([[0.0], np.cumsum(rng.permutation(gaps))]))[0] for _ in range(300)]
    marks_path = SAMPLES / "tracker" / "marks" / "02-live-viva-la-vida.json"
    marks = sorted(m["t"] for m in json.loads(marks_path.read_text())["marks"]) if marks_path.exists() else []
    return {"designer_cues": int(cues.size), "show_span_s": float(cues.max()), "recording_s": round(dur, 1), "model_cues": int(model.size),
            "best_offset_s": off, "designer_cues_inside_at_best": n_in, "hit_at_best": hit,
            "null_best_hit_mean": round(float(np.mean(null)), 2), "p": round(float(np.mean(np.array(null) >= hit)), 3),
            "user_marks_s": marks, "designer_cues_at_best_offset_s": [round(float(c + off), 1) for c in cues if 0 <= c + off <= dur],
            "show_tempo_found": bool(show.meta["stats"].get("grid_found")),
            "verdict": "not trustworthy" if np.mean(np.array(null) >= hit) > 0.05 else "possible — check by ear"}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    thr = {"boundary": 0.4, **json.loads((RUNS / args.run / "thresholds_real.json").read_text())}
    tracks = [t for t in json.loads((REAL / "tracks.json").read_text()) if t["group"] == "fma"]
    res = {"run": args.run, "designers": designer_stats(),
           "policies": {name: stream_stats(args.run, thr, tracks, heads, gate) for name, (heads, gate) in POLICIES.items()}, "viva": viva(args.run, thr)}
    d = res["designers"]
    row = lambda n, s: (f"| {n} | {s['cues_per_min_median']} ({s['cues_per_min_p10_p90'][0]}–{s['cues_per_min_p10_p90'][1]}) | {s['share_on_beat']} ({s['chance_on_beat']}) | "  # noqa: E731
                        + " / ".join(str(s["gap_share"][str(b)]) for b in BEAT_BINS[:4]) + f" | {s['share_big']} |")
    v = res["viva"]
    L = [f"# MusiLux designer streams next to our cue policies ({args.run}, 102 FMA tracks)", "",
         "A plausibility reference, not a target (other genres, one community of designers).", "",
         "| stream | cues per minute, median (10–90 %) | on a beat (chance) | spacing 1 / 2 / 4 / 8 beats | big cues |", "|---|---|---|---|---|",
         row(f"designers (MusiLux, {d['shows']} shows; beat numbers from {d['shows_with_tempo']})", d)]
    L += [row(n, s) for n, s in res["policies"].items()]
    L += ["", "Big cue: designers = more than half of the rig changes; ours = predicted salience ≥ 0.5 (not the same quantity).", "",
          "## Viva La Vida (Live): designer show vs the user's live recording", "",
          f"{v['designer_cues']} designer cues over the first {v['show_span_s']:.0f} s of the song; the recording is {v['recording_s']} s of a live version, "
          f"position in the song unknown; the show's tempo could {'not ' if not v['show_tempo_found'] else ''}be read from its cues.",
          f"Best offset {v['best_offset_s']:+.2f} s: {v['hit_at_best']} of {v['designer_cues_inside_at_best']} designer cues within ±0.5 s of a model cue "
          f"({v['model_cues']} model cues). Randomly re-ordered cue spacings reach {v['null_best_hit_mean']} at THEIR best offset (p = {v['p']}).",
          f"Verdict: **{v['verdict']}**.", ""]
    out = DATA / "report"
    (out / "musilux_compare.json").write_text(json.dumps(res, indent=1))
    (out / "musilux_compare.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
