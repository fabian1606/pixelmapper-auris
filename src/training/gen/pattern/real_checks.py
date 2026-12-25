"""Indirect evidence on real music (there is no ground truth for these tasks).

(i)   the user's light marks on his recordings (preset switches, tags t1 / t2):
      marks hit ONE-TO-ONE within +-1 beat by causally decoded cues, vs a circular-shift
      chance level, and whether tension is raised before a mark
      (rounds 1-2 used the offline picker, +-1 bar and many-to-one matching: see causal_checks.py
      for old next to new)
(ii)  agreement with the offline analyzer's events on the tracks that have
      them (F one-to-one within +-1 beat vs circular-shift chance); tension before the
      analyzer's drops
(iii) plausibility on ~100 FMA tracks: events per minute per type next to the
      generated test set (model output and truth), share of events on a bar
      line, spread over the track, tracks without any event, tension and state shares
None of this proves the outputs are right on real music; it shows whether they
are related to anything, and whether the model fires constantly or never.

Reads real/pred/<run>/ (infer.py --gen-test). Writes report/real_<run>.json and .md.

Usage (repo root):
    $PY src/training/gen/pattern/real_checks.py --run mix-b
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from pathlib import Path

import numpy as np

from gen.pattern.build_view import ANALYZER_MAP, MARK_TAGS_SWITCH
from gen.pattern.common import CHANNELS, DATA, EVENTS, FPS, GEN_MEL_CACHE, REAL, RUNS, SAMPLES, STATES, TARGETS
from gen.pattern.decode import cue_counts, decode_type, event_frames, f1
from gen.pattern.infer import load_pred, pred_path
from gen.pattern.real_tracks import GENRES

TYPES = EVENTS + ("boundary",)
DRAWS = 1000


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


DECODER = "stream"  # causal replay (decode.stream_events); "strongest" = the offline picker of rounds 1-2


def decode(prob: np.ndarray, thr: dict) -> dict[str, np.ndarray]:
    """Cue times (s) per type with the causal streaming decoder (emission times; 1 s cooldown, section changes 2 s)."""
    out = {e: decode_type(prob[ch(e)], thr.get(e, 0.5), DECODER) / FPS for e in EVENTS}
    out["boundary"] = decode_type(prob[ch("boundary")], thr.get("boundary", 0.4), DECODER, 2.0) / FPS
    return out


def bar_length(tid: str) -> float:
    """Median bar length (s) of a real track: analyzer grid, else 4 beats of the reference beat file."""
    for folder in ("labels", "labels_fma"):
        p = SAMPLES / "analyze" / folder / f"{tid}.json"
        if p.exists():
            bars = json.loads(p.read_text())["grid"]["bars"]
            if bars:
                return float(np.median([b["end"] - b["start"] for b in bars]))
    p = SAMPLES / f"{tid}.beats.json"
    if p.exists():
        return 4 * 60.0 / float(json.loads(p.read_text())["bpm"])
    return 2.0


def near(a: np.ndarray, b: np.ndarray, tol: float) -> tuple[int, int]:
    """(items of a with an item of b within tol, items of b with an item of a within tol)."""
    if a.size == 0 or b.size == 0:
        return 0, 0
    d = np.abs(a[:, None] - b[None, :])
    return int((d.min(1) <= tol).sum()), int((d.min(0) <= tol).sum())


def shift_test(pairs: list[tuple[np.ndarray, np.ndarray, float, float]], rng: np.random.Generator) -> dict:
    """pairs: (reference times, cue times, duration, tolerance) per track. ONE-TO-ONE matching
    (decode.cue_counts): a reference is hit by at most one cue and a cue hits at most one reference,
    for the observed cues and for every circular shift of them (the control)."""
    n_ref = sum(len(r) for r, _, _, _ in pairs)
    n_ev = sum(len(e) for _, e, _, _ in pairs)
    hit = red = 0
    delays: list[float] = []
    for r, e, _, tol in pairs:
        c = cue_counts(r, e, tol)
        hit, red = hit + c["hit"], red + c["redundant"]
        delays += c["delays"]
    base = np.zeros(DRAWS)
    for k in range(DRAWS):
        for r, e, dur, tol in pairs:
            if e.size:
                base[k] += cue_counts(r, np.sort((e + rng.uniform(0, dur)) % dur), tol)["hit"]
    chance = float(base.mean())
    return {"n_ref": n_ref, "n_events": n_ev, "hit_rate": hit / max(n_ref, 1), "hit_chance": chance / max(n_ref, 1),
            "hit_p": float((base >= hit).mean()), "precision": hit / max(n_ev, 1), "precision_chance": chance / max(n_ev, 1),
            "precision_p": float((base >= hit).mean()), "redundant": red,
            "delay_median_s": float(np.median(delays)) if delays else None,
            "delay_p90_s": float(np.percentile(delays, 90)) if delays else None,
            "f": f1(hit, n_ref, n_ev), "f_chance": f1(chance, n_ref, n_ev)}


# ── (i) light marks ──────────────────────────────────────────────────────────


def marks_check(run: str, thr: dict, tracks: list[dict], rng: np.random.Generator) -> dict:
    """Hit rate of the user's preset-switch marks per event type, and tension before the marks."""
    rows: dict[str, list] = {t: [] for t in TYPES + ("any change",)}
    ten_before, ten_rand = [], []
    n_marks = n_rec = 0
    for t in tracks:
        mp = SAMPLES / "tracker" / "marks" / f"{t['id']}.json"
        if t["group"] != "rec" or not mp.exists():
            continue
        marks = np.array(sorted({round(m["t"], 2) for m in json.loads(mp.read_text())["marks"] if m["tag"] in MARK_TAGS_SWITCH}))
        if marks.size == 0:
            continue
        prob = load_pred(run, t["id"])
        ev, dur, bar = decode(prob, thr), prob.shape[1] / FPS, bar_length(t["id"])
        n_marks, n_rec = n_marks + marks.size, n_rec + 1
        for typ in TYPES:
            rows[typ].append((marks, ev[typ], dur, bar / 4))
        rows["any change"].append((marks, np.sort(np.concatenate([ev[e] for e in ("switch", "enter", "leave", "release")])), dur, bar / 4))
        # Mean tension in the two bars before each mark vs before random times.
        ten = prob[ch("tension")]
        win = lambda x: float(ten[max(0, int((x - 2 * bar) * FPS)) : max(1, int(x * FPS))].mean())  # noqa: E731
        ten_before += [win(m) for m in marks if m > 1.0]
        ten_rand += [win(x) for x in rng.uniform(2 * bar, dur, 400)]
    out = {"n_recordings": n_rec, "n_marks": n_marks, "tolerance": "+-1 beat, one-to-one, causal decoder", "types": {k: shift_test(v, rng) for k, v in rows.items()}}
    out["tension_before_marks"] = {"mean_before_marks": float(np.mean(ten_before)) if ten_before else None,
                                   "mean_before_random_times": float(np.mean(ten_rand)) if ten_rand else None, "n": len(ten_before)}
    return out


# ── (ii) offline analyzer ────────────────────────────────────────────────────


def analyzer_check(run: str, thr: dict, tracks: list[dict], rng: np.random.Generator) -> dict:
    """F within +-1 bar against the analyzer's events (mapped types), and tension before its drops."""
    rows: dict[str, list] = {}
    before, overall, n_tracks = [], [], 0
    for t in tracks:
        path = next((p for f in ("labels", "labels_fma") if (p := SAMPLES / "analyze" / f / f"{t['id']}.json").exists()), None)
        if path is None:
            continue
        n_tracks += 1
        lab = json.loads(path.read_text())
        prob = load_pred(run, t["id"])
        ev, dur, bar = decode(prob, thr), prob.shape[1] / FPS, bar_length(t["id"])
        for src, typ in ANALYZER_MAP.items():
            if typ not in ev:
                continue
            ref = np.array(sorted({round(e["t"], 1) for e in lab["events"] if e["type"] == src and e.get("conf", 1) >= 0.5}))
            rows.setdefault(typ, []).append((ref, ev[typ], dur, bar / 4))
        ten = prob[ch("tension")]
        for e in lab["events"]:
            if e["type"] == "drop" and e["t"] > 4 * bar:
                before.append(float(ten[int((e["t"] - 4 * bar) * FPS) : int(e["t"] * FPS)].max()))
                overall.append(float(np.median(ten)))
    return {"n_tracks": n_tracks, "tolerance": "+-1 beat, one-to-one, causal decoder", "types": {k: shift_test(v, rng) for k, v in rows.items()},
            "tension_before_drops": {"n_drops": len(before), "max_in_4_bars_before": [round(x, 2) for x in before],
                                     "track_median": [round(x, 2) for x in overall]}}


# ── (iii) plausibility ───────────────────────────────────────────────────────


def track_stats(prob: np.ndarray, thr: dict) -> dict:
    """Per-track plausibility numbers of one prediction."""
    ev = decode(prob, thr)
    dur = prob.shape[1] / FPS
    down = event_frames(prob[ch("downbeat")], 0.5) / FPS
    beat = event_frames(prob[ch("beat")], 0.5) / FPS
    st = np.bincount(prob[ch("state.groove") : ch("state.groove") + 5].argmax(0), minlength=5) / prob.shape[1]
    out = {"minutes": dur / 60, "tension_mean": float(prob[ch("tension")].mean()), "tension_high": float((prob[ch("tension")] > 0.4).mean()),
           "state": st.tolist(), "bars_found": int(down.size), "fade_share": float((prob[ch("fade")] >= thr.get("fade", 0.5)).mean())}
    for typ in TYPES:
        e = ev[typ]
        out[typ] = {"n": int(e.size), "on_bar": near(e, down, 0.14)[0] if e.size else 0, "on_beat": near(e, beat, 0.14)[0] if e.size else 0,
                    "quarters": np.bincount(np.minimum((e / dur * 4).astype(int), 3), minlength=4).tolist()}
    return out


def pool_stats(rows: list[dict]) -> dict:
    """Pools track_stats rows."""
    minutes = sum(r["minutes"] for r in rows)
    out = {"n_tracks": len(rows), "minutes": round(minutes, 1), "tension_mean": float(np.mean([r["tension_mean"] for r in rows])),
           "tension_high_share": float(np.mean([r["tension_high"] for r in rows])),
           "tracks_with_tension_peak": float(np.mean([r["tension_high"] > 0.01 for r in rows])),
           "state_share": dict(zip(STATES, np.mean([r["state"] for r in rows], axis=0).round(3).tolist())),
           "fade_share": float(np.mean([r["fade_share"] for r in rows])), "events": {}}
    for typ in TYPES:
        n = sum(r[typ]["n"] for r in rows)
        q = np.sum([r[typ]["quarters"] for r in rows], axis=0)
        per_min = [r[typ]["n"] / r["minutes"] for r in rows]
        out["events"][typ] = {"per_min": n / minutes, "per_min_p10_p90": [float(np.percentile(per_min, 10)), float(np.percentile(per_min, 90))],
                              "on_bar_share": sum(r[typ]["on_bar"] for r in rows) / max(n, 1),
                              "on_beat_share": sum(r[typ]["on_beat"] for r in rows) / max(n, 1),
                              "tracks_without": float(np.mean([r[typ]["n"] == 0 for r in rows])),
                              "quarter_share": (q / max(q.sum(), 1)).round(2).tolist()}
    return out


def gen_truth_rates(names: list[str]) -> dict:
    """Events per minute of the generated truth (targets) for the same tracks."""
    n = {e: 0 for e in EVENTS}
    minutes = 0.0
    for name in names:
        row = json.loads((TARGETS / f"{name}.json").read_text())
        minutes += row["frames"] / FPS / 60
        for e in EVENTS:
            n[e] += row["events"][e]
    return {e: n[e] / minutes for e in EVENTS}


def plausibility(run: str, thr: dict, tracks: list[dict]) -> dict:
    """FMA tracks (all and per genre) next to the generated test set."""
    fma = [t for t in tracks if t["group"] == "fma"]
    stats = {t["id"]: track_stats(load_pred(run, t["id"]), thr) for t in fma}
    gen_names = json.loads((GEN_MEL_CACHE / "splits.json").read_text())["test"]
    gen_stats = [track_stats(load_pred(run, n), thr) for n in gen_names if pred_path(run, n).exists()]
    rec = [track_stats(load_pred(run, t["id"]), thr) for t in tracks if t["group"] == "rec"]
    return {"fma": pool_stats(list(stats.values())),
            "fma_per_genre": {g: pool_stats([stats[t["id"]] for t in fma if t["genre"] == g]) for g in GENRES},
            "recordings": pool_stats(rec), "gen_test_model": pool_stats(gen_stats) if gen_stats else None,
            "gen_test_truth_per_min": gen_truth_rates(gen_names)}


# ── Report ───────────────────────────────────────────────────────────────────


def to_markdown(res: dict) -> str:
    """Short human-readable report."""
    L = [f"# Real-music checks — run {res['run']}", "", "Indirect evidence only; none of this proves correctness on real music.", ""]
    m = res["marks"]
    L += [f"## (i) Light marks ({m['n_marks']} preset-switch marks on {m['n_recordings']} recordings, ±1 beat, one-to-one, causal decoder)", "",
          "| event type | events | marks hit | chance | p | events on a mark | chance | p |", "|---|---|---|---|---|---|---|---|"]
    for k, r in m["types"].items():
        L.append(f"| {k} | {r['n_events']} | {r['hit_rate']:.2f} | {r['hit_chance']:.2f} | {r['hit_p']:.3f} | {r['precision']:.2f} | "
                 f"{r['precision_chance']:.2f} | {r['precision_p']:.3f} |")
    tb = m["tension_before_marks"]
    L += ["", f"Mean tension in the 2 bars before a mark: {tb['mean_before_marks']:.3f}; before random times: {tb['mean_before_random_times']:.3f}.", ""]
    a = res["analyzer"]
    L += [f"## (ii) Offline analyzer ({a['n_tracks']} tracks, ±1 beat, one-to-one, causal decoder)", "", "| type | analyzer events | model events | F | chance F | recall | chance | p |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in a["types"].items():
        L.append(f"| {k} | {r['n_ref']} | {r['n_events']} | {r['f']:.2f} | {r['f_chance']:.2f} | {r['hit_rate']:.2f} | {r['hit_chance']:.2f} | {r['hit_p']:.3f} |")
    td = a["tension_before_drops"]
    L += ["", f"Tension before the analyzer's {td['n_drops']} drops (max in the 4 bars before / track median): "
          + ", ".join(f"{x:.2f}/{y:.2f}" for x, y in zip(td["max_in_4_bars_before"], td["track_median"])), ""]
    p = res["plausibility"]
    L += ["## (iii) Plausibility", "", "Events per minute (share on a bar line of the model's own grid):", "",
          "| type | FMA (102 real) | your recordings | generated test, model | generated test, truth |", "|---|---|---|---|---|"]
    for typ in TYPES:
        g = p["gen_test_model"]["events"][typ] if p["gen_test_model"] else None
        f, r = p["fma"]["events"][typ], p["recordings"]["events"][typ]
        truth = p["gen_test_truth_per_min"].get(typ)
        L.append(f"| {typ} | {f['per_min']:.1f} ({100 * f['on_bar_share']:.0f} %) | {r['per_min']:.1f} ({100 * r['on_bar_share']:.0f} %) | "
                 + (f"{g['per_min']:.1f} ({100 * g['on_bar_share']:.0f} %)" if g else "–") + f" | {truth:.1f} |" if truth is not None else
                 f"| {typ} | {f['per_min']:.1f} ({100 * f['on_bar_share']:.0f} %) | {r['per_min']:.1f} ({100 * r['on_bar_share']:.0f} %) | "
                 + (f"{g['per_min']:.1f} ({100 * g['on_bar_share']:.0f} %)" if g else "–") + " | – |")
    L += ["", "Per genre (FMA): events per minute, time with tension > 0.4, state shares", "",
          "| genre | switch | deviation | enter | leave | release | tension > 0.4 | tracks with a tension peak | groove / breakdown / buildup / drop |", "|---|---|---|---|---|---|---|---|---|"]
    for g, s in {**p["fma_per_genre"], "generated test (model)": p["gen_test_model"]}.items():
        if s:
            st = s["state_share"]
            L.append(f"| {g} | " + " | ".join(f"{s['events'][e]['per_min']:.1f}" for e in EVENTS)
                     + f" | {100 * s['tension_high_share']:.1f} % | {100 * s['tracks_with_tension_peak']:.0f} % | "
                     f"{st['groove']:.2f} / {st['breakdown']:.2f} / {st['buildup']:.2f} / {st['drop']:.2f} |")
    f = p["fma"]["events"]
    L += ["", "Spread over the track (share of events per quarter of the track, FMA): "
          + "; ".join(f"{t} {f[t]['quarter_share']}" for t in TYPES),
          "Tracks without any event of the type (FMA): " + ", ".join(f"{t} {100 * f[t]['tracks_without']:.0f} %" for t in TYPES), ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--real-thresholds", action="store_true", help="use thresholds_real.json (calibrate_real.py); report suffix _real")
    args = ap.parse_args(argv)
    tp = RUNS / args.run / ("thresholds_real.json" if args.real_thresholds else "thresholds.json")
    thr = {"boundary": 0.4, **(json.loads(tp.read_text()) if tp.exists() else {})}
    tracks = [t for t in json.loads((REAL / "tracks.json").read_text()) if (REAL / "pred" / args.run / f"{t['id']}.npz").exists()]
    rng = np.random.default_rng(0)
    res = {"run": args.run, "thresholds": thr, "marks": marks_check(args.run, thr, tracks, rng),
           "analyzer": analyzer_check(args.run, thr, tracks, rng), "plausibility": plausibility(args.run, thr, tracks)}
    out = DATA / "report"
    out.mkdir(parents=True, exist_ok=True)
    tag = args.run + ("_real" if args.real_thresholds else "")
    (out / f"real_{tag}.json").write_text(json.dumps(res, indent=1))
    md = to_markdown(res)
    (out / f"real_{tag}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
