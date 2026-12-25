"""J2: distinct, causally deliverable cues — old numbers next to the causal one-to-one decoder.

Three ways to read the same stored predictions:
    old        strongest-first peak picking (offline: a later, stronger peak can replace an earlier one),
               many-to-one matching within +-1 bar (several detections may "hit" the same mark, one
               detection may hit several marks) — how round 1 / 2 reported the real-music checks
    strongest  the same picker, but ONE detection per reference (decode.cue_counts)
    stream     causal replay (decode.stream_events): first qualifying peak, confirmed one frame later,
               1 s same-type cooldown (2 s for section changes), timestamped at its emission; one-to-one
    votes      review_rules: "any frame above the threshold within +-0.75 s" (no notion of distinct cues)
Headline tolerance +-1 beat (beat length of the track from the reference grid, the same for every
decoder), +-0.5 s next to it. Controls: the same detections shifted circularly in time (500 draws).
Parts: the user's preset-switch marks, the offline analyzer's events, the generated test split
(in-domain F with the allowed-delay windows, thresholds as tuned earlier on the val split — nothing
is re-tuned here), and prefix invariance on the real pool.

Writes report/causal.json and report/causal.md.

Usage (repo root):
    $PY src/training/gen/pattern/causal_checks.py --runs v3-mix-long v3-mix v3-gen mix-b gen-a
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np

from gen.pattern.build_view import ANALYZER_MAP, MARK_TAGS_SWITCH
from gen.pattern.common import CHANNELS, DATA, EVENTS, FPS, GEN_MEL_CACHE, REAL, RUNS, SAMPLES, TARGETS
from gen.pattern.decode import cue_counts, decode_type, f1, match_event
from gen.pattern.feedback import EVENT_TOL_S
from gen.pattern.infer import load_pred, pred_path
from gen.pattern.real_checks import bar_length, near
from gen.pattern.review_rules import LIGHT_TYPES

DRAWS = 500
FOUR = ("switch", "enter", "leave", "release")
GROUPS = {**{e: (e,) for e in EVENTS + ("boundary",)}, "four heads": FOUR, "four heads + boundary": LIGHT_TYPES}
DECODERS = ("strongest", "stream")


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


def thresholds(run: str, real: bool) -> dict:
    """Thresholds of a run: rate-matched for real music, generated-tuned for the generated test."""
    path = RUNS / run / ("thresholds_real.json" if real else "thresholds.json")
    return {"boundary": 0.4, **json.loads(path.read_text())}


def detections(prob: np.ndarray, thr: dict, types: tuple[str, ...], decoder: str) -> np.ndarray:
    """Pooled detection times (s) of several heads."""
    out = [decode_type(prob[ch(e)], thr.get(e, 0.5), decoder, 2.0 if e == "boundary" else 1.0) / FPS for e in types]
    return np.sort(np.concatenate(out)) if out else np.zeros(0)


def pooled(rows: list[tuple[np.ndarray, np.ndarray, float, float]], rng: np.random.Generator) -> dict:
    """rows: (references, detections, duration, tolerance) per track -> one-to-one counts, timing, shifted control."""
    hit = red = n_ref = n_est = 0
    delays: list[float] = []
    minutes = sum(d for _, _, d, _ in rows) / 60
    for ref, est, _, tol in rows:
        c = cue_counts(ref, est, tol)
        hit, red, n_ref, n_est = hit + c["hit"], red + c["redundant"], n_ref + c["n_ref"], n_est + c["n_est"]
        delays += c["delays"]
    base = np.zeros(DRAWS)
    for k in range(DRAWS):
        for ref, est, dur, tol in rows:
            if est.size:
                base[k] += cue_counts(ref, np.sort((est + rng.uniform(0, dur)) % dur), tol)["hit"]
    return {"n_ref": n_ref, "n_est": n_est, "cues_per_min": round(n_est / minutes, 2), "unique_hit": hit,
            "hit_rate": round(hit / max(n_ref, 1), 3), "hit_chance": round(float(base.mean()) / max(n_ref, 1), 3),
            "p": round(float((base >= hit).mean()), 3), "precision": round(hit / max(n_est, 1), 3),
            "precision_chance": round(float(base.mean()) / max(n_est, 1), 3), "redundant": red,
            "delay_median_s": round(float(np.median(delays)), 3) if delays else None,
            "delay_p90_s": round(float(np.percentile(delays, 90)), 3) if delays else None}


def old_many_to_one(rows: list[tuple[np.ndarray, np.ndarray, float, float]]) -> dict:
    """The earlier reporting: marks with any detection within +-1 bar, detections with any mark within +-1 bar."""
    hit = on = n_ref = n_est = 0
    for ref, est, _, bar in rows:
        h, o = near(ref, est, bar)
        hit, on, n_ref, n_est = hit + h, on + o, n_ref + len(ref), n_est + len(est)
    return {"hit_rate": round(hit / max(n_ref, 1), 3), "precision": round(on / max(n_est, 1), 3), "n_est": n_est}


def real_part(run: str, tracks: list[dict], rng: np.random.Generator) -> dict:
    """Marks and analyzer events under every decoder and tolerance."""
    thr = thresholds(run, True)
    out: dict = {"marks": {}, "analyzer": {}}
    marks, analyzer = {}, {}
    for t in tracks:
        mp = SAMPLES / "tracker" / "marks" / f"{t['id']}.json"
        if t["group"] == "rec" and mp.exists():
            m = np.array(sorted({round(k["t"], 2) for k in json.loads(mp.read_text())["marks"] if k["tag"] in MARK_TAGS_SWITCH}))
            if m.size:
                marks[t["id"]] = m
        lp = next((p for f in ("labels", "labels_fma") if (p := SAMPLES / "analyze" / f / f"{t['id']}.json").exists()), None)
        if lp is not None:
            lab = json.loads(lp.read_text())
            analyzer[t["id"]] = {typ: np.array(sorted({round(e["t"], 1) for e in lab["events"] if e["type"] == src and e.get("conf", 1) >= 0.5}))
                                 for src, typ in ANALYZER_MAP.items() if typ in EVENTS + ("boundary",)}
    probs = {tid: load_pred(run, tid) for tid in set(marks) | set(analyzer)}
    for name, types in GROUPS.items():
        entry: dict = {}
        for dec in DECODERS:
            for tol_name in ("beat", "0.5s"):
                rows = []
                for tid, m in marks.items():
                    p = probs[tid]
                    tol = bar_length(tid) / 4 if tol_name == "beat" else 0.5
                    rows.append((m, detections(p, thr, types, dec), p.shape[1] / FPS, tol))
                entry[f"{dec} ±{tol_name}"] = pooled(rows, rng)
        rows = [(m, detections(probs[tid], thr, types, "strongest"), probs[tid].shape[1] / FPS, bar_length(tid)) for tid, m in marks.items()]
        entry["old (many-to-one, ±1 bar)"] = old_many_to_one(rows)
        # Window votes: a mark counts when any head of the group is above its threshold within +-0.75 s.
        votes = [any(probs[tid][ch(e)][int(max(0, (x - EVENT_TOL_S) * FPS)) : int((x + EVENT_TOL_S) * FPS) + 1].max() >= thr.get(e, 0.5)
                     for e in types) for tid, m in marks.items() for x in m]
        entry["votes ±0.75s"] = {"hit_rate": round(float(np.mean(votes)), 3), "n_ref": len(votes)}
        out["marks"][name] = entry
    for typ in EVENTS + ("boundary",):
        entry = {}
        for dec in DECODERS:
            rows = [(a[typ], detections(probs[tid], thr, (typ,), dec), probs[tid].shape[1] / FPS, bar_length(tid) / 4)
                    for tid, a in analyzer.items() if typ in a]
            entry[f"{dec} ±beat"] = pooled(rows, rng)
        rows = [(a[typ], detections(probs[tid], thr, (typ,), "strongest"), probs[tid].shape[1] / FPS, bar_length(tid))
                for tid, a in analyzer.items() if typ in a]
        entry["old (many-to-one, ±1 bar)"] = old_many_to_one(rows)
        out["analyzer"][typ] = entry
    out["n_marks"] = int(sum(len(m) for m in marks.values()))
    out["n_analyzer_tracks"] = len(analyzer)
    return out


def gen_part(run: str) -> dict:
    """Generated test split: F per event type with the allowed-delay windows, strongest picker vs causal stream."""
    thr = thresholds(run, False)
    names = [n for n in json.loads((GEN_MEL_CACHE / "splits.json").read_text())["test"] if pred_path(run, n).exists()]
    out: dict = {"n_tracks": len(names)}
    for i, e in enumerate(EVENTS):
        row = {}
        for dec in DECODERS:
            tp = nr = ne = 0
            delays: list[int] = []
            for n in names:
                with np.load(TARGETS / f"{n}.npz") as z:
                    ref = np.nonzero(z["imp"][i])[0]
                est = decode_type(load_pred(run, n)[ch(e)], thr[e], dec)
                pairs = match_event(e, ref, est)
                tp, nr, ne = tp + len(pairs), nr + ref.size, ne + est.size
                delays += [int(est[b] - ref[a]) for a, b in pairs]
            row[dec] = {"f": round(f1(tp, nr, ne), 3), "precision": round(tp / max(ne, 1), 3), "recall": round(tp / max(nr, 1), 3),
                        "delay_median_s": round(float(np.median(delays)) / FPS, 3) if delays else None,
                        "delay_p90_s": round(float(np.percentile(delays, 90)) / FPS, 3) if delays else None}
        out[e] = row
    return out


def prefix_part(run: str, tracks: list[dict]) -> dict:
    """Prefix invariance on real predictions: cues of the first N seconds with and without the rest of the track."""
    thr = thresholds(run, True)
    res = {d: {"cues": 0, "changed": 0} for d in DECODERS}
    for t in tracks[:40]:
        p = load_pred(run, t["id"])
        for e in FOUR:
            for dec in DECODERS:
                full = decode_type(p[ch(e)], thr.get(e, 0.5), dec)
                for cut in (0.3, 0.6):
                    n = int(p.shape[1] * cut)
                    part = decode_type(p[ch(e), :n], thr.get(e, 0.5), dec)
                    want = full[full < n]
                    res[dec]["cues"] += int(want.size)
                    res[dec]["changed"] += len(set(part.tolist()) ^ set(want.tolist()))
    return {d: {**v, "share_changed": round(v["changed"] / max(v["cues"], 1), 4)} for d, v in res.items()}


def to_markdown(res: dict) -> str:
    """Tables: old next to causal one-to-one."""
    L = ["# J2 — distinct, causally deliverable cues", "",
         "old = strongest-first picker, many-to-one, ±1 bar (as reported in rounds 1–2). stream = causal replay "
         "(confirmed one frame later, cooldown, emission time), one-to-one. Controls: circular time shifts.", ""]
    for run, r in res["runs"].items():
        L += [f"## {run}", "", f"### Light marks ({r['real']['n_marks']} preset-switch marks, 7 recordings)", "",
              "| cues | old: marks hit / cues on a mark | strongest 1:1 ±beat: marks hit (chance, p) / precision / redundant | "
              "**stream 1:1 ±beat**: marks hit (chance, p) / precision / redundant / cues per min / delay median, p90 | stream 1:1 ±0.5 s: marks hit (chance) | window votes |",
              "|---|---|---|---|---|---|"]
        for name, e in r["real"]["marks"].items():
            o, s, c, h, v = e["old (many-to-one, ±1 bar)"], e["strongest ±beat"], e["stream ±beat"], e["stream ±0.5s"], e["votes ±0.75s"]
            L.append(f"| {name} | {o['hit_rate']:.2f} / {o['precision']:.2f} | {s['hit_rate']:.2f} ({s['hit_chance']:.2f}, p {s['p']}) / {s['precision']:.2f} / {s['redundant']} | "
                     f"**{c['hit_rate']:.2f}** ({c['hit_chance']:.2f}, p {c['p']}) / {c['precision']:.2f} / {c['redundant']} / {c['cues_per_min']} / "
                     f"{c['delay_median_s']}, {c['delay_p90_s']} s | {h['hit_rate']:.2f} ({h['hit_chance']:.2f}) | {v['hit_rate']:.2f} |")
        L += ["", f"### Offline analyzer ({r['real']['n_analyzer_tracks']} tracks)", "",
              "| type | old: recall / precision (±1 bar, many-to-one) | strongest 1:1 ±beat: recall (chance) / precision | stream 1:1 ±beat: recall (chance, p) / precision / delay median, p90 |",
              "|---|---|---|---|"]
        for typ, e in r["real"]["analyzer"].items():
            o, s, c = e["old (many-to-one, ±1 bar)"], e["strongest ±beat"], e["stream ±beat"]
            L.append(f"| {typ} | {o['hit_rate']:.2f} / {o['precision']:.2f} | {s['hit_rate']:.2f} ({s['hit_chance']:.2f}) / {s['precision']:.2f} | "
                     f"{c['hit_rate']:.2f} ({c['hit_chance']:.2f}, p {c['p']}) / {c['precision']:.2f} / {c['delay_median_s']}, {c['delay_p90_s']} s |")
        g = r["gen"]
        L += ["", f"### Generated test ({g['n_tracks']} tracks, set {res['set']}; allowed-delay windows, thresholds unchanged)", "",
              "| type | strongest-first: F / P / R / delay median, p90 | causal stream: F / P / R / delay median, p90 |", "|---|---|---|"]
        for e in EVENTS:
            a, b = g[e]["strongest"], g[e]["stream"]
            L.append(f"| {e} | {a['f']:.3f} / {a['precision']:.2f} / {a['recall']:.2f} / {a['delay_median_s']}, {a['delay_p90_s']} s | "
                     f"{b['f']:.3f} / {b['precision']:.2f} / {b['recall']:.2f} / {b['delay_median_s']}, {b['delay_p90_s']} s |")
        pf = r["prefix"]
        L += ["", f"Prefix invariance (40 real tracks, cuts at 30 % and 60 %): stream {pf['stream']['changed']} of {pf['stream']['cues']} cues changed; "
              f"strongest-first {pf['strongest']['changed']} of {pf['strongest']['cues']} ({100 * pf['strongest']['share_changed']:.1f} %).", ""]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args(argv)
    from gen.pattern.common import SET
    tracks = json.loads((REAL / "tracks.json").read_text())
    res: dict = {"set": SET, "runs": {}}
    for run in args.runs:
        rng = np.random.default_rng(0)
        mine = [t for t in tracks if pred_path(run, t["id"]).exists()]
        res["runs"][run] = {"real": real_part(run, mine, rng), "gen": gen_part(run), "prefix": prefix_part(run, [t for t in mine if t["group"] == "fma"])}
        print(f"[causal] {run} done", flush=True)
    out = DATA / "report"
    (out / "causal.json").write_text(json.dumps(res, indent=1))
    md = to_markdown(res)
    (out / "causal.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
