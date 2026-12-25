"""Delft yardstick (SSME, TU Delft "Socially Significant Music Events"): the first real, human-labelled
reference for Tension. 402 real EDM tracks with expert marks for drops (points), builds and breaks
(spans), whole-second resolution. Internal measurement only: nothing is trained on these tracks, no
audio is copied (only mel features and predictions are cached under gen/pattern/delft/).

Split ONCE by track (delft/split.json, seeded, stratified by the sync verdict of the reference agent)
into a DEVELOPMENT half and a LOCKED TEST half. Nothing may be tuned on the test half; this script
tunes nothing at all (thresholds are the run's rate-matched real-music thresholds) and reports both
halves. Headline numbers use the tracks whose marks are "in sync" with the audio.

Per model version:
    tension in builds    mean Tension inside build spans vs outside, rise inside a build (last third
                         minus first third), AUC of "inside a build" from the Tension value (per track,
                         averaged) — control: the build spans shifted circularly in time
    before drops         share of drops with Tension clearly raised (track median + 0.15) within the 4 s
                         before the mark (+2 s for the mark's own uncertainty), and since when — control: shifted drops
    release vs drops     causal release cues one-to-one within +-3 s of a drop — control: shifted cues
    joins / drops-out    enter cues vs break ENDS, leave cues vs break STARTS, one-to-one within +-3 s
This is club music only: it says nothing about pop, band or hip-hop.

Usage (repo root):
    $PY src/training/gen/pattern/delft.py --prepare [--workers 3]        # split + mel cache (resumable)
    $PY src/training/gen/pattern/delft.py --runs v3-mix-long v3-mix mix-b gen-a real-c
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gen.pattern.common import CHANNELS, DATA, FPS, HARMONIX_LEVEL_FILE, RUNS
from gen.pattern.decode import FALL, cue_counts, stream_events
from gen.pattern.feedback import TENSION_MARGIN

import features  # noqa: E402  (train/features.py)

DELFT = DATA / "delft"
SEED = 20261221
TOL_S = 3.0  # marks are whole seconds and sit 1.6 s from the audible step on average
DRAWS = 200
VERDICTS = ("in sync", "doubtful", "misaligned", "no evidence")


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


# ── Prepare: split and mel cache ─────────────────────────────────────────────


def load_tracks() -> list:
    """SSME tracks that have expert marks and audio."""
    from gen.extref.load import load_ssme
    return [t for t in load_ssme() if t.audio_path and t.events_of("drop", "build", "break")]


def make_split(tracks: list) -> dict:
    """Development / locked test halves, by track, stratified by sync verdict. Written once."""
    path = DELFT / "split.json"
    if path.exists():
        return json.loads(path.read_text())
    rng = random.Random(SEED)
    out = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED, "dev": [], "test": []}
    for v in VERDICTS:
        ids = sorted(t.id for t in tracks if (t.meta.get("sync_check") or {}).get("verdict", "no evidence") == v)
        rng.shuffle(ids)
        out["dev"] += ids[: len(ids) // 2]
        out["test"] += ids[len(ids) // 2 :]
    DELFT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def make_mel(args: tuple[str, str, float]) -> dict:
    """One track -> delft/mel/<id>.npz (log1p mel at the Harmonix level, as real_tracks.py; AGC runs cancel the gain)."""
    tid, audio, target_db = args
    out = DELFT / "mel" / f"{tid}.npz"
    try:
        if out.exists():
            return {"id": tid, "skipped": True}
        x, sr = features.load_mono(audio)
        power = features.audio_to_logmel(x, sr, log=False)
        lv = features.frame_levels(power)
        active = lv[lv > features.AGC_SILENT_DB]
        gain = float(np.clip(target_db - active.mean(), -40, 40)) if active.size else 0.0
        tmp = out.with_suffix(".tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, mel=np.log1p(power * 10 ** (gain / 10)).astype(np.float16), gain_db=np.float64(gain))
        os.replace(tmp, out)
        return {"id": tid}
    except Exception as exc:  # unreadable file: report, keep going
        return {"id": tid, "error": f"{type(exc).__name__}: {exc}"}


def prepare(workers: int) -> None:
    """Split + mel cache."""
    tracks = load_tracks()
    split = make_split(tracks)
    (DELFT / "mel").mkdir(parents=True, exist_ok=True)
    target = float(json.loads(HARMONIX_LEVEL_FILE.read_text())["track_level_db_harmonix"]["p50"])
    with ProcessPoolExecutor(max_workers=max(1, min(workers, 4))) as pool:
        rows = list(pool.map(make_mel, [(t.id, str(t.audio_path), target) for t in tracks], chunksize=4))
    bad = [r for r in rows if "error" in r]
    print(f"[delft] {len(tracks)} tracks with expert marks, split dev {len(split['dev'])} / test {len(split['test'])}, "
          f"{len(bad)} failed: {bad[:3]}")


# ── Predictions ──────────────────────────────────────────────────────────────


def predict(run: str, tracks: list) -> Path:
    """Cached predictions of a run on all tracks."""
    import torch  # noqa: F401
    from gen.pattern.infer import run_model
    from gen.pattern.pattern_model import load_checkpoint
    from gen.probe.train_probe import pick_device
    out = DELFT / "pred" / run
    items = [(t.id, DELFT / "mel" / f"{t.id}.npz") for t in tracks if (DELFT / "mel" / f"{t.id}.npz").exists()]
    if any(not (out / f"{tid}.npz").exists() for tid, _ in items):
        device = pick_device("auto")
        model, cfg = load_checkpoint(str(RUNS / run / "final.pt"), device)
        run_model(model, items, out, device, bool(cfg.get("agc")))
    return out


# ── Measures ─────────────────────────────────────────────────────────────────


def auc(score: np.ndarray, y: np.ndarray) -> float | None:
    """ROC AUC (average ranks)."""
    from scipy.stats import rankdata
    if y.all() or not y.any():
        return None
    r = rankdata(score)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def shifted(t: float, end: float | None, dur: float, off: float) -> tuple[float, float | None]:
    """A mark moved circularly by `off` seconds (spans keep their length; a span crossing the end is cut)."""
    a = (t + off) % dur
    return a, (None if end is None else min(dur, a + (end - t)))


def track_measures(prob: np.ndarray, events: list, thr: dict, rng: np.random.Generator) -> dict:
    """All measures of one track, with their shifted-time controls."""
    ten = prob[ch("tension")]
    n = ten.size
    dur = n / FPS
    base = float(np.median(ten)) + TENSION_MARGIN
    builds = [(e.time, e.end) for e in events if e.type == "build" and e.end and e.end > e.time]
    drops = np.array([e.time for e in events if e.type == "drop"])
    b_start = np.array([e.time for e in events if e.type == "break"])
    b_end = np.array([e.end for e in events if e.type == "break" and e.end])
    out: dict = {"minutes": dur / 60}

    def build_stats(spans: list) -> dict:
        mask = np.zeros(n, bool)
        rise = []
        for a, b in spans:
            fa, fb = int(a * FPS), int(min(n, b * FPS))
            if fb - fa >= 6:
                mask[fa:fb] = True
                third = (fb - fa) // 3
                rise.append(float(ten[fb - third : fb].mean() - ten[fa : fa + third].mean()))
        if not mask.any() or mask.all():
            return {}
        return {"inside": float(ten[mask].mean()), "outside": float(ten[~mask].mean()), "auc": auc(ten, mask),
                "rise": float(np.mean(rise)) if rise else None, "n": len(spans)}

    def drop_stats(times: np.ndarray) -> dict:
        raised, lead = [], []
        for t in times:
            f = int(min(n - 1, (t + 2.0) * FPS))
            a = int(max(0, (t - 4.0) * FPS))
            win = ten[a : f + 1]
            ok = bool(win.size and win.max() > base)
            raised.append(ok)
            if ok:
                last = a + int(np.nonzero(win > base)[0][-1])
                k = last
                while k > 0 and ten[k - 1] > base:
                    k -= 1
                lead.append(t - k / FPS)
        return {"n": len(raised), "raised": int(sum(raised)), "leads": lead}

    out["build"] = build_stats(builds)
    out["drop"] = drop_stats(drops)
    offs = rng.uniform(20.0, max(21.0, dur - 20.0), DRAWS // 10)
    ctrl_b = [build_stats([shifted(a, b, dur, o) for a, b in builds]) for o in offs] if builds else []
    out["build_ctrl"] = {k: float(np.mean([c[k] for c in ctrl_b if c.get(k) is not None])) for k in ("inside", "auc", "rise")
                         if any(c.get(k) is not None for c in ctrl_b)}
    out["drop_ctrl_raised"] = float(np.mean([drop_stats((drops + o) % dur)["raised"] for o in offs])) if drops.size else 0.0
    # Cues against marks, one-to-one, with circularly shifted cues as control.
    for name, head, ref in (("release_vs_drop", "release", drops), ("enter_vs_break_end", "enter", b_end), ("leave_vs_break_start", "leave", b_start),
                            ("enter_vs_drop", "enter", drops)):
        cues = stream_events(prob[ch(head)], thr.get(head, 0.5), fall=FALL)[0] / FPS
        c = cue_counts(ref, cues, TOL_S)
        ctrl = float(np.mean([cue_counts(ref, np.sort((cues + o) % dur), TOL_S)["hit"] for o in offs])) if cues.size and ref.size else 0.0
        out[name] = {"hit": c["hit"], "n_ref": c["n_ref"], "n_cues": c["n_est"], "ctrl_hit": ctrl, "delays": c["delays"]}
    return out


def pool(rows: list[dict]) -> dict:
    """Pooled numbers of a group of tracks."""
    if not rows:
        return {"tracks": 0}
    b = [r["build"] for r in rows if r["build"]]
    bc = [r["build_ctrl"] for r in rows if r["build_ctrl"]]
    mean = lambda xs: (round(float(np.nanmean(xs)), 3) if np.isfinite(xs).any() else None) if len(xs) else None  # noqa: E731
    leads = [x for r in rows for x in r["drop"]["leads"]]
    n_drop = sum(r["drop"]["n"] for r in rows)
    eps = [e for r in rows for e in r.get("episodes", [])]
    outside = [e for e in eps if not e["in_build"]]
    out_ep = {"n": len(eps), "share_in_build": round(float(np.mean([e["in_build"] for e in eps])), 3) if eps else None,
              "outside_n": len(outside), "outside_ending_at_a_mark": round(float(np.mean([e["ends_at_mark"] for e in outside])), 3) if outside else None,
              "outside_peak_median": round(float(np.median([e["peak"] for e in outside])), 2) if outside else None,
              "inside_peak_median": round(float(np.median([e["peak"] for e in eps if e["in_build"]])), 2) if len(eps) > len(outside) else None}
    out = {"tracks": len(rows), "minutes": round(sum(r["minutes"] for r in rows), 1), "tension_episodes": out_ep,
           "builds": {"n": sum(x["n"] for x in b), "tension_inside": mean([x["inside"] for x in b]), "tension_outside": mean([x["outside"] for x in b]),
                      "auc": mean([x["auc"] for x in b if x["auc"] is not None]), "auc_shifted": mean([x["auc"] for x in bc if "auc" in x]),
                      "rise_inside": mean([x["rise"] for x in b if x["rise"] is not None]), "rise_shifted": mean([x["rise"] for x in bc if "rise" in x])},
           "drops": {"n": n_drop, "tension_raised_before": round(sum(r["drop"]["raised"] for r in rows) / max(n_drop, 1), 3),
                     "shifted": round(sum(r["drop_ctrl_raised"] for r in rows) / max(n_drop, 1), 3),
                     "lead_s_median": round(float(np.median(leads)), 1) if leads else None,
                     "lead_s_p25_p75": [round(float(np.percentile(leads, q)), 1) for q in (25, 75)] if leads else None}}
    minutes = sum(r["minutes"] for r in rows)
    for name in ("release_vs_drop", "enter_vs_break_end", "leave_vs_break_start", "enter_vs_drop"):
        hit, n_ref, n_cues = (sum(r[name][k] for r in rows) for k in ("hit", "n_ref", "n_cues"))
        ctrl = sum(r[name]["ctrl_hit"] for r in rows)
        d = [x for r in rows for x in r[name]["delays"]]
        out[name] = {"n_ref": n_ref, "recall": round(hit / max(n_ref, 1), 3), "recall_shifted": round(ctrl / max(n_ref, 1), 3),
                     "precision": round(hit / max(n_cues, 1), 3), "precision_shifted": round(ctrl / max(n_cues, 1), 3),
                     "cues_per_min": round(n_cues / minutes, 2), "delay_median_s": round(float(np.median(d)), 2) if d else None,
                     "delay_p90_s": round(float(np.percentile(d, 90)), 2) if d else None}
    return out


def episodes(prob: np.ndarray, events: list, min_s: float = 2.0) -> list[dict]:
    """Tension episodes (above track median + margin for >= min_s): inside an expert build span or not,
    and whether an episode outside builds ENDS at an expert mark (drop, break start / end, build start)
    within TOL_S — an aimed rise — or nowhere (a plateau / ride that leads to nothing)."""
    ten = prob[ch("tension")]
    on = ten > float(np.median(ten)) + TENSION_MARGIN
    edges = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    builds = [(e.time, e.end) for e in events if e.type == "build" and e.end]
    marks = np.array([e.time for e in events if e.type in ("drop", "break", "build")] + [e.end for e in events if e.type == "break" and e.end])
    out = []
    for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
        t0, t1 = a / FPS, b / FPS
        if t1 - t0 < min_s:
            continue
        overlap = sum(max(0.0, min(t1, be) - max(t0, bs)) for bs, be in builds)
        out.append({"len": t1 - t0, "in_build": overlap >= 0.5 * (t1 - t0),
                    "ends_at_mark": bool(marks.size and np.abs(marks - t1).min() <= TOL_S), "peak": float(ten[a:b].max())})
    return out


def to_markdown(res: dict) -> str:
    """Report."""
    L = ["# Delft yardstick (SSME): Tension and cues against expert marks on real club music", "",
         f"{res['n_tracks']} tracks with expert marks; split once by track: development {res['n_dev']}, locked test {res['n_test']}. "
         "Headline = tracks whose marks are in sync with the audio. Marks ±3 s (whole-second marks). Controls: marks / cues shifted in time. "
         "Nothing was tuned on either half; club music only.", ""]
    for part in ("dev, in sync", "test, in sync"):
        L += [f"## {part}", "",
              "| run | tracks | Tension inside / outside builds | AUC inside-a-build (shifted) | rise inside a build (shifted) | drops with Tension raised before (shifted) "
              "| lead before the drop, median [25–75 %] | release cue at a drop: recall (shifted) / precision (shifted) / cues per min |",
              "|---|---|---|---|---|---|---|---|"]
        for run, r in res["runs"].items():
            x = r[part]
            if not x.get("tracks"):
                continue
            b, d, rel = x["builds"], x["drops"], x["release_vs_drop"]
            L.append(f"| {run} | {x['tracks']} | {b['tension_inside']} / {b['tension_outside']} | {b['auc']} ({b['auc_shifted']}) | {b['rise_inside']} ({b['rise_shifted']}) | "
                     f"{d['tension_raised_before']:.2f} ({d['shifted']:.2f}) of {d['n']} | {d['lead_s_median']} s {d['lead_s_p25_p75']} | "
                     f"{rel['recall']:.2f} ({rel['recall_shifted']:.2f}) / {rel['precision']:.2f} ({rel['precision_shifted']:.2f}) / {rel['cues_per_min']} |")
        L += ["", "| run | joins at break ends: recall (shifted) / precision (shifted) | joins at drops: recall (shifted) / precision (shifted) | drops-out at break starts: recall (shifted) / precision (shifted) |",
              "|---|---|---|---|"]
        for run, r in res["runs"].items():
            x = r[part]
            if x.get("tracks"):
                cell = lambda e: f"{e['recall']:.2f} ({e['recall_shifted']:.2f}) / {e['precision']:.2f} ({e['precision_shifted']:.2f})"  # noqa: E731
                L.append(f"| {run} | {cell(x['enter_vs_break_end'])} | {cell(x['enter_vs_drop'])} | {cell(x['leave_vs_break_start'])} |")
        L.append("")
    L += ["## Tension episodes (above median + 0.15 for at least 2 s), development half, in sync", "",
          "| run | episodes | share inside an expert build | outside builds: n / ending at an expert mark (±3 s) / median peak | inside builds: median peak |", "|---|---|---|---|---|"]
    for run, r in res["runs"].items():
        e = r["dev, in sync"].get("tension_episodes", {})
        if e:
            L.append(f"| {run} | {e['n']} | {e['share_in_build']} | {e['outside_n']} / {e['outside_ending_at_a_mark']} / {e['outside_peak_median']} | {e['inside_peak_median']} |")
    L += ["", "## Other sync classes (both halves together): AUC inside-a-build / drops with Tension raised / release recall", ""]
    for run, r in res["runs"].items():
        L.append(f"- {run}: " + " · ".join(f"{v}: {r[v]['builds']['auc']} / {r[v]['drops']['tension_raised_before']} / {r[v]['release_vs_drop']['recall']} ({r[v]['tracks']} tracks)"
                                           for v in VERDICTS[1:] if r.get(v, {}).get("tracks")))
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--runs", nargs="*", default=[])
    args = ap.parse_args(argv)
    if args.prepare:
        prepare(args.workers)
    if not args.runs:
        return 0
    tracks = [t for t in load_tracks() if (DELFT / "mel" / f"{t.id}.npz").exists()]
    split = make_split(tracks)
    side = {**{i: "dev" for i in split["dev"]}, **{i: "test" for i in split["test"]}}
    res: dict = {"n_tracks": len(tracks), "n_dev": len(split["dev"]), "n_test": len(split["test"]), "tolerance_s": TOL_S, "runs": {}}
    for run in args.runs:
        folder = predict(run, tracks)
        tp = next(p for p in (RUNS / run / "thresholds_real.json", RUNS / run / "thresholds.json") if p.exists())
        thr = json.loads(tp.read_text())
        rng = np.random.default_rng(0)
        groups: dict[str, list] = {}
        for t in tracks:
            with np.load(folder / f"{t.id}.npz") as z:
                prob = z["prob"].astype(np.float32) / 255.0
            m = track_measures(prob, t.events, thr, rng)
            m["episodes"] = episodes(prob, t.events)
            verdict = (t.meta.get("sync_check") or {}).get("verdict", "no evidence")
            groups.setdefault(f"{side[t.id]}, {verdict}", []).append(m)
            if verdict != "in sync":
                groups.setdefault(verdict, []).append(m)
        res["runs"][run] = {k: pool(v) for k, v in groups.items()}
        print(f"[delft] {run} done", flush=True)
    out = DATA / "report"
    (out / "delft.json").write_text(json.dumps(res, indent=1))
    md = to_markdown(res)
    (out / "delft.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
