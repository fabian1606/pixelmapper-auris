"""Diagnostics on the composer's scenario demo batch and minimal pairs (TEST material, not training):
what does a model do in each situation, and how do the round-4 target definitions treat it?

Material: data/gen/c6_scenarios/<family>/<track>/ (22 tracks) and
.../pairs/<kind>/<track>_a|_b (6 pairs). Mels (fixed Harmonix level gain, as for real audio) and the
model's predictions are cached under gen/pattern/c6/. Targets are recomputed from the labels with the
current definitions (targets.build_targets with layer_levels.npz = measured salience).

Per scenario occurrence: target Tension / model Tension inside the span (mean, max above the track
median), the relevant event (target salience, model probability and predicted salience), and cues
per minute inside vs outside the span. Per pair: |a - b| of the model's outputs inside the span vs
the noise floor measured OUTSIDE the span (the renderer is not sample-identical outside, ~1 dB).

Writes report/scenarios_<run>.json / .md.

Usage (repo root):
    $PY src/training/gen/pattern/scenario_diag.py --run v3-mix-long
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from pathlib import Path

import numpy as np

from gen.pattern.common import CHANNELS, DATA, EVENTS, FPS, HARMONIX_LEVEL_FILE, REGS, RUNS, SAMPLES
from gen.pattern.decode import stream_events
from gen.pattern.targets import build_targets

import features  # noqa: E402  (train/features.py)

C6 = SAMPLES / "gen" / "c6_scenarios"
OUT = DATA / "c6"
HEADS = ("switch", "deviation", "enter", "leave", "release")


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


def track_dirs() -> list[Path]:
    """All demo track folders (single tracks and pair variants)."""
    return sorted(p.parent for p in C6.glob("**/labels.json"))


def key(d: Path) -> str:
    """Cache key of a track folder: <family-or-pair-kind>__<track>."""
    return f"{d.parent.name}__{d.name}"


def mel_of(d: Path) -> np.ndarray:
    """Cached log1p mel of a demo track (one fixed gain to the Harmonix level; AGC runs cancel it)."""
    path = OUT / "mel" / f"{key(d)}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        x, sr = features.load_mono(str(d / "mix.flac"))
        power = features.audio_to_logmel(x, sr, log=False)
        lv = features.frame_levels(power)
        target = float(json.loads(HARMONIX_LEVEL_FILE.read_text())["track_level_db_harmonix"]["p50"])
        gain = float(np.clip(target - lv[lv > features.AGC_SILENT_DB].mean(), -40, 40))
        np.savez_compressed(path, mel=np.log1p(power * 10 ** (gain / 10)).astype(np.float16))
    with np.load(path) as z:
        return z["mel"]


def predictions(run: str, dirs: list[Path]) -> dict[str, np.ndarray]:
    """Model probabilities (C, T) per track (cached)."""
    from gen.pattern.infer import run_model
    from gen.pattern.pattern_model import load_checkpoint
    from gen.probe.train_probe import pick_device
    folder = OUT / "pred" / run
    items = []
    for d in dirs:
        mel_of(d)
        items.append((key(d), OUT / "mel" / f"{key(d)}.npz"))
    if any(not (folder / f"{k}.npz").exists() for k, _ in items):
        device = pick_device("auto")
        model, cfg = load_checkpoint(str(RUNS / run / "final.pt"), device)
        run_model(model, items, folder, device, bool(cfg.get("agc")))
    out = {}
    for k, _ in items:
        with np.load(folder / f"{k}.npz") as z:
            out[k] = z["prob"].astype(np.float32) / 255.0
    return out


def targets_of(d: Path, n: int) -> dict:
    """Targets with the current definitions (measured salience when layer_levels.npz exists)."""
    labels = json.loads((d / "labels.json").read_text())
    with np.load(d / "frames_hx.npz") as z:
        frames = {k: np.asarray(z[k]) for k in ("state", "section_energy")}
    levels = None
    if (d / "layer_levels.npz").exists():
        with np.load(d / "layer_levels.npz") as z:
            levels = {k: np.asarray(z[k]) for k in ("layer_ids", "rms_db", "peak_db")}
    return {"labels": labels, "tg": build_targets(labels, n, frames, levels)}


def span_stats(prob: np.ndarray, tg: dict, thr: dict, t0: float, t1: float) -> dict:
    """What happens inside [t0, t1): Tension (target and model), the strongest event of each head (target
    salience, model probability, model predicted salience), cues per minute inside vs outside."""
    n = prob.shape[1]
    a, b = int(max(0, t0 * FPS)), int(min(n, max(t1 * FPS, t0 * FPS + 1)))
    lo, hi = max(0, a - int(1.0 * FPS)), min(n, b + int(2.0 * FPS))  # events: a little before, up to 2 s after
    ten_t = tg["reg"][REGS.index("tension")] / 255.0
    ten_m = prob[ch("tension")]
    out = {"tension_target_max": round(float(ten_t[a:b].max()), 2), "tension_model_max_above_median": round(float(ten_m[a:b].max() - np.median(ten_m)), 2),
           "tension_model_mean": round(float(ten_m[a:b].mean()), 2), "events": {}}
    for e in HEADS:
        imp = tg["imp"][EVENTS.index(e)][lo:hi]
        f = int(prob[ch(e)][lo:hi].argmax()) + lo
        out["events"][e] = {"target_salience": round(float(imp.max()) / 255, 2), "model_p": round(float(prob[ch(e)][f]), 2),
                            "model_salience": round(float(prob[ch(f"sal.{e}")][f]), 2), "threshold": thr.get(e, 0.5)}
    cues_in = sum(int(((em := stream_events(prob[ch(e)], thr.get(e, 0.5))[0]) >= a).sum() - (em >= b).sum()) for e in HEADS)
    cues_all = sum(stream_events(prob[ch(e)], thr.get(e, 0.5))[0].size for e in HEADS)
    span_min, all_min = (b - a) / FPS / 60, n / FPS / 60
    out["cues_per_min_inside"] = round(cues_in / max(span_min, 1e-6), 1)
    out["cues_per_min_outside"] = round((cues_all - cues_in) / max(all_min - span_min, 1e-6), 1)
    return out


def pair_stats(pa: np.ndarray, pb: np.ndarray, t0: float, t1: float) -> dict:
    """|a - b| of every output inside the span vs outside (noise floor = 99th percentile outside)."""
    n = min(pa.shape[1], pb.shape[1])
    a, b = int(t0 * FPS), int(min(n, t1 * FPS + 2 * FPS))
    d = np.abs(pa[:, :n] - pb[:, :n])
    outside = np.concatenate([d[:, : max(0, a - int(2 * FPS))], d[:, b:]], axis=1)
    out = {}
    for name in ("tension",) + HEADS:
        i = ch(name)
        floor = float(np.percentile(outside[i], 99)) if outside.shape[1] else 0.0
        out[name] = {"inside_max": round(float(d[i, a:b].max()), 2), "outside_p99": round(floor, 2),
                     "a_minus_b_inside_mean": round(float((pa[i, a:b] - pb[i, a:b]).mean()), 3)}
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    thr = json.loads((RUNS / args.run / "thresholds.json").read_text())
    dirs = track_dirs()
    probs = predictions(args.run, dirs)
    res: dict = {"run": args.run, "scenarios": [], "pairs": []}
    for d in dirs:
        if d.parent.parent.name == "pairs":
            continue
        prob = probs[key(d)]
        t = targets_of(d, prob.shape[1])
        for e in t["labels"]["events"]:
            if e["type"] == "scenario":
                st = span_stats(prob, t["tg"], thr, e["t"], e.get("t_end", e["t"]))
                res["scenarios"].append({"track": f"{d.parent.name}/{d.name}", "name": e["name"], "family": e.get("family"), "polarity": e.get("polarity"),
                                         "t": round(e["t"], 1), "t_end": round(e.get("t_end", e["t"]), 1), **st})
    for kind in sorted(p.name for p in (C6 / "pairs").iterdir() if p.is_dir()):
        dirs_k = sorted(p.parent for p in (C6 / "pairs" / kind).glob("*/labels.json"))
        if len(dirs_k) != 2:
            continue
        a, b = dirs_k
        pair = json.loads((a / "labels.json").read_text())["track"]["pair"]
        pa, pb = probs[key(a)], probs[key(b)]
        ta, tb = targets_of(a, pa.shape[1])["tg"], targets_of(b, pb.shape[1])["tg"]
        n = min(pa.shape[1], pb.shape[1])
        s0, s1 = int(pair["span"]["t0"] * FPS), int(min(n, pair["span"]["t1"] * FPS + 2 * FPS))
        tgt = {name: round(float(np.abs(ta["imp"][EVENTS.index(name)][s0:s1].astype(float) - tb["imp"][EVENTS.index(name)][s0:s1]).max() / 255), 2) for name in HEADS}
        tgt["tension"] = round(float(np.abs(ta["reg"][REGS.index("tension")][s0:s1].astype(float) - tb["reg"][REGS.index("tension")][s0:s1]).max() / 255), 2)
        res["pairs"].append({"kind": kind, "what": pair["what"], "span": [round(pair["span"]["t0"], 1), round(pair["span"]["t1"], 1)],
                             "target_diff": tgt, "model": pair_stats(pa, pb, pair["span"]["t0"], pair["span"]["t1"])})
    out = DATA / "report"
    (out / f"scenarios_{args.run}.json").write_text(json.dumps(res, indent=1))
    L = [f"# Scenario diagnostics ({args.run}; test material, nothing trained on it)", "",
         "| track | scenario (polarity) | span s | Tension target max / model max above median | strongest event in span: target salience → model p (predicted size) | cues/min inside / outside |",
         "|---|---|---|---|---|---|"]
    for r in res["scenarios"]:
        ev = max(r["events"].items(), key=lambda kv: (kv[1]["target_salience"], kv[1]["model_p"]))
        L.append(f"| {r['track']} | {r['name']} ({r['polarity']}) | {r['t']}–{r['t_end']} | {r['tension_target_max']} / {r['tension_model_max_above_median']} | "
                 f"{ev[0]}: {ev[1]['target_salience']} → {ev[1]['model_p']} ({ev[1]['model_salience']}; thr {ev[1]['threshold']}) | {r['cues_per_min_inside']} / {r['cues_per_min_outside']} |")
    L += ["", "## Minimal pairs: model |a − b| inside the span vs the noise floor outside (99th percentile)", "",
          "| pair | a / b | target difference (Tension, switch, enter, leave, release) | model: inside max / outside floor per output |", "|---|---|---|---|"]
    for p in res["pairs"]:
        m = p["model"]
        L.append(f"| {p['kind']} | {p['what']['a']} / {p['what']['b']} | " + ", ".join(f"{k} {p['target_diff'][k]}" for k in ("tension", "switch", "enter", "leave", "release"))
                 + " | " + ", ".join(f"{k} {m[k]['inside_max']}/{m[k]['outside_p99']}" for k in ("tension", "switch", "enter", "leave", "release")) + " |")
    (out / f"scenarios_{args.run}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
