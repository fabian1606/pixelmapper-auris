"""Evaluate a pattern-model run.

1. generated val split  -> event / fade thresholds (best pooled F on a grid)
2. generated test split -> every head with its chance level (metrics_core.py)
3. Harmonix test split  -> beat / downbeat / boundary F with the probe's
   metrics (comparable with data/gen/probe/summary.md)
Writes runs/<name>/eval.json and runs/<name>/thresholds.json (the viewer's
default thresholds).

Usage (repo root):
    $PY src/training/gen/pattern/eval_pattern.py --name gen-a [--no-harmonix]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from gen.pattern import metrics_core as M
from gen.pattern.agc import agc_logmel
from gen.pattern.common import EVENTS, FPS, GRID, HARMONIX_CACHE, REGS, RUNS, SET, SL_GRID, TARGETS
from gen.pattern.decode import f1
from gen.pattern.pattern_data import COL, iter_full_tracks, load_gen
from gen.pattern.pattern_model import load_checkpoint, probabilities
from gen.probe.probe_data import load_set
from gen.probe.probe_eval_core import evaluate_tracks
from gen.probe.train_probe import pick_device

THR_GRID = [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]


@torch.no_grad()
def predict(model: torch.nn.Module, tracks: list, device: torch.device, agc: bool = False) -> dict[str, np.ndarray]:
    """{track name: (C, T) float32 probabilities} for full tracks."""
    out = {}
    for group, mel in iter_full_tracks(tracks, device, agc=agc):
        p = probabilities(model(mel)).float().cpu().numpy()
        for b, tr in enumerate(group):
            out[tr.name] = p[b, :, : tr.length]
    return out


def bar_frames(name: str) -> float:
    """Median bar length of a generated track in frames (side-car of build_targets.py)."""
    return json.loads((TARGETS / f"{name}.json").read_text())["bar_len"] * FPS


def tune_thresholds(tracks: list, probs: dict) -> dict[str, float]:
    """Per event type (and fade): the threshold with the best pooled F on these tracks."""
    thr = {}
    for i, e in enumerate(EVENTS):
        best = (-1.0, 0.5)
        for t in THR_GRID:
            rows = [M.event_counts(e, probs[tr.name][M.ch(e)], probs[tr.name][M.ch(f"sal.{e}")], tr.imp[i], t, 1.0, None)
                    for tr in tracks]
            f = f1(sum(r["tp"] for r in rows), sum(r["n_ref"] for r in rows), sum(r["n_est"] for r in rows))
            best = max(best, (f, t))
        thr[e] = best[1]
    p = np.concatenate([probs[tr.name][M.ch("fade")] for tr in tracks])
    y = np.concatenate([tr.lab[:, COL["act"]][:, 0] for tr in tracks]) > 0
    thr["fade"] = max((f1(float((p >= t)[y].sum()), float(y.sum()), float((p >= t).sum())), t) for t in THR_GRID)[1]
    return thr


def evaluate_gen(tracks: list, probs: dict, thr: dict[str, float], lookahead: int = 0) -> dict:
    """All in-domain metrics on generated tracks."""
    rng = np.random.default_rng(0)
    res: dict = {"n_tracks": len(tracks), "events": {}, "regs": {}}
    bf = {tr.name: bar_frames(tr.name) for tr in tracks}
    for i, e in enumerate(EVENTS):
        rows = [M.event_counts(e, probs[tr.name][M.ch(e)], probs[tr.name][M.ch(f"sal.{e}")], tr.imp[i], thr[e], bf[tr.name], rng)
                for tr in tracks]
        res["events"][e] = {"threshold": thr[e], **M.pool_events(rows)}
        res["events"][e]["per_genre_f"] = {
            g: round(f1(*(sum(r[k] for r, tr in zip(rows, tracks) if tr.genre == g) for k in ("tp", "n_ref", "n_est"))), 3)
            for g in sorted({tr.genre for tr in tracks})}
    # Frame detector: fade.
    p = np.concatenate([probs[tr.name][M.ch("fade")] for tr in tracks])
    y = np.concatenate([tr.lab[:, COL["act"]][:, 0] for tr in tracks]) > 0
    hit = p >= thr["fade"]
    res["fade"] = {"auc": float(roc_auc_score(y, p)), "frame_f": f1(float(hit[y].sum()), float(y.sum()), float(hit.sum())),
                   "base_rate": float(y.mean()), "threshold": thr["fade"]}
    # State, regressions.
    views = {tr.name: M.frame_views(probs[tr.name], tr.lab, COL) for tr in tracks}
    res["state"] = M.state_summary(np.concatenate([v["state_pred"] for v in views.values()]),
                                   np.concatenate([v["state_true"] for v in views.values()]))
    for r in ("energy", "tension"):
        res["regs"][r] = M.reg_summary(np.concatenate([v["reg_pred"][r] for v in views.values()]),
                                       np.concatenate([v["reg_true"][r] for v in views.values()]))
    for r in ("same1", "same4", "age"):  # per bar: prediction over the second half of the bar
        pred, true = [], []
        for tr in tracks:
            down = np.nonzero(tr.lab[:, 1])[0]
            pred.append(M.bar_values(views[tr.name]["reg_pred"][r], down))
            true.append(M.bar_values(views[tr.name]["reg_true"][r], down))
        res["regs"][r] = {**M.reg_summary(np.concatenate(pred), np.concatenate(true)), "unit": "bars"}
    # Tension: per genre, false tension, lead before big releases.
    ten_p = {tr.name: views[tr.name]["reg_pred"]["tension"] for tr in tracks}
    ten_t = {tr.name: views[tr.name]["reg_true"]["tension"] for tr in tracks}
    res["tension"] = {"per_genre": {}}
    for g in sorted({tr.genre for tr in tracks}):
        names = [tr.name for tr in tracks if tr.genre == g]
        res["tension"]["per_genre"][g] = M.reg_summary(np.concatenate([ten_p[n] for n in names]), np.concatenate([ten_t[n] for n in names]))
    allp, allt = np.concatenate(list(ten_p.values())), np.concatenate(list(ten_t.values()))
    res["tension"]["false_high_share"] = float(((allp > 0.4) & (allt < 0.05)).mean())
    res["tension"]["true_high_share"] = float((allt > 0.4).mean())
    leads = [x for tr in tracks for x in M.tension_leads(ten_p[tr.name], ten_t[tr.name], tr.imp[EVENTS.index("release")], bf[tr.name])]
    if leads:
        det = [x for x in leads if x["detected"]]
        res["tension"]["big_releases"] = {
            "n": len(leads), "raised_before": len(det) / len(leads),
            "lead_bars_median": float(np.median([x["lead_bars"] for x in det])) if det else 0.0,
            "lead_s_median": float(np.median([x["lead_s"] for x in det])) if det else 0.0,
            "true_lead_bars_median": float(np.median([x["true_lead_bars"] for x in leads])),
            "lead_ge_2_bars": float(np.mean([x["lead_bars"] >= 2 for x in leads])),
            "lead_ge_4_bars": float(np.mean([x["lead_bars"] >= 4 for x in leads]))}
    res["lookahead_frames"] = lookahead
    return res


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--no-harmonix", action="store_true")
    ap.add_argument("--cross", action="store_true",
                    help="evaluate on the active set although the run was trained on another one: writes eval_<set>.json, "
                         "leaves eval.json and thresholds.json alone (old run on the new test set)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    run = Path(args.runs) / args.name
    device = pick_device(args.device)
    model, config = load_checkpoint(str(run / "final.pt"), device)
    look = int(config.get("lookahead", 0))
    agc = bool(config.get("agc", False))
    gen, splits = load_gen(None, lookahead=look)
    val = [gen[n] for n in splits["val"]]
    test = [gen[n] for n in splits["test"]]
    thr = tune_thresholds(val, predict(model, val, device, agc))
    res = {"run": args.name, "set": SET, "agc": agc, "thresholds": thr,
           "gen_test": evaluate_gen(test, predict(model, test, device, agc), thr, look)}
    # Grid heads on generated test and Harmonix test with the probe's own evaluation code.
    grid_model = GridOnly(model)
    res["gen_test"]["grid"] = evaluate_tracks(grid_model, _as_probe_tracks(test, agc), device)["summary"]
    if not args.no_harmonix and not args.cross and look == 0:
        hx, hx_splits = load_set(HARMONIX_CACHE)
        hx_test = [hx[n] for n in hx_splits["test"]]
        if agc:
            for tr in hx_test:
                tr.mel = agc_logmel(tr.mel)
        res["harmonix_test"] = evaluate_tracks(grid_model, hx_test, device)["summary"]
    if args.cross:
        (run / f"eval_{SET}.json").write_text(json.dumps(res, indent=1))
    else:
        (run / "eval.json").write_text(json.dumps(res, indent=1))
        (run / "thresholds.json").write_text(json.dumps(thr, indent=1))
    show(res)
    return 0


class GridOnly(torch.nn.Module):
    """Adapter: pattern model -> the probe's {beat, downbeat, boundary} logit dict."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.model(x)[:, SL_GRID]
        return {k: z[:, i] for i, k in enumerate(GRID)}


def _as_probe_tracks(tracks: list, agc: bool = False) -> list:
    """PTracks -> objects with the fields probe_eval_core needs (name, mel, length, labels, fps)."""
    from types import SimpleNamespace
    return [SimpleNamespace(name=t.name, mel=agc_logmel(t.mel) if agc else t.mel, length=t.length, fps=FPS,
                            labels={k: t.lab[:, i] for i, k in enumerate(GRID)}) for t in tracks]


def show(res: dict) -> None:
    """Prints the key numbers."""
    g = res["gen_test"]
    print(f"== {res['run']} — generated test ({g['n_tracks']} tracks)")
    for e, r in g["events"].items():
        print(f"  {e:10s} F {r['f']:.3f} (chance {r.get('chance_f', 0):.3f}, bar-shift {r.get('chance_f_bars', 0):.3f}) "
              f"P {r['precision']:.2f} R {r['recall']:.2f} thr {r['threshold']} | recall small/mid/big "
              f"{r['recall_small']}/{r['recall_mid']}/{r['recall_big']} | sal r {r.get('salience_r', float('nan')):.2f} "
              f"| delay med {r.get('delay_s_median', 0):.2f}s p90 {r.get('delay_s_p90', 0):.2f}s")
    print(f"  fade       AUC {g['fade']['auc']:.3f} frame F {g['fade']['frame_f']:.3f} (base rate {g['fade']['base_rate']:.3f})")
    print(f"  state      acc {g['state']['acc']:.3f} (majority {g['state']['majority_share']:.3f}) macro F1 {g['state']['macro_f1']:.3f}")
    for r in REGS:
        x = g["regs"][r]
        print(f"  {r:10s} r {x['r']:.3f} MAE {x['mae']:.3f} (const {x['mae_const']:.3f})")
    print(f"  tension    {json.dumps(g['tension'].get('big_releases'))} false-high {g['tension']['false_high_share']:.4f}")
    for tag in ("gen_test", "harmonix_test"):
        s = res.get(tag, {}).get("grid") if tag == "gen_test" else res.get(tag)
        if s:
            print(f"  grid {tag}: " + " ".join(f"{m} {s[m]['mean']:.3f}" for m in ("beat_f", "downbeat_f", "boundary_f_05s", "boundary_f_3s")))


if __name__ == "__main__":
    sys.exit(main())
