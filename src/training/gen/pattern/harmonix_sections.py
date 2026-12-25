"""J4: section starts of the Harmonix VALIDATION split as a second real yardstick.

The 91 Harmonix test songs stay locked; this uses the validation split only. Per checkpoint one
full-head inference pass (cached in real/pred/<run>/hxval/), then three causal cue streams
    boundary    the section-change head alone
    four heads  switch + enter + leave + release (cues of different heads within 0.5 s are one cue)
    combined    all five
are compared AT MATCHED CUES PER MINUTE: for each budget a common threshold offset per stream is
chosen so that it fires at that rate (rate matching uses no labels). Counted: distinct annotated
section starts hit one-to-one within +-1 bar (the song's median bar from its annotated downbeats),
against the same cues shifted by whole bars (control), with the signed delay. The question is the
INCREMENTAL coverage: at the same number of cues, does adding the pattern heads reach section
starts that the boundary head alone (with a lower threshold) does not? Cues that are not on a
section start are not errors — the pattern heads are meant to fire inside sections too.

Writes report/harmonix_sections.json / .md.

Usage (repo root):
    $PY src/training/gen/pattern/harmonix_sections.py --runs v3-mix-long v3-mix mix-b gen-a
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from gen.pattern.common import CHANNELS, DATA, FPS, HARMONIX_CACHE, REAL, RUNS
from gen.pattern.decode import cue_counts, stream_events
from gen.pattern.infer import run_model
from gen.pattern.pattern_model import load_checkpoint
from gen.probe.probe_data import load_set
from gen.probe.train_probe import pick_device

STREAMS = {"boundary": ("boundary",), "four heads": ("switch", "enter", "leave", "release"),
           "combined": ("boundary", "switch", "enter", "leave", "release")}
BUDGETS = (1.5, 2.5, 4.0, 6.0)  # cues per minute
MERGE_S = 0.5
OFFSETS = [round(x, 3) for x in np.arange(-0.6, 0.451, 0.025)]
SHIFTS = 200


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


def predict(run: str, tracks: list, device: torch.device) -> Path:
    """Full-head predictions of the validation tracks (cached)."""
    out = REAL / "pred" / run / "hxval"
    todo = [t for t in tracks if not (out / f"{t.name}.npz").exists()]
    if todo:
        model, cfg = load_checkpoint(str(RUNS / run / "final.pt"), device)
        tmp = out / "_mel"
        tmp.mkdir(parents=True, exist_ok=True)
        items = []
        for t in todo:
            np.savez(tmp / f"{t.name}.npz", mel=t.mel)
            items.append((t.name, tmp / f"{t.name}.npz"))
        run_model(model, items, out, device, bool(cfg.get("agc")))
        for _, p in items:
            p.unlink()
        tmp.rmdir()
    return out


def stream(prob: np.ndarray, heads: tuple[str, ...], thr: dict, offset: float) -> np.ndarray:
    """Cue times (s) of a stream: causal cues of its heads, cross-head cues within MERGE_S are one (the first)."""
    times = np.sort(np.concatenate([stream_events(prob[ch(e)], min(0.98, max(0.02, thr.get(e, 0.5) + offset)), 2.0 if e == "boundary" else 1.0)[0]
                                    for e in heads]) / FPS)
    keep = []
    for t in times:
        if not keep or t - keep[-1] >= MERGE_S:
            keep.append(float(t))
    return np.asarray(keep)


def evaluate(songs: list[dict], heads: tuple[str, ...], thr: dict, budget: float, rng: np.random.Generator) -> dict:
    """One stream at one budget: rate-matched offset, distinct section starts hit, bar-shift control, timing."""
    minutes = sum(s["dur"] for s in songs) / 60
    off = min(OFFSETS, key=lambda o: abs(sum(stream(s["prob"], heads, thr, o).size for s in songs) / minutes - budget))
    hit = n_ref = n_cues = 0
    delays: list[float] = []
    base = np.zeros(SHIFTS)
    for s in songs:
        cues = stream(s["prob"], heads, thr, off)
        c = cue_counts(s["sections"], cues, s["bar"])
        hit, n_ref, n_cues = hit + c["hit"], n_ref + c["n_ref"], n_cues + cues.size
        delays += c["delays"]
        n_bars = max(2, int(s["dur"] / s["bar"]))
        for k in range(SHIFTS):
            shifted = np.sort((cues + rng.integers(2, n_bars) * s["bar"]) % s["dur"])
            base[k] += cue_counts(s["sections"], shifted, s["bar"])["hit"]
    return {"offset": off, "cues_per_min": round(n_cues / minutes, 2), "sections": n_ref, "hit": hit, "coverage": round(hit / max(n_ref, 1), 3),
            "coverage_bar_shift": round(float(base.mean()) / max(n_ref, 1), 3), "p": round(float((base >= hit).mean()), 3),
            "cues_on_a_section_start": round(hit / max(n_cues, 1), 3),
            "delay_median_s": round(float(np.median(delays)), 3) if delays else None,
            "delay_p90_s": round(float(np.percentile(delays, 90)), 3) if delays else None}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args(argv)
    device = pick_device("auto")
    hx, splits = load_set(HARMONIX_CACHE)
    val = [SimpleNamespace(name=n, mel=hx[n].mel, length=hx[n].length, labels=hx[n].labels) for n in splits["val"]]
    res: dict = {"split": "harmonix val", "n_songs": len(val), "budgets": list(BUDGETS), "runs": {}}
    for run in args.runs:
        folder = predict(run, val, device)
        tp = next(p for p in (RUNS / run / "thresholds_real.json", RUNS / run / "thresholds.json") if p.exists())
        thr = {"boundary": 0.4, **json.loads(tp.read_text())}
        songs = []
        for t in val:
            with np.load(folder / f"{t.name}.npz") as z:
                prob = z["prob"].astype(np.float32) / 255.0
            down = np.nonzero(t.labels["downbeat"])[0] / FPS
            bar = float(np.median(np.diff(down))) if down.size > 3 else 2.0
            songs.append({"prob": prob, "sections": np.nonzero(t.labels["boundary"])[0] / FPS, "bar": bar, "dur": t.length / FPS})
        rng = np.random.default_rng(0)
        res["runs"][run] = {str(b): {name: evaluate(songs, heads, thr, b, rng) for name, heads in STREAMS.items()} for b in BUDGETS}
        print(f"[hx] {run} done", flush=True)
    L = ["# J4 — Harmonix validation section starts (second real yardstick)", "",
         f"{res['n_songs']} validation songs (the 91 test songs stay locked). Distinct section starts hit one-to-one within ±1 bar by causal "
         "cues, at matched cues per minute; in brackets the same cues shifted by whole bars.", ""]
    for run, r in res["runs"].items():
        L += [f"## {run}", "", "| cues / min | boundary head alone | four pattern heads | combined (five heads) | combined − boundary alone |", "|---|---|---|---|---|"]
        for b in BUDGETS:
            x = r[str(b)]
            cell = lambda e: f"{e['coverage']:.2f} ({e['coverage_bar_shift']:.2f}) · delay {e['delay_median_s']} / {e['delay_p90_s']} s · {e['cues_per_min']}/min"  # noqa: E731
            L.append(f"| {b} | {cell(x['boundary'])} | {cell(x['four heads'])} | {cell(x['combined'])} | {x['combined']['coverage'] - x['boundary']['coverage']:+.3f} |")
        L.append("")
    out = DATA / "report"
    (out / "harmonix_sections.json").write_text(json.dumps(res, indent=1))
    (out / "harmonix_sections.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
