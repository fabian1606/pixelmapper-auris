"""Collect every run's eval_*.json into data/gen/probe/summary.md.

Tables:
1. Harmonix test (real music, human labels): condition x metric, mean
   per-track F [95 % bootstrap CI] and the pooled F of train/metrics.py.
2. Paired difference vs the real-only run with the same real fraction
   (mean per-track delta [95 % paired bootstrap CI]); > 0 = generated data helped.
3. In-domain: the same models on the generated set's test split.

Usage: $PY src/training/gen/probe/summarize.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from pathlib import Path

from gen.probe.common import PROBE_DATA, RUNS
from gen.probe.probe_metrics import METRICS, paired_diff

SHORT = {"beat_f": "beat F", "downbeat_f": "downbeat F", "boundary_f_05s": "bnd F ±0.5 s", "boundary_f_3s": "bnd F ±3 s"}


def load_runs(runs_dir: Path) -> list[dict]:
    """Every run with a config.json, its condition and its eval files."""
    runs = []
    for cfg_path in sorted(runs_dir.glob("*/config.json")):
        d = cfg_path.parent
        cfg = json.loads(cfg_path.read_text())
        a = cfg["args"]
        evals = {p.stem[len("eval_"):]: json.loads(p.read_text()) for p in d.glob("eval_*.json")}
        runs.append({"name": d.name, "train": a["train"], "fraction": a["real_fraction"],
                     "gen_set": Path(a["gen_set"]).name if a.get("gen_set") else "-",
                     "steps": cfg.get("steps_done", "?"), "minutes": cfg.get("train_minutes"),
                     "init": Path(a["init"]).parent.name if a.get("init") else "",
                     "seed": a["seed"], "evals": evals})
    return runs


def _cell(s: dict) -> str:
    """'mean [lo, hi] (pooled)' for one metric summary."""
    if s["mean"] is None:
        return "n/a"
    return f"{s['mean']:.3f} [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}] ({s['pooled']:.3f})"


def _cond(r: dict) -> str:
    """Readable condition label."""
    if r["train"] == "real":
        return f"real only ({r['fraction'] * 100:.0f}% of train)"
    frac = "" if r["train"] == "gen" else f" {r['fraction'] * 100:.0f}% real"
    gen = f" + {r['gen_set']}" if r["train"] in ("gen", "both") and r["gen_set"] != "-" else ""
    init = f" (init {r['init']})" if r["init"] else ""
    return f"{r['train']}{frac}{gen}{init}"


def table(runs: list[dict], target: str) -> list[str]:
    """Markdown table of one eval target."""
    rows = [r for r in runs if target in r["evals"]]
    if not rows:
        return [f"_no runs evaluated on {target}_"]
    out = ["| run | condition | steps | min | tracks | " + " | ".join(SHORT[m] for m in METRICS) + " |",
           "|---" * (5 + len(METRICS)) + "|"]
    for r in rows:
        s = r["evals"][target]["summary"]
        mins = f"{r['minutes']:.1f}" if isinstance(r["minutes"], (int, float)) else "?"
        out.append(f"| {r['name']} | {_cond(r)} | {r['steps']} | {mins} | {s['n_tracks']} | "
                   + " | ".join(_cell(s[m]) for m in METRICS) + " |")
    return out


def diff_table(runs: list[dict], target: str = "harmonix") -> list[str]:
    """Paired deltas of each non-baseline run vs the real-only run with the
    same real fraction and seed (gen-only runs vs the 100 % baseline)."""
    base = {(r["fraction"], r["seed"]): r for r in runs if r["train"] == "real" and target in r["evals"]}
    out = ["| run | vs baseline | " + " | ".join(f"Δ {SHORT[m]}" for m in METRICS) + " |",
           "|---" * (2 + len(METRICS)) + "|"]
    for r in runs:
        if r["train"] == "real" or target not in r["evals"]:
            continue
        b = base.get((1.0 if r["train"] == "gen" else r["fraction"], r["seed"]))
        if b is None:
            continue
        cells = []
        for m in METRICS:
            d = paired_diff(r["evals"][target]["per_track"], b["evals"][target]["per_track"], m)
            cells.append("n/a" if d is None else f"{d['mean']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]")
        out.append(f"| {r['name']} | {b['name']} | " + " | ".join(cells) + " |")
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--out", default=str(PROBE_DATA / "summary.md"))
    args = ap.parse_args(argv)
    runs = load_runs(Path(args.runs_dir))
    gen_targets = sorted({t for r in runs for t in r["evals"] if t != "harmonix"})
    lines = ["# Transfer probe summary", "",
             "Probe: causal tiny TCN (train/model.py trunk, beat/downbeat/boundary heads), equal step budget per "
             "condition, final weights (no checkpoint selection). Cells: mean per-track F [95 % bootstrap CI over "
             "tracks] (pooled F as in train/metrics.py). See src/training/gen/probe/README.md.", "",
             "## Harmonix test split (real music, human labels)", "", *table(runs, "harmonix"), "",
             "## Paired difference vs real-only baseline (Harmonix test)", "",
             "Δ = mean over test tracks of F(run) - F(baseline), 95 % paired bootstrap CI; > 0 means the "
             "generated data helped.", "", *diff_table(runs), ""]
    for t in gen_targets:
        lines += [f"## In-domain: {t} test split", "", *table(runs, t), ""]
    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
