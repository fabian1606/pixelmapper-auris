"""How much tension material do generated tracks carry? Statistics per genre and example curves.

Three curves per track, all at the pattern model's frame rate:
  model      what the pattern model's present definition makes of the labels
             (`gen.pattern.targets.build_targets`, imported read-only)
  composer   the composer's own reference curve of its `tension_device` events
             (`gen.labels.device_tension`)
  proposed   the pattern definition with the additions listed in LABELS.md "Tension devices"
             (build-up sections, `tension_device` events, and only those gradual ramps and fills
             that belong to no device)

Sources: `--seeds N` composes N tracks per genre with the seeds of generate.py (nothing is
rendered) with the tension devices off ("before") and on ("after"); `--set DIR` reads the
labels.json files of a generated set instead.

Usage (repo root):
    $PY src/training/gen/compose/tension_check.py --seeds 84 --out data/gen/c5_tension/check
    $PY src/training/gen/compose/tension_check.py --set data/gen/c5_tension --out data/gen/c5_tension/check_set
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from gen.compose import compose
from gen.labels import build_labels, device_tension, n_frames
from gen.pattern import tension as TN
from gen.pattern.common import FPS, REGS
from gen.pattern.targets import bar_changes, build_targets

GENRES = ("house", "techno", "dnb", "hiphop", "pop", "band")
ON = 0.02  # tension above this counts as "there" (the threshold of pattern/build_targets.py)
BINS = ((1.5, "1"), (3.0, "2"), (6.0, "4"), (12.0, "8"), (1e9, "16+"))


def seed_of(genre: str, index: int, seed_base: int = 1) -> int:
    """Track seed of generate.py."""
    return seed_base * 1_000_000 + GENRES.index(genre) * 100_000 + index


# ── Curves ───────────────────────────────────────────────────────────────────


def proposed_curve(labels: dict, T: int) -> np.ndarray:
    """The pattern definition extended by the composer's devices (what LABELS.md asks for)."""
    devs = TN.devices({**labels, "events": [e for e in labels["events"] if "device_id" not in e]}, [])
    devs = [d for d in devs if d["kind"] in TN.BASE]
    own = [e for e in labels["events"] if e["type"] == "tension_device"]
    covered = [(e["t"], e["t_end"]) for e in own if e.get("has_fill")]
    bar_len = float(np.median([b["t_end"] - b["t"] for b in labels["bars"]]))
    for a, b in bar_changes(labels)["fills"]:
        if not any(c0 - 1e-3 <= a and b <= c1 + 1e-3 for c0, c1 in covered):
            devs.append({"kind": "fill", "t0": a, "t1": b, "amp": TN.BASE["fill"] * TN.length_factor((b - a) / bar_len)})
    base = TN.tension_curve(devs, T).astype(np.float64)
    return (1.0 - (1.0 - base) * (1.0 - device_tension(own, FPS, T))).astype(np.float32)


def curves(labels: dict) -> dict[str, np.ndarray]:
    """The three curves of a track (see module docstring)."""
    T = 1 + int(np.ceil(labels["track"]["n_samples"] / 2)) // 1024
    frames = {"state": np.zeros(T, np.uint8), "section_energy": np.zeros(T, np.float32)}
    tg = build_targets(labels, T, frames)
    return {"model": tg["reg"][REGS.index("tension")].astype(np.float32) / 255.0, "composer": device_tension(labels["events"], FPS, T),
            "proposed": proposed_curve(labels, T)}


# ── Statistics ───────────────────────────────────────────────────────────────


def track_stats(labels: dict, ten: np.ndarray) -> dict:
    """Numbers of one track for one curve."""
    bars = labels["bars"]
    bar_len = float(np.median([b["t_end"] - b["t"] for b in bars]))
    on = ten > ON
    per_bar = [bool(on[int(round(b["t"] * FPS)):max(int(round(b["t_end"] * FPS)), int(round(b["t"] * FPS)) + 1)].any()) for b in bars]
    # Spans: runs of tension; a new span also starts where the curve collapses (a release).
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    spans = []
    for a, b in zip(edges[::2], edges[1::2]):
        cuts = [a] + [int(i) + 1 for i in np.flatnonzero(ten[a:b - 1] - ten[a + 1:b] >= TN.RELEASE_MIN) + a] + [b]
        spans += [(c1 - c0) / FPS / bar_len for c0, c1 in zip(cuts, cuts[1:]) if c1 > c0]
    secs = labels["sections"]
    beat = bar_len / labels["track"]["beats_per_bar"]

    def before(t: float) -> float:
        a, b = int(round((t - beat) * FPS)), int(round(t * FPS))
        return float(ten[max(a, 0):max(b, 1)].max())

    trans = [(s["kind"] in ("chorus", "drop") and p["kind"] not in ("chorus", "drop"), before(s["t_start"]))
             for p, s in zip(secs, secs[1:])]
    return {"frame_share": float(on.mean()), "bar_share": float(np.mean(per_bar)), "high_share": float((ten > 0.4).mean()),
            "peak": float(ten.max()), "spans": spans, "trans": [x for _, x in trans], "trans_main": [x for m, x in trans if m]}


def summarize(rows: list[dict]) -> dict:
    """Per-genre summary of track_stats rows."""
    spans = [x for r in rows for x in r["spans"]]
    hist = Counter(next(name for lim, name in BINS if x < lim) for x in spans)
    tr = [x for r in rows for x in r["trans"]]
    tm = [x for r in rows for x in r["trans_main"]]
    return {"tracks": len(rows), "frame_share": float(np.mean([r["frame_share"] for r in rows])),
            "bar_share": float(np.mean([r["bar_share"] for r in rows])),
            "high_share": float(np.mean([r["high_share"] for r in rows])),
            "peak_median": float(np.median([r["peak"] for r in rows])),
            "spans_per_track": len(spans) / max(len(rows), 1),
            "span_bars": {name: hist.get(name, 0) for _, name in BINS},
            "transitions_with_tension": float(np.mean([x > 0.05 for x in tr])) if tr else 0.0,
            "chorus_entries_with_tension": float(np.mean([x > 0.05 for x in tm])) if tm else 0.0,
            "chorus_entries_above_0.3": float(np.mean([x > 0.3 for x in tm])) if tm else 0.0}


def table(res: dict, genres: list[str]) -> str:
    """Markdown table of all summaries."""
    lines = ["| genre | set | curve | tracks | time with tension | bars with tension | time > 0.4 | spans / track | span lengths in bars "
             "(1 / 2 / 4 / 8 / 16+) | transitions with tension | chorus entries with tension (> 0.3) |", "|---|" * 1 + "---|" * 10]
    for g in genres:
        for tag in res[g]:
            for curve, x in res[g][tag].items():
                sb = x["span_bars"]
                lines.append(f"| {g} | {tag} | {curve} | {x['tracks']} | {100 * x['frame_share']:.0f} % | {100 * x['bar_share']:.0f} % | "
                             f"{100 * x['high_share']:.1f} % | {x['spans_per_track']:.1f} | "
                             f"{sb['1']} / {sb['2']} / {sb['4']} / {sb['8']} / {sb['16+']} | "
                             f"{100 * x['transitions_with_tension']:.0f} % | {100 * x['chorus_entries_with_tension']:.0f} % "
                             f"({100 * x['chorus_entries_above_0.3']:.0f} %) |")
    return "\n".join(lines)


# ── Plot ─────────────────────────────────────────────────────────────────────


def plot_examples(examples: list[tuple[str, dict, dict]], path: Path) -> None:
    """One panel per example: model curve (today), proposed curve, device spans, section names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), 1, figsize=(8, 2.3 * len(examples)), dpi=110, squeeze=False)
    for ax, (name, labels, cv) in zip(axes[:, 0], examples):
        t = np.arange(cv["model"].size) / FPS
        ax.fill_between(t, 0, cv["proposed"], color="#d9534f", alpha=0.45, lw=0, label="Tension mit den neuen Labels")
        ax.plot(t, cv["model"], color="#1f4e8c", lw=1.0, label="Tension nach heutiger Modell-Definition")
        devs = [e for e in labels["events"] if e["type"] == "tension_device"]
        for e in devs:
            ax.plot([e["t"], e["t_end"]], [-0.1, -0.1], color="#333" if e["shape"] == "ramp" else "#e0a23c", lw=4,
                    solid_capstyle="butt")
        for s in labels["sections"]:
            ax.axvline(s["t_start"], color="#999", lw=0.5)
            ax.text(s["t_start"] + 0.4, 1.03, s["name"][:6], fontsize=6, color="#333")
        ax.set_xlim(0, t[-1])
        ax.set_ylim(-0.18, 1.14)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("Tension 0–1", fontsize=7)
        ax.set_title(name, fontsize=8, loc="left", pad=11)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=6, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.32))
    axes[-1, 0].set_xlabel("Zeit (s) — Balken unten: Tension-Mittel (dunkel = ansteigend, orange = Stopp / ausgedünnt)", fontsize=7)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    """Writes <out>/tension_check.json, .md and tension_examples.png."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=0, help="tracks per genre to compose (seeds of generate.py)")
    ap.add_argument("--seed-base", type=int, default=1)
    ap.add_argument("--set", default="", help="generated set to read instead of composing")
    ap.add_argument("--genres", default="pop,hiphop,band")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    genres = args.genres.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {g: {} for g in genres}
    examples = []
    for g in genres:
        sets: dict[str, list[dict]] = {}
        if args.set:
            dirs = sorted(p for p in Path(args.set).glob(f"{g}_*") if (p / "labels.json").exists())
            sets["set"] = [json.loads((p / "labels.json").read_text()) for p in dirs]
        else:
            for tag, flag in (("before", False), ("after", True)):
                sets[tag] = [json.loads(json.dumps(build_labels(compose(g, seed_of(g, i, args.seed_base), tension=flag)), default=float))
                             for i in range(args.seeds)]
        for tag, labs in sets.items():
            cvs = [curves(lab) for lab in labs]
            res[g][tag] = {c: summarize([track_stats(lab, cv[c]) for lab, cv in zip(labs, cvs)])
                           for c in (("model",) if tag == "before" else ("model", "composer", "proposed"))}
            kinds = Counter(e["device"] for lab in labs for e in lab["events"] if e["type"] == "tension_device")
            res[g][tag]["model"]["devices_per_track"] = {k: round(v / len(labs), 2) for k, v in kinds.most_common()}
            if tag != "before" and labs:  # examples: the track with the median amount of proposed tension ...
                order = np.argsort([float((cv["proposed"] > ON).mean()) for cv in cvs])
                picks = [(len(order) // 2, "typischer Track")]
                if g == genres[-1] and len(order) >= 10:  # ... and one with a lot of it
                    picks.append((int(len(order) * 0.9), "Track mit viel Tension-Material"))
                for q, what in picks:
                    k = int(order[q])
                    examples.append((f"{labs[k]['track']['genre']}_{labs[k]['track']['seed']:09d} — {g}, {what}", labs[k], cvs[k]))
    md = table({g: {t: {c: v for c, v in x.items()} for t, x in res[g].items()} for g in genres}, genres)
    extra = ["", "Devices per track:"] + [f"- {g} ({t}): {x['model'].get('devices_per_track')}" for g in genres for t, x in res[g].items()]
    (out / "tension_check.md").write_text(md + "\n" + "\n".join(extra) + "\n")
    (out / "tension_check.json").write_text(json.dumps(res, indent=1))
    if examples:
        plot_examples(examples, out / "tension_examples.png")
    print(md)
    print("\n".join(extra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
