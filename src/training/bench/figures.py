"""Draws the figures of the paper from results/*.json (and one held-out song from the data folder).

Usage (repo root): PATTERN_SET=v4 $PY src/training/bench/figures.py [--example <track id>]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "training"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
INK, SOFT, LINE, PAPER = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
OUT = ROOT / "figures"
NAMES = {"v3-mix-long": "v3", "v4.1": "v4.1", "v6": "v6", "v7": "v7", "v8": "v8", "v9": "v9 / v9.1", "t1": "teacher t1\n(not live)"}
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": LINE, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold"})


def save(fig: plt.Figure, name: str) -> None:
    """PNG at print size."""
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def versions(d: dict) -> None:
    """Figure 2: every version against the ceiling of the reference."""
    keys = list(NAMES)
    top = d["ceiling"]["f"]
    panels = (("Tension, correlation", [d["versions"][v]["tension_r"] for v in keys], d["ceiling"]["tension_r"]),
              ("Pattern switches, F", [d["versions"][v]["events"]["switch"]["f"] for v in keys], top["switch"]),
              ("Any change, F", [d["versions"][v]["events"]["any"]["f"] for v in keys], top["any"]))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    y = np.arange(len(keys))[::-1]
    for ax, (title, values, limit) in zip(axes, panels):
        ax.barh(y, values, height=0.58, color=[BLUE] * 6 + [GREY])
        ax.axvline(limit, color=INK, lw=1.2, ls=(0, (4, 3)))
        ax.annotate(f"ceiling {limit:.2f}", (limit, len(keys) - 0.42), ha="center", va="bottom", fontsize=9, color=SOFT, annotation_clip=False)
        for a, b in zip(y, values):
            ax.text(b + 0.012, a, f"{b:.2f}", va="center", fontsize=9, bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 0.8})
        ax.set(title=title, xlim=(0, 0.95), yticks=y, yticklabels=[NAMES[k] for k in keys], xticks=[0, 0.25, 0.5, 0.75])
        ax.title.set_position((0, 1.12))
        ax.set_title(title, pad=20)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=LINE, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "versions")


def genres(d: dict) -> None:
    """Figure 3: Tension per kind of music, live model and teacher."""
    live, teacher = d["versions"]["v9"]["tension_by_genre"], d["versions"]["t1"]["tension_by_genre"]
    label = {"dnb": "drum and bass", "hiphop": "hip-hop", "band": "band / rock", "quiet": "quiet", "slowbuild": "slow builds", "vocal": "vocal-heavy"}
    order = sorted(live, key=live.get)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, g in enumerate(order):
        ax.plot([live[g], teacher[g]], [i, i], color=LINE, lw=3, zorder=1)
    ax.scatter([live[g] for g in order], range(len(order)), s=60, color=BLUE, zorder=2, label="live model v9")
    ax.scatter([teacher[g] for g in order], range(len(order)), s=60, color=ORANGE, zorder=2, label="teacher t1, hears the whole song")
    ax.set(yticks=range(len(order)), yticklabels=[label.get(g, g) for g in order], xlim=(0, 0.8), xlabel="Tension, mean correlation per song")
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=2, frameon=False, fontsize=9)
    save(fig, "tension_by_genre")


def beat(d: dict) -> None:
    """Figure 4: downbeats against Beat This."""
    groups = (("harmonix", "Harmonix\nmostly pop"), ("rwc dance", "RWC\ndance"), ("rwc other", "RWC other\nrock, pop, latin,\njazz, world"))
    systems = (("v9.1", "ours, live (0.9 M)", BLUE), ("beat_this_live", "Beat This! Live (2.1 M)", ORANGE), ("beat_this", "Beat This, whole song (20 M)", GREY))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    for ax, (key, title) in zip(axes, (("beat", "Beats, F"), ("downbeat", "Downbeats, F"))):
        for k, (s, name, colour) in enumerate(systems):
            x = np.arange(3) + (k - 1) * 0.27
            v = [d["groups"][g][s][key] for g, _ in groups]
            ax.bar(x, v, width=0.24, color=colour, label=name)
            for a, b in zip(x, v):
                ax.text(a, b + 0.015, f"{b:.2f}", ha="center", fontsize=8.5)
        ax.set(title=title, xticks=range(3), ylim=(0, 1.08), yticks=[0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels([f"{t}\n({d['groups'][g]['songs']} songs)" for g, t in groups])
        ax.tick_params(length=0)
        ax.grid(axis="y", color=LINE, lw=0.8)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.98), ncols=3, frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "beat")


def example(track: str | None) -> str:
    """Figure 1: one held-out song, reference and models."""
    from bench.versions import REFERENCE, TENSION, marks, predict
    from gen.pattern.common import CHANNELS, FPS
    from gen.pattern.decode import FALL, stream_events
    from gen.pattern.listener_data import load_listener

    _, held = load_listener(workers=1)
    if track is None:  # the median song of the live model among those with a strong build, not the best one
        strong = [t for t in held if t.lab[:, REFERENCE].max() > 0.5 * 255]
        P = predict("v9", strong)
        r = [np.corrcoef(p[TENSION], t.lab[:, REFERENCE])[0, 1] for t, p in zip(strong, P)]
        track = strong[int(np.argsort(r)[len(r) // 2])].name
    song = next(t for t in held if t.name == track)
    live, teacher = (predict(v, [song])[0] for v in ("v9", "t1"))
    time = np.arange(song.length) / FPS
    fig, axes = plt.subplots(4, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 0.85], "hspace": 0.28})
    for ax, y, c, name in ((axes[0], song.lab[:, REFERENCE] / 255, SOFT, "reference: audio language model"), (axes[1], teacher[TENSION], ORANGE, "teacher t1, hears the whole song"),
                           (axes[2], live[TENSION], BLUE, "live model v9.1")):
        ax.fill_between(time, y, color=c, alpha=0.25, lw=0)
        ax.plot(time, y, color=c, lw=1.4)
        ax.set(ylim=(0, 1), yticks=[0, 1])
        ax.set_title(f"Tension, {name}", fontsize=9.5, fontweight="normal", pad=3)
    ax = axes[3]
    ref = np.sort(np.concatenate([marks(song, e)[0] for e in ("switch", "enter", "leave", "release")]))
    est = np.sort(np.concatenate([stream_events(live[CHANNELS.index(e)], 0.55, fall=FALL)[0] / FPS for e in ("switch", "enter", "leave", "release")]))
    ax.vlines(ref, 1.1, 1.9, color=SOFT, lw=1.6)
    ax.vlines(est, 0.1, 0.9, color=BLUE, lw=1.6)
    ax.set(yticks=[0.5, 1.5], yticklabels=["live model", "reference"], ylim=(0, 2), xlabel="seconds", xlim=(0, time[-1]))
    ax.set_title("Changes, all kinds", fontsize=9.5, fontweight="normal", pad=3)
    for a in axes:
        a.tick_params(length=0)
    save(fig, "example")
    return f"{track} ({song.genre})"


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--example", help="track id; default: the song with the median correlation")
    args = ap.parse_args()
    d = json.loads((ROOT / "results" / "versions.json").read_text())
    versions(d)
    genres(d)
    if (ROOT / "results" / "beat.json").exists():
        beat(json.loads((ROOT / "results" / "beat.json").read_text()))
    print("example song:", example(args.example))
    return 0


if __name__ == "__main__":
    sys.exit(main())
