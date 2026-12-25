"""Pictures of songs for checking the labels by eye: one row per stem (darker = louder), the stretches of playing
as a line under it, joins and drop-outs as triangles at their stem and as dashed lines through the song.

Usage (repo root): $PY src/training/gen/multitrack/plots.py [song ids ...]    (default: ten songs over all sources)
       $PY src/training/gen/multitrack/plots.py overview
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from gen.multitrack.activity import make_grid, parts
from gen.multitrack.common import BEATS, CATALOG, LABELS, OUT, PLOTS, STEMS
from gen.multitrack.stem_features import FPS_S

SURFACE, INK, MUTED, JOIN, LEAVE = "#fcfcfb", "#0b0b0b", "#898781", "#2a78d6", "#eb6834"
LEVEL = LinearSegmentedColormap.from_list("level", [SURFACE, "#d3d2cd", "#6f6d68"])  # one neutral hue: loudness


def plot(song: dict) -> str:
    """Writes plots/<id>.png."""
    sid = song["id"]
    lab = json.loads((LABELS / f"{sid}.json").read_text())
    b = json.loads((BEATS / f"{sid}.json").read_text())
    late = b["stems_late_s"]
    with np.load(STEMS / f"{sid}.npz") as z:
        feat = {k: z[k] for k in ("rms", "band", "groups", "ids")}
    n, dur = len(feat["ids"]), feat["rms"].shape[1] / FPS_S
    grid = make_grid(np.array(b["beats"]) - late, np.array(b["downbeats"]) - late, dur)
    ps = parts(feat, grid)
    fig, ax = plt.subplots(figsize=(13, 1.6 + 0.33 * n), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    # Half-second maxima relative to each stem's own loud level.
    k = FPS_S // 2
    m = feat["rms"].shape[1] // k * k
    lev = feat["rms"][:, :m].astype(np.float32).reshape(n, -1, k).max(2)
    ref = np.array([np.quantile(r[r > -75], 0.95) if (r > -75).any() else 0 for r in lev])
    ax.imshow(np.clip((lev - ref[:, None] + 35) / 35, 0, 1), aspect="auto", extent=(late, late + m / FPS_S, n - 0.5, -0.5), cmap=LEVEL, vmin=0, vmax=1.1, interpolation="nearest")
    for p in ps:
        for a, z_ in p.spans:
            ax.plot([a / FPS_S + late, z_ / FPS_S + late], [p.stem + 0.43] * 2, color=INK, lw=1.6, solid_capstyle="butt")
    row = {str(s): i for i, s in enumerate(feat["ids"])}
    for name, color, mark, dy in (("enter", JOIN, "^", 0.05), ("leave", LEAVE, "v", -0.05)):
        for i, e in enumerate(lab[name]):
            ax.axvline(e["t"], color=color, lw=0.8 + 1.6 * e["sal"], ls=(0, (3, 2)), alpha=0.75)
            ax.plot([e["t"]] * len(e["stems"]), [row[s] + dy for s in e["stems"]], mark, color=color, ms=8, mec=SURFACE, mew=1, ls="none",
                    label={"enter": "joins", "leave": "drops out"}[name] if i == 0 else None)
            ax.text(e["t"], -0.62 if name == "enter" else n - 0.38, f"{e['sal']:.2f}".lstrip("0"), color=MUTED, fontsize=6.5, ha="center", va="bottom" if name == "enter" else "top")
    ax.set_yticks(range(n), [f"{s}  ({g})" if str(s) != str(g) else str(s) for s, g in zip(feat["ids"], feat["groups"])], fontsize=7.5, color=INK)
    ax.set_xlabel("time (s) · number = share of the sound that changed", color=MUTED, fontsize=8)
    ax.set_xlim(0, max(b["dur"], 1))
    ax.set_ylim(n - 0.1, -1.1)
    ax.tick_params(colors=MUTED, length=2, labelsize=7.5)
    ax.spines[:].set_visible(False)
    if lab["enter"] or lab["leave"]:
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title(f"{song['artist']} – {song['title']}  ({song['genre']}, mix: {lab['mix']}, bar {lab['bar_s']:.2f} s)", loc="left", fontsize=10, color=INK, pad=12)
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / f"{sid}.png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return str(PLOTS / f"{sid}.png")


def overview() -> str:
    """Joins and drop-outs per minute of every source next to the generated tracks -> plots/overview.png (German)."""
    st = json.loads((OUT / "stats.json").read_text())
    names = {"archive": "Künstler-Stems (archive.org)", "albumdb": "AlbumDB (Indie-Rock)", "mshoxx": "mshoxxDB (elektronisch)", "jazzsamba": "JazzSAMBA (Jazz)", "musdb": "MUSDB (nur 4 Spuren)"}
    rows = [("generierte Tracks", 2.49, 2.25)] + [(f"{n}, {st[k]['songs']} Songs", st[k]["enter_per_min"], st[k]["leave_per_min"]) for k, n in names.items() if k in st]
    fig, ax = plt.subplots(figsize=(7.2, 3.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    y = np.arange(len(rows))
    for off, col, color, label in ((-0.19, 1, JOIN, "kommt dazu"), (0.19, 2, LEAVE, "fällt weg")):
        ax.barh(y + off, [r[col] for r in rows], height=0.34, color=color, label=label)
        for i, r in enumerate(rows):
            ax.text(r[col] + 0.05, i + off, f"{r[col]:.1f}".replace(".", ","), va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Ereignisse pro Minute", color=INK, fontsize=10.5)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.legend(frameon=False, fontsize=10, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    fig.savefig(PLOTS / "overview.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return str(PLOTS / "overview.png")


def main() -> int:
    """CLI entry point."""
    songs = {s["id"]: s for s in json.loads(CATALOG.read_text()) if (LABELS / f"{s['id']}.json").exists()}
    ids = sys.argv[1:]
    if ids == ["overview"]:
        print(overview())
        return 0
    if not ids:  # a fixed random choice, spread over the sources
        rng, by = random.Random(5), {}
        for i, s in songs.items():
            by.setdefault(s["source"], []).append(i)
        for v in by.values():
            rng.shuffle(v)
        while len(ids) < min(10, len(songs)):
            for v in by.values():
                if v and len(ids) < 10:
                    ids.append(v.pop())
    for i in ids:
        print(plot(songs[i]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
