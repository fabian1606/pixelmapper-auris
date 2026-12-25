"""Report on the tension target: how much tension material the generated sets
contain per genre (active set next to the other one), how it relates to the
gradual-change events, and example curves against their labels (PNG for the
status page).

Reads the side-car json files of build_targets.py and a few labels.json.
Outputs in data/gen/pattern/report/: tension_<set>.md, tension_examples_<set>.png.

Usage (repo root):
    $PY src/training/gen/pattern/tension_report.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gen.pattern.common import DATA, EVENTS, FPS, GEN_SETS, GEN_TRACKS, REGS, SET, TARGETS  # noqa: E402
from gen.pattern.tension import is_rising  # noqa: E402

GENRES = ("house", "techno", "dnb", "hiphop", "pop", "band")
EXAMPLES = ("house", "pop", "hiphop", "band")  # one example track per genre: the one with the median amount of tension
DEVICE_COLOR = {"build": "#c9c9c9", "riser": "#e0a23c", "roll": "#d9534f", "sweep": "#f0d264", "hpf": "#6aa6d8",
                "cutoff": "#8fc98f", "velocity": "#b58ad6", "gain_db": "#9a9a9a", "register": "#7fb7b0", "fill": "#333333"}
COMPOSER_COLOR = "#2f7fd9"  # composer devices (pop / hip-hop / band); holds are drawn dashed


def genre_table(rows: list[dict]) -> tuple[str, dict]:
    """Markdown table of the tension material per genre + raw numbers."""
    by = defaultdict(list)
    for r in rows:
        by[r["genre"]].append(r)
    lines = ["| genre | tracks | time with tension > 0 | time with tension > 0.4 | build-up sections / track | build lengths (bars) "
             "| fills counted as tension / track | other rising ramps / track | composer devices / track (ramp / hold) | device spans in bars (≤1 / 2 / 4 / 8+) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    raw = {}
    for g in GENRES:
        rs = by.get(g, [])
        if not rs:
            continue
        builds = [d["bars"] for r in rs for d in r["devices"] if d["kind"] == "build"]
        fills = sum(1 for r in rs for d in r["devices"] if d["kind"] == "fill")
        comp = [d for r in rs for d in r["devices"] if d.get("composer")]
        ramps = sum(1 for r in rs for d in r["devices"] if d["kind"] not in ("build", "fill") and not d.get("composer"))
        holds = sum(1 for d in comp if d.get("shape") == "hold")
        spans = Counter("≤1" if d["bars"] < 1.5 else "2" if d["bars"] < 3 else "4" if d["bars"] < 6 else "8+" for d in comp)
        lens = Counter(int(round(b)) for b in builds)
        raw[g] = {"tracks": len(rs), "tension_share": float(np.mean([r["tension_share"] for r in rs])),
                  "tension_share_high": float(np.mean([r["tension_share_high"] for r in rs])),
                  "builds_per_track": len(builds) / len(rs), "build_lengths": dict(sorted(lens.items())),
                  "fills_per_track": fills / len(rs), "ramps_per_track": ramps / len(rs),
                  "composer_devices_per_track": len(comp) / len(rs), "composer_holds_per_track": holds / len(rs),
                  "composer_kinds": dict(Counter(d["kind"] for d in comp).most_common())}
        x = raw[g]
        lines.append(f"| {g} | {len(rs)} | {100 * x['tension_share']:.0f} % | {100 * x['tension_share_high']:.1f} % | "
                     f"{x['builds_per_track']:.1f} | {', '.join(f'{k}: {v}' for k, v in sorted(lens.items())) or '–'} | "
                     f"{x['fills_per_track']:.1f} | {x['ramps_per_track']:.1f} | {x['composer_devices_per_track']:.1f} "
                     f"({(len(comp) - holds) / len(rs):.1f} / {holds / len(rs):.1f}) | "
                     + " / ".join(str(spans.get(k, 0)) for k in ("≤1", "2", "4", "8+")) + " |")
    return "\n".join(lines), raw


def gradual_overlap(ids: list[str]) -> dict:
    """How the labels' gradual changes relate to tension: share of gradual
    events that rise (= tension devices) vs fall (= `fade`), by count and by time."""
    n = Counter()
    secs = Counter()
    for tid in ids:
        lab = json.loads((GEN_TRACKS / tid / "labels.json").read_text())
        for e in lab["events"]:
            if e["type"] == "gradual_start" and "device_id" not in e:
                k = "rising" if is_rising(e) else "falling"
                n[k] += 1
                secs[k] += e["t_end"] - e["t"]
    tot_n, tot_s = sum(n.values()), sum(secs.values())
    return {"events": dict(n), "rising_share_events": n["rising"] / max(tot_n, 1), "rising_share_time": secs["rising"] / max(tot_s, 1e-9)}


def plot_examples(rows: list[dict], path) -> list[str]:
    """One panel per example track: tension curve, device spans, section names, release events."""
    picks = []
    for g in EXAMPLES:
        cands = sorted((r for r in rows if r["genre"] == g), key=lambda r: r["track"])
        # A track with a typical amount of tension for its genre (median).
        cands.sort(key=lambda r: r["tension_share"])
        if cands:
            picks.append(cands[len(cands) // 2])
    fig, axes = plt.subplots(len(picks), 1, figsize=(8, 2.1 * len(picks)), dpi=110)
    for ax, r in zip(axes, picks):
        with np.load(TARGETS / f"{r['track']}.npz") as z:
            ten = z["reg"][REGS.index("tension")] / 255.0
            rel = z["imp"][EVENTS.index("release")]
        lab = json.loads((GEN_TRACKS / r["track"] / "labels.json").read_text())
        t = np.arange(ten.size) / FPS
        order = list(DEVICE_COLOR)
        kinds = sorted({d["kind"] for d in r["devices"]}, key=lambda k: (order.index(k) if k in order else 99, k))
        for row, kind in enumerate(kinds):
            for d in r["devices"]:
                if d["kind"] == kind:
                    y = -0.12 - 0.09 * row
                    ax.plot([d["t0"], d["t1"]], [y, y], color=DEVICE_COLOR.get(kind, COMPOSER_COLOR), lw=4, solid_capstyle="butt",
                            ls=(0, (1, 0.6)) if d.get("shape") == "hold" else "-")
            ax.text(t[-1] * 1.005, -0.12 - 0.09 * row, kind.replace("_db", ""), fontsize=6, va="center")
        ax.fill_between(t, 0, ten, color="#d9534f", alpha=0.55, lw=0)
        ax.plot(t, ten, color="#a02c28", lw=0.8)
        f = np.nonzero(rel)[0]
        ax.scatter(f / FPS, rel[f] / 255.0, s=10 + 60 * rel[f] / 255.0, marker="v", color="#1f4e8c", zorder=3)
        for s in lab["sections"]:
            ax.axvline(s["t_start"], color="#888", lw=0.5)
            ax.text(s["t_start"] + 0.5, 1.02, s["kind"], fontsize=6, color="#333")
        ax.set_ylim(-0.12 - 0.09 * len(kinds), 1.12)
        ax.set_xlim(0, t[-1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("Tension 0–1", fontsize=7)
        ax.set_title(f"{r['track']} ({r['genre']})", fontsize=8, loc="left", pad=10)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Zeit (s) — rote Fläche: Tension, Balken darunter: Auslöser (blau = neue Mittel für Pop / Hip-Hop / Band), Dreiecke: Auflösung", fontsize=7)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return [r["track"] for r in picks]


def load_rows(set_name: str) -> list[dict]:
    """Side-car rows of one set's targets (empty when the set was not built)."""
    folder = GEN_SETS[set_name][2]
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json")) if p.name != "stats.json"]


def main() -> int:
    """Writes report/tension_<set>.md / .json and report/tension_examples_<set>.png for the active set."""
    out = DATA / "report"
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(SET)
    table, raw = genre_table(rows)
    overlap = gradual_overlap([r["track"] for r in rows][::3])
    picks = plot_examples(rows, out / f"tension_examples_{SET}.png")
    kinds = Counter(d["kind"] for r in rows for d in r["devices"])
    md = [f"# Tension target: material in the generated set {SET}", "", table, "",
          f"Devices in the whole set: {dict(kinds.most_common())}", "",
          f"Gradual-change events without a composer device: {overlap['events']} (every third track) — "
          f"{100 * overlap['rising_share_events']:.0f} % of the events and {100 * overlap['rising_share_time']:.0f} % of their time rise "
          "and are tension devices; the falling rest is the `fade` target.", "", f"Examples: {', '.join(picks)} -> tension_examples_{SET}.png", ""]
    res = {"set": SET, "genres": raw, "gradual": overlap, "devices": dict(kinds)}
    for other in GEN_SETS:
        orows = load_rows(other) if other != SET else []
        if orows:
            otable, oraw = genre_table(orows)
            md += [f"## For comparison: set {other} (as its targets were built)", "", otable, ""]
            res[f"genres_{other}"] = oraw
    (out / f"tension_{SET}.md").write_text("\n".join(md))
    (out / f"tension_{SET}.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
