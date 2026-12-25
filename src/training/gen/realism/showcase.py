"""Status-page material: one chart and a before/after table for generated sets.

Usage (repo root):
    $PY src/training/gen/realism/showcase.py --sets data/gen/smoke,data/gen/examples_2210 \\
        --labels "erster Stand,Stand 22:10" --out data/gen/bench/showcase

Chart (German labels, for non-experts): per genre the share of PATTERN statistics
of a track that lie outside the range of real music (FMA, same beat tracker on
both sides). Floor = a typical real track (median, whisker to the 95th
percentile), ceiling = the quantised click / loop fakes of the sanity set.
Table: the statistics that moved most between the first and the last set.
All features come from the cache (run realism.py on the sets first).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

from gen.realism import sources as src  # noqa: E402
from gen.realism.bench import CLICK_DIR  # noqa: E402
from gen.realism.dataset import build_rows  # noqa: E402
from gen.realism.extract import extract_all  # noqa: E402
from gen.realism.findings import build  # noqa: E402
from gen.realism.findings_md import meaning  # noqa: E402
from gen.realism.genres import GENRES  # noqa: E402

GENRE_DE = {"house": "House", "techno": "Techno", "dnb": "Drum & Bass", "hiphop": "Hip-Hop", "pop": "Pop", "band": "Band / Rock"}


def load_findings(set_dirs: list[str]) -> dict[str, dict]:
    """Findings (vs FMA and Harmonix) of every set plus the click fakes."""
    refs = []
    for d in set_dirs + [CLICK_DIR]:
        refs += src.discover_gen(d)
    hx_sources, hx_genres = src.harmonix_form_sources(refs), src.harmonix_form_genres(refs)
    refs += src.discover_fma(plausible_only=("dnb",)) + src.discover_harmonix()
    with contextlib.redirect_stdout(io.StringIO()):
        rows = build_rows(refs, extract_all(refs, workers=3))
    names = [os.path.basename(os.path.normpath(d)) for d in set_dirs + [CLICK_DIR]]
    return {n: build(rows, n, list(GENRES), hx_sources, hx_genres) for n in names}


def chart(fd: dict[str, dict], labels: list[str], path: str) -> None:
    """Grouped bars: outlier share of the pattern statistics per genre."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(fd)
    sets, click = names[:-1], names[-1]
    genres = [g for g in GENRES if g in fd[sets[0]]["fma"]["genres"]]
    x = np.arange(len(genres))
    series = [("echte Musik (typischer Song)", "#9aa0a6", None)]
    series += [(lab, col, s) for lab, col, s in zip(labels, ("#f4a261", "#e9c46a", "#2a9d8f"), sets)]
    series.append(("offensichtliche Fälschung (Klick-Loop)", "#c1121f", click))
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=130)
    for i, (lab, col, s) in enumerate(series):
        vals, err = [], []
        for j, g in enumerate(genres):
            o = fd[s or sets[0]]["fma"]["genres"][g]["outliers"]["pattern"]
            if o["n_features"] < 30:  # the beat tracker found no regular bar grid: nothing to measure
                if s == sets[-1]:
                  ax.text(x[j] + (i - (len(series) - 1) / 2) * w, 1.5, "Takt nicht\nerkennbar", rotation=90, ha="center", va="bottom", fontsize=7, color=col)
                vals.append(0.0)
                err.append(0.0)
                continue
            vals.append(100 * (o["real_median"] if s is None else o["gen_median"]))
            err.append(100 * (o["real_p95"] - o["real_median"]) if s is None else 0.0)
        ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=lab, color=col,
               yerr=[np.zeros(len(err)), err] if s is None else None, capsize=2, ecolor="#5f6368")
    ax.set_xticks(x, [GENRE_DE[g] for g in genres], fontsize=9)
    ax.set_ylabel("Anteil auffälliger Muster-Merkmale (%)", fontsize=10)
    ax.set_xlabel("Genre  (grauer Strich: bis hierhin reichen 95 % der echten Songs)", fontsize=9)
    ax.set_title("Wie stark fallen erzeugte Tracks unter echten Songs auf?\nniedriger = unauffälliger", fontsize=11)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    ax.set_ylim(0, max(100, ax.get_ylim()[1]) if False else ax.get_ylim()[1] * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(path)


def detection_chart(tag: str, set_name: str, path: str, min_features: int = 30) -> None:
    """Two panels (vs FMA, vs Harmonix): held-out detection rate of the generated set per
    genre between the floor (real vs real) and the ceiling (click / loop fakes) of the
    sanity report; a tick marks the 95 % chance level of the generated comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rep = json.load(open(os.path.join(src.BENCH_DIR, tag, "report.json")))["comparisons"]
    san = json.load(open(os.path.join(src.BENCH_DIR, "sanity", "report.json")))["comparisons"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=130, sharey=True)
    for ax, ref, title in zip(axes, ("fma", "harmonix"), ("gegen FMA (freie Musik, 480 Songs)", "gegen Harmonix (Charts, 881 Songs)")):
        rows = (("echt gegen echt (Untergrenze)", "#9aa0a6", san[f"{ref}_a|{ref}_b"]),
                ("erzeugte Tracks", "#2a9d8f", rep[f"{set_name}|{ref}"]),
                ("Klick-Loop-Fälschung (Obergrenze)", "#c1121f", san[f"click|{ref}"]))
        x = np.arange(len(GENRES))
        for i, (lab, col, comp) in enumerate(rows):
            for j, g in enumerate(GENRES):
                d = comp["genres"].get(g, {}).get("discrim") or {}
                xpos = x[j] + (i - 1) * 0.27
                if "best_accuracy" not in d or d.get("n_features", 0) < min_features:
                    ax.text(xpos, 0.51, "nicht messbar", rotation=90, ha="center", va="bottom", fontsize=6.5, color=col)
                    continue
                ax.bar(xpos, d["best_accuracy"], 0.27, color=col, label=lab if j == 0 else None)
                if i == 1 and d.get("null"):
                    ax.plot([xpos - 0.13, xpos + 0.13], [d["null"]["p95"]] * 2, color="black", lw=1.5,
                            label="Zufallsgrenze bei 10 Tracks" if j == 0 else None)
        ax.axhline(0.5, color="#5f6368", lw=0.8, ls=":")
        ax.set_xticks(x, [GENRE_DE[g].replace(" / ", "/\n").replace(" & ", "\n& ") for g in GENRES], fontsize=8)
        ax.set_ylim(0.4, 1.02)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Genre", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Erkennungsquote (0,5 = nicht unterscheidbar)", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), fontsize=8, frameon=False, ncol=4, loc="lower center")
    fig.suptitle("Wie oft erkennt ein Klassifikator die erzeugten Tracks?", fontsize=11)
    fig.patch.set_facecolor("white")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path)


def before_after(fd: dict[str, dict], a: str, b: str, top: int = 8) -> str:
    """Markdown: per genre the outlier shares and the statistics that moved most (vs FMA)."""
    L = [f"# Before / after: `{a}` -> `{b}` (vs FMA, one generated track per genre unless noted)", "",
         "z = (generated - real median) / real robust SD; floor = 95 % of abs(z) among real tracks. "
         "With one track per genre every row is a hint (see FINDINGS.md section 1).", ""]
    for g, ga in fd[a]["fma"]["genres"].items():
        gb = fd[b]["fma"]["genres"].get(g)
        if not gb:
            continue
        oa, ob = ga["outliers"], gb["outliers"]
        L += [f"## {g}", "", "share of statistics outside the real 5-95 % band: " + "; ".join(
            f"{k} {oa[k]['gen_median']:.0%} -> {ob[k]['gen_median']:.0%} (real median {ob[k]['real_median']:.0%}, 95 % {ob[k]['real_p95']:.0%})"
            for k in ("pattern", "production") if k in oa and k in ob), ""]
        fa = {f["feature"]: f for f in ga["features"]}
        fb = {f["feature"]: f for f in gb["features"]}
        rows = []
        for k in set(fa) & set(fb):
            ra, rb = abs(fa[k]["z"]) / max(fa[k]["z95"], 1e-6), abs(fb[k]["z"]) / max(fb[k]["z95"], 1e-6)
            if max(ra, rb) >= 1.0:  # beyond the real floor before or after
                rows.append((rb - ra, k, fa[k], fb[k]))
        rows.sort(key=lambda t: t[0])
        pick = rows[:top] + [r for r in rows[-top:] if r[0] > 0 and r not in rows[:top]]
        L += ["| statistic | group | meaning | before: value (z) | after: value (z) | floor | real median | change |", "|---|---|---|---|---|---|---|---|"]
        for d, k, x, y in pick:
            L.append(f"| `{k}` | {x['group']} | {meaning(k)} | {x['gen']:.3g} ({x['z']:+.1f}) | {y['gen']:.3g} ({y['z']:+.1f}) | {y['z95']:.1f} | "
                     f"{y['real_med']:.3g} | {'closer' if d < 0 else 'FURTHER'} |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", required=True, help="comma list of generated set dirs (oldest first)")
    ap.add_argument("--labels", required=True, help="comma list of German legend labels, one per set")
    ap.add_argument("--out", required=True, help="output dir (chart.png, before_after.md, showcase.json)")
    ap.add_argument("--detect", default=None, help="benchmark tag of the LAST set: also writes detection.png from its report.json")
    args = ap.parse_args()
    dirs = [d for d in args.sets.split(",") if d]
    fd = load_findings(dirs)
    os.makedirs(args.out, exist_ok=True)
    chart(fd, args.labels.split(","), os.path.join(args.out, "chart.png"))
    names = list(fd)
    if len(dirs) >= 2:
        with open(os.path.join(args.out, "before_after.md"), "w") as fh:
            fh.write(before_after(fd, names[0], names[len(dirs) - 1]))
    with open(os.path.join(args.out, "showcase.json"), "w") as fh:
        json.dump(fd, fh, default=float)
    if args.detect:
        detection_chart(args.detect, names[len(dirs) - 1], os.path.join(args.out, "detection.png"))
    print(f"written {args.out}/chart.png")


if __name__ == "__main__":
    main()
