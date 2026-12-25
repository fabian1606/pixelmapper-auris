"""Summary of all evaluated pattern-model runs: report/summary.md (tables for
the final report / status file) and report/in_domain.png (event F next to its
chance level, for the status page).

Usage (repo root):
    $PY src/training/gen/pattern/summarize.py [--chart-run mix-b]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gen.pattern.common import DATA, EVENTS, REGS, RUNS  # noqa: E402

ORDER = ("gen-a", "mix-b", "real-c", "look-d", "v3-gen", "v3-mix", "v3-mix-long", "v3-base")
NAMES = {"switch": "Pattern switch", "deviation": "Deviation / fill", "enter": "Joins", "leave": "Drops out", "release": "Release"}
# Probe reference on Harmonix test (data/gen/probe/summary.md).
PROBE = {"g2r-100-tracks500 (probe, tiny, 3 heads)": (0.905, 0.774, 0.394), "gen-tracks500 (probe, generated only)": (0.81, 0.55, 0.27)}


def load_runs() -> dict[str, dict]:
    """eval.json of every evaluated run, known ones first."""
    found = {p.parent.name: json.loads(p.read_text()) for p in RUNS.glob("*/eval.json")}
    out = {k: found[k] for k in list(ORDER) + sorted(set(found) - set(ORDER)) if k in found}
    # Cross evaluations (old run on another set's test split): extra rows "<run> on <set>".
    for p in sorted(RUNS.glob("*/eval_v*.json")):
        r = json.loads(p.read_text())
        out[f"{p.parent.name} tested on {r['set']}"] = r
    return out


def tables(runs: dict[str, dict]) -> str:
    """Markdown tables: events, continuous outputs, grid skill."""
    L = ["# Pattern model — results", "", "## In-domain: behaviour changes (generated test split, 51 tracks)", "",
         "F at the allowed delay (threshold tuned on the generated val split); chance = same detections shifted in time "
         "(random / by whole bars). [v1] / [v3] = generated set the run was trained and tested on (different targets: "
         "v3 has the composer tension devices and measured salience, so v1 and v3 rows are not the same test).", "", "| run | " + " | ".join(EVENTS) + " |", "|---|" + "---|" * len(EVENTS)]
    for name, r in runs.items():
        ev = r["gen_test"]["events"]
        name = name if " tested on " in name else f"{name} [{r.get('set', 'v1')}]"
        L.append(f"| {name} | " + " | ".join(f"{ev[e]['f']:.2f} (chance {ev[e]['chance_f']:.2f} / {ev[e]['chance_f_bars']:.2f})" for e in EVENTS) + " |")
    L += ["", "Recall by size of the change (small < 0.2 ≤ mid < 0.5 ≤ big), salience correlation, median delay:", "",
          "| run | type | recall small / mid / big | salience r | delay median / p90 (s) | precision |", "|---|---|---|---|---|---|"]
    for name, r in runs.items():
        for e in EVENTS:
            x = r["gen_test"]["events"][e]
            rec = " / ".join("–" if x[f"recall_{k}"] is None else f"{x[f'recall_{k}']:.2f}" for k in ("small", "mid", "big"))
            L.append(f"| {name} | {e} | {rec} | {x.get('salience_r', float('nan')):.2f} | {x.get('delay_s_median', 0):.2f} / "
                     f"{x.get('delay_s_p90', 0):.2f} | {x['precision']:.2f} |")
    L += ["", "## In-domain: continuous outputs", "", "Correlation r (MAE / MAE of a constant); same1 / same4 / age per bar.", "",
          "| run | " + " | ".join(REGS) + " | fade AUC | state acc (majority) | state macro F1 |", "|---|" + "---|" * (len(REGS) + 3)]
    for name, r in runs.items():
        g = r["gen_test"]
        L.append(f"| {name} | " + " | ".join(f"{g['regs'][k]['r']:.2f} ({g['regs'][k]['mae']:.3f} / {g['regs'][k]['mae_const']:.3f})" for k in REGS)
                 + f" | {g['fade']['auc']:.2f} | {g['state']['acc']:.3f} ({g['state']['majority_share']:.3f}) | {g['state']['macro_f1']:.2f} |")
    L += ["", "Tension before big releases (tension ≥ 0.5 just before; generated test):", "",
          "| run | releases | tension raised before | median lead (bars) | true lead (bars) | lead ≥ 2 bars | lead ≥ 4 bars | false high tension |",
          "|---|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        t = r["gen_test"]["tension"]
        b = t.get("big_releases")
        if b:
            L.append(f"| {name} | {b['n']} | {100 * b['raised_before']:.0f} % | {b['lead_bars_median']:.1f} | {b['true_lead_bars_median']:.1f} | "
                     f"{100 * b['lead_ge_2_bars']:.0f} % | {100 * b['lead_ge_4_bars']:.0f} % | {100 * t['false_high_share']:.2f} % of frames |")
    L += ["", "Tension per genre (r, MAE):", "", "| run | " + " | ".join(sorted(next(iter(runs.values()))["gen_test"]["tension"]["per_genre"])) + " |",
          "|---|" + "---|" * 6]
    for name, r in runs.items():
        pg = r["gen_test"]["tension"]["per_genre"]
        L.append(f"| {name} | " + " | ".join(f"{pg[g]['r']:.2f} ({pg[g]['mae']:.3f})" for g in sorted(pg)) + " |")
    L += ["", "## Grid skill (mean per-track F)", "", "| run | Harmonix test: beat | downbeat | boundary ±0.5 s | ±3 s | generated test: beat | downbeat | boundary ±0.5 s |",
          "|---|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        h, g = r.get("harmonix_test"), r["gen_test"]["grid"]
        hx = " | ".join(f"{h[m]['mean']:.3f}" for m in ("beat_f", "downbeat_f", "boundary_f_05s", "boundary_f_3s")) if h else "– | – | – | –"
        L.append(f"| {name} | {hx} | " + " | ".join(f"{g[m]['mean']:.3f}" for m in ("beat_f", "downbeat_f", "boundary_f_05s")) + " |")
    for name, (b, d, bn) in PROBE.items():
        L.append(f"| {name} | {b:.3f} | {d:.3f} | {bn:.3f} | | | | |")
    return "\n".join(L) + "\n"


def real_table(names: list[str]) -> str:
    """Real-music indirect evidence per run (report/real_<run>_real.json, rate-matched thresholds), incl. the
    behaviours that looked suspicious in round 1."""
    rows = {}
    for n in names:
        p = DATA / "report" / f"real_{n}_real.json"
        if p.exists():
            rows[n] = json.loads(p.read_text())
    if not rows:
        return ""
    L = ["", "## Real music: indirect evidence per run (rate-matched thresholds)", "",
         "| run | marks hit by any change (chance) | events on a mark (chance) | analyzer: enter F (chance) | leave F | release F | switch F "
         "| tension > 0.3 before the analyzer's drops | recordings: share of time in state breakdown | recordings: switches / min "
         "| recordings: tension before marks vs random |", "|---|" + "---|" * 10]
    for n, r in rows.items():
        m, a, p = r["marks"]["types"]["any change"], r["analyzer"]["types"], r["plausibility"]
        td = r["analyzer"]["tension_before_drops"]["max_in_4_bars_before"]
        tb = r["marks"]["tension_before_marks"]
        f = lambda k: f"{a[k]['f']:.2f} ({a[k]['f_chance']:.2f})" if k in a else "–"  # noqa: E731
        L.append(f"| {n} | {m['hit_rate']:.2f} ({m['hit_chance']:.2f}, p {m['hit_p']:.3f}) | {m['precision']:.2f} ({m['precision_chance']:.2f}) | "
                 f"{f('enter')} | {f('leave')} | {f('release')} | {f('switch')} | {sum(x > 0.3 for x in td)} of {len(td)} | "
                 f"{100 * p['recordings']['state_share']['breakdown']:.0f} % | {p['recordings']['events']['switch']['per_min']:.1f} | "
                 f"{tb['mean_before_marks']:.3f} vs {tb['mean_before_random_times']:.3f} |")
    L += ["", "Tension on the 102 real FMA tracks per genre: share of tracks with a peak above 0.4 (share of time above 0.4):", "",
          "| run | house | techno | dnb | hiphop | pop | band | FMA: breakdown share | FMA switches / min |", "|---|" + "---|" * 8]
    for n, r in rows.items():
        g = r["plausibility"]["fma_per_genre"]
        L.append(f"| {n} | " + " | ".join(f"{100 * g[k]['tracks_with_tension_peak']:.0f} % ({100 * g[k]['tension_high_share']:.1f} %)"
                                          for k in ("house", "techno", "dnb", "hiphop", "pop", "band"))
                 + f" | {100 * r['plausibility']['fma']['state_share']['breakdown']:.0f} % | {r['plausibility']['fma']['events']['switch']['per_min']:.1f} |")
    return "\n".join(L) + "\n"


def chart(run: dict, name: str, path) -> None:
    """Bar chart: event F of one run next to its chance level."""
    ev = run["gen_test"]["events"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=110)
    x = range(len(EVENTS))
    ax.bar([i - 0.2 for i in x], [ev[e]["f"] for e in EVENTS], 0.4, label="Modell", color="#3f3f46")
    ax.bar([i + 0.2 for i in x], [max(ev[e]["chance_f"], ev[e]["chance_f_bars"]) for e in EVENTS], 0.4, label="Zufall", color="#c4c4cc")
    ax.set_xticks(list(x))
    ax.set_xticklabels([NAMES[e] for e in EVENTS], fontsize=7)
    ax.set_ylabel("Trefferquote F (1 = perfekt)", fontsize=8)
    ax.set_xlabel(f"Art der Änderung — gebaute Prüf-Tracks, Modell {name}", fontsize=8)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chart-run", default="mix-b")
    args = ap.parse_args(argv)
    runs = load_runs()
    out = DATA / "report"
    out.mkdir(parents=True, exist_ok=True)
    md = tables(runs) + real_table(list(runs))
    (out / "summary.md").write_text(md)
    if args.chart_run in runs:
        chart(runs[args.chart_run], args.chart_run, out / "in_domain.png")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
