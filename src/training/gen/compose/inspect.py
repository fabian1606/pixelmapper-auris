"""Text dump of a composed track for musical sanity checks.

Usage (repo root):
    $PY src/training/gen/compose/inspect.py --genre house --seed 1 [--bars 2] [--events]

Prints the template parameters, the arrangement (sections x layers, '#' =
layer plays in that section, '+' = only in part of it), chords per section,
and for the first bar(s) of every section each layer as a grid
(16 columns per 4/4 bar: X accent, x normal, g ghost, digits = number of
simultaneous notes for chords; '|' marks beats).
"""

import os
import sys

# This file is named like the stdlib module `inspect`: drop its own folder from
# the import path (Python puts the script folder first) before anything imports it.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
sys.modules.pop("inspect", None)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse

from gen.compose import compose


def _grid_line(score, layer, bar: int, steps: int) -> str:
    """One bar of a layer as characters on a `steps` grid (by grid_t)."""
    bt = score.beat_times
    bpb = score.time_signature[0] if score.time_signature != (6, 8) else 2
    b0 = bar * bpb
    if b0 + bpb >= len(bt):
        return ""
    t0, t1 = bt[b0], bt[b0 + bpb] if b0 + bpb < len(bt) else score.meta["grid_end"]
    cells = [[] for _ in range(steps)]
    for n in layer.notes:
        if t0 - 1e-6 <= n.grid_t < t1 - 1e-6:
            k = int(round((n.grid_t - t0) / (t1 - t0) * steps))
            cells[min(k, steps - 1)].append(n)
    out = []
    per_beat = steps // bpb
    for i, c in enumerate(cells):
        if i and i % per_beat == 0:
            out.append("|")
        if not c:
            out.append(".")
        elif len(c) > 1 and layer.role not in ("kick", "snare"):
            out.append(str(min(9, len(c))))
        else:
            tags = c[0].tags
            out.append("X" if "accent" in tags else "g" if "ghost" in tags else "x")
    return "".join(out)


def main() -> None:
    """CLI entry."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--genre", default="house")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bars", type=int, default=1, help="bars shown per section")
    ap.add_argument("--events", action="store_true", help="also list label events")
    ap.add_argument("--form", choices=["auto", "rules", "skeleton"], default=None,
                    help="form source: real song skeletons (auto, default for pop / hiphop / band) or the rules")
    a = ap.parse_args()
    s = compose(a.genre, a.seed, form=a.form)
    m = s.meta
    tp = m["template"]
    print(f"{s.genre} seed {s.seed}: {s.tempo_bpm:.1f} BPM {s.time_signature} {s.key['name']}, "
          f"{s.duration_s / 60:.2f} min, {m['n_bars']} bars, drums={tp['drum_style']} feel={tp['feel']} "
          f"swing={tp['swing']:.3f} live={m.get('live_drums')} gmd={m.get('gmd_grooves', {})}")
    fm = m["form"]
    print("form:", f"Harmonix skeleton {fm['skeleton_id']} ({fm['skeleton_genre']}, {fm['skeleton_bpm']:.0f} BPM, "
          f"jitter x{fm['tempo_jitter']:.3f}, bars x{fm['bar_multiplier']}): {fm['skeleton_form']}"
          if fm["source"] == "harmonix" else f"rules ({fm.get('fallback', fm['mode'])})")
    print("progressions:", {k: f"{v} ({tp['bars_per_chord'][k]:g} bar/chord)" for k, v in tp["progs"].items()})
    lids = [lay.id for lay in s.layers]
    w = max(len(x) for x in lids)
    print("\nARRANGEMENT")
    header = " " * (w + 1) + " ".join(f"{sec['name'][:5]:>5}" for sec in m["sections_plan"])
    print(header)
    print(" " * (w + 1) + " ".join(f"{sec['n_bars']:>5}" for sec in m["sections_plan"]))
    print(" " * (w + 1) + " ".join(f"{sec['state'][:5]:>5}" for sec in m["sections_plan"]))
    for lid in lids:
        on = m["facets"][lid]["on"]
        row = []
        for sec in m["sections_plan"]:
            seg = on[sec["start_bar"]:sec["start_bar"] + sec["n_bars"]]
            row.append("    #" if all(seg) else "    +" if any(seg) else "    .")
        print(f"{lid:<{w}} " + " ".join(row))
    print("\nCHORDS")
    for sec in m["sections_plan"]:
        t0 = s.sections[[x.start_bar for x in s.sections].index(sec["start_bar"])].t_start
        t1 = t0 + 1e9
        syms = [c["symbol"] for c in s.chords if t0 - 1e-6 <= c["t"] < t1][:8]
        print(f"  {sec['name']:<10} {' '.join(syms)}")
    bpb = s.time_signature[0] if s.time_signature != (6, 8) else 2
    steps = 16 if bpb == 4 else 12
    print("\nPATTERNS (first bar(s) of each section)")
    for sec in m["sections_plan"]:
        print(f"-- {sec['name']} (bar {sec['start_bar']}, {sec['n_bars']} bars, phrase {sec['phrase_len']}, "
              f"flags {sec['flags']})")
        for k in range(a.bars):
            bar = sec["start_bar"] + k
            for lay in s.layers:
                line = _grid_line(s, lay, bar, steps)
                if line.strip(".|"):
                    f = m["facets"][lay.id]
                    print(f"   {lay.id:<{w}} {line}  r={f['rhythm'][bar]} dev={f['dev'][bar]}")
    if a.events:
        print("\nEVENTS")
        for e in s.events:
            print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()})
    print("\nprinciples:", [(p["type"], p["layers"], len(p["bars"])) for p in m["principles"]])


if __name__ == "__main__":
    main()
