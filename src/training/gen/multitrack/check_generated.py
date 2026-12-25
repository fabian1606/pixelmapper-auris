"""How right are the label rules? Generated tracks with stems have exact labels: compare.

The rules see what they see on real songs: stems as audio, beats tracked in the mix by beat_this.
Reference: pattern/targets.bar_changes (joins, drop-outs, switches, deviations with measured salience).
Tracks are rendered once with
  $PY src/training/gen/generate.py --out data/gen/multitrack/check_gen --per-genre 3 --seed-base 77 --workers 1

Usage (repo root): $PY src/training/gen/multitrack/check_generated.py [--per-track]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np

from gen.multitrack.activity import make_grid
from gen.multitrack.common import OUT, write_json
from gen.multitrack.label import label_song
from gen.multitrack.stem_features import extract
from gen.pattern.targets import bar_changes

CHECK = OUT / "check_gen"
TYPES = ("enter", "leave", "switch", "fill")


def prepare(d) -> tuple[dict, dict]:
    """Features and tracked beats of one generated track (cached next to it)."""
    f, b = d / "stem_features.npz", d / "tracked_beats.json"
    if not f.exists():
        extract([{"id": p.stem, "group": {"vocal": "vocals"}.get(p.stem.split(".")[0], p.stem.split(".")[0]), "paths": [str(p)]} for p in sorted((d / "stems").glob("*.flac"))], f)
    if not b.exists():
        import librosa

        from gen.realism.beats import track_beats

        y, _ = librosa.load(d / "mix.flac", sr=22050, mono=True)
        beats, down, _ = track_beats(y, 22050)
        write_json(b, {"beats": beats.tolist(), "downbeats": down.tolist(), "dur": len(y) / 22050})
    with np.load(f) as z:
        feat = {k: z[k] for k in z.files}
    feat["groups"] = np.array(["lead" if str(i).endswith(".lead") and not str(i).startswith("vocal") else g for i, g in zip(feat["ids"], feat["groups"])])
    return feat, json.loads(b.read_text())


def drum_fills(lab: dict, dev: dict) -> dict:
    """The deviations whose bar holds a fill, roll or hole of the drums (the only ones the rules look for)."""
    group = {la["id"]: la["group"] for la in lab["layers"]}
    bars = {e["bar"] for e in lab["events"] if e["type"] == "deviation" and group.get(e.get("layer")) == "drums" and set(e.get("kinds", [])) & {"fill", "roll", "omit", "ending"}}
    return {b: v for b, v in dev.items() if b in bars}


def match(ref: list[float], est: list[float], tol: float) -> list[tuple[int, int]]:
    """One-to-one matches (closest first)."""
    c = sorted((abs(r - e), i, j) for i, r in enumerate(ref) for j, e in enumerate(est) if abs(r - e) <= tol)
    ui, uj, out = set(), set(), []
    for _, i, j in c:
        if i not in ui and j not in uj:
            ui.add(i), uj.add(j), out.append((i, j))
    return out


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-track", action="store_true")
    ap.add_argument("--part", choices=("all", "tune", "test"), default="all", help="tune = first track of each genre, test = the others")
    args = ap.parse_args()
    tot = {(e, k): [0, 0, 0, [], 0] for e in TYPES for k in ("all", "big")}
    sal_pairs, minutes = {e: [] for e in TYPES}, 0.0
    for d in sorted(p.parent for p in CHECK.glob("*/labels.json")):
        first = d.name.endswith("0000")
        if (args.part == "tune" and not first) or (args.part == "test" and first):
            continue
        feat, bt = prepare(d)
        lab = json.loads((d / "labels.json").read_text())
        with np.load(d / "layer_levels.npz") as z:
            ref = bar_changes(lab, {k: z[k] for k in z.files})
        est = label_song(feat, make_grid(bt["beats"], bt["downbeats"], bt["dur"]))
        ref["fill"], est["fill"] = drum_fills(lab, ref["deviation"]), est["deviation"]
        minutes += bt["dur"] / 60
        bar = float(np.median(np.diff([b["t"] for b in lab["bars"]])))
        for e in TYPES:
            R, E = sorted(ref[e].values()), [(x["t"], x["sal"]) for x in est[e]]
            m = match([r[0] for r in R], [x[0] for x in E], {"enter": 0.6, "leave": 0.8, "switch": 1.1, "fill": 0.8}[e] * bar)
            sal_pairs[e] += [(R[i][1], E[j][1]) for i, j in m]
            for k, lim in (("all", 0.0), ("big", 0.2)):
                t = tot[e, k]
                t[0] += len({i for i, _ in m if R[i][1] >= lim})
                t[1] += sum(r[1] >= lim for r in R)
                t[2] += sum(x[1] >= lim for x in E)
                t[4] += len({j for _, j in m if E[j][1] >= lim})
                t[3] += [E[j][0] - R[i][0] for i, j in m if R[i][1] >= lim]
            if args.per_track:
                hr, he = {i for i, _ in m}, {j for _, j in m}
                print(f"{d.name[:14]:14s} {e:9s} ref {len(R):3d} est {len(E):3d} hit {len(m):3d} | missed {[(round(R[i][0], 1), round(R[i][1], 2)) for i in range(len(R)) if i not in hr][:7]} "
                      f"| extra {[(x[0], x[1]) for j, x in enumerate(E) if j not in he][:7]}")
    res = {"minutes": round(minutes, 1)}
    for (e, k), (h, n, m, off, right) in tot.items():
        # "big" = salience >= 0.2: recall of the big references, precision of the marks that call themselves big
        res[f"{e}.{k}"] = {"recall": round(h / max(n, 1), 3), "precision": round(right / max(m, 1), 3), "ref": n, "est": m,
                           "offset_median_s": round(float(np.median(off)), 3) if off else None, "offset_p10_p90": [round(float(q), 2) for q in np.quantile(off, [0.1, 0.9])] if off else None}
        print(e, k, res[f"{e}.{k}"])
    for e in TYPES:
        if len(sal_pairs[e]) > 5:
            a = np.array(sal_pairs[e])
            res[f"{e}.salience_r"] = round(float(np.corrcoef(a.T)[0, 1]), 3)
            print(e, "salience: r", res[f"{e}.salience_r"], "median reference / measured", np.median(a, 0).round(2))
    write_json(OUT / f"check_generated_{args.part}.json", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
