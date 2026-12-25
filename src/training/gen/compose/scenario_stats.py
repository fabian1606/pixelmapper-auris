"""Scenario statistics: for a spec and N seeds (or a generated set), how often does each
scenario really occur, how long and how strong is it - and what do the pattern model's present
targets make of it (README "Scenario controls").

Per scenario:
  tracks      tracks in which it was written / tracks composed for a genre it applies to
  bars, s     median length of an occurrence
  size        median of the occurrence's own strength number (tension strength, dB, factor, ...)
  tension     median of the highest value of the pattern targets' tension curve inside the span
              (`gen.pattern.targets.build_targets`, imported read-only, role-prior salience)
  events      mean number of switch / deviation / enter / leave (/ release) target events at the start of the
              span, strictly inside it, and of releases at its end; median of the largest salience
  skipped     why it was not written where it was chosen

Paired specs: both variants are composed and diffed (pair_check.py).

Usage (repo root):
    $PY src/training/gen/compose/scenario_stats.py --spec spec.json --seeds 20 [--genres house,pop] [--out report.md]
    $PY src/training/gen/compose/scenario_stats.py --set data/gen/c6_scenarios/<family>
    $PY src/training/gen/compose/scenario_stats.py --catalogue          # the catalogue as a markdown table
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from gen.compose import compose
from gen.compose.scenario import ALL, CATALOGUE, load_spec, weights_for
from gen.labels import build_labels

SIZE_KEYS = ("strength", "rise_db", "rise_factor", "rel", "depth", "semitones", "same_groove", "bars_with_change",
             "layers_after", "entry_bars", "period")
EVENTS = ("switch", "deviation", "enter", "leave", "release")


def seed_of(genre: str, index: int, seed_base: int = 1) -> int:
    """Track seed of generate.py."""
    return seed_base * 1_000_000 + ALL.index(genre) * 100_000 + index


def model_view(labels: dict, track_dir: Path | None = None) -> dict | None:
    """What the pattern targets make of a track: tension curve and event frames (None when the
    pattern package cannot be imported). With `track_dir` (a rendered track) the builder gets what
    `pattern/build_targets.py` gives it: the frame labels and the measured layer loudness
    (`layer_levels.npz`), else the role prior."""
    try:
        from gen.pattern.common import EVENTS as EV, FPS, REGS
        from gen.pattern.targets import build_targets
    except Exception:  # the pattern package is another workstream's: statistics work without it
        return None
    T = 1 + int(np.ceil(labels["track"]["n_samples"] / 2)) // 1024
    frames, levels = {"state": np.zeros(T, np.uint8), "section_energy": np.zeros(T, np.float32)}, None
    if track_dir is not None:
        with np.load(track_dir / "frames_hx.npz") as z:
            frames = {k: np.asarray(z[k]) for k in ("state", "section_energy")}
        if (track_dir / "layer_levels.npz").exists():
            with np.load(track_dir / "layer_levels.npz") as z:
                levels = {k: np.asarray(z[k]) for k in ("layer_ids", "rms_db", "peak_db")}
    tg = build_targets(labels, T, frames, levels)
    return {"fps": FPS, "tension": tg["reg"][REGS.index("tension")] / 255.0,
            "events": {e: np.flatnonzero(tg["imp"][EV.index(e)]) for e in EVENTS},
            "salience": {e: tg["imp"][EV.index(e)] / 255.0 for e in EVENTS}}


def occurrences(labels: dict, view: dict | None) -> list[dict]:
    """One row per `scenario` event of a track, with the model view of its span."""
    rows = []
    for e in labels["events"]:
        if e["type"] != "scenario":
            continue
        row = {"name": e["name"], "genre": labels["track"]["genre"], "seed": labels["track"]["seed"], "bars": e["bars"],
               "seconds": e["t_end"] - e["t"], "polarity": e["polarity"], "bar": e["bar"],
               "size": next((e[k] for k in SIZE_KEYS if isinstance(e.get(k), (int, float))), None),
               "size_key": next((k for k in SIZE_KEYS if isinstance(e.get(k), (int, float))), None)}
        if view is not None:
            a, b = int(round(e["t"] * view["fps"])), max(int(round(e["t_end"] * view["fps"])), int(round(e["t"] * view["fps"])) + 1)
            row["tension"] = float(view["tension"][a:b].max()) if b > a else 0.0
            row["tension_end"] = float(view["tension"][max(a, b - 3):b].max())
            # Events at the start of the span (its first bar line or first note), strictly inside it,
            # and the release where it ends.
            row["events"] = {k: int(((f > a + 1) & (f < b - 1)).sum()) for k, f in view["events"].items()}
            row["at_start"] = {k: int(((f >= a - 1) & (f <= a + 1)).sum()) for k, f in view["events"].items()}
            row["release_end"] = int(((view["events"]["release"] >= b - 1) & (view["events"]["release"] <= b + 1)).sum())
            row["salience"] = {k: float(view["salience"][k][max(a - 1, 0):b + 2].max()) for k in EVENTS}
        rows.append(row)
    return rows


def summarize(tracks: list[dict]) -> dict[str, dict]:
    """tracks = [{genre, requested {name: w}, chosen, applied names, skipped, rows}] -> per scenario summary."""
    out: dict[str, dict] = {}
    names = sorted({n for t in tracks for n in t["requested"]} | {r["name"] for t in tracks for r in t["rows"]},
                   key=lambda n: list(CATALOGUE).index(n))
    for name in names:
        scn = CATALOGUE[name]
        rel = [t for t in tracks if t["genre"] in scn.genres and name in t["requested"]]
        rows = [r for t in tracks for r in t["rows"] if r["name"] == name]
        why = Counter(s["reason"] for t in tracks for s in t["skipped"] if s["name"] == name)
        med = lambda xs: round(float(np.median(xs)), 3) if len(xs) else None  # noqa: E731
        sizes = [r["size"] for r in rows if r["size"] is not None]
        out[name] = {
            "family": scn.family, "polarity": scn.polarity, "weight": float(np.mean([t["requested"][name] for t in rel])) if rel else 0.0,
            "tracks": len(rel), "chosen": sum(name in t["chosen"] for t in rel), "written": sum(name in t["applied"] for t in rel),
            "occurrences": len(rows), "bars": med([r["bars"] for r in rows]), "seconds": med([r["seconds"] for r in rows]),
            "size": med(sizes), "size_key": next((r["size_key"] for r in rows if r["size_key"]), None),
            "tension": med([r["tension"] for r in rows if "tension" in r]),
            "tension_p90": round(float(np.percentile([r["tension"] for r in rows if "tension" in r], 90)), 3) if any("tension" in r for r in rows) else None,
            "events": {k: round(float(np.mean([r["events"][k] for r in rows if "events" in r])), 2) for k in EVENTS} if any("events" in r for r in rows) else {},
            "at_start": {k: round(float(np.mean([r["at_start"][k] for r in rows if "at_start" in r])), 2) for k in EVENTS} if any("at_start" in r for r in rows) else {},
            "release_end": round(float(np.mean([r["release_end"] for r in rows if "release_end" in r])), 2) if any("release_end" in r for r in rows) else None,
            "salience": {k: round(float(np.median([r["salience"][k] for r in rows if "salience" in r])), 2) for k in EVENTS} if any("salience" in r for r in rows) else {},
            "skipped": dict(why)}
    return out


def markdown(summary: dict[str, dict], title: str) -> str:
    """Summary as a markdown table."""
    lines = [f"### {title}", "",
             "| scenario | polarity | weight | written / tracks | bars | s | size | model tension (median, p90) | at its start: switch / dev / enter / leave | "
             "inside: switch / dev / enter / leave / release | release at its end | largest salience: switch / dev / enter / leave | skipped |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in summary.items():
        ev = " / ".join(f"{r['events'].get(k, 0):g}" for k in EVENTS) if r["events"] else "-"
        size = f"{r['size']:g} ({r['size_key']})" if r["size"] is not None else "-"
        st = " / ".join(f"{r['at_start'].get(k, 0):g}" for k in EVENTS[:4]) if r["at_start"] else "-"
        sal = " / ".join(f"{r['salience'].get(k, 0):g}" for k in EVENTS[:4]) if r["salience"] else "-"
        lines.append(f"| `{name}` | {r['polarity']} | {r['weight']:.2f} | {r['written']} / {r['tracks']} | {r['bars']} | {r['seconds']} | {size} | "
                     f"{r['tension']} , {r['tension_p90']} | {st} | {ev} | {r['release_end']} | {sal} | "
                     f"{', '.join(f'{k} {v}' for k, v in r['skipped'].items()) or '-'} |")
    return "\n".join(lines) + "\n"


def catalogue_markdown() -> str:
    """The catalogue (scenario.CATALOGUE) as a markdown table."""
    lines = ["| scenario | family | genres | tension? | real practice | how it is written | labels | pattern targets need | pair |", "|---|---|---|---|---|---|---|---|---|"]
    for s in CATALOGUE.values():
        genres = "all" if set(s.genres) == set(ALL) else ", ".join(s.genres)
        lines.append(f"| `{s.name}` | {s.family} | {genres} | {s.polarity} | {s.practice} | {s.how} | {s.labels} | {s.needs} | {'yes' if s.pairable else ''} |")
    return "\n".join(lines) + "\n"


def from_compose(spec: dict, genres: list[str], n: int, seed0: int) -> tuple[list[dict], list[dict]]:
    """Compose n tracks per genre with the spec; returns (track rows, pair check rows)."""
    tracks, pairs = [], []
    for g in genres:
        for i in range(seed0, seed0 + n):
            seed = seed_of(g, i)
            sc = compose(g, seed, scenario=spec, variant="a" if spec.get("pair") else None)
            lab = build_labels(sc)
            m = sc.meta["scenarios"]
            tracks.append({"genre": g, "requested": weights_for(spec, g), "chosen": m["chosen"], "applied": lab["track"]["scenarios"],
                           "skipped": m["skipped"], "rows": occurrences(lab, model_view(lab))})
            if spec.get("pair"):
                from gen.compose.pair_check import diff_scores

                pairs.append({"genre": g, "seed": seed, **diff_scores(sc, compose(g, seed, scenario=spec, variant="b"))})
    return tracks, pairs


def from_set(root: Path) -> list[dict]:
    """Track rows from the labels.json / score.json files of a generated set."""
    tracks = []
    for lp in sorted(root.rglob("*/labels.json")):
        lab = json.loads(lp.read_text())
        if "scenarios" not in lab["track"]:
            continue
        meta = json.loads((lp.parent / "score.json").read_text())["meta"]["scenarios"]
        tracks.append({"genre": lab["track"]["genre"], "requested": meta["requested"], "chosen": meta["chosen"], "applied": lab["track"]["scenarios"],
                       "skipped": meta["skipped"], "rows": occurrences(lab, model_view(lab, lp.parent)), "id": lp.parent.name})
    return tracks


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", help="scenario spec JSON")
    ap.add_argument("--seeds", type=int, default=10, help="tracks per genre (with --spec)")
    ap.add_argument("--seed0", type=int, default=0, help="first track index (as generate.py --start)")
    ap.add_argument("--genres", default="all")
    ap.add_argument("--set", help="generated set: read its labels instead of composing")
    ap.add_argument("--catalogue", action="store_true", help="print the catalogue table and exit")
    ap.add_argument("--out", help="also write the table to this markdown file")
    ap.add_argument("--json", help="also write the raw rows to this JSON file")
    args = ap.parse_args(argv)
    if args.catalogue:
        print(catalogue_markdown())
        return 0
    pairs: list[dict] = []
    if args.set:
        tracks, title = from_set(Path(args.set)), f"set {args.set}"
    else:
        spec = load_spec(args.spec)
        genres = list(ALL) if args.genres == "all" else [g.strip() for g in args.genres.split(",")]
        tracks, pairs = from_compose(spec, genres, args.seeds, args.seed0)
        title = f"spec {args.spec}, {args.seeds} seeds x {', '.join(genres)}"
    text = markdown(summarize(tracks), title)
    if pairs:
        c = Counter("empty" if p.get("empty") else "ok" if p["ok"] else "failed" for p in pairs)
        text += f"\nPairs: {len(pairs)} composed, {dict(c)} (failed = something outside the span differs, see pair_check.py)\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    if args.json:
        Path(args.json).write_text(json.dumps({"tracks": tracks, "pairs": [{k: v for k, v in p.items() if k != "inside"} for p in pairs]}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
