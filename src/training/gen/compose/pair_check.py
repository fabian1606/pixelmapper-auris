"""Check a minimal pair: diff two variants of a track and confirm that nothing but the recorded
span differs (scenario_pairs.py, README "Scenario controls").

`diff_scores(a, b)` compares two `Score`s (or two score.json dicts):
  hard   differences that must not exist: tempo grid, sections, key, layer presets / level / pan,
         a note or an automation value outside the span, a layer missing in one variant although
         it has notes outside the span
  soft   label events outside the span that differ (reported; e.g. a layer_enter at the end of
         the span when a layer stayed out)
  inside what differs inside the span (notes per layer, automation, events) - the point of the pair

Notes are compared by layer on (grid time, pitch, onset time, velocity); a note counts as inside
the span when its grid time lies in [t0, t1). The LENGTH of a note before the span may differ
when the note rings into it (a stop cuts ringing notes). Automation is sampled every 50 ms.

Usage (repo root):
    $PY src/training/gen/compose/pair_check.py --set data/gen/c6_scenarios/pairs   # all *_a / *_b folders
    $PY src/training/gen/compose/pair_check.py --genre house --seed 5 --spec spec.json          # compose both and compare
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

TOL = 1e-6
STEP_S = 0.05  # automation sampling


def _dict(score: Any) -> dict:
    """Score object or score.json dict -> plain dict (as JSON would give it)."""
    return score if isinstance(score, dict) else json.loads(json.dumps(score.to_dict(), default=str))


def _auto(curve: list, t: np.ndarray, default: float) -> np.ndarray:
    """Automation curve sampled at times t."""
    if not curve:
        return np.full(len(t), default)
    return np.interp(t, [p[0] for p in curve], [p[1] for p in curve])


def _events(score: dict) -> list[tuple]:
    """Comparable form of the composer's label events."""
    skip = ("device_id", "id", "strength")  # (device numbering may shift; strength jitter is drawn per device)
    return sorted((round(e["t"], 5), e["type"], json.dumps({k: v for k, v in e.items() if k not in skip + ("t",)}, sort_keys=True, default=str))
                  for e in score["events"] if e["type"] != "scenario")


def diff_scores(a: Any, b: Any) -> dict[str, Any]:
    """Compare two variants of a pair (see module docstring). Returns
    {ok, span, hard: [...], soft: [...], inside: {...}}."""
    a, b = _dict(a), _dict(b)
    pa, pb = a["meta"].get("pair"), b["meta"].get("pair")
    hard: list[str] = []
    soft: list[str] = []
    if not pa or not pb or pa["id"] != pb["id"] or pa["variant"] == pb["variant"]:
        return {"ok": False, "span": None, "hard": ["not two variants of one pair"], "soft": [], "inside": {}}
    if pa["empty"] or pb["empty"] or pa["span"] != pb["span"]:
        same = json.dumps({**a, "meta": None}, sort_keys=True) == json.dumps({**b, "meta": None}, sort_keys=True)
        if pa["empty"] and pb["empty"] and same:
            return {"ok": True, "empty": True, "span": None, "hard": [], "soft": [], "inside": {}}
        return {"ok": False, "span": pa["span"], "hard": ["variants record different spans"], "soft": [], "inside": {}}
    t0, t1 = pa["span"]["t0"], pa["span"]["t1"]
    inside_t = lambda t: t0 - TOL <= t < t1 - TOL  # noqa: E731

    # Global timing and form.
    for key in ("genre", "seed", "sr", "time_signature", "tempo_bpm", "tatum_per_beat", "key"):
        if a[key] != b[key]:
            hard.append(f"{key} differs")
    if len(a["beat_times"]) != len(b["beat_times"]) or not np.allclose(a["beat_times"], b["beat_times"], atol=TOL):
        hard.append("beat grid differs")
    if [(s["name"], s["kind"], s["start_bar"], s["n_bars"]) for s in a["sections"]] != [(s["name"], s["kind"], s["start_bar"], s["n_bars"]) for s in b["sections"]]:
        hard.append("sections differ")
    if abs(a["duration_s"] - b["duration_s"]) > TOL:
        (soft if max(a["duration_s"], b["duration_s"]) - t1 < 20.0 else hard).append("track length differs")
    grid = np.arange(0.0, max(a["duration_s"], b["duration_s"]), STEP_S)
    out_mask = (grid < t0 - 2 * STEP_S) | (grid > t1 + 2 * STEP_S)

    def chord_at(s: dict) -> list:
        """Chord symbol sounding at every grid time outside the span."""
        starts = np.array([c["t"] for c in s["chords"]])
        idx = np.searchsorted(starts, grid[out_mask] + 1e-6) - 1
        return [s["chords"][i]["symbol"] if i >= 0 and grid[out_mask][k] < s["chords"][i]["t_end"] else None for k, i in enumerate(idx)]

    if chord_at(a) != chord_at(b):
        hard.append("chords outside the span differ")

    # Layers: presets, levels, notes, automation.
    la, lb = {l["id"]: l for l in a["layers"]}, {l["id"]: l for l in b["layers"]}
    inside: dict[str, Any] = {"notes": {}, "automation": [], "layers_only_in": {}}
    for lid in sorted(set(la) | set(lb)):
        x, y = la.get(lid), lb.get(lid)
        if x is None or y is None:
            only = x or y
            if any(not inside_t(n["grid_t"]) for n in only["notes"]):
                hard.append(f"{lid}: exists in one variant only but has notes outside the span")
            inside["layers_only_in"][lid] = "a" if y is None else "b"
            inside["notes"][lid] = (len(x["notes"]) if x else 0, len(y["notes"]) if y else 0)
            continue
        if x["instrument"] != y["instrument"]:
            hard.append(f"{lid}: preset differs")
        if (x["gain_db"], x["pan"], x["sidechain"]) != (y["gain_db"], y["pan"], y["sidechain"]):
            hard.append(f"{lid}: level / pan / sidechain differs")
        key = lambda n: (round(n["grid_t"], 5), n["pitch"], round(n["t"], 6), round(n["vel"], 6))  # noqa: E731
        ox, oy = sorted(key(n) for n in x["notes"] if not inside_t(n["grid_t"])), sorted(key(n) for n in y["notes"] if not inside_t(n["grid_t"]))
        if ox != oy:
            hard.append(f"{lid}: {len(set(ox) ^ set(oy))} notes outside the span differ")
        else:  # lengths: only notes that ring into the span may differ
            dx = {key(n): n["dur"] for n in x["notes"]}
            for n in y["notes"]:
                k = key(n)
                if not inside_t(n["grid_t"]) and abs(dx[k] - n["dur"]) > 1e-5 and max(n["t"] + n["dur"], n["t"] + dx[k]) < t0 - 0.02:
                    hard.append(f"{lid}: a note length outside the span differs")
                    break
        nx, ny = [n for n in x["notes"] if inside_t(n["grid_t"])], [n for n in y["notes"] if inside_t(n["grid_t"])]
        if sorted((key(n), round(n["dur"], 5)) for n in nx) != sorted((key(n), round(n["dur"], 5)) for n in ny):
            inside["notes"][lid] = (len(nx), len(ny))
        for prm in sorted(set(x["automation"]) | set(y["automation"])):
            default = 1.0 if prm == "cutoff" else 0.0
            va, vb = _auto(x["automation"].get(prm, []), grid, default), _auto(y["automation"].get(prm, []), grid, default)
            # Automation only matters while the layer sounds (a filter position of a silent layer is inaudible).
            sounds = np.zeros(len(grid), bool)
            for n in x["notes"] + y["notes"]:
                sounds[int(np.ceil(n["t"] / STEP_S)):int((n["t"] + n["dur"] + 0.1) / STEP_S) + 1] = True
            if np.any(np.abs(va - vb)[out_mask & sounds] > 1e-4):
                hard.append(f"{lid}: automation {prm} differs outside the span")
            elif np.any(np.abs(va - vb) > 1e-4):
                inside["automation"].append(f"{lid}.{prm}")

    # Label events of the composer.
    ea, eb = _events(a), _events(b)
    only = sorted(set(ea) ^ set(eb))
    for t, typ, _ in only:
        if not (t0 - 1e-4 <= t <= t1 + 1e-4):
            soft.append(f"event {typ} at {t:.2f} s only in one variant")
    inside["events"] = sorted({typ for t, typ, _ in only if t0 - 1e-4 <= t <= t1 + 1e-4})
    changed = bool(inside["notes"] or inside["automation"] or inside["events"])
    if not changed:
        hard.append("the variants do not differ inside the span")
    return {"ok": not hard, "span": pa["span"], "kind": pa["kind"], "hard": hard, "soft": soft, "inside": inside}


def check_set(root: Path) -> list[dict]:
    """Diff every `<id>_a` / `<id>_b` pair of track folders under `root`."""
    rows = []
    for da in sorted(root.glob("*_a")):
        db = da.with_name(da.name[:-2] + "_b")
        if not (da / "score.json").exists() or not (db / "score.json").exists():
            continue
        res = diff_scores(json.loads((da / "score.json").read_text()), json.loads((db / "score.json").read_text()))
        rows.append({"pair": da.name[:-2], **res})
    return rows


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", help="folder with <id>_a / <id>_b track folders")
    ap.add_argument("--genre")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--spec", help="scenario spec JSON with a 'pair' (with --genre and --seed)")
    args = ap.parse_args(argv)
    if args.set:
        rows = check_set(Path(args.set))
    else:
        from gen.compose import compose

        rows = [{"pair": f"{args.genre}_{args.seed}", **diff_scores(compose(args.genre, args.seed, scenario=args.spec, variant="a"),
                                                                    compose(args.genre, args.seed, scenario=args.spec, variant="b"))}]
    bad = 0
    for r in rows:
        state = "EMPTY" if r.get("empty") else "ok" if r["ok"] else "FAIL"
        bad += not r["ok"]
        sp = r["span"]
        where = f"bars {sp['bar0']}-{sp['bar1']} ({sp['t0']:.1f}-{sp['t1']:.1f} s)" if sp else "-"
        ins = r["inside"]
        print(f"{state:5s} {r['pair']:28s} {r.get('kind', ''):10s} {where:32s} differs in: notes of {len(ins.get('notes', {}))} layers, "
              f"{len(ins.get('automation', []))} automation curves, events {ins.get('events', [])}")
        for h in r["hard"]:
            print(f"        HARD {h}")
        for s in r["soft"][:6]:
            print(f"        soft {s}")
    print(f"{len(rows)} pairs, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
