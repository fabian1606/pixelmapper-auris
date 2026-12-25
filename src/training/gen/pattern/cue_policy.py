"""J3: one cue policy at a fixed cue budget (generated data; nothing selected on the test split).

A policy turns the model's heads into ONE stream of cues (causal streaming decoder, emission
times). Compared, for the head sets enter / enter + release / all four (switch, enter, leave, release):
    ungated    every cue of the chosen heads at the default thresholds
    gate       enter and release cues need a predicted salience >= 0.3 (other heads untouched)
    cooldown   a shared 1 s cooldown across the chosen heads (after any cue, none for 1 s)
    threshold  control: no gate, instead all thresholds raised by one common offset
All variants are brought to the SAME cue budget — the cues per minute of the gated policy of
that head set on the VAL split — by one common threshold offset fitted on val (the gate keeps its
0.3, the offset moves the thresholds around it). The offsets are then frozen and everything
below is measured on the TEST split.

A cue is correct when it matches a true event of its own type one-to-one inside that type's
allowed-delay window (common.LATE_S). Reported: cues per minute, precision, recall of all
references and of those with true salience >= 0.2 and >= 0.5, precision by predicted-salience
bucket (all detections, matched or not), median delay.

Writes report/cue_policy_<run>.json / .md.

Usage (repo root):
    $PY src/training/gen/pattern/cue_policy.py --run v3-mix-long
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np

from gen.pattern.common import CHANNELS, DATA, EVENTS, FPS, GEN_MEL_CACHE, RUNS, SET, TARGETS
from gen.pattern.decode import match_event, stream_events
from gen.pattern.infer import load_pred, pred_path

HEAD_SETS = {"enter": ("enter",), "enter + release": ("enter", "release"), "all four": ("switch", "enter", "leave", "release")}
GATED = ("enter", "release")
GATE = 0.3
SHARED_COOLDOWN_S = 1.0
OFFSETS = [round(x, 3) for x in np.arange(-0.4, 0.401, 0.025)]
BUCKETS = (("<0.2", 0.0, 0.2), ("0.2-0.3", 0.2, 0.3), ("0.3-0.5", 0.3, 0.5), (">=0.5", 0.5, 9.0))


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


def load_split(run: str, split: str) -> list[dict]:
    """Predictions and truth of one generated split: [{prob, imp, minutes}]."""
    out = []
    for n in json.loads((GEN_MEL_CACHE / "splits.json").read_text())[split]:
        if pred_path(run, n).exists():
            prob = load_pred(run, n)
            with np.load(TARGETS / f"{n}.npz") as z:
                out.append({"prob": prob, "imp": z["imp"][:, : prob.shape[1]], "minutes": prob.shape[1] / FPS / 60})
    return out


def cues(track: dict, heads: tuple[str, ...], thr: dict, offset: float, variant: str) -> list[tuple[int, str, float]]:
    """The cue stream of one track under a policy: [(emission frame, head, predicted salience)]."""
    out = []
    for e in heads:
        emit, peak = stream_events(track["prob"][ch(e)], min(0.98, max(0.02, thr[e] + offset)))
        sal = track["prob"][ch(f"sal.{e}")][peak]
        for f, s in zip(emit, sal):
            if variant == "gate" and e in GATED and s < GATE:
                continue
            out.append((int(f), e, float(s)))
    out.sort()
    if variant == "cooldown":
        kept, last = [], -10**9
        for c in out:
            if c[0] - last >= int(round(SHARED_COOLDOWN_S * FPS)):
                kept.append(c)
                last = c[0]
        out = kept
    return out


def rate(tracks: list[dict], heads: tuple[str, ...], thr: dict, offset: float, variant: str) -> float:
    """Cues per minute of a policy on a set of tracks."""
    return sum(len(cues(t, heads, thr, offset, variant)) for t in tracks) / sum(t["minutes"] for t in tracks)


def fit_offset(tracks: list[dict], heads: tuple[str, ...], thr: dict, variant: str, budget: float) -> float:
    """The common threshold offset at which the policy fires closest to the budget (on these tracks)."""
    return min(OFFSETS, key=lambda o: abs(rate(tracks, heads, thr, o, variant) - budget))


def measure(tracks: list[dict], heads: tuple[str, ...], thr: dict, offset: float, variant: str) -> dict:
    """Precision / recall of a policy's cue stream (see module docstring)."""
    n_cues = n_ok = n_ref = n_hit = 0
    ref_sal: list[float] = []
    ref_hit: list[bool] = []
    est_sal: list[float] = []
    est_ok: list[bool] = []
    delays: list[int] = []
    for t in tracks:
        stream = cues(t, heads, thr, offset, variant)
        for e in heads:
            imp = t["imp"][EVENTS.index(e)]
            ref = np.nonzero(imp)[0]
            mine = [(f, s) for f, h, s in stream if h == e]
            est = np.array([f for f, _ in mine], np.int64)
            pairs = match_event(e, ref, est)
            ok = np.zeros(est.size, bool)
            hit = np.zeros(ref.size, bool)
            for r, k in pairs:
                ok[k], hit[r] = True, True
                delays.append(int(est[k] - ref[r]))
            n_cues, n_ok, n_ref, n_hit = n_cues + est.size, n_ok + int(ok.sum()), n_ref + ref.size, n_hit + int(hit.sum())
            ref_sal += (imp[ref] / 255.0).tolist()
            ref_hit += hit.tolist()
            est_sal += [s for _, s in mine]
            est_ok += ok.tolist()
    rs, rh, es, eo = np.array(ref_sal), np.array(ref_hit, bool), np.array(est_sal), np.array(est_ok, bool)
    minutes = sum(t["minutes"] for t in tracks)
    return {"cues_per_min": round(n_cues / minutes, 2), "precision": round(n_ok / max(n_cues, 1), 3), "recall": round(n_hit / max(n_ref, 1), 3),
            "recall_sal_ge_0.2": round(float(rh[rs >= 0.2].mean()), 3) if (rs >= 0.2).any() else None,
            "recall_sal_ge_0.5": round(float(rh[rs >= 0.5].mean()), 3) if (rs >= 0.5).any() else None,
            "n_ref": n_ref, "n_ref_ge_0.5": int((rs >= 0.5).sum()), "correct_cues_per_min": round(n_ok / minutes, 2),
            "wrong_cues_per_min": round((n_cues - n_ok) / minutes, 2),
            "delay_median_s": round(float(np.median(delays)) / FPS, 3) if delays else None,
            "precision_by_predicted_salience": {name: {"n": int(((es >= a) & (es < b)).sum()),
                                                       "precision": round(float(eo[(es >= a) & (es < b)].mean()), 3) if ((es >= a) & (es < b)).any() else None}
                                                for name, a, b in BUCKETS}}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    thr = json.loads((RUNS / args.run / "thresholds.json").read_text())
    val, test = load_split(args.run, "val"), load_split(args.run, "test")
    res: dict = {"run": args.run, "set": SET, "n_val": len(val), "n_test": len(test), "gate": GATE, "sets": {}}
    for name, heads in HEAD_SETS.items():
        budget = rate(val, heads, thr, 0.0, "gate")
        entry: dict = {"budget_cues_per_min_val": round(budget, 2), "policies": {}}
        entry["policies"]["ungated, default thresholds (not at budget)"] = {"offset": 0.0, **measure(test, heads, thr, 0.0, "ungated")}
        for variant, label in (("gate", f"salience gate {GATE} on enter / release"), ("cooldown", "shared 1 s cooldown"), ("ungated", "threshold only (control)")):
            off = 0.0 if variant == "gate" else fit_offset(val, heads, thr, variant, budget)
            entry["policies"][label] = {"offset": off, **measure(test, heads, thr, off, variant)}
        res["sets"][name] = entry
    L = [f"# J3 — cue policies at one cue budget ({args.run}, generated set {SET})", "",
         f"Budget per head set = cues per minute of the gated policy on the val split ({len(val)} tracks); offsets fitted on val, "
         f"numbers below on the test split ({len(test)} tracks). Causal streaming decoder, one-to-one, allowed-delay windows.", ""]
    for name, entry in res["sets"].items():
        L += [f"## {name} (budget {entry['budget_cues_per_min_val']} cues / min)", "",
              "| policy | threshold offset | cues / min | precision | wrong cues / min | recall all | recall size ≥ 0.2 | recall size ≥ 0.5 | delay median |",
              "|---|---|---|---|---|---|---|---|---|"]
        for label, m in entry["policies"].items():
            L.append(f"| {label} | {m['offset']:+.3f} | {m['cues_per_min']} | {m['precision']:.2f} | {m['wrong_cues_per_min']} | {m['recall']:.2f} | "
                     f"{m['recall_sal_ge_0.2']} | {m['recall_sal_ge_0.5']} | {m['delay_median_s']} s |")
        b = entry["policies"]["ungated, default thresholds (not at budget)"]["precision_by_predicted_salience"]
        L += ["", "Precision by predicted size (ungated, all detections): " + " · ".join(f"{k}: {v['precision']} (n {v['n']})" for k, v in b.items()), ""]
    out = DATA / "report"
    (out / f"cue_policy_{args.run}.json").write_text(json.dumps(res, indent=1))
    (out / f"cue_policy_{args.run}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
