"""Score model versions against the user's review answers and tap-along curves.

For every run the answer at each stored spot is RECOMPUTED from the run's
stored predictions (review_rules.vote), so versions trained after the session
are scored on exactly the same spots. Reported per run and question type:

    test      agreement on the held-out test songs (random spots; THE yardstick), with a 95 % Wilson interval
    train     agreement on the train songs (picked where versions disagree: harder than average, biased)
    marks     share of his imported light marks at which the run detects any change (recall only)
    tap       against his tap-along curves: AUC, correlation, rises and releases found — test songs / train songs
Also: his self-consistency per question type (repeats) and per tapped track, the share of "unsure" /
"bad question", which model outputs predict his "change the light" (logistic regression fitted on
train songs, AUC on test songs), and the list of spots where he and the best run disagree (for the
generator: where does he hear it differently from our definitions).

Writes report/review_scores.json and .md.

Usage (repo root):
    $PY src/training/gen/pattern/score_review.py --runs v3-mix-long gen-a mix-b v3-gen v3-mix [--feedback-dir <test folder>]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from gen.pattern import review_split as SP
from gen.pattern import review_store as RS
from gen.pattern import review_tap as TAP
from gen.pattern.common import DATA, FEEDBACK, FPS
from gen.pattern.decode import event_frames
from gen.pattern.feedback import EVENT_TOL_S
from gen.pattern.infer import load_pred, pred_path
from gen.pattern.review_candidates import thresholds
from gen.pattern.review_rules import LIGHT_TYPES, QUESTIONS, agrees, ch, vote

MIN_LIGHT = 40  # yes / no light answers on train songs needed before the regression says anything


def wilson(k: int, n: int) -> list[float] | None:
    """95 % Wilson interval of k successes in n trials."""
    if n == 0:
        return None
    z, p = 1.96, k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(mid - half), 3), round(float(mid + half), 3)]


def rate(rows: list[bool]) -> dict:
    """Agreement rate with its interval."""
    k, n = int(sum(rows)), len(rows)
    return {"n": n, "agree": round(k / n, 3) if n else None, "ci95": wilson(k, n)}


class Preds:
    """Lazy cache of stored predictions per (run, track)."""

    def __init__(self) -> None:
        self.cache: dict[tuple[str, str], np.ndarray | None] = {}

    def get(self, run: str, track: str) -> np.ndarray | None:
        key = (run, track)
        if key not in self.cache:
            self.cache[key] = load_pred(run, track) if pred_path(run, track).exists() else None
        return self.cache[key]


def score_answers(answers: list[dict], marks: list[dict], runs: list[str], thrs: dict, preds: Preds, split: dict) -> dict:
    """Agreement per run, split and question type."""
    out = {}
    for run in runs:
        rows: dict[str, dict[str, list[bool]]] = {"test": {}, "train": {}}
        for a in answers:
            if a["reason"] == "repeat":
                continue
            p = preds.get(run, a["track"])
            if p is None:
                continue
            ok = agrees(a["question"], a["answer"], vote(a["question"], p, thrs[run], a["mark"])["answer"])
            if ok is not None:
                rows[SP.split_of(a["track"], split)].setdefault(a["question"], []).append(ok)
        hit = [vote("light", p, thrs[run], m["mark"])["answer"] == "yes" for m in marks if (p := preds.get(run, m["track"])) is not None]
        out[run] = {s: {"all": rate([x for v in d.values() for x in v]), **{q: rate(v) for q, v in sorted(d.items())}} for s, d in rows.items()}
        out[run]["marks"] = rate(hit)
    return out


def consistency(answers: list[dict]) -> dict:
    """Same answer on repeats, per question type (low = the question is ill-posed, not the model wrong)."""
    first: dict[str, str] = {}
    same: dict[str, list[bool]] = {}
    for a in answers:
        if a["reason"] == "repeat" and a.get("item") in first:
            same.setdefault(a["question"], []).append(first[a["item"]] == a["answer"])
        elif a["reason"] != "repeat":
            first.setdefault(a.get("item"), a["answer"])
    return {q: {"n": len(v), "same": round(float(np.mean(v)), 3)} for q, v in same.items()}


def score_taps(takes: list[dict], runs: list[str], thrs: dict, preds: Preds, split: dict) -> dict:
    """Runs against the tap curves (mean over tracks, test / train songs), and his consistency on repeated tracks."""
    out: dict = {"n_takes": len(takes), "runs": {}, "consistency": []}
    for run in runs:
        acc: dict[str, list[dict]] = {"test": [], "train": []}
        for t in takes:
            p = preds.get(run, t["track"])
            if p is None:
                continue
            rel = event_frames(p[ch("release")], thrs[run].get("release", 0.5)) / FPS
            acc[SP.split_of(t["track"], split)].append(TAP.score_tap(p[ch("tension")], rel, t))
        out["runs"][run] = {s: {k: (round(float(np.mean([x[k] for x in rows if x.get(k) is not None])), 3)
                                    if any(x.get(k) is not None for x in rows) else None) for k in ("auc", "r", "rises_hit", "releases_hit")}
                               | {"tracks": len(rows)} for s, rows in acc.items()}
    by_track: dict[str, list[dict]] = {}
    for t in takes:
        by_track.setdefault(t["track"], []).append(t)
    for track, ts in by_track.items():
        if len(ts) >= 2:
            n = int(max(t["clip"][1] for t in ts) * FPS) + 1
            out["consistency"].append({"track": track, **TAP.self_consistency(ts[0], ts[1], n)})
    return out


def light_features(p: np.ndarray, t: float) -> list[float]:
    """Model outputs around a spot: the largest probability of every change type, their salience, the fall of tension."""
    a, b = int(max(0, (t - EVENT_TOL_S) * FPS)), int((t + EVENT_TOL_S) * FPS) + 1
    feats = []
    for e in LIGHT_TYPES:
        feats.append(float(p[ch(e)][a:b].max()))
    for e in ("switch", "enter", "leave", "release"):
        feats.append(float(p[ch(f"sal.{e}")][a:b].max()))
    ten = p[ch("tension")]
    feats.append(float(ten[max(0, a - int(2 * FPS)) : a + 1].max() - ten[b : b + int(FPS) + 1].mean()) if b < ten.size else 0.0)
    return feats


LIGHT_NAMES = [f"p({e})" for e in LIGHT_TYPES] + [f"size({e})" for e in ("switch", "enter", "leave", "release")] + ["tension falls"]


def light_analysis(answers: list[dict], marks: list[dict], run: str, preds: Preds, split: dict) -> dict:
    """Which outputs of `run` predict his "I would change the light"? Fitted on train songs, tested on test songs."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rows = [(a, a["answer"] in ("yes", "yes_big")) for a in answers if a["question"] == "light" and a["answer"] in ("yes", "yes_big", "no")
            and a["reason"] != "repeat"] + [(m, True) for m in marks]
    data = {"train": ([], []), "test": ([], [])}
    for a, y in rows:
        p = preds.get(run, a["track"])
        if p is not None:
            side = data[SP.split_of(a["track"], split)]
            side[0].append(light_features(p, a["mark"]["t"]))
            side[1].append(y)
    (xtr, ytr), (xte, yte) = data["train"], data["test"]
    out: dict = {"run": run, "n_train": len(ytr), "n_test": len(yte), "yes_share_train": round(float(np.mean(ytr)), 3) if ytr else None}
    if len(ytr) < MIN_LIGHT or len(set(ytr)) < 2:
        out["note"] = f"too few light answers on train songs ({len(ytr)}; needs {MIN_LIGHT} with both yes and no)"
        return out
    SP.assert_trainable([a["track"] for a, _ in rows if not SP.is_test(a["track"], split)], split)
    x = np.asarray(xtr)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    model = LogisticRegression(max_iter=500).fit((x - mu) / sd, ytr)
    out["weights"] = dict(sorted(zip(LIGHT_NAMES, np.round(model.coef_[0], 2).tolist()), key=lambda kv: -abs(kv[1])))
    if len(set(yte)) == 2:
        out["auc_test"] = round(float(roc_auc_score(yte, model.predict_proba((np.asarray(xte) - mu) / sd)[:, 1])), 3)
    return out


def disagreements(answers: list[dict], run: str, thrs: dict, preds: Preds) -> list[dict]:
    """Spots where he clearly said one thing and the best run the other (for the generator and for mining)."""
    out = []
    for a in answers:
        p = preds.get(run, a["track"])
        if p is None or a["reason"] == "repeat" or a["answer"] in ("unsure", "bad"):
            continue
        v = vote(a["question"], p, thrs[run], a["mark"])
        if agrees(a["question"], a["answer"], v["answer"]) is False:
            out.append({"track": a["track"], "genre": a.get("genre"), "question": a["question"], "mark": a["mark"], "he": a["answer"],
                        "model": v["answer"], "score": round(v["score"], 3), "split": SP.split_of(a["track"])})
    return out


def to_markdown(res: dict) -> str:
    """Report text."""
    fmt = lambda r: "–" if not r or r["agree"] is None else f"{r['agree']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] (n {r['n']})"  # noqa: E731
    L = ["# Model versions against the user's review answers", "",
         f"{res['n_answers']} excerpt answers ({res['answer_kinds']}), {res['n_marks']} imported light marks, {res['taps']['n_takes']} tapped tracks.", "",
         "## Held-out test songs (random spots) — the yardstick", "", "| run | all | " + " | ".join(QUESTIONS) + " |", "|---|---|" + "---|" * len(QUESTIONS)]
    for run, r in res["answers"].items():
        L.append(f"| {run} | {fmt(r['test']['all'])} | " + " | ".join(fmt(r["test"].get(q)) for q in QUESTIONS) + " |")
    L += ["", "## Train songs (picked where versions disagree: biased, harder) and light marks (recall)", "",
          "| run | train, all | light marks with a detected change |", "|---|---|---|"]
    for run, r in res["answers"].items():
        L.append(f"| {run} | {fmt(r['train']['all'])} | {fmt(r['marks'])} |")
    L += ["", "## Tap-along (Tension)", "", "| run | test songs: AUC / r / rises / releases | train songs: AUC / r / rises / releases |", "|---|---|---|"]
    for run, r in res["taps"]["runs"].items():
        cell = lambda d: f"{d['auc']} / {d['r']} / {d['rises_hit']} / {d['releases_hit']} ({d['tracks']} tracks)"  # noqa: E731
        L.append(f"| {run} | {cell(r['test'])} | {cell(r['train'])} |")
    L += ["", f"His consistency on repeated excerpts: {res['consistency'] or 'no repeats yet'}",
          f"His consistency on repeated tap tracks: {res['taps']['consistency'] or 'no repeats yet'}", "",
          "## What predicts “I would change the light”", "", json.dumps(res["light"]), "",
          f"## Where he and {res['best']} disagree ({len(res['disagreements'])} spots; full list in review_scores.json)", ""]
    by = Counter((d["question"], d["he"], d["model"]) for d in res["disagreements"])
    L += [f"- {q}: he {he}, model {m}: {n}" for (q, he, m), n in by.most_common()]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="first = best")
    ap.add_argument("--feedback-dir", default=None)
    ap.add_argument("--out", default=str(DATA / "report"))
    args = ap.parse_args(argv)
    folder = Path(args.feedback_dir) if args.feedback_dir else FEEDBACK
    everything = RS.load_answers(folder)
    marks = [a for a in everything if a.get("reason") == "light_mark"]
    answers = [a for a in everything if a.get("reason") != "light_mark"]
    takes = TAP.load_takes(folder)
    split = SP.load_split()
    thrs = {r: thresholds(r) for r in args.runs}
    preds = Preds()
    res = {"runs": args.runs, "best": args.runs[0], "n_answers": len(answers), "n_marks": len(marks),
           "answer_kinds": dict(Counter(a["answer"] for a in answers)),
           "answers": score_answers(answers, marks, args.runs, thrs, preds, split), "consistency": consistency(answers),
           "taps": score_taps(takes, args.runs, thrs, preds, split), "light": light_analysis(answers, marks, args.runs[0], preds, split),
           "disagreements": disagreements(answers, args.runs[0], thrs, preds)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "review_scores.json").write_text(json.dumps(res, indent=1))
    md = to_markdown(res)
    (out / "review_scores.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
