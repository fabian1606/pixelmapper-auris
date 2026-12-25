"""Review mode: the two-hour foundation session.

One long sitting (resumable, splittable) that becomes both the first real
training labels and the yardstick for every later model. Eight blocks of about
15 minutes, alternating:
    tap-along blocks (4)     Tension on whole tracks, about half of the time (review_tap.py)
    question blocks (4)      excerpt questions for the events and the light question

Budget (measured clip lengths + an assumed 4 s to decide and move on, see
`estimate_minutes`): about 230 excerpt answers and 20 tap tracks in two hours.

Composition of the 232 excerpt items (ALLOCATION) and why:
    light 60       the end use; no model output exists for it and his answers are most reliable here
    switch 40, deviation 34   no other real-music measurement exists (the analyzer is at chance for
                   switches) and the versions disagree most on deviations (40 % of random spots)
    tension 28, release 26    fewer spans, because the tap-along half covers tension continuously
    salience 16    pairs are slow (two clips), but the only check of "how big"
    enter 14, leave 14        fewest: his light marks and the analyzer already give evidence here
TEST part (TEST, 100 items): drawn at RANDOM from the random frame of the held-out TEST SONGS
(review_split.py: a quarter of the songs of every genre, split once by song — a song is either test or
train, for questions AND tap-along), stratified over genres and tracks, fixed when the plan is made,
never used for training, refitting or selecting anything.
    95 % interval of an agreement rate around 70 %: all 100 items +-9 points; light (30) +-16;
    switch (20) / deviation (18) +-20; release (12) / tension (10) +-27; enter / leave (5 each): too few
    alone, only meaningful pooled.
    Of the 30 test light questions, 20 sit on uniformly sampled distinct cues of the frozen reference
    (review/reference.json; "is a cue of the model a moment he would change the light": reported as the
    share of yes among decided answers) and 10 on random bars (how often he wants a change where nothing
    is claimed; with / without a cue nearby), each half balanced weak genres vs club. Reported separately.
TRAIN part (132 items): from the train songs only, selected block by block by information gain, 20 % random inside.
Between blocks the remaining candidates are re-ranked with what he already said: per question
type the best version's decision point is re-fitted to his train answers (shrunk towards the
default, a few milliseconds of work), so later blocks ask what is still uncertain.
Repeats: 4 per question block from the second on (items of earlier blocks) -> his self-consistency
per question type. Order inside a block: runs of one type, the hardest judgements first.

State: review/foundation_plan.json (the plan and the materialised blocks); progress is derived
from the stored answers (records carry session "foundation", block, split), so a reload or a
second sitting continues where he stopped.

Usage (repo root):
    $PY src/training/gen/pattern/review_foundation.py --prepare     # after review_candidates.py: make the plan, mark "ready"
    $PY src/training/gen/pattern/review_foundation.py --status
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from gen.pattern import review_store as RS
from gen.pattern import review_split as SP
from gen.pattern import review_tap as TAP
from gen.pattern.common import FPS, REAL
from gen.pattern.feedback import TENSION_MARGIN
from gen.pattern.review_rules import QUESTIONS, mark_time

PLAN = RS.REVIEW / "foundation_plan.json"
SESSION = "foundation"
ALLOCATION = {"light": 60, "switch": 40, "deviation": 34, "tension": 28, "release": 26, "salience": 16, "enter": 14, "leave": 14}
TEST = {"light": 30, "switch": 20, "deviation": 18, "release": 12, "tension": 10, "enter": 5, "leave": 5}
N_QUESTION_BLOCKS = 4
TRAIN_RANDOM_SHARE = 0.2
REPEATS_PER_BLOCK = 4
ORDER = ("tension", "switch", "deviation", "light", "release", "salience", "enter", "leave")  # hardest judgements first
DECIDE_S = 4.0  # assumed time to decide and move on per excerpt (a person; the headless run needs none)
LIGHT_TEST_CUES = 20  # of the 30 test light questions: on the reference model's own cues (the rest on random bars)
WEAK_GENRES = ("pop", "band", "hiphop")
TAP_TEST = {"rec": 2, "pop": 1, "band": 1, "hiphop": 1, "any": 1}
TAP_TRAIN = {"pop": 2, "band": 2, "hiphop": 2, "house": 1, "dnb": 1, "techno": 0}
TAP_REPEATS = 2

# ── Budget ───────────────────────────────────────────────────────────────────


def clip_seconds(question: str, bar: float = 2.0) -> float:
    """Length of one excerpt of a question type."""
    q = QUESTIONS[question]
    span = q.get("span", bar if question == "deviation" else 0.0)
    return (q["lead"] + span + q["tail"]) * (2 if question == "salience" else 1)


def estimate_minutes(tap_tracks: list[dict]) -> dict:
    """Planned duration: excerpts (full clip + DECIDE_S each) and tap-along (track time + 20 s between tracks + calibration)."""
    q_min = sum(n * (clip_seconds(q) + DECIDE_S) for q, n in ALLOCATION.items()) / 60
    reps = N_QUESTION_BLOCKS - 1
    q_min += reps * REPEATS_PER_BLOCK * (12 + DECIDE_S) / 60
    tap_min = (sum(t["clip"][1] - t["clip"][0] + 20 for t in tap_tracks) + 90) / 60
    return {"question_minutes": round(q_min, 1), "tap_minutes": round(tap_min, 1), "total_minutes": round(q_min + tap_min, 1),
            "excerpts": sum(ALLOCATION.values()) + reps * REPEATS_PER_BLOCK, "tap_tracks": len(tap_tracks)}


# ── Plan ─────────────────────────────────────────────────────────────────────


def _stratified(pool: list[dict], n: int, rng: random.Random, used_tracks: Counter, cap: int = 4) -> list[dict]:
    """n random candidates, round-robin over genres, preferring tracks used least so far; a track gets at
    most `cap` test items in total (his two short test recordings must not carry a sixth of the test)."""
    by_genre: dict[str, list[dict]] = {}
    for c in pool:
        by_genre.setdefault(c["genre"], []).append(c)
    for v in by_genre.values():
        rng.shuffle(v)
    out: list[dict] = []
    here: Counter = Counter()  # tracks already taken in this draw (one question type): avoid a second spot on them
    genres = sorted(by_genre)
    rng.shuffle(genres)
    while len(out) < n and any(by_genre.values()):
        for g in genres:
            if by_genre[g] and len(out) < n:
                by_genre[g] = [c for c in by_genre[g] if used_tracks[c["track"]] < cap]
                if not by_genre[g]:
                    continue
                by_genre[g].sort(key=lambda c: (here[c["track"]], used_tracks[c["track"]]))
                c = by_genre[g].pop(0)
                used_tracks[c["track"]] += 1
                here[c["track"]] += 1
                out.append(c)
    return out


def tension_disagreement(table: dict) -> dict[str, float]:
    """Per track: share of the tension windows on which the versions disagree (from the candidate table)."""
    acc: dict[str, list[float]] = {}
    for c in table["candidates"]:
        if c["question"] == "tension":
            acc.setdefault(c["track"], []).append(float(c["disagreement"] > 0))
    return {t: float(np.mean(v)) for t, v in acc.items()}


def pick_tap_tracks(table: dict, rng: random.Random, split: dict) -> list[dict]:
    """Tracks for tap-along. TEST: random tracks of the held-out test songs (his recordings among them).
    TRAIN: from the train songs, his other recordings and the tracks where the versions disagree most on
    tension, with emphasis on pop / band / hip-hop. Two repeats (the shortest tracks) late in the session."""
    tracks = {t["id"]: t for t in json.loads((REAL / "tracks.json").read_text()) if t["group"] in ("rec", "fma", "fma2")}
    dis = tension_disagreement(table)
    test_ids = {t for t in tracks if SP.is_test(t, split)}

    def entry(tid: str, reason: str) -> dict:
        t = tracks[tid]
        dur = t["frames"] / FPS
        return {"track": tid, "genre": t.get("genre") or "recording", "title": t.get("title", tid), "audio": "/" + t["audio"],
                "clip": [0.0, round(min(dur, TAP.TAP_MAX_S), 1)], "split": SP.split_of(tid, split), "reason": reason,
                "disagreement": round(dis.get(tid, 0.0), 3)}

    out, taken = [], set()
    recs = sorted(t for t in tracks if tracks[t]["group"] == "rec")
    for tid in recs:  # all of his recordings: test or train as their song says
        out.append(entry(tid, "random" if tid in test_ids else "own recording"))
        taken.add(tid)
    for g, k in TAP_TEST.items():
        if g == "rec":
            continue
        pool = sorted(t for t in test_ids if t not in taken and (g == "any" or tracks[t].get("genre") == g))
        for tid in rng.sample(pool, min(k, len(pool))):
            out.append(entry(tid, "random"))
            taken.add(tid)
    for g, k in TAP_TRAIN.items():
        pool = sorted((t for t in tracks if tracks[t].get("genre") == g and t not in taken and t not in test_ids), key=lambda t: -dis.get(t, 0.0))
        for tid in pool[:k]:
            out.append(entry(tid, "disagreement"))
            taken.add(tid)
    rng.shuffle(out)
    for e in sorted(out, key=lambda e: e["clip"][1])[:TAP_REPEATS]:
        out.append({**e, "reason": "repeat"})
    return out


def create_plan(table: dict, seed: int = 1) -> dict:
    """The plan: test items (fixed now), tap tracks, the block sequence. Train items are chosen per block later."""
    rng = random.Random(seed)
    split = SP.load_split()
    used: Counter = Counter()
    test: list[dict] = []
    for q, n in TEST.items():
        pool = [c for c in table["candidates"] if c["question"] == q and c["random"] and SP.is_test(c["track"], split)]
        if q != "light":
            test += [{**c, "split": "test", "reason": "random", "p": c.get("frame_p")} for c in _stratified(pool, n, rng, used)]
            continue
        # Light: 20 on uniformly sampled distinct cues of the frozen reference, 10 on random bars; each half
        # balanced between the weak genres (pop / band / hip-hop) and club music (+ his recordings).
        for frame, count, reason in (("cue", LIGHT_TEST_CUES, "reference_cue"), ("bar", n - LIGHT_TEST_CUES, "random")):
            for weak in (True, False):
                part = [c for c in pool if c.get("frame") == frame and (c["genre"] in WEAK_GENRES) == weak]
                test += [{**c, "split": "test", "reason": reason, "p": c.get("frame_p")} for c in _stratified(part, count // 2, rng, used)]
    rng.shuffle(test)
    tap = pick_tap_tracks(table, rng, split)
    per = int(np.ceil(len(tap) / N_QUESTION_BLOCKS))
    blocks = []
    for i in range(N_QUESTION_BLOCKS):
        blocks.append({"kind": "tap", "tracks": tap[i * per : (i + 1) * per], "calibrate": i == 0})
        blocks.append({"kind": "questions", "test": [c["id"] for c in test[i::N_QUESTION_BLOCKS]], "items": None})
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "best": table["best"], "runs": table["runs"], "seed": seed,
            "split_created": split["created"], "n_test_songs": len(split["test_songs"]),
            "test_items": {c["id"]: c for c in test}, "blocks": blocks, "budget": estimate_minutes(tap),
            "allocation": ALLOCATION, "test_allocation": TEST}


def save_plan(plan: dict) -> None:
    """Writes the plan atomically."""
    tmp = PLAN.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, separators=(",", ":")))
    os.replace(tmp, PLAN)


# ── Re-ranking with his answers so far ───────────────────────────────────────


def default_point(question: str, thr: dict) -> float:
    """Decision point of the best version for a question's score (review_rules.vote)."""
    return TENSION_MARGIN if question == "tension" else 0.0 if question in ("light", "salience") else float(thr.get(question) or 0.5)


def recalibrate(answers: list[dict], best: str, thr: dict) -> dict[str, float]:
    """Per question type: the decision point on the best version's score that agrees best with his TRAIN
    answers so far, shrunk towards the default (weight 10 answers). Test answers are never used."""
    out = {}
    split = SP.load_split()
    answers = [a for a in answers if a.get("split") != "test" and not SP.is_test(a["track"], split)]
    SP.assert_trainable([a["track"] for a in answers], split)
    for q in QUESTIONS:
        d0 = default_point(q, thr)
        rows = [(a["votes"][best]["score"], a["answer"] in ("yes", "yes_big")) for a in answers
                if a["question"] == q and a["answer"] in ("yes", "yes_big", "no") and best in (a.get("votes") or {})]
        if q == "salience" or len(rows) < 8:
            out[q] = d0
            continue
        s, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        grid = np.unique(np.concatenate([s, [d0]]))
        fit = max(grid, key=lambda d: (float(((s >= d) == y).mean()), -abs(d - d0)))
        out[q] = float((len(rows) * fit + 10 * d0) / (len(rows) + 10))
    return out


def rerank(table: dict, points: dict[str, float]) -> None:
    """Updates every candidate's uncertainty for the re-fitted decision points (in place)."""
    best = table["best"]
    for c in table["candidates"]:
        band = 0.15 if c["question"] in ("tension", "salience") else 0.25
        c["uncertainty"] = round(max(0.0, 1 - abs(c["votes"][best]["score"] - points[c["question"]]) / band), 3)


# ── Blocks ───────────────────────────────────────────────────────────────────


def materialise(plan: dict, index: int, table: dict, answers: list[dict], folder: Path | None, seed: int) -> list[dict]:
    """Chooses the items of question block `index` now: its fixed test items, train items by information
    gain (after re-ranking with the answers so far) with a random share, and repeats of earlier blocks."""
    rng = random.Random(seed)
    thr = table["thresholds"][table["best"]]
    points = recalibrate(answers, table["best"], thr)
    rerank(table, points)
    done = RS.answered_spots(folder)
    split = SP.load_split()
    k = index // 2  # number of this question block (0..3)
    items = [dict(plan["test_items"][i]) for i in plan["blocks"][index]["test"]]
    per_track: Counter = Counter(c["track"] for c in items)
    for q, total in ALLOCATION.items():
        n_train = total - TEST.get(q, 0)
        n = n_train // N_QUESTION_BLOCKS + (1 if k < n_train % N_QUESTION_BLOCKS else 0)
        n_rand = round(n * TRAIN_RANDOM_SHARE)
        pool = [c for c in table["candidates"] if c["question"] == q and not c.get("_used")
                and not SP.is_test(c["track"], split)  # train items never come from a test song
                and not any(abs(mark_time(c["mark"]) - t) <= RS.NEAR_S for t in done.get((c["track"], q), []))]
        for want_random, count in ((True, n_rand), (False, n - n_rand)):
            part = [c for c in pool if c["random"] == want_random] or pool
            for _ in range(count):
                ok = [c for c in part if not c.get("_used") and per_track[c["track"]] < 3]
                if not ok:
                    break
                w = [1.0 if want_random else (0.05 + RS.priority(c) ** 2) / (1 + per_track[c["track"]]) for c in ok]
                c = rng.choices(ok, w)[0]
                c["_used"] = True
                per_track[c["track"]] += 1
                reason = "random" if want_random else ("disagreement" if c["disagreement"] >= 0.7 * c["uncertainty"] else "uncertain")
                p = (c.get("frame_p") or 1.0) / len(ok) if want_random else w[ok.index(c)] / sum(w)
                items.append({**{a: b for a, b in c.items() if not a.startswith("_")}, "split": "train", "reason": reason, "p": round(p, 6)})
    # Repeats of earlier question blocks (answered, not unsure / bad).
    old = [a for a in answers if a.get("session") == SESSION and a.get("block", 99) < index and a["answer"] not in ("unsure", "bad")
           and a["reason"] != "repeat"]
    by_id = {c["id"]: c for c in table["candidates"]}
    for a in rng.sample(old, min(REPEATS_PER_BLOCK, len(old))) if k > 0 else []:
        if a.get("item") in by_id:
            items.append({**by_id[a["item"]], "split": SP.split_of(a["track"], split), "reason": "repeat", "p": None})
    # Runs of one type, hardest first; inside a run random order.
    rng.shuffle(items)
    items.sort(key=lambda c: ORDER.index(c["question"]))
    tracks = {t["id"]: t for t in json.loads((REAL / "tracks.json").read_text())}
    for i, it in enumerate(items):
        it.pop("_used", None)
        it.update(item=it["id"], n=i + 1, block=index, clip=RS.clip_of(it), audio="/" + tracks[it["track"]]["audio"],
                  text=QUESTIONS[it["question"]]["text"], envelope=RS.envelope(it["track"], RS.clip_of(it)))
    plan["blocks"][index]["items"] = items
    plan["blocks"][index]["points"] = {q: round(v, 3) for q, v in points.items()}
    return items


def state(folder: Path | None = None, seed: int | None = None) -> dict:
    """Where the session stands and what comes next (materialises the next question block when needed)."""
    if not PLAN.exists():
        return {"ready": False}
    plan = json.loads(PLAN.read_text())
    answers = [a for a in RS.load_answers(folder) if a.get("session") == SESSION]
    takes = [t for t in TAP.load_takes(folder) if t.get("session") == SESSION]
    n_blocks = len(plan["blocks"])
    out = {"ready": True, "session": SESSION, "blocks": n_blocks, "best": plan["best"], "runs": plan["runs"], "budget": plan["budget"],
           "answers": len(answers), "takes": len(takes)}
    for i, b in enumerate(plan["blocks"]):
        if b["kind"] == "tap":
            done = Counter(t["track"] for t in takes if t.get("block") == i)
            need = Counter(t["track"] for t in b["tracks"])
            left = []
            for t in b["tracks"]:
                if done[t["track"]] > 0:
                    done[t["track"]] -= 1
                else:
                    left.append(t)
            if left:
                return {**out, "block": i, "kind": "tap", "tracks": left, "block_size": sum(need.values()),
                        "calibrate": b["calibrate"] and not takes, "done": False}
        else:
            if b["items"] is None:
                table = json.loads((RS.REVIEW / "candidates.json").read_text())
                for prev in plan["blocks"]:  # nothing already planned may be chosen again
                    used = {it["id"] for it in (prev.get("items") or [])}
                    for c in table["candidates"]:
                        if c["id"] in used:
                            c["_used"] = True
                materialise(plan, i, table, RS.load_answers(folder), folder, (seed if seed is not None else plan["seed"]) + i)
                save_plan(plan)
            answered = Counter((a["item"], a["reason"] == "repeat") for a in answers if a.get("block") == i)
            left = [it for it in b["items"] if not answered[(it["item"], it["reason"] == "repeat")]]
            if left:
                thr = json.loads((RS.REVIEW / "candidates.json").read_text())["thresholds"]
                return {**out, "block": i, "kind": "questions", "items": left, "block_size": len(b["items"]), "done": False,
                        "thresholds": {r: {q: t.get(q) for q in QUESTIONS} for r, t in thr.items()}}
    return {**out, "done": True}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true", help="make the plan from review/candidates.json (refuses when a session has started)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--feedback-dir", default=None, help="test folder: plan and answers live there instead of the real ones")
    args = ap.parse_args(argv)
    folder = None
    if args.feedback_dir:
        global PLAN
        folder = Path(args.feedback_dir)
        folder.mkdir(parents=True, exist_ok=True)
        PLAN = folder / "foundation_plan.json"
    if args.prepare:
        if any(a.get("session") == SESSION for a in RS.load_answers(folder)) or any(t.get("session") == SESSION for t in TAP.load_takes(folder)):
            print("[foundation] a session has already started: the plan is not replaced")
            return 1
        table = json.loads((RS.REVIEW / "candidates.json").read_text())
        plan = create_plan(table, args.seed)
        save_plan(plan)
        print(f"[foundation] plan ready: best {plan['best']}, budget {plan['budget']}")
        print("  tap tracks:", Counter((t["split"], t["genre"]) for b in plan["blocks"] if b["kind"] == "tap" for t in b["tracks"]))
        print("  test items:", Counter(c["question"] for c in plan["test_items"].values()),
              "genres", Counter(c["genre"] for c in plan["test_items"].values()))
    if args.status or not args.prepare:
        s = state(folder) if PLAN.exists() else {"ready": False}
        print({k: v for k, v in s.items() if k not in ("items", "tracks", "thresholds")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
