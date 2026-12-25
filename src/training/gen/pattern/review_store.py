"""Review mode: assembling a short session and storing the answers.

Session (`build_session`, default 25 items, about five minutes):
    * 20 % RANDOM spots (5 of 25): drawn uniformly from the random frame of the
      candidate table ON THE HELD-OUT TEST SONGS (review_split.py) — the unbiased sample, never
      trained on; errors all versions share only show up here
    * 8 % repeats (2 of 25, once 20 answers exist) of spots answered in an earlier
      session — measures the user's own consistency
    * the rest from the TRAIN songs by expected information: sampled without replacement with weight
      0.05 + max(disagreement between versions, 0.7 * uncertainty of the best version) ** 2
  spread: a fixed mix of question types, at most 2 items per track, tracks and
  genres already in the session are down-weighted, nothing within 3 s of a spot
  that was already answered for the same question (viewer feedback included).
  Every item records why it was picked (`reason`) and with which probability (`p`).

Answers: append-only, ONE FILE PER ANSWER in
data/gen/pattern/feedback/review/<YYYY-MM-DD>/<time>-<id>.json,
written atomically (tmp + rename) and never overwritten (an existing name is refused).

    {"schema": "pm-pattern-review/1", "id": "...", "item": "c01234", "session": "2026-12-21#2", "n": 7,
     "track": "01-techno", "genre": "recording", "question": "switch", "mark": {"t": 48.2}, "clip": [40.2, 54.2],
     "answer": "yes" | "no" | "unsure" | "a" | "b", "response_ms": 2310, "replays": 0, "heard_ms": 9400,
     "reason": "disagreement" | "uncertain" | "random" | "reference_cue" | "repeat" | "light_mark", "p": 0.013, "best": "v3-mix-long",
     "split": "train" | "test" | null (foundation session: test = random, held out, never trained on), "block": 3,
     "votes": {"<run>": {"answer": "yes", "score": 0.71}, ...}, "thresholds": {"<run>": 0.8, ...}, "created": "..."}
"""

from __future__ import annotations

import json
import os
import random
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

from gen.pattern import feedback as FB
from gen.pattern import review_split as SP
from gen.pattern.common import DATA, FEEDBACK, REAL
from gen.pattern.review_rules import ANSWERS, QUESTIONS, agrees, mark_time

SCHEMA = "pm-pattern-review/1"
REVIEW = DATA / "review"
SESSION_SIZE = 25
RANDOM_SHARE = 0.2
REPEAT_SHARE = 0.08
REPEAT_MIN_ANSWERS = 20
MAX_PER_TRACK = 2
NEAR_S = 3.0  # a spot this close to an answered one (same question, same track) is not asked again
# Question mix of a session of 25 (scaled for other sizes): tension is the first-class output and gets most.
TYPE_MIX = {"light": 6, "tension": 4, "switch": 4, "deviation": 3, "release": 3, "enter": 2, "leave": 1, "salience": 2}

# ── Answers ──────────────────────────────────────────────────────────────────


def answers_dir(folder: Path | None = None) -> Path:
    """Folder of the review answers (below the feedback folder)."""
    return (folder or FEEDBACK) / "review"


def load_answers(folder: Path | None = None) -> list[dict]:
    """All stored answers, oldest first."""
    out = []
    for p in sorted(answers_dir(folder).glob("*/*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue  # a broken file must not stop a session
    return sorted(out, key=lambda a: a.get("created", ""))


def save_answer(record: dict, folder: Path | None = None) -> dict:
    """Validates one answer and writes it to a new file (never overwrites). Returns the stored record."""
    if record.get("answer") not in ANSWERS or record.get("question") not in QUESTIONS:
        raise ValueError("unknown answer or question")
    if not FB.TRACK_RE.match(str(record.get("track", ""))) or not isinstance(record.get("mark"), dict):
        raise ValueError("bad track or mark")
    now = time.time()
    rec = {"schema": SCHEMA, "id": uuid.uuid4().hex[:12], **{k: record.get(k) for k in (
        "item", "session", "n", "track", "genre", "question", "mark", "clip", "answer", "response_ms", "replays", "heard_ms",
        "reason", "p", "best", "votes", "thresholds", "split", "block", "source")}, "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now))}
    day = answers_dir(folder) / time.strftime("%Y-%m-%d", time.localtime(now))
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"{time.strftime('%H%M%S', time.localtime(now))}-{rec['id']}.json"
    tmp = day / f".{rec['id']}.tmp"
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    os.link(tmp, path)  # fails if the name exists: an answer file is never replaced
    os.unlink(tmp)
    return rec


def answered_spots(folder: Path | None = None) -> dict[tuple[str, str], list[float]]:
    """(track, question) -> times already judged, from review answers and the viewer's feedback files."""
    out: dict[tuple[str, str], list[float]] = {}
    for a in load_answers(folder):
        out.setdefault((a["track"], a["question"]), []).append(mark_time(a["mark"]))
    for p in (folder or FEEDBACK).glob("*.json"):
        try:
            doc = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for it in doc.get("items", []):
            q = "tension" if it["kind"] == "span" else it.get("type")
            out.setdefault((doc["track"], q), []).append(float(it.get("t", it.get("t0", 0.0))))
    return out


# ── Session ──────────────────────────────────────────────────────────────────


def priority(c: dict) -> float:
    """Expected information of a candidate, 0..1."""
    return max(c["disagreement"], 0.7 * c["uncertainty"])


def type_plan(n: int) -> list[str]:
    """Question types of a session of n items (the mix of TYPE_MIX, largest shares first)."""
    total = sum(TYPE_MIX.values())
    plan = []
    for q, k in TYPE_MIX.items():
        plan += [q] * max(1, round(n * k / total))
    while len(plan) > n:
        plan.remove(Counter(plan).most_common(1)[0][0])
    return plan


def build_session(table: dict, n: int = SESSION_SIZE, folder: Path | None = None, seed: int | None = None) -> dict:
    """Draws the items of one session from the candidate table (see module docstring)."""
    rng = random.Random(seed)
    answers = load_answers(folder)
    done = answered_spots(folder)
    fresh = [c for c in table["candidates"]
             if not any(abs(mark_time(c["mark"]) - t) <= NEAR_S for t in done.get((c["track"], c["question"]), []))]
    plan = type_plan(n)
    rng.shuffle(plan)
    n_random = round(n * RANDOM_SHARE)
    n_repeat = round(n * REPEAT_SHARE) if len(answers) >= REPEAT_MIN_ANSWERS else 0
    items: list[dict] = []
    per_track: Counter = Counter()
    per_genre: Counter = Counter()

    def take(pool: list[dict], weights: list[float], reason: str, p_of) -> dict | None:
        """Weighted draw of one candidate that respects the per-track cap; marks it as used."""
        ok = [(c, w) for c, w in zip(pool, weights) if per_track[c["track"]] < MAX_PER_TRACK and not c.get("_used")]
        if not ok:
            return None
        adj = [w / ((1 + per_track[c["track"]]) * (1 + 0.5 * per_genre[c["genre"]])) for c, w in ok]
        c = rng.choices([c for c, _ in ok], adj)[0]
        c["_used"] = True
        per_track[c["track"]] += 1
        per_genre[c["genre"]] += 1
        item = {k: v for k, v in c.items() if not k.startswith("_")}
        item.update(item=c["id"], reason=reason, p=p_of(c, ok))
        items.append(item)
        return item

    # Repeats of earlier sessions (not the last 10 answers: he should not remember them).
    old = [a for a in answers[:-10] if a["answer"] != "unsure"] if n_repeat else []
    for a in rng.sample(old, min(n_repeat, len(old))):
        cand = next((c for c in table["candidates"] if c["id"] == a.get("item")), None)
        if cand and plan:
            if cand["question"] in plan:
                plan.remove(cand["question"])
            else:
                plan.pop()
            items.append({**cand, "item": cand["id"], "reason": "repeat", "p": None})
            per_track[cand["track"]] += 1
    # Random share: uniform inside the random frame of its question type.
    split = SP.load_split()
    for q in plan[:n_random]:
        pool = [c for c in fresh if c["question"] == q and c["random"] and SP.is_test(c["track"], split)]
        take(pool, [1.0] * len(pool), "random", lambda c, ok: round((c.get("frame_p") or 1.0) / max(len(ok), 1), 6))
    # The rest: by expected information.
    for q in plan[n_random:]:
        pool = [c for c in fresh if c["question"] == q and not c["random"] and not SP.is_test(c["track"], split)]
        weights = [0.05 + priority(c) ** 2 for c in pool]

        def p_of(c: dict, ok: list) -> float:
            return round((0.05 + priority(c) ** 2) / sum(w for _, w in ok), 6)

        it = take(pool, weights, "", p_of)
        if it:
            it["reason"] = "disagreement" if it["disagreement"] >= 0.7 * it["uncertainty"] else "uncertain"
    for c in table["candidates"]:
        c.pop("_used", None)
    rng.shuffle(items)
    today = time.strftime("%Y-%m-%d")
    n_sessions = len({a.get("session") for a in answers if str(a.get("session", "")).startswith(today)})
    tracks = {t["id"]: t for t in json.loads((REAL / "tracks.json").read_text())}
    for i, it in enumerate(items):
        it["split"] = SP.split_of(it["track"], split)
        it.update(n=i + 1, clip=clip_of(it), audio="/" + tracks[it["track"]]["audio"], text=QUESTIONS[it["question"]]["text"],
                  envelope=envelope(it["track"], clip_of(it)))
    return {"session": f"{today}#{n_sessions + 1}", "size": len(items), "best": table["best"], "runs": table["runs"],
            "thresholds": {r: {q: t.get(q) for q in QUESTIONS} for r, t in table["thresholds"].items()}, "items": items,
            "answered_total": len(answers), "answered_today": sum(1 for a in answers if a.get("created", "").startswith(today))}


def clip_of(item: dict) -> list:
    """Playback window(s) of an item: [t0, t1], or [[a0, a1], [b0, b1]] for a pair."""
    q = QUESTIONS[item["question"]]
    m = item["mark"]
    if item["question"] == "salience":
        return [[round(max(0.0, m[k] - q["lead"]), 2), round(m[k] + q["tail"], 2)] for k in ("a", "b")]
    start, end = (m["t0"], m["t1"]) if "t0" in m else (m["t"], m["t"])
    return [round(max(0.0, start - q["lead"]), 2), round(end + q["tail"], 2)]


def envelope(track: str, clip: list, n: int = 160) -> list:
    """Loudness outline of the clip(s) from the cached mel (model-independent orientation), 0..100."""
    from gen.pattern.common import FPS
    try:
        with np.load(REAL / "mel" / f"{track}.npz") as z:
            lv = z["mel"].astype(np.float32).mean(axis=1)
    except OSError:
        return []
    top = float(np.percentile(lv, 99.5)) or 1.0

    def one(c: list) -> list[int]:
        seg = lv[int(c[0] * FPS) : max(int(c[0] * FPS) + 2, int(c[1] * FPS))]
        idx = np.linspace(0, len(seg) - 1, n).astype(int)
        return np.round(np.clip(seg[idx] / top, 0, 1) * 100).astype(int).tolist()

    return [one(c) for c in clip] if isinstance(clip[0], list) else one(clip)


# ── Statistics (dashboard, scoring) ──────────────────────────────────────────


def stats(answers: list[dict]) -> dict:
    """Counts per question type, agreement of every model version with the
    answers (all answers / the random share alone = the unbiased number), the
    share of "unsure" per genre, and the user's consistency on repeats."""
    out: dict = {"n": len(answers), "per_type": {}, "runs": {}, "unsure_by_genre": {}, "consistency": None}
    for q in QUESTIONS:
        part = [a for a in answers if a["question"] == q]
        if part:
            out["per_type"][q] = {"n": len(part), **Counter(a["answer"] for a in part), "random": sum(a["reason"] == "random" for a in part)}
    # Imported light marks are positives only (no "no" possible): reported on their own, as recall.
    marks = [a for a in answers if a.get("reason") == "light_mark"]
    answers = [a for a in answers if a.get("reason") != "light_mark"]
    out["n"] = len(answers)
    out["light_marks"] = {"n": len(marks)}
    runs = sorted({r for a in answers + marks for r in (a.get("votes") or {})})
    for r in runs:
        rows = {"all": [], "random": [], "test": []}
        per_type: dict[str, list] = {}
        hit = [a["votes"][r]["answer"] == "yes" for a in marks if r in (a.get("votes") or {})]
        out["light_marks"][r] = round(float(np.mean(hit)), 3) if hit else None
        for a in answers:
            v = (a.get("votes") or {}).get(r)
            ok = agrees(a["question"], a["answer"], v["answer"]) if v else None
            if ok is None:
                continue
            rows["all"].append(ok)
            per_type.setdefault(a["question"], []).append(ok)
            if a["reason"] in ("random", "reference_cue"):
                rows["random"].append(ok)
            if a.get("split") == "test" and a["reason"] != "repeat":
                rows["test"].append(ok)
        out["runs"][r] = {k: {"n": len(v), "agree": round(float(np.mean(v)), 3) if v else None} for k, v in rows.items()}
        out["runs"][r]["per_type"] = {q: {"n": len(v), "agree": round(float(np.mean(v)), 3)} for q, v in per_type.items()}
    for g in sorted({a.get("genre") or "?" for a in answers}):
        part = [a for a in answers if (a.get("genre") or "?") == g]
        out["unsure_by_genre"][g] = {"n": len(part), "unsure": round(float(np.mean([a["answer"] == "unsure" for a in part])), 3),
                                     "versions_disagree": round(float(np.mean([len({v["answer"] for v in (a.get("votes") or {}).values()}) > 1
                                                                               for a in part])), 3)}
    # Consistency: answers to the same item, first vs repeat.
    first: dict[str, str] = {}
    same = []
    for a in answers:
        if a.get("item") in first and a["reason"] == "repeat":
            same.append(first[a["item"]] == a["answer"])
        first.setdefault(a.get("item"), a["answer"])
    if same:
        out["consistency"] = {"n": len(same), "same_answer": round(float(np.mean(same)), 3)}
    return out
