"""The user's judgements from the viewer: file format, validation, atomic
storage, and scoring of a model version against them.

One file per track, data/gen/pattern/feedback/<track>.json:

    {"schema": "pm-pattern-feedback/1", "track": "01-techno", "updated": "2026-12-20T15:04:05",
     "rating": 4 | null, "comment": "...",
     "items": [
       {"id": "a1", "kind": "event",   "verdict": "ok" | "wrong", "type": "switch", "t": 83.42,
        "salience": 0.4, "prob": 0.71, "threshold": 0.45, "model": "mix-b", "created": "..."},
       {"id": "a2", "kind": "missing", "type": "enter", "t": 120.1, "model": "mix-b", "created": "..."},
       {"id": "a3", "kind": "span",    "verdict": "tension" | "no_tension", "t0": 60.0, "t1": 75.5, "model": "mix-b", "created": "..."}
     ]}

`t` of an event judgement is the time of the judged detection; `t` of a
"missing" item is where the playhead was when the user clicked, i.e. usually a
moment AFTER what he heard. Items are independent of the model version that
produced them, so any later version can be scored (`score_track`):

    ok       still good if the version has an event of that type within +-EVENT_TOL_S
    wrong    fixed      if it has none within +-EVENT_TOL_S
    missing  fixed      if it has one in [t - MISSING_BEFORE_S, t + MISSING_AFTER_S]
    span     agrees     if its mean tension inside the span is above (tension) /
                        not above (no_tension) its track median + TENSION_MARGIN
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

SCHEMA = "pm-pattern-feedback/1"
EVENT_TYPES = ("switch", "deviation", "enter", "leave", "release", "boundary", "fade")
KINDS = {"event": ("ok", "wrong"), "missing": (None,), "span": ("tension", "no_tension")}
EVENT_TOL_S = 0.75
MISSING_BEFORE_S = 2.5
MISSING_AFTER_S = 1.0
TENSION_MARGIN = 0.15
TRACK_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")

# ── Storage ──────────────────────────────────────────────────────────────────


def empty(track: str) -> dict:
    """Feedback document without judgements."""
    return {"schema": SCHEMA, "track": track, "updated": None, "rating": None, "comment": "", "items": []}


def validate(doc: dict, track: str) -> dict:
    """Checks and normalises a document coming from the browser (raises ValueError)."""
    if not isinstance(doc, dict) or not TRACK_RE.match(track):
        raise ValueError("bad document or track id")
    rating = doc.get("rating")
    if rating is not None and (not isinstance(rating, int) or not 1 <= rating <= 5):
        raise ValueError("rating must be 1..5 or null")
    items = []
    for it in doc.get("items", []):
        kind = it.get("kind")
        if kind not in KINDS or it.get("verdict") not in KINDS[kind]:
            raise ValueError(f"bad item kind / verdict: {it}")
        if kind == "span":
            t0, t1 = float(it["t0"]), float(it["t1"])
            if not t1 > t0 >= 0:
                raise ValueError("span needs t1 > t0 >= 0")
            core = {"t0": round(t0, 3), "t1": round(t1, 3)}
        else:
            if it.get("type") not in EVENT_TYPES:
                raise ValueError(f"unknown event type: {it.get('type')}")
            core = {"type": it["type"], "t": round(float(it["t"]), 3)}
        extra = {k: it[k] for k in ("salience", "prob", "threshold", "model", "created") if it.get(k) is not None}
        items.append({"id": str(it.get("id") or f"i{len(items)}"), "kind": kind,
                      **({"verdict": it["verdict"]} if it.get("verdict") else {}), **core, **extra})
    return {"schema": SCHEMA, "track": track, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "rating": rating,
            "comment": str(doc.get("comment", ""))[:4000], "items": items}


def load(folder: Path, track: str) -> dict:
    """Stored feedback of a track (an empty document when none)."""
    path = folder / f"{track}.json"
    if not TRACK_RE.match(track) or not path.exists():
        return empty(track)
    return json.loads(path.read_text())


def save(folder: Path, track: str, doc: dict) -> dict:
    """Validates and writes atomically (tmp + rename). Returns the stored document."""
    clean = validate(doc, track)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{track}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(clean, indent=1, ensure_ascii=False))
    os.replace(tmp, folder / f"{track}.json")
    return clean


# ── Scoring ──────────────────────────────────────────────────────────────────


def score_track(doc: dict, events: dict[str, np.ndarray], tension: np.ndarray, fps: float) -> list[dict]:
    """Scores one model version on one track's judgements.
    events: {type: event times in seconds}, tension: per-frame curve 0..1.
    Returns one row per item: {kind, verdict, type, agree: bool}."""
    rows = []
    base = float(np.median(tension)) + TENSION_MARGIN if tension.size else TENSION_MARGIN
    for it in doc.get("items", []):
        if it["kind"] == "span":
            a, b = int(it["t0"] * fps), max(int(it["t1"] * fps), int(it["t0"] * fps) + 1)
            high = bool(tension[a:b].mean() > base) if tension[a:b].size else False
            rows.append({"kind": "span", "verdict": it["verdict"], "type": "tension", "agree": high == (it["verdict"] == "tension")})
            continue
        ev = np.asarray(events.get(it["type"], []), np.float64)
        if it["kind"] == "missing":
            found = bool(((ev >= it["t"] - MISSING_BEFORE_S) & (ev <= it["t"] + MISSING_AFTER_S)).any())
            rows.append({"kind": "missing", "verdict": None, "type": it["type"], "agree": found})
        else:
            near = bool((np.abs(ev - it["t"]) <= EVENT_TOL_S).any())
            rows.append({"kind": "event", "verdict": it["verdict"], "type": it["type"], "agree": near == (it["verdict"] == "ok")})
    return rows


def summarize(rows: list[dict]) -> dict:
    """Agreement per (kind/verdict, type) and overall: {key: {n, agree, rate}}."""
    out: dict[str, dict] = {}
    for r in rows:
        tag = r["kind"] if r["verdict"] is None else f"{r['kind']}:{r['verdict']}"
        for key in (f"{tag} {r['type']}", tag, "all"):
            d = out.setdefault(key, {"n": 0, "agree": 0})
            d["n"] += 1
            d["agree"] += int(r["agree"])
    for d in out.values():
        d["rate"] = d["agree"] / d["n"]
    return dict(sorted(out.items()))
