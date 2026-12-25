"""Review mode, tap-along: the user holds a key while tension builds.

He listens to a track (or its first TAP_MAX_S seconds) and holds F while
tension is building, J while it is building strongly, and taps Space at the
release. That gives a continuous curve — the same kind of thing the model
outputs — and far more labelled seconds per minute than yes / no items.

Storage: one file per take, append-only, in
feedback/review/tap/<YYYY-MM-DD>/<time>-<id>.json, RAW key events included:

    {"schema": "pm-pattern-tap/1", "id": "...", "track": "...", "genre": "...", "split": "train" | "test",
     "clip": [0.0, 150.0], "playback_rate": 1.0, "take": 2, "redo_of": "<id>" | null, "block": 1, "session": "foundation",
     "lag_ms": 180, "lag_source": "calibration", "calibration": {"taps_ms": [...], "n": 14},
     "events": [{"key": "build" | "strong" | "release", "type": "down" | "up", "audio_t": 31.42, "perf_ms": 81234.5}, ...],
     "complete": true, "created": "..."}

`audio_t` is the audio position when the key event arrived (raw); the
corrected time is audio_t - lag_ms / 1000 (reaction latency, from the short
click calibration at the start of a sitting). Nothing is corrected in the file.

Scoring a model against a tap curve (`score_tap`):
    auc       does the model's tension rank the held seconds above the rest (0.5 = chance)
    r         correlation of the model's tension with the tap level (0 / 0.5 / 1), both smoothed over 1 s
    rises     share of hold starts at which the model's tension is above its track
              median + 0.15 somewhere in [-2 s, +4 s]
    releases  share of hold ends / release taps with a model release event (or a fall of
              tension >= 0.12) within +-1.5 s
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from gen.pattern import feedback as FB
from gen.pattern.common import FEEDBACK, FPS
from gen.pattern.feedback import TENSION_MARGIN

SCHEMA = "pm-pattern-tap/1"
TAP_MAX_S = 150.0  # longer tracks are tapped for their first 2.5 minutes
LEVEL = {"build": 0.5, "strong": 1.0}
RISE_WINDOW_S = (-2.0, 4.0)
RELEASE_TOL_S = 1.5

# ── Storage ──────────────────────────────────────────────────────────────────


def tap_dir(folder: Path | None = None) -> Path:
    """Folder of the tap-along takes."""
    return (folder or FEEDBACK) / "review" / "tap"


def save_take(record: dict, folder: Path | None = None) -> dict:
    """Validates one take and writes it to a new file (never overwrites)."""
    if not FB.TRACK_RE.match(str(record.get("track", ""))) or not isinstance(record.get("events"), list):
        raise ValueError("bad track or events")
    events = []
    for e in record["events"]:
        if e.get("key") not in ("build", "strong", "release") or e.get("type") not in ("down", "up"):
            raise ValueError(f"bad key event: {e}")
        events.append({"key": e["key"], "type": e["type"], "audio_t": round(float(e["audio_t"]), 3), "perf_ms": round(float(e.get("perf_ms", 0)), 1)})
    now = time.time()
    rec = {"schema": SCHEMA, "id": uuid.uuid4().hex[:12], **{k: record.get(k) for k in (
        "track", "genre", "split", "clip", "playback_rate", "take", "redo_of", "block", "session", "lag_ms", "lag_source", "calibration",
        "reason", "complete")}, "events": events, "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now))}
    day = tap_dir(folder) / time.strftime("%Y-%m-%d", time.localtime(now))
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"{time.strftime('%H%M%S', time.localtime(now))}-{rec['id']}.json"
    tmp = day / f".{rec['id']}.tmp"
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    os.link(tmp, path)  # fails if the name exists: a take is never replaced
    os.unlink(tmp)
    return rec


def load_takes(folder: Path | None = None, valid_only: bool = True) -> list[dict]:
    """Stored takes, oldest first. `valid_only`: complete takes that were not redone later."""
    takes = []
    for p in sorted(tap_dir(folder).glob("*/*.json")):
        try:
            takes.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    takes.sort(key=lambda t: t.get("created", ""))
    if not valid_only:
        return takes
    redone = {t["redo_of"] for t in takes if t.get("redo_of")}
    return [t for t in takes if t.get("complete") and t["id"] not in redone]


# ── Curve and scoring ────────────────────────────────────────────────────────


def tap_curve(take: dict, n_frames: int) -> tuple[np.ndarray, list[float], np.ndarray]:
    """A take -> (level per frame 0 / 0.5 / 1, release times in s, mask of the frames that were listened to).
    Times are corrected by the take's reaction lag."""
    lag = float(take.get("lag_ms") or 0.0) / 1000.0
    level = np.zeros(n_frames, np.float32)
    held: dict[str, float] = {}
    releases: list[float] = []
    t_end = take["clip"][1]

    def fill(key: str, a: float, b: float) -> None:
        fa, fb = int(max(0, round((a - lag) * FPS))), int(min(n_frames, round((b - lag) * FPS)))
        level[fa:fb] = np.maximum(level[fa:fb], LEVEL[key])

    for e in sorted(take["events"], key=lambda e: e["audio_t"]):
        if e["key"] == "release":
            if e["type"] == "down":
                releases.append(e["audio_t"] - lag)
        elif e["type"] == "down":
            held.setdefault(e["key"], e["audio_t"])
        elif e["key"] in held:
            fill(e["key"], held.pop(e["key"]), e["audio_t"])
    for key, a in held.items():  # still held when the excerpt ended
        fill(key, a, t_end)
    heard = np.zeros(n_frames, bool)
    heard[int(take["clip"][0] * FPS) : int(min(n_frames, take["clip"][1] * FPS))] = True
    return level, releases, heard


def _smooth(x: np.ndarray, frames: int) -> np.ndarray:
    """Moving average over `frames`."""
    k = np.ones(max(1, frames)) / max(1, frames)
    return np.convolve(x, k, mode="same")


def score_tap(tension: np.ndarray, release_times: np.ndarray, take: dict) -> dict:
    """One model (its tension curve and its release event times) against one take (see module docstring)."""
    level, taps, heard = tap_curve(take, tension.size)
    y, p = level[heard] > 0, tension[heard]
    out: dict = {"held_share": float(y.mean()), "seconds": float(heard.sum() / FPS)}
    if 0 < y.sum() < y.size:
        ranks = rankdata(p)  # average ranks: ties count half
        out["auc"] = float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
        a, b = _smooth(level, int(FPS))[heard], _smooth(tension, int(FPS))[heard]
        out["r"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    edges = np.diff(np.concatenate([[0], (level > 0).astype(np.int8), [0]]))
    starts, ends = np.nonzero(edges == 1)[0] / FPS, np.nonzero(edges == -1)[0] / FPS
    base = float(np.median(tension)) + TENSION_MARGIN
    rises = [bool(tension[int(max(0, (s + RISE_WINDOW_S[0]) * FPS)) : int((s + RISE_WINDOW_S[1]) * FPS) + 1].max() > base) for s in starts]
    rel = sorted(set(np.round(ends, 2)) | set(np.round(taps, 2)))
    fall = np.concatenate([[0.0], tension[:-1] - tension[1:]])
    hits = []
    for t in rel:
        a, b = int(max(0, (t - RELEASE_TOL_S) * FPS)), int((t + RELEASE_TOL_S) * FPS) + 1
        hits.append(bool((np.abs(np.asarray(release_times) - t) <= RELEASE_TOL_S).any() or (fall[a:b].max() if b > a else 0) >= 0.12))
    out.update(n_rises=len(rises), rises_hit=float(np.mean(rises)) if rises else None, n_releases=len(hits),
               releases_hit=float(np.mean(hits)) if hits else None)
    return out


def self_consistency(a: dict, b: dict, n_frames: int) -> dict:
    """Two takes of the same track: agreement of the held / not held frames and correlation of the smoothed curves."""
    la, _, ha = tap_curve(a, n_frames)
    lb, _, hb = tap_curve(b, n_frames)
    m = ha & hb
    x, y = _smooth(la, int(FPS))[m], _smooth(lb, int(FPS))[m]
    return {"same_state": float(((la > 0) == (lb > 0))[m].mean()),
            "r": float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None, "seconds": float(m.sum() / FPS)}


def estimate_lag_ms(take: dict, onset_strength: np.ndarray, max_ms: float = 600.0) -> float | None:
    """Second opinion on the reaction lag, without calibration: the shift (0..max_ms) at which the
    key-down times line up best with rises of the audio's loudness (cross-correlation). None when there are too few events."""
    downs = np.array([e["audio_t"] for e in take["events"] if e["type"] == "down"])
    if downs.size < 6:
        return None
    best, best_v = None, -np.inf
    for lag in np.arange(0.0, max_ms + 1, 1000.0 / FPS):
        idx = np.round((downs - lag / 1000.0) * FPS).astype(int)
        idx = idx[(idx >= 0) & (idx < onset_strength.size)]
        v = float(onset_strength[idx].mean()) if idx.size else -np.inf
        if v > best_v:
            best, best_v = float(lag), v
    return best
