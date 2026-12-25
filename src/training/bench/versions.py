"""All model versions on the same 76 held-out real songs (paper, section 7.2), with the noise ceiling of the reference.

* Events: the decoder a live system can run (decode.stream_events), one-to-one matching within +-1 s. The threshold of each
  detector is chosen on one half of the songs and applied to the other half. Differences: paired bootstrap over songs.
* `sure`: marks of a kind and size that are right in fewer than 45 % of the cases on the hidden controls do not count, neither as
  references nor against a detection next to them.
* `any`: all kinds merged into "something changes".
* Tension: correlation over all frames, and how many strong builds (reference above 0.4) lift the curve above 0.3.
* Ceiling: the exact truth of the 28 hidden control tracks, scored against the listening model's marks as if it were a model.

Usage (repo root): PATTERN_SET=v4 $PY src/training/bench/versions.py            -> results/versions.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from gen.pattern.astra_score import curve, hits
from gen.pattern.common import CHANNELS, EVENTS, FPS, REGS, RUNS
from gen.pattern.decode import FALL, stream_events
from gen.pattern.listener_data import annotated, load_listener, trust
from gen.pattern.pattern_data import COL, iter_full_tracks, load_gen_track
from gen.pattern.pattern_model import load_checkpoint, probabilities
from gen.pattern.train_large import is_val

OUT = Path(__file__).resolve().parents[3] / "results" / "versions.json"
VERSIONS = ("v3-mix-long", "v4.1", "v6", "v7", "v8", "v9", "t1")
GRID = np.arange(0.2, 0.96, 0.05)
TOL, SURE = 1.0, 0.45
CHANGES = tuple(e for e in EVENTS if e != "deviation")
TENSION, REFERENCE = CHANNELS.index("tension"), COL["reg"].start + REGS.index("tension")


def f1(a: np.ndarray) -> float:
    """(..., 3) hits, references, detections -> F over all of them."""
    a = a.reshape(-1, 3).sum(0)
    return float(2 * a[0] / max(a[1] + a[2], 1))


@torch.no_grad()
def predict(run: str, tracks: list) -> list[np.ndarray]:
    """Probabilities (channels, frames) of every track."""
    net, cfg = load_checkpoint(str(RUNS / run / "final.pt"))
    out = {}
    for group, mel in iter_full_tracks(tracks, torch.device("cpu"), batch_size=2, agc=cfg["agc"]):
        p = probabilities(net(mel)).float().numpy()
        out.update({t.name: p[i, :, : t.length] for i, t in enumerate(group)})
    return [out[t.name] for t in tracks]


def merge(times: np.ndarray, gap: float = 1.0) -> np.ndarray:
    """Times closer than `gap` count once."""
    out: list[float] = []
    for t in np.sort(times):
        if not out or t - out[-1] > gap:
            out.append(float(t))
    return np.array(out)


def marks(track, event: str) -> tuple[np.ndarray, np.ndarray]:
    """(sure marks, doubtful marks) of the listening model in seconds."""
    k = EVENTS.index(event)
    f = np.nonzero(track.imp[k])[0]
    ok = track.lab[f, COL["trust"].start + k] >= SURE * 255
    return f[ok] / FPS, f[~ok] / FPS


def count(ref: np.ndarray, doubt: np.ndarray, est: np.ndarray) -> list[float]:
    """Hits, references, detections; detections beside a doubtful mark are left out."""
    skip = sum(1 for t in est if len(doubt) and np.abs(doubt - t).min() <= TOL and (not len(ref) or np.abs(ref - t).min() > TOL))
    return [hits(ref, est, TOL), len(ref), len(est) - skip]


def two_halves(table: dict[float, np.ndarray]) -> np.ndarray:
    """Counts per song with the threshold that is best on the OTHER half of the songs."""
    n = len(next(iter(table.values())))
    side, out = np.arange(n) % 2, np.zeros((n, 3))
    for s in (0, 1):
        best = max(table, key=lambda g: f1(table[g][side != s]))
        out[side == s] = table[best][side == s]
    return out


def score(tracks: list, P: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Per measure the counts per song."""
    out = {}
    cues = lambda p, e, g: stream_events(p[CHANNELS.index(e)], g, fall=FALL)[0] / FPS  # noqa: E731
    for e in EVENTS:
        out[e] = two_halves({g: np.array([count(np.concatenate(marks(t, e)), np.zeros(0), cues(p, e, g)) for t, p in zip(tracks, P)], float) for g in GRID})
    out["switch, sure"] = two_halves({g: np.array([count(*marks(t, "switch"), cues(p, "switch", g)) for t, p in zip(tracks, P)], float) for g in GRID})
    any_ref = [merge(np.concatenate([marks(t, e)[0] for e in EVENTS])) for t in tracks]
    out["any"] = two_halves({g: np.array([count(r, np.zeros(0), merge(np.concatenate([cues(p, e, g) for e in CHANGES]))) for r, p in zip(any_ref, P)], float)
                             for g in GRID})
    return out


def builds(tracks: list, P: list[np.ndarray]) -> tuple[int, int]:
    """(strong builds in which the curve passes 0.3, strong builds)."""
    seen = n = 0
    for t, p in zip(tracks, P):
        y = t.lab[:, REFERENCE] / 255
        d = np.diff(np.concatenate([[0], (y > 0.1).astype(int), [0]]))
        for a, z in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if y[a:z].max() > 0.4 and z - a > 4 * FPS:
                n, seen = n + 1, seen + bool(p[TENSION, a:z].max() > 0.3)
    return seen, n


def ceiling() -> dict:
    """What a perfect model would reach against the listening model's marks (hidden controls)."""
    rows = list(annotated("control").values())
    truth = [load_gen_track(r["track"]) for r in rows]
    out = {}
    at = lambda t, e, low: np.nonzero(t.imp[EVENTS.index(e)] >= max(1, low * 255))[0] / FPS  # noqa: E731
    said = lambda r, e, sure: np.array([x["t"] for x in r["ann"]["events"] if x["type"] == e and (trust(e, x.get("size", 0.5)) >= SURE) == sure])  # noqa: E731
    for e in EVENTS:
        out[e] = f1(np.array([count(np.concatenate([said(r, e, True), said(r, e, False)]), np.zeros(0), at(t, e, 0)) for r, t in zip(rows, truth)], float))
    out["switch, sure"] = f1(np.array([count(said(r, "switch", True), said(r, "switch", False), at(t, "switch", 0.18)) for r, t in zip(rows, truth)], float))
    out["any"] = f1(np.array([count(merge(np.concatenate([said(r, e, True) for e in EVENTS])), np.zeros(0),
                                    merge(np.concatenate([at(t, e, 0.18) for e in EVENTS]))) for r, t in zip(rows, truth)], float))
    a, b = [], []
    for r, t in zip(rows, truth):
        y = t.lab[:, REFERENCE] / 255
        n = int(len(y) / FPS / 0.5)
        a.append(y[(np.arange(n) * 0.5 * FPS).astype(int)])
        b.append(curve(r["ann"], n))
    return {"tracks": len(rows), "f": out, "tension_r": float(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1])}


def pooled(tracks: list, P: list[np.ndarray], idx: np.ndarray) -> float:
    """Tension correlation over all frames of the chosen songs."""
    return float(np.corrcoef(np.concatenate([P[i][TENSION] for i in idx]), np.concatenate([tracks[i].lab[:, REFERENCE] for i in idx]))[0, 1])


def main() -> int:
    """CLI entry point."""
    train, held = load_listener(workers=1)
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(held), len(held)) for _ in range(1000)]
    P = {v: predict(v, held) for v in VERSIONS}
    S = {v: score(held, P[v]) for v in VERSIONS}
    res = {"songs": len(held), "minutes": round(sum(t.length for t in held) / FPS / 60), "ceiling": ceiling(), "versions": {}}
    for v in VERSIONS:
        seen, n = builds(held, P[v])
        genres = {g: round(float(np.mean([np.corrcoef(p[TENSION], t.lab[:, REFERENCE])[0, 1] for t, p in zip(held, P[v])
                                          if t.genre == g and t.lab[:, REFERENCE].std() > 2])), 3) for g in sorted({t.genre for t in held})}
        r = {"tension_r": pooled(held, P[v], np.arange(len(held))), "builds_seen": [seen, n], "tension_by_genre": genres, "events": {}}
        for e, a in S[v].items():
            d = np.array([f1(a[i]) - f1(S["v8"][e][i]) for i in draws])
            c = a.sum(0)
            r["events"][e] = {"f": f1(a), "found": c[0] / c[1], "right": c[0] / max(c[2], 1), "minus_v8": [float(np.quantile(d, q)) for q in (0.025, 0.975)]}
        d = np.array([pooled(held, P[v], i) - pooled(held, P["v8"], i) for i in draws[:300]])
        r["tension_minus_v8"] = [float(np.quantile(d, q)) for q in (0.025, 0.975)]
        res["versions"][v] = r
        print(v, json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k != "events"}), {e: round(x["f"], 3) for e, x in r["events"].items()}, flush=True)
    # v8, v9 and their mean on every song neither was trained on: 44 validation + 76 held-out songs.
    more = [t for t in train if is_val(t.name, 11)] + held
    Q = {v: predict(v, more) for v in ("v8", "v9")}
    Q["mean"] = [(a + b) / 2 for a, b in zip(Q["v8"], Q["v9"])]
    M = {v: score(more, q) for v, q in Q.items()}
    draws = [rng.integers(0, len(more), len(more)) for _ in range(1000)]
    res["v8_v9_mean"] = {"songs": len(more)}
    for v in Q:
        row = {e: {"f": f1(a), "minus_v9": [float(np.quantile([f1(a[i]) - f1(M["v9"][e][i]) for i in draws], q)) for q in (0.025, 0.975)]} for e, a in M[v].items()}
        d = [pooled(more, Q[v], i) - pooled(more, Q["v9"], i) for i in draws[:300]]
        row["tension_r"] = {"f": pooled(more, Q[v], np.arange(len(more))), "minus_v9": [float(np.quantile(d, q)) for q in (0.025, 0.975)]}
        res["v8_v9_mean"][v] = row
    OUT.write_text(json.dumps(res, indent=1))
    print("ceiling", json.dumps(res["ceiling"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
