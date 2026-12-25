"""Hand-over: the multitrack songs as PTracks for the pattern model's trainer.

    from gen.multitrack.multitrack_data import load_multitrack, LABELLED, frame_mask
    train, held_out = load_multitrack()                  # lists of PTrack, split by song and artist (split.json)
    train, held_out = load_multitrack(licences="open")   # only CC BY / CC BY-SA songs, see README

Same form as pattern/listener_data.py: `imp` (salience impulses), `lab` with the soft targets and salience windows
of joins and drop-outs, `is_gen` False, everything else 0. The mask:
* LABELLED[event] says which event types are labelled at all: only "enter" and "leave".
* Per frame: a doubtful moment (slow swell, change just under the smallest salience, the final fade) is neither an
  event nor "nothing happened". PatternSampler only carries `lab`, so the mask travels in its unused `state` column:
  bit 3 + k is set where event type k is labelled. `frame_mask(lab)` decodes it for a batch (B, L, K) -> (B, events, L);
  the sampler's padding (state 4) decodes to "not labelled".
In a loss like finetune_listener.listener_loss multiply the per-frame event loss by `frame_mask(lab)`; missing
annotations are real negatives here (`neg` = 1), unlike with the listening model.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import collections
import json
import random

import numpy as np

from gen.multitrack.common import CATALOG, LABELS, MEL, SPLIT, write_json
from gen.pattern.common import EVENTS, FPS
from gen.pattern.pattern_data import COL, N_COLS, PTrack
from gen.pattern.targets import salience_window, soft_events

LABELLED = {e: e in ("enter", "leave") for e in EVENTS}
HELD_OUT = 0.2
MASK_BIT = 3  # state uses 0..4, so bits from 3 on never collide with the padding value 4
OPEN = ("CC BY 2.0", "CC BY 3.0", "CC BY 4.0", "CC BY-SA 2.0", "CC BY-SA 3.0", "CC BY-SA 4.0")


def frame_mask(lab):
    """(..., K) label matrix (numpy or torch, uint8) -> (..., len(EVENTS)) last axis moved before time for batches:
    (B, L, K) -> (B, events, L), (T, K) -> (events, T); 1 where the event type is labelled."""
    s = lab[..., COL["state"]]
    s = s[..., 0] if s.ndim == lab.ndim else s
    rows = [(s >> (MASK_BIT + k)) & 1 for k in range(len(EVENTS))]
    if isinstance(lab, np.ndarray):
        return np.stack(rows, axis=-2)
    import torch

    return torch.stack(rows, dim=-2)


def to_track(song: dict) -> PTrack:
    """Labels + cached mel -> PTrack."""
    with np.load(MEL / f"{song['id']}.npz") as z:
        mel = z["mel"]
    r, n = json.loads((LABELS / f"{song['id']}.json").read_text()), len(mel)
    imp = np.zeros((len(EVENTS), n), np.uint8)
    for e in ("enter", "leave"):
        k = EVENTS.index(e)
        for x in r[e]:
            f = min(int(round(x["t"] * FPS)), n - 1)
            imp[k, f] = max(imp[k, f], max(1, int(round(255 * x["sal"]))))
    mask = np.array([LABELLED[e] for e in EVENTS])[:, None].repeat(n, 1)
    for a, z, e in r["unsure"]:
        mask[EVENTS.index(e), max(int(a * FPS), 0) : max(int(z * FPS), 0) + 1] = False
    soft, salw = soft_events(imp), salience_window(imp)
    mask |= (soft > 0) & np.array([LABELLED[e] for e in EVENTS])[:, None]  # a sure event wins over a doubtful neighbour
    lab = np.zeros((n, N_COLS), np.uint8)
    lab[:, COL["soft"]], lab[:, COL["salw"]] = soft.T, salw.T
    lab[:, COL["state"].start] = (mask.astype(np.uint8) << (MASK_BIT + np.arange(len(EVENTS)))[:, None]).sum(0).astype(np.uint8)
    return PTrack(song["id"], mel, lab, False, imp, song["genre"])


def make_split(songs: list[dict]) -> dict[str, str]:
    """artist -> "train" / "held_out". About 20 % of the songs of every source, whole artists only; artists that
    already have a side keep it when songs are added."""
    old = json.loads(SPLIT.read_text())["artists"] if SPLIT.exists() else {}
    side = dict(old)
    total, held = len(songs), sum(old.get(s["artist"]) == "held_out" for s in songs)
    per = collections.Counter(s["artist"] for s in songs)
    new = sorted(a for a in per if a not in side)
    random.Random(7).shuffle(new)
    for a in sorted(new, key=lambda a: per[a] > 0.08 * total):  # artists with very many songs last: they stay in training
        take = held + per[a] <= round(HELD_OUT * total) and per[a] <= 0.08 * total
        side[a] = "held_out" if take and random.Random(a).random() < 0.45 else "train"
        held += per[a] * (side[a] == "held_out")
    return side


def load_multitrack(licences: str = "all") -> tuple[list[PTrack], list[PTrack]]:
    """(training songs, held-out songs). `licences`: "all" or "open" (no NonCommercial songs)."""
    songs = [s for s in json.loads(CATALOG.read_text()) if (LABELS / f"{s['id']}.json").exists() and (MEL / f"{s['id']}.npz").exists()]
    side = json.loads(SPLIT.read_text())["artists"]
    if missing := {s["artist"] for s in songs} - set(side):
        raise RuntimeError(f"artists without a side, run multitrack_data.py: {sorted(missing)}")
    songs = [s for s in songs if licences == "all" or s["licence"] in OPEN]
    return [to_track(s) for s in songs if side[s["artist"]] == "train"], [to_track(s) for s in songs if side[s["artist"]] == "held_out"]


def main() -> int:
    """Fixes the split (split.json) and prints what the loader returns."""
    songs = [s for s in json.loads(CATALOG.read_text()) if (LABELS / f"{s['id']}.json").exists()]
    side = make_split(songs)
    write_json(SPLIT, {"artists": side, "songs": {s["id"]: side[s["artist"]] for s in songs}})
    train, held = load_multitrack()
    for name, ts in (("train", train), ("held out", held)):
        m = sum(t.length for t in ts) / FPS / 60
        ev = {e: round(sum((t.imp[EVENTS.index(e)] > 0).sum() for t in ts) / m, 2) for e in EVENTS if LABELLED[e]}
        known = np.mean([frame_mask(t.lab)[[EVENTS.index(e) for e in EVENTS if LABELLED[e]]].mean() for t in ts])
        print(f"[multitrack] {name}: {len(ts)} songs, {m:.0f} min, per minute {ev}, frames with a sure label {known:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
