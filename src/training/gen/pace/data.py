"""Batches for the pace network: chunks of songs with frame targets, played clean or in a room, at a random speed.

Targets per frame (86 per second), see `targets`:
    hit      a hit sounds (its weight), for the three frames in which it comes up
    pulse    something plays a rhythm
    level    log2 of the hits per second of the step that runs
    faster / slower   the pace just stepped up / down: 1 at the moment, fading over the time an answer is still useful
    sure     how much pulse and level count here (little right after a step: nobody can know yet; little where the label is doubtful)
    known    how much the steps count here
"""

from __future__ import annotations

import json
import random
import zlib
from dataclasses import dataclass

import numpy as np
import torch

from gen.pace.features import CENTERS, FPS, SPEC, normalise, to_power
from gen.pace.labels import MULTI, OUT

HIT, PULSE, LEVEL, FASTER, SLOWER, SURE, KNOWN = range(7)
STEP_MIN = 0.6  # octaves: smaller steps are no event
LATE = {FASTER: 0.9, SLOWER: 1.6}  # s an answer is still useful
UNSURE = {FASTER: 0.35, SLOWER: 1.0}  # s in which the new level cannot be known
JAZZ = 0.3  # weight of the events of jazz recordings: phrases, not steps


@dataclass
class Song:
    """One labelled song with its spectra on disk."""

    name: str
    source: str
    y: np.ndarray  # (T, 7) targets
    weight: float

    @property
    def length(self) -> int:
        """Frames."""
        return len(self.y)

    def spec(self, kind: str, a: int, z: int) -> np.ndarray:
        """Frames a..z of the "clean" or "room" version."""
        return CACHE[(self.name, kind)][a:z]


CACHE: dict[tuple[str, str], np.ndarray] = {}


def targets(row: dict, n: int) -> np.ndarray:
    """(n, 7) frame targets of a song."""
    y = np.zeros((n, 7), np.float32)
    f = np.round(np.array(row["hits"]) * FPS).astype(int)
    for d in (0, 1, 2):
        k = np.clip(f + d, 0, n - 1)
        np.maximum.at(y[:, HIT], k, np.minimum(np.array(row["weights"], np.float32), 1) if len(k) else np.zeros(0, np.float32))
    beats = np.array(row["beats"])
    rate = 1 / np.maximum(np.gradient(beats), 0.15)
    trust = row.get("trust") or [1.0] * len(row["steps"])
    s, end = row["steps"], [x[0] for x in row["steps"][1:]] + [row["end"]]
    for i, ((a, lv, pulse), z) in enumerate(zip(s, end)):
        i0, i1 = max(int(round(a * FPS)), 0), min(int(round(z * FPS)), n)
        if i1 <= i0:
            continue
        y[i0:i1, PULSE], y[i0:i1, SURE], y[i0:i1, KNOWN] = pulse, 1, max(trust[i], 0.15)
        y[i0:i1, LEVEL] = lv + np.log2(np.median(rate[(beats >= a - 0.01) & (beats <= z + 0.01)])) if pulse else 0
        if i == 0:
            y[i0 : i0 + int(2 * FPS), SURE] = 0.2
            y[i0:i1, SURE] *= trust[i]
            continue
        before = s[i - 1]
        kind = FASTER if (pulse, lv) > (before[2], before[1]) else SLOWER
        y[i0 : min(i0 + int(UNSURE[kind] * FPS), i1), SURE] = 0.15
        if pulse and before[2] and abs(lv - before[1]) >= STEP_MIN:
            m = min(int(LATE[kind] * FPS), n - i0)
            y[i0 : i0 + m, kind] = np.maximum(y[i0 : i0 + m, kind], np.linspace(1, 0.25, m))
            y[i0 : i0 + m, KNOWN] = max(min(trust[i], trust[i - 1]), 0.1)
        y[i0:i1, SURE] *= trust[i]
    return y


def split_of(row: dict) -> str:
    """train / val / test. Test: the held-out songs of every source; validation: a part of the training songs."""
    if row["source"] == "stems":
        side = _side("stems")[row["where"]] == "held_out"
    elif row["source"] == "rwc":
        side = int(row["name"][-3:]) % 7 == 0
    else:
        side = zlib.crc32(row["name"].encode()) % 10 == 0
    return "test" if side else "val" if zlib.crc32(row["name"].split("--")[0].encode()) % 14 == 1 else "train"


def _side(_: str, memo: dict = {}) -> dict:  # noqa: B006  read once
    if not memo:
        memo.update(json.loads((MULTI / "split.json").read_text())["songs"])
    return memo


def load(*which: str) -> dict[str, list[Song]]:
    """{split: songs}; spectra are kept in memory (about 2 MB per song)."""
    rows = json.loads((OUT / "labels.json").read_text())
    out: dict[str, list[Song]] = {w: [] for w in which}
    for r in rows:
        w, path = split_of(r), SPEC / f"{r['name']}.npz"
        if w not in out or not path.exists():
            continue
        with np.load(path) as z:
            for kind in ("clean", "room"):
                CACHE[(r["name"], kind)] = z[kind]
            n = len(z["clean"])
        source = r["source"] + (f"-{r['kind']}" if "kind" in r else "")
        out[w].append(Song(r["name"], source, targets(r, n), JAZZ if r["name"].startswith("jazz-") else 1.0))
    return out


# ── Batches ──────────────────────────────────────────────────────────────────

SHARE = {"generated": 0.40, "stems": 0.32, "stems-voice": 0.06, "stems-bare": 0.08, "rwc": 0.14}


class Sampler:
    """Random chunks of `frames` frames."""

    def __init__(self, songs: list[Song], batch: int, frames: int, seed: int = 1) -> None:
        self.rng, self.batch, self.frames = random.Random(seed), batch, frames
        self.pools = {s: [x for x in songs if x.source == s] for s in SHARE}
        self.cum = {s: np.cumsum([x.length for x in p]) / sum(x.length for x in p) for s, p in self.pools.items()}
        # Moments worth hearing: half of the chunks end soon after a step.
        self.steps = {x.name: np.nonzero(np.diff((x.y[:, FASTER] >= 0.999) | (x.y[:, SLOWER] >= 0.999), prepend=False))[0] for x in songs}

    def sample(self, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(input (B, T, 48), targets (B, T, 7), weight of the events (B,))."""
        r, xs, ys, ws = self.rng, [], [], []
        for _ in range(self.batch):
            s = r.choices(list(SHARE), list(SHARE.values()))[0]
            song = self.pools[s][int(np.searchsorted(self.cum[s], r.random()))]
            speed = 2 ** r.uniform(-0.3, 0.3)
            n = int(self.frames * speed)
            k = self.steps[song.name]
            end = int(r.choice(k)) + r.randint(20, self.frames // 2) if len(k) and r.random() < 0.5 else r.randint(0, max(song.length, n))
            a = min(max(end - n, 0), max(song.length - n, 0))
            x = torch.from_numpy(song.spec("room" if r.random() < 0.6 else "clean", a, a + n))
            y = song.y[a : a + n]
            if len(x) < n:
                x = torch.nn.functional.pad(x, (0, 0, 0, n - len(x)))
                y = np.pad(y, ((0, n - len(y)), (0, 0)))
            i = (np.arange(self.frames) + 0.5) * n / self.frames - 0.5
            j = np.clip(np.round(i).astype(int), 0, n - 1)
            xs.append(x[j])
            q = y[j].copy()
            # A hit is three frames long: at higher speed none gets lost.
            q[:, LEVEL] = np.where(q[:, PULSE] > 0, q[:, LEVEL] + np.log2(speed), 0)
            ys.append(q)
            ws.append(song.weight)
        with torch.no_grad():
            p = augment(to_power(torch.stack(xs).to(dev)))
        return normalise(p), torch.from_numpy(np.stack(ys)).to(dev), torch.tensor(ws, device=dev)


def augment(p: torch.Tensor) -> torch.Tensor:
    """Equaliser, missing lows or highs, noise floor, a hole in the spectrum: other rooms, speakers, microphones and instruments."""
    b, t, f = p.shape
    dev = p.device
    u = lambda lo, hi, *s: torch.rand(b, *s, device=dev) * (hi - lo) + lo  # noqa: E731
    on = lambda q: (torch.rand(b, 1, device=dev) < q).float()  # noqa: E731
    pos = torch.linspace(-1, 1, f, device=dev)
    octave = torch.log2(torch.tensor(CENTERS, dtype=torch.float32, device=dev) / 1000)
    g = u(-6, 6, 1) * pos
    for _ in range(3):
        g = g + u(-6, 6, 1) * torch.exp(-0.5 * ((pos - u(-1, 1, 1)) / u(0.05, 0.4, 1)) ** 2)
    g = g - on(0.4) * (u(-4.5, -2.5, 1) - octave).clamp_min(0) * u(6, 24, 1) - on(0.35) * (octave - u(1.3, 3, 1)).clamp_min(0) * u(6, 24, 1)
    width, low = u(2, 9, 1), u(0, f, 1)
    i = torch.arange(f, device=dev)[None]
    g = g - on(0.3) * ((i >= low) & (i < low + width)) * 40
    q = p * torch.pow(10.0, g[:, None] / 10)
    level = q.mean((1, 2), keepdim=True) * torch.pow(10.0, -u(8, 45, 1, 1) / 10)
    tilt = torch.pow(torch.tensor(CENTERS, dtype=torch.float32, device=dev) / 1000, u(-1, 0.4, 1))[:, None]
    return q + level * tilt * -torch.log(torch.rand(b, t, f, device=dev) + 1e-6)
