"""Tension curve ("Spannung") of a generated track, from its labels.

Tension rises while the music signals that something is about to happen and
falls back the moment it happens. Every *tension device* is a time span with a
ramp; concurrent devices combine as a noisy-or, so more devices mean more
tension and the curve stays inside 0..1:

    tension(t) = 1 - prod_d (1 - a_d * u_d(t) ** SHAPE),   u_d = (t - t0_d) / (t1_d - t0_d) in 0..1

    a_d = BASE[device] * length_factor(span in bars) * (1 + 0.15 * (layers - 1), capped at 1.3)
    length_factor(n) = clip(0.4 + 0.15 * log2(n), 0.4, 1)     1 bar 0.4, 4 bars 0.7, 16 bars 1.0

A device ends at its release point and its contribution falls to 0 there
(quick reset). Devices, all instrument-agnostic:
    build     a build-up section (section state `buildup`)
    riser, sweep (fx intensity rising), roll (notes per bar accelerating),
    velocity (hits getting louder), hpf (low end being filtered away),
    cutoff (filter opening), gain (something fading in), register (notes
    moving up)   — `gradual_start` events that rise and belong to no composer device
    fill      a drum fill / roll that leads into a phrase or section boundary,
              from its first fill note to the bar end
    composer devices (pop / hip-hop / band, LABELS.md "Tension devices"): every
    `tension_device` event, exactly as the composer specifies — amplitude =
    its `strength` (already graded by length), span = `t` .. release point
    `t_end`, shape `ramp` (u ** 1.5) or `hold` (constant: something is missing —
    a stop, a stripped arrangement). This covers crescendos, long build fills,
    snare builds, risers, filter moves incl. `underwater` (a filter CLOSING
    before the hook), register climbs, stops, beat cuts, tacets, half-time and
    the ritardando into a last chorus. Gradual events with a `device_id` and
    fills inside a device with `has_fill` are parts of that device and not
    counted again. The device part equals the composer's reference curve
    (`gen.labels.device_tension`, frame key `device_tension`; tested).
Not tension: falling ramps without a device (fade-outs, filters closing: the
`fade` target), a ritardando at the very end of a track (an ending), drum
ornaments inside a phrase (a trap hi-hat roll on a random beat: a deviation
event, but nothing is coming), and every ramp the composer marks `tension: false`
(decoys of the scenario controls: a mix move that ends in a plateau, a swell that
subsides, filter play inside a groove). `release_points` lists where tension
collapses; `answered_releases` keeps only those where something answers (see there).
"""

from __future__ import annotations

import math

import numpy as np

from gen.pattern.common import FPS

SHAPE = 1.5  # ramp exponent: slow start, steep finish
BASE = {"build": 0.55, "riser": 0.45, "roll": 0.45, "sweep": 0.35, "hpf": 0.3, "cutoff": 0.3,
        "velocity": 0.25, "gain_db": 0.25, "register": 0.3, "fill": 0.4}
RELEASE_MIN = 0.12  # a fall of at least this within one frame is a release


def length_factor(n_bars: float) -> float:
    """Grading by span length: a one-bar fill is small, a 16-bar build-up is full."""
    return float(min(1.0, max(0.4, 0.4 + 0.15 * math.log2(max(n_bars, 1e-6)))))


def is_rising(event: dict) -> bool:
    """True when a gradual_start event ramps upwards (to > from)."""
    a, b = event.get("from"), event.get("to")
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and b > a


def boundary_fills(labels: dict, fills: list[tuple[float, float, int]]) -> list[tuple[float, float]]:
    """Drum fills (start, end, bar) that are tension: the bar is the last of its
    phrase or of its section (the fill leads into a boundary), and no composer
    device with `has_fill` already contains it. Everything else is ornament."""
    bars = labels["bars"]
    covered = [(e["t"], e["t_end"]) for e in labels["events"] if e["type"] == "tension_device" and e.get("has_fill")]
    out = []
    for t0, t1, b in fills:
        bar = bars[b]
        last_of_phrase = bar.get("bar_in_phrase", -1) == bar.get("phrase_len", 0) - 1
        last_of_section = b + 1 >= len(bars) or bars[b + 1].get("section") != bar.get("section")
        inside = any(c0 - 1e-3 <= t0 and t1 <= c1 + 1e-3 for c0, c1 in covered)
        if (last_of_phrase or last_of_section) and not inside:
            out.append((t0, t1))
    return out


def devices(labels: dict, fills: list[tuple[float, float, int]]) -> list[dict]:
    """All tension devices of a track: {kind, t0, t1, amp, shape, bars}. `fills`
    are the (start, end, bar) of drum fills (computed in targets.py)."""
    bar_len = float(np.median([b["t_end"] - b["t"] for b in labels["bars"]]))
    out = []
    for s in labels["sections"]:
        if s["state"] == "buildup":
            out.append({"kind": "build", "t0": s["t_start"], "t1": s["t_end"], "n": 1})
    # Rising ramps outside composer devices: the same parameter over the same span in several layers is one device.
    merged: dict[tuple, dict] = {}
    for e in labels["events"]:
        if (e["type"] == "gradual_start" and "device_id" not in e and e.get("tension") is not False
                and is_rising(e) and e["param"] in BASE):
            key = (e["param"], round(e["t"], 2), round(e["t_end"], 2))
            d = merged.setdefault(key, {"kind": e["param"], "t0": e["t"], "t1": e["t_end"], "n": 0})
            d["n"] += 1
    out += list(merged.values())
    out += [{"kind": "fill", "t0": a, "t1": b, "n": 1} for a, b in boundary_fills(labels, fills)]
    for d in out:
        d["bars"] = (d["t1"] - d["t0"]) / bar_len
        d["amp"] = BASE[d["kind"]] * length_factor(d["bars"]) * min(1.3, 1 + 0.15 * (d["n"] - 1))
        d["shape"] = "ramp"
    # Composer devices: strength and shape as labelled.
    for e in labels["events"]:
        if e["type"] == "tension_device":
            out.append({"kind": e["device"], "t0": e["t"], "t1": e["t_end"], "amp": float(e["strength"]),
                        "shape": e.get("shape", "ramp"), "bars": (e["t_end"] - e["t"]) / bar_len, "composer": True})
    return [d for d in out if d["t1"] > d["t0"]]


def tension_curve(devs: list[dict], n_frames: int) -> np.ndarray:
    """Devices -> float32 tension per frame (noisy-or; ramps rise as u ** SHAPE, holds are constant)."""
    idx = np.arange(n_frames)
    keep = np.ones(n_frames, np.float64)
    for d in devs:
        # Frame range of the device; the release frame round(t1 * FPS) is already outside.
        a, b = int(round(d["t0"] * FPS)), int(round(d["t1"] * FPS))
        if b <= a:
            continue
        u = (idx - a) / (b - a)
        level = np.ones(n_frames) if d.get("shape") == "hold" else np.clip(u, 0, 1) ** SHAPE
        keep *= 1.0 - min(d["amp"], 1.0) * np.where((u >= 0) & (u < 1), level, 0.0)
    return (1.0 - keep).astype(np.float32)


# Section flags (scenario controls) that mark a build which is NOT answered: the old groove returns
# (`return`: cut-off build), a second build starts (`second_build`), the drop is withheld (`late_entry`).
UNANSWERED_FLAGS = {"return", "second_build", "late_entry"}


def answered_releases(labels: dict, points: list[tuple[int, float]], n_frames: int) -> list[tuple[int, float]]:
    """Release points where something answers the tension. A fall of the curve is NOT a release when
    it happens at the start of a section flagged as unanswered (UNANSWERED_FLAGS) or where a
    `tension_device` with `release: "none"` ends, or where a hold device (a stop, the fake-out bar) begins
    and carries the tension on to its own release — unless a `drop` event or an answered device
    (release not "none") ends at the same moment (within 2 frames). Decision (round 4): a build is
    tension while it runs, whatever follows (a causal model cannot know the outcome); its RELEASE
    exists only where the music answers it. Phrase-end fills keep their small release (the next phrase
    is the answer)."""
    near = 2

    def frame(t: float) -> int:
        return int(min(max(round(t * FPS), 0), n_frames - 1))

    unanswered = {frame(s["t_start"]) for s in labels["sections"] if UNANSWERED_FLAGS & set(s.get("flags", []))}
    unanswered |= {frame(e["t_end"]) for e in labels["events"] if e["type"] == "tension_device" and e.get("release") == "none"}
    # A hole that starts while a build runs (the fake-out bar, a stop) carries the tension on to its own
    # release: the ramps ending at the start of the hole are no release.
    unanswered |= {frame(e["t"]) for e in labels["events"]
                   if e["type"] == "tension_device" and e.get("shape") == "hold" and e["t_end"] - e["t"] > 0.25}
    answered = {frame(e["t"]) for e in labels["events"] if e["type"] == "drop"}
    answered |= {frame(e["t_end"]) for e in labels["events"] if e["type"] == "tension_device" and e.get("release") not in (None, "none")}
    out = []
    for f, level in points:
        if any(abs(f - u) <= near for u in unanswered) and not any(abs(f - a) <= near for a in answered):
            continue
        out.append((f, level))
    return out


def release_points(tension: np.ndarray) -> list[tuple[int, float]]:
    """(frame, level before) wherever tension falls by >= RELEASE_MIN from one frame to the next."""
    fall = tension[:-1] - tension[1:]
    return [(int(i) + 1, float(tension[i])) for i in np.nonzero(fall >= RELEASE_MIN)[0]]
