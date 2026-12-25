"""Targets of the pattern model from a generated track's labels.

Input: `labels.json` (schema pmgen-labels/1, gen/LABELS.md) and the frame
labels `frames_hx.npz` (state, section_energy at the model's frame rate).
Output (`build_targets`): arrays over the T frames of the track's mel

    imp     uint8 (len(EVENTS), T)   salience * 255 (>= 1) at the frame of each event, else 0
    act     uint8 (len(FRAMES), T)   1 while it is happening (fade)
    state   uint8 (T)                0 groove, 1 breakdown, 2 buildup, 3 drop, 4 silence
    reg     uint8 (len(REGS), T)     energy, tension, same1, same4, age, each * 255

Behaviour changes (instrument-agnostic; several layers changing at once are
ONE event with a higher salience, see salience.py):
* switch     the repeating pattern changes to a different one (pattern_switch
             of any layer whose old and new pattern are established)
* deviation  a bar departs from the pattern and returns (fill, roll, extra or
             omitted notes, variation, ending); time = its first audible difference
* enter / leave   something joins / drops out of the arrangement
* release    tension collapses (drop, end of a riser or fill); salience =
             tension level just before (tension.py)
Continuous:
* tension    see tension.py;  fade: a falling ramp runs (fade-out, filter closing)
* same1 / same4   audible share of the bar that repeats the bar 1 / 4 bars ago
* age        bars since the last change of salience >= AGE_MIN_SALIENCE, / AGE_CAP_BARS
`soft_events` / `salience_window` turn the impulses into training targets.
"""

from __future__ import annotations

import numpy as np

from gen.pattern import salience as S
from gen.pattern import tension as TN
from gen.pattern.common import AGE_CAP_BARS, AGE_MIN_SALIENCE, EVENTS, FPS, FRAMES, MIN_SALIENCE, REGS, late_frames

FILL_KINDS = {"fill", "roll"}

# ── Helpers ──────────────────────────────────────────────────────────────────


def frame_of(t: float, n_frames: int) -> int:
    """Frame nearest to time t, clipped into the track."""
    return int(min(max(round(t * FPS), 0), n_frames - 1))


def _span(arr: np.ndarray, t0: float, t1: float, value: float = 1) -> None:
    """Sets arr[frame(t0) .. frame(t1)) to `value` (at least one frame)."""
    n = arr.shape[0]
    a = frame_of(t0, n)
    b = min(max(int(round(t1 * FPS)), a + 1), n)
    arr[a:b] = value


def _first_tagged(layer: dict, bar: int, tags: set[str], default: float) -> float:
    """Time of the first note of `layer` in `bar` carrying one of `tags` (default if none)."""
    on = layer.get("onsets", {})
    ts = [t for t, b, tg in zip(on.get("t", []), on.get("bar", []), on.get("tags", [])) if b == bar and tags & set(tg)]
    return min(ts) if ts else default


def first_difference(layer: dict, bar: int, bars: list[dict]) -> float | None:
    """Time at which `layer` first sounds different in `bar` than its pattern makes one expect: an onset the pattern
    does not have, or the moment of an onset that stays away. The pattern is the neighbouring bar that is most alike
    (1, 2 or 4 bars away: loops can be longer than a bar). None when the onsets are the same (other notes, accents)."""
    on = layer.get("onsets", {})
    where: dict[int, list[float]] = {}
    near = [b for d in (1, 2, 4) for b in (bar - d, bar + d) if 0 <= b < len(bars)]
    for t, b in zip(on.get("t", []), on.get("bar", [])):
        if b == bar or b in near:
            where.setdefault(b, []).append((t - bars[b]["t"]) / max(bars[b]["t_end"] - bars[b]["t"], 1e-6))
    mine, best = where.get(bar, []), None
    for b in near:
        other = where.get(b)
        if not other:
            continue
        gone = [x for x in other if not any(abs(x - y) < 0.03 for y in mine)]
        new = [y for y in mine if not any(abs(x - y) < 0.03 for x in other)]
        n = len(gone) + len(new)
        if best is None or n < best[0]:
            best = (n, min(gone + new, default=None))
    if best is None or best[1] is None:
        return None
    t0, t1 = bars[bar]["t"], bars[bar]["t_end"]
    return t0 + min(max(best[1], 0.0), 1.0) * (t1 - t0)


# ── Per-bar behaviour changes ────────────────────────────────────────────────


def bar_changes(labels: dict, levels: dict | None = None) -> dict:
    """Aggregates the layer events per bar. Returns
    {"switch" | "deviation" | "enter" | "leave": {bar: (time, salience)}, "fills": [(t0, t1, bar)]}.
    `levels`: measured layer loudness (layer_levels.npz) for the salience; None = role prior."""
    bars = labels["bars"]
    layers = {la["id"]: la for la in labels["layers"]}
    w = S.bar_weights(labels, levels)
    sums = S.bar_weight_sums(labels["layers"], w, len(bars))
    floor = S.floor_of(sums, levels is not None)
    changed: dict[str, dict[int, dict[str, float]]] = {k: {} for k in ("switch", "deviation", "enter", "leave")}
    times: dict[int, dict[str, float]] = {}  # per bar and layer: first audible difference
    fill_start: dict[int, float] = {}
    holes = hole_starts(labels)
    for e in labels["events"]:
        la, bar = layers.get(e.get("layer", "")), e.get("bar", 0)
        if la is None or bar >= len(bars):
            continue
        typ = e["type"]
        if typ == "pattern_switch" and not la.get("oneshot") and S.switch_is_established(la, e["facet"], bar):
            k = 1.0 if e["facet"] == "rhythm" else S.PITCH_ONLY_FACTOR
            d = changed["switch"].setdefault(bar, {})
            d[la["id"]] = max(d.get(la["id"], 0.0), k)
        elif typ in ("layer_enter", "layer_leave"):
            changed["enter" if typ == "layer_enter" else "leave"].setdefault(bar, {})[la["id"]] = 1.0
        elif typ == "deviation" and e.get("facets") and S.deviation_is_established(la, bar):
            kinds = set(e.get("kinds", []))
            k = max((S.KIND_FACTOR.get(x, 0.4) for x in kinds), default=0.4)
            changed["deviation"].setdefault(bar, {})[la["id"]] = k
            # The first audible difference (until 2026-12-24 omitted notes sat on the bar line, 0.65 s too early).
            t = holes[bar] if "omit" in kinds and bar in holes else first_difference(la, bar, bars)
            if t is None:
                t = _first_tagged(la, bar, kinds, holes.get(bar, bars[bar]["t"]))
            times.setdefault(bar, {})[la["id"]] = t
            if la["group"] == "drums" and kinds & FILL_KINDS:
                fill_start[bar] = min(fill_start.get(bar, t), t)
    out: dict = {}
    for typ, per_bar in changed.items():
        out[typ] = {}
        for bar, d in per_bar.items():
            sal = S.share(sum(S.change_weight(w[lid], bar) * k for lid, k in d.items()), sums, bar, floor)
            if sal >= MIN_SALIENCE:
                t = bars[bar]["t"]
                if typ == "deviation":
                    # The earliest among the layers one really notices (at least half the weight of the clearest one).
                    loud = {lid: S.change_weight(w[lid], bar) * k for lid, k in d.items()}
                    t = min(times[bar][lid] for lid, v in loud.items() if v >= 0.5 * max(loud.values()))
                out[typ][bar] = (t, sal)
    out["fills"] = [(t, bars[b]["t_end"], b) for b, t in sorted(fill_start.items())]
    return out


HOLE_SCENARIOS = {"dropped_beat", "pause"}
HOLE_DEVICES = {"stop", "tag_stop", "beat_cut", "tacet"}


def hole_starts(labels: dict) -> dict[int, float]:
    """bar -> time at which a hole (omitted notes) really starts in that bar. Omitted notes have no
    onset, so an `omit` deviation would sit at the bar line, up to three beats before anything is
    audible; the scenario events (`dropped_beat`, `pause`: exact `t`) and the hold devices that stop
    the music (`stop`, `tag_stop`, `beat_cut`, `tacet`) give the real start."""
    bars = labels["bars"]
    out: dict[int, float] = {}
    for e in labels["events"]:
        if (e["type"] == "scenario" and e.get("name") in HOLE_SCENARIOS) or (e["type"] == "tension_device" and e.get("device") in HOLE_DEVICES):
            b = e.get("bar")
            if b is not None and 0 <= b < len(bars) and bars[b]["t"] - 1e-6 <= e["t"] < bars[b]["t_end"]:
                out[b] = min(out.get(b, e["t"]), e["t"])
    return out


def repetition(labels: dict, lag: int, weights: dict[str, list[float]] | None = None) -> np.ndarray:
    """Per bar: audible share of the music that repeats the bar `lag` bars
    ago (same rhythm and notes), over the layers playing in either bar."""
    n = len(labels["bars"])
    num, den = np.zeros(n), np.zeros(n)
    for la in labels["layers"]:
        if la.get("oneshot"):
            continue
        # One weight per layer: its mean measured weight while it plays, else the role prior.
        act = np.asarray(la["active"][:n], bool)
        wb = np.asarray(weights[la["id"]][:n]) if weights else None
        w = float(wb[act].mean()) if wb is not None and act.any() else S.layer_weight(la)
        prev = np.concatenate([np.zeros(lag, bool), act[:-lag]]) if lag < n else np.zeros(n, bool)
        key = f"same_as_{lag}"
        same = (np.asarray(la["facets"]["rhythm"][key][:n]) == 1) & (np.asarray(la["facets"]["pitch"][key][:n]) != 0)
        den += w * (act | prev)
        num += w * (act & prev & same)
    return np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)


def pattern_age(changes: dict, n_bars: int) -> np.ndarray:
    """Per bar: bars since the last salient switch / enter / leave, capped, 0..1."""
    reset = {b for typ in ("switch", "enter", "leave") for b, (_, sal) in changes[typ].items() if sal >= AGE_MIN_SALIENCE}
    out, age = np.zeros(n_bars), 0
    for b in range(n_bars):
        age = 0 if b in reset else age + 1
        out[b] = min(age, AGE_CAP_BARS) / AGE_CAP_BARS
    return out


# ── Targets ──────────────────────────────────────────────────────────────────


def build_targets(labels: dict, n_frames: int, frames: dict, levels: dict | None = None) -> dict[str, np.ndarray]:
    """labels.json dict + frame labels (needs `state`, `section_energy`) ->
    target arrays (see module docstring). `levels` = layer_levels.npz content
    for measured salience (None: role prior). Also returns `devices` (list,
    not an array) for reports."""
    bars = labels["bars"]
    ei = {name: i for i, name in enumerate(EVENTS)}
    imp = np.zeros((len(EVENTS), n_frames), np.uint8)
    act = np.zeros((len(FRAMES), n_frames), np.uint8)
    reg = np.zeros((len(REGS), n_frames), np.float32)
    changes = bar_changes(labels, levels)

    def put(name: str, t: float, sal: float) -> None:
        f = frame_of(t, n_frames)
        imp[ei[name], f] = max(imp[ei[name], f], max(1, int(round(min(sal, 1.0) * 255))))

    for typ in ("switch", "deviation", "enter", "leave"):
        for t, sal in changes[typ].values():
            put(typ, t, sal)

    # Tension, its releases, and falling ramps.
    devs = TN.devices(labels, changes["fills"])
    tension = TN.tension_curve(devs, n_frames)
    for f, level in TN.answered_releases(labels, TN.release_points(tension), n_frames):
        put("release", f / FPS, level)
    for e in labels["events"]:
        # Falling ramps are `fade`, except the returning half of a decoy (tension: false; the swell or
        # filter dip comes back the way it went — nothing is fading out of the track).
        if e["type"] == "gradual_start" and not TN.is_rising(e) and "device_id" not in e and e.get("tension") is not False:
            _span(act[FRAMES.index("fade")], e["t"], e.get("t_end", e["t"]))

    # Per-bar behaviour signals, held over the frames of their bar.
    w = S.bar_weights(labels, levels) if levels is not None else None
    per_bar = {"same1": repetition(labels, 1, w), "same4": repetition(labels, 4, w), "age": pattern_age(changes, len(bars))}
    for name, vals in per_bar.items():
        row = reg[REGS.index(name)]
        for b, bar in enumerate(bars):
            _span(row, bar["t"], bar["t_end"], float(vals[b]))
    reg[REGS.index("tension")] = tension
    energy = np.clip(np.asarray(frames["section_energy"], np.float32), 0, 1)
    reg[REGS.index("energy")] = _fit(energy, n_frames, 0)
    state = _fit(np.asarray(frames["state"], np.uint8), n_frames, 4)
    return {"imp": imp, "act": act, "state": state, "reg": np.round(reg * 255).astype(np.uint8), "devices": devs}


def _fit(x: np.ndarray, n: int, fill: int) -> np.ndarray:
    """Cuts / pads a frame array to n frames."""
    if x.shape[0] >= n:
        return x[:n]
    return np.concatenate([x, np.full(n - x.shape[0], fill, x.dtype)])


# ── Training targets of the event heads ──────────────────────────────────────


def soft_events(imp: np.ndarray) -> np.ndarray:
    """(len(EVENTS), T) impulses (> 0) -> uint8 soft detection target 0..255:
    1 at the event, 0.5 one frame before, then a linear decay to 0.2 at the
    allowed lateness (common.LATE_S). The peak stays at the true time, so a
    model that can know the event at once is rewarded for it, and one that
    must hear a beat or a bar first is not punished for firing late."""
    out = np.zeros(imp.shape, np.float32)
    for c, name in enumerate(EVENTS):
        y = (imp[c] > 0).astype(np.float32)
        late = late_frames(name)
        soft = y.copy()
        soft[:-1] = np.maximum(soft[:-1], 0.5 * y[1:])
        for d in range(1, late + 1):
            soft[d:] = np.maximum(soft[d:], (1.0 - 0.8 * d / late) * y[:-d])
        out[c] = soft
    return np.round(out * 255).astype(np.uint8)


def salience_window(imp: np.ndarray) -> np.ndarray:
    """(len(EVENTS), T) salience impulses -> uint8: the event's salience held
    from one frame before to the allowed lateness (0 elsewhere = not trained);
    overlapping events keep the larger value."""
    out = np.zeros_like(imp)
    for c, name in enumerate(EVENTS):
        y = imp[c]
        win = y.copy()
        win[:-1] = np.maximum(win[:-1], y[1:])
        for d in range(1, late_frames(name) + 1):
            win[d:] = np.maximum(win[d:], y[:-d])
        out[c] = win
    return out
