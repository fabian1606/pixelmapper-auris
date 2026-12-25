"""Exact labels of a composed Score (schema "pmgen-labels/1", see LABELS.md).

Everything is derived from the Score itself (notes, grid, sections, chords,
automation) plus the composer's bookkeeping in `Score.meta["facets"]`
(arrangement activity, base pattern keys, deviations) and `Score.events`
(gradual changes, build-ups, drops, tempo events). Never from audio.

Public API (used by generate.py):
    build_labels(score) -> dict                      JSON label file
    frame_labels(score, fps) -> dict[str, ndarray]   frame-wise labels
    score_to_midi(score, path)                       type-1 MIDI export
    save_score_json(score, path)                     score.json export
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from gen.score import Score

SCHEMA = "pmgen-labels/1"
Q = 48  # positions are quantised to 1/48 counted beat (covers 16ths, 32nds, triplets)
DROP_BARS = 4  # frame state "drop" lasts this many bars after a drop (train CONTRACT / labels.py)
BARS_TO_DROP_CAP = 16.0
SILENCE_RELEASE_S = 0.25  # a note counts as sounding until t + dur + this (release tail)
REPEAT_LAGS = (1, 2, 4, 8, 16)
OBS_PERIODS = (1, 2, 3, 4, 6, 8, 12, 16, 32)
FACETS = ("rhythm", "pitch", "timbre", "dynamics", "density")
FACET_BIT = {f: 1 << i for i, f in enumerate(FACETS)}
STATES = {"groove": 0, "breakdown": 1, "buildup": 2, "drop": 3, "silence": 4}
TIMBRE_PARAMS = ("cutoff", "hpf", "resonance", "drive")
AUTO_DEFAULT = {"cutoff": 1.0, "hpf": 0.0, "resonance": 0.0, "drive": 0.0, "gain_db": 0.0}


# ── Grid helpers ─────────────────────────────────────────────────────────────


class _Grid:
    """Beat grid of a score with time <-> (bar, position) conversion."""

    def __init__(self, score: Score):
        self.bpb = int(max(score.beat_in_bar))
        bt = np.asarray(score.beat_times, dtype=np.float64)
        end = float(score.meta.get("grid_end", bt[-1] + (bt[-1] - bt[-2])))
        self.bt = np.concatenate([bt, [end]])  # + final bar line
        self.n_bars = int(score.meta.get("n_bars", len(bt) // self.bpb))
        self.db = self.bt[:: self.bpb][: self.n_bars + 1]  # bar lines incl. the final one

    def beat_pos(self, t: np.ndarray) -> np.ndarray:
        """Fractional global beat index of times (extrapolated outside the grid)."""
        bt = self.bt
        t = np.asarray(t, dtype=np.float64)
        i = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 2)
        return i + (t - bt[i]) / (bt[i + 1] - bt[i])

    def locate(self, grid_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(bar index, position in beats quantised to 1/Q) of grid times."""
        g = np.round(self.beat_pos(grid_t) * Q) / Q
        bar = np.floor(g / self.bpb + 1e-9).astype(np.int64)
        pos = np.round((g - bar * self.bpb) * Q).astype(np.int64)  # in 1/Q beats
        return bar, pos

    def bar_pos(self, t: np.ndarray) -> np.ndarray:
        """Fractional bar index of times."""
        return self.beat_pos(t) / self.bpb


def _auto_value(curve: list, t: float, default: float) -> float:
    """Piecewise-linear automation value at t (held before / after the breakpoints)."""
    if not curve:
        return default
    ts = [p[0] for p in curve]
    vs = [p[1] for p in curve]
    return float(np.interp(t, ts, vs))


def _ids(keys: list[Any]) -> list[int]:
    """Integer ids by first appearance (None -> -1)."""
    table: dict[Any, int] = {}
    out = []
    for k in keys:
        if k is None:
            out.append(-1)
            continue
        if k not in table:
            table[k] = len(table)
        out.append(table[k])
    return out


def _base_name(key: str | None) -> str | None:
    """Pattern name of a base key ('name@phase...' -> 'name')."""
    return None if key is None else key.split("@", 1)[0]


# ── Per-layer facet analysis ─────────────────────────────────────────────────


def _layer_bars(score: Score, grid: _Grid, lay) -> dict[str, Any]:
    """Per bar facet keys of one layer computed from its notes and automation."""
    nb = grid.n_bars
    gt = np.array([n.grid_t for n in lay.notes])
    bars, pos = grid.locate(gt) if len(gt) else (np.zeros(0, int), np.zeros(0, int))
    rhythm: list[Any] = [None] * nb
    pitch: list[Any] = [None] * nb
    dyn: list[Any] = [None] * nb
    dens = [0] * nb
    per_bar: dict[int, list[int]] = {}
    for i, b in enumerate(bars):
        if 0 <= b < nb:
            per_bar.setdefault(int(b), []).append(i)
    drums = lay.id.startswith(("drums.", "fx."))
    gain = lay.automation.get("gain_db", [])
    for b, idx in per_bar.items():
        ps = sorted({int(pos[i]) for i in idx})
        rhythm[b] = tuple(ps)
        dens[b] = len(ps)
        if not drums:
            pitch[b] = tuple(sorted((int(pos[i]), lay.notes[i].pitch) for i in idx))
        cls = tuple(sorted({(int(pos[i]), 2 if "accent" in lay.notes[i].tags else 0 if "ghost" in lay.notes[i].tags else 1)
                            for i in idx}))
        g0 = round(_auto_value(gain, grid.db[b], 0.0) / 3.0)
        g1 = round(_auto_value(gain, grid.db[b + 1] - 1e-4, 0.0) / 3.0)
        dyn[b] = (cls, g0, g1)
    timbre: list[Any] = [None] * nb
    for b in range(nb):
        vals = []
        for prm in TIMBRE_PARAMS:
            curve = lay.automation.get(prm, [])
            for t in (grid.db[b], grid.db[b + 1] - 1e-4):
                vals.append(round(_auto_value(curve, t, AUTO_DEFAULT[prm]) / 0.05))
        timbre[b] = tuple(vals)
    return {"rhythm": rhythm, "pitch": pitch, "dynamics": dyn, "timbre": timbre, "density": dens,
            "note_bar": bars, "note_pos": pos}


def _repetition(ids: list[int]) -> dict[str, list[int]]:
    """Repeat flags against lags and the observed repetition period per bar."""
    n = len(ids)
    out: dict[str, list[int]] = {}
    for lag in REPEAT_LAGS:
        out[f"same_as_{lag}"] = [(-1 if (b < lag or ids[b] < 0 or ids[b - lag] < 0) else int(ids[b] == ids[b - lag]))
                                 for b in range(n)]
    per = []
    for b in range(n):
        p = -1
        if ids[b] >= 0:
            for lag in OBS_PERIODS:
                if b >= lag and ids[b - lag] == ids[b]:
                    p = lag
                    break
        per.append(p)
    out["observed_period"] = per
    return out


def _facet_block(name: str, keys: list[Any], fb: dict[str, Any] | None, on: list[int], gradual_bars: set[int]) -> dict[str, Any]:
    """Facet labels of a layer: ids, repetition, changes (switch / deviation / gradual)."""
    ids = _ids(keys) if name != "density" else [k if o else -1 for k, o in zip(keys, on)]
    block: dict[str, Any] = {"id": ids, **_repetition(ids)}
    n = len(ids)
    change = ["none"] * n
    base = None
    if fb is not None and name in ("rhythm", "pitch"):
        base = fb.get(name)
        block["base"] = base
        if name == "rhythm":
            block["period"] = fb.get("period")
    prev_name = None
    expected: dict[str, int] = {}
    for b in range(n):
        devs = fb["dev"][b] if fb is not None else []
        if not on[b] and not devs:
            continue
        if not on[b]:  # notes outside the arrangement (e.g. toms only in a fill): pure deviation
            if ids[b] >= 0 or name in ("dynamics", "density"):
                change[b] = "deviation"
            continue
        if base is not None:
            nm = _base_name(base[b])
            if prev_name is not None and nm is not None and nm != prev_name:
                change[b] = "switch"
            if nm is not None:
                prev_name = nm
            k = base[b]
            if devs and k is not None:
                exp = expected.get(k)
                if exp is None or exp != ids[b]:
                    change[b] = "deviation"
            elif k is not None:
                expected[k] = ids[b]
        elif name in ("dynamics", "density") and devs:
            if b > 0 and ids[b] != ids[b - 1]:
                change[b] = "deviation"
        if b in gradual_bars:
            change[b] = "gradual" if change[b] == "none" else change[b]
    block["change"] = change
    return block


# ── Principles computed from notes ───────────────────────────────────────────


def _computed_principles(layer_bars: dict[str, dict[str, Any]], on: dict[str, list[int]], nb: int) -> list[dict[str, Any]]:
    """Shared rhythm, alternation (A-B-A-B) and octave doubling found in the notes."""
    out: list[dict[str, Any]] = []
    lids = sorted(layer_bars)
    # Shared rhythm: a non-drum layer whose onsets (>=2 in the bar) all coincide with another layer's onsets.
    for a in lids:
        if a.startswith(("drums.", "fx.")):
            continue
        for b in lids:
            if a == b or b.startswith("fx."):
                continue
            bars = []
            for k in range(nb):
                ra, rb = layer_bars[a]["rhythm"][k], layer_bars[b]["rhythm"][k]
                if ra and rb and len(ra) >= 2 and set(ra) <= set(rb) and len(set(ra)) >= 0.8 * len(set(rb)):
                    bars.append(k)
            if len(bars) >= 4:
                out.append({"type": "shared_rhythm", "layers": [a, b], "bars": bars, "source": "notes"})
    # Octave doubling: same rhythm, pitches shifted by +-12 (all notes).
    for i, a in enumerate(lids):
        for b in lids[i + 1:]:
            if a.startswith(("drums.", "fx.")) or b.startswith(("drums.", "fx.")):
                continue
            bars = []
            for k in range(nb):
                pa, pb = layer_bars[a]["pitch"][k], layer_bars[b]["pitch"][k]
                if pa and pb and len(pa) == len(pb) and len(pa) >= 2:
                    d = {y[1] - x[1] for x, y in zip(pa, pb) if x[0] == y[0]}
                    if len(d) == 1 and all(x[0] == y[0] for x, y in zip(pa, pb)) and next(iter(d)) in (12, -12, 24, -24):
                        bars.append(k)
            if len(bars) >= 2:
                out.append({"type": "octave_doubling", "layers": [a, b], "bars": bars, "source": "notes"})
    # Alternation A-B-A-B on the rhythm facet (>= 4 consecutive alternating bars).
    for a in lids:
        ids = _ids(layer_bars[a]["rhythm"])
        run: list[int] = []
        for k in range(2, nb):
            if ids[k] >= 0 and ids[k] == ids[k - 2] and ids[k] != ids[k - 1] and ids[k - 1] >= 0 and ids[k - 1] == ids[k - 3 if k >= 3 else k - 1]:
                run.append(k)
            else:
                if len(run) >= 3:
                    out.append({"type": "alternation", "layers": [a], "bars": [run[0] - 2, run[0] - 1] + run, "source": "notes"})
                run = []
        if len(run) >= 3:
            out.append({"type": "alternation", "layers": [a], "bars": [run[0] - 2, run[0] - 1] + run, "source": "notes"})
    return out


# ── build_labels ─────────────────────────────────────────────────────────────


def _r(x: float) -> float:
    """Round seconds for JSON (microsecond precision; samples are exact ints)."""
    return round(float(x), 6)


def build_labels(score: Score) -> dict[str, Any]:
    """The JSON label dict of a score (see LABELS.md)."""
    sr = score.sr
    grid = _Grid(score)
    nb = grid.n_bars
    meta = score.meta
    facets_meta = meta.get("facets", {})
    plan = meta.get("sections_plan", [])
    smp = lambda t: int(round(float(t) * sr))  # noqa: E731 (sample index of a time)

    # ── Global timing ──
    bt = grid.bt[:-1]
    beat_bpm = (60.0 / np.diff(grid.bt)).tolist()
    beats = {"t": [_r(t) for t in bt], "sample": [smp(t) for t in bt], "beat_in_bar": list(score.beat_in_bar),
             "bar": [i // grid.bpb for i in range(len(bt))], "bpm": [round(x, 4) for x in beat_bpm]}
    downbeats = {"t": [_r(t) for t in grid.db[:-1]], "sample": [smp(t) for t in grid.db[:-1]]}

    # ── Sections, phrases, bars ──
    sec_of_bar = np.zeros(nb, dtype=np.int64)
    letters: dict[tuple[str, str], str] = {}
    sections = []
    for i, s in enumerate(score.sections):
        p = plan[i] if i < len(plan) else {}
        sec_of_bar[s.start_bar:s.start_bar + s.n_bars] = i
        lk = (s.kind, p.get("harm", "A"))
        if lk not in letters:
            letters[lk] = chr(ord("A") + len(letters))
        sections.append({"index": i, "name": s.name, "kind": s.kind, "label": letters[lk],
                         "state": p.get("state", "groove"), "drop": bool(p.get("drop", False)),
                         "flags": p.get("flags", []), "start_bar": s.start_bar, "n_bars": s.n_bars,
                         "phrase_len": p.get("phrase_len", 4), "harmonic_group": p.get("harm", "A"),
                         "t_start": _r(s.t_start), "t_end": _r(s.t_end), "sample_start": smp(s.t_start),
                         "sample_end": smp(s.t_end), "energy": round(s.energy, 4)})
    chords = score.chords

    def chords_in(t0: float, t1: float) -> list[str]:
        return [c["symbol"] for c in chords if c["t"] < t1 - 1e-6 and c["t_end"] > t0 + 1e-6]

    harm_keys = []
    bars = []
    for b in range(nb):
        si = int(sec_of_bar[b])
        s = sections[si]
        bis = b - s["start_bar"]
        L = s["phrase_len"] or s["n_bars"]
        t0, t1 = grid.db[b], grid.db[b + 1]
        cs = [(round((grid.beat_pos(max(c["t"], t0)) - b * grid.bpb) * Q) / Q, c["symbol"]) for c in chords
              if c["t"] < t1 - 1e-6 and c["t_end"] > t0 + 1e-6]
        harm_keys.append(tuple(cs))
        bars.append({"index": b, "t": _r(t0), "t_end": _r(t1), "sample": smp(t0), "section": si, "bar_in_section": bis,
                     "phrase": bis // L, "bar_in_phrase": bis % L, "phrase_len": L,
                     "chords": [{"pos": p, "symbol": sym} for p, sym in cs]})
    harm_ids = _ids(harm_keys)
    harm_rep = _repetition(harm_ids)
    for b in range(nb):
        bars[b]["harmony_id"] = harm_ids[b]
        bars[b]["harmony_repeat"] = {k: v[b] for k, v in harm_rep.items()}

    # Chord per beat (root pitch class, quality, symbol; None before the first chord).
    cpb = []
    ci = 0
    for t in bt:
        while ci + 1 < len(chords) and chords[ci + 1]["t"] <= t + 1e-6:
            ci += 1
        c = chords[ci] if chords and chords[ci]["t"] <= t + 1e-6 < chords[ci]["t_end"] + 1e-6 else None
        cpb.append(None if c is None else c["symbol"])

    # ── Gradual changes per layer and facet (bars touched) ──
    grad: dict[tuple[str, str], set[int]] = {}
    for e in score.events:
        if e["type"] == "gradual_start" and e.get("layer"):
            b0 = int(np.floor(grid.bar_pos(np.array([e["t"]]))[0] + 1e-9))
            b1 = int(np.ceil(grid.bar_pos(np.array([e["t_end"]]))[0] - 1e-9))
            grad.setdefault((e["layer"], e["facet"]), set()).update(range(max(0, b0), min(nb, b1)))

    # ── Layers ──
    layer_bars: dict[str, dict[str, Any]] = {}
    layers_out = []
    on_map: dict[str, list[int]] = {}
    events: list[dict[str, Any]] = [dict(e) for e in score.events]
    for lay in score.layers:
        fb = facets_meta.get(lay.id)
        lb = _layer_bars(score, grid, lay)
        layer_bars[lay.id] = lb
        # Arrangement activity (composer plan); notes outside it are deviations (fills).
        on = list(fb["on"]) if fb else [int(x is not None) for x in lb["rhythm"]]
        on_map[lay.id] = on
        fblocks = {}
        for f in FACETS:
            keys = lb[f] if f != "density" else lb["density"]
            fblocks[f] = _facet_block(f, keys, fb, on, grad.get((lay.id, f), set()))
        if lay.id.startswith(("drums.", "fx.")):
            fblocks["pitch"]["id"] = [-1] * nb
        # Onsets with micro-timing.
        n = lay.notes
        onsets = {"t": [_r(x.t) for x in n], "sample": [smp(x.t) for x in n], "grid_t": [_r(x.grid_t) for x in n],
                  "dt_ms": [round((x.t - x.grid_t) * 1000.0, 3) for x in n], "dur": [_r(x.dur) for x in n],
                  "pitch": [x.pitch for x in n], "vel": [round(x.vel, 4) for x in n],
                  "bar": [int(b) for b in lb["note_bar"]], "pos_beats": [round(int(p) / Q, 6) for p in lb["note_pos"]],
                  "tags": [list(x.tags) for x in n]}
        dts = np.array(onsets["dt_ms"]) if n else np.zeros(1)
        vels = np.array(onsets["vel"]) if n else np.zeros(1)
        layers_out.append({"id": lay.id, "group": lay.group, "role": lay.role, "oneshot": bool(fb["oneshot"]) if fb else False,
                           "n_notes": len(n), "active": on, "facets": fblocks, "info": fb.get("info", {}) if fb else {},
                           "microtiming_ms": {"mean": round(float(dts.mean()), 3), "sd": round(float(dts.std()), 3)},
                           "velocity": {"mean": round(float(vels.mean()), 4), "sd": round(float(vels.std()), 4)},
                           "onsets": onsets})
        # Computed events: enter / leave, switches, deviations.
        oneshot = bool(fb["oneshot"]) if fb else False
        for b in range(nb):
            if not oneshot:
                if on[b] and (b == 0 or not on[b - 1]):
                    events.append({"t": grid.db[b], "type": "layer_enter", "layer": lay.id, "bar": b})
                if not on[b] and b > 0 and on[b - 1]:
                    events.append({"t": grid.db[b], "type": "layer_leave", "layer": lay.id, "bar": b})
            for f in ("rhythm", "pitch"):
                ch = fblocks[f]["change"][b]
                if ch == "switch":
                    base = fblocks[f].get("base") or [None] * nb
                    prev = next((base[k] for k in range(b - 1, -1, -1) if base[k] is not None), None)
                    events.append({"t": grid.db[b], "type": "pattern_switch", "layer": lay.id, "facet": f, "bar": b,
                                   "from": _base_name(prev), "to": _base_name(base[b])})
            devs = fb["dev"][b] if fb else []
            if devs:
                which = [f for f in FACETS if fblocks[f]["change"][b] == "deviation"]
                events.append({"t": grid.db[b], "type": "deviation", "layer": lay.id, "bar": b, "kinds": devs,
                               "facets": which})
        if not oneshot and on and on[-1]:
            events.append({"t": grid.db[nb], "type": "layer_leave", "layer": lay.id, "bar": nb})

    # Groups.
    groups: dict[str, dict[str, Any]] = {}
    for lo in layers_out:
        g = groups.setdefault(lo["group"], {"layers": [], "active": [0] * nb})
        g["layers"].append(lo["id"])
        g["active"] = [int(a or b) for a, b in zip(g["active"], lo["active"])]

    for e in events:
        e["t"] = _r(e["t"])
        e["sample"] = smp(e["t"])
        for k in ("t_end", "t_start", "t_drop"):  # (t_end of a tension_device = its release point)
            if k in e:
                e[k] = _r(e[k])
        if "bar" not in e:
            e["bar"] = int(np.floor(grid.bar_pos(np.array([e["t"]]))[0] + 1e-9))
    order = {"section": 0, "drop": 1, "buildup_start": 2, "layer_leave": 3, "layer_enter": 4}
    events.sort(key=lambda e: (e["sample"], order.get(e["type"], 9), str(e.get("layer"))))

    principles = list(meta.get("principles", []))
    for p in principles:
        p.setdefault("source", "composer")
    principles += _computed_principles(layer_bars, on_map, nb)

    n_samples = int(round(score.duration_s * sr))
    tp = meta.get("template", {})
    # Scenario controls (compose/scenario.py): present only in tracks composed with a spec.
    extra_track: dict[str, Any] = {}
    if meta.get("scenarios") is not None:
        extra_track["scenarios"] = sorted({o["name"] for o in meta["scenarios"].get("applied", [])})
    if meta.get("pair") is not None:
        extra_track["pair"] = meta["pair"]
    return {
        "schema": SCHEMA,
        "track": {"genre": score.genre, "seed": score.seed, "sr": sr, "duration_s": _r(score.duration_s),
                  "n_samples": n_samples, "time_signature": list(score.time_signature), "beats_per_bar": grid.bpb,
                  "tempo_bpm": round(score.tempo_bpm, 4), "tatum_per_beat": score.tatum_per_beat,
                  "key": score.key, "n_bars": nb, "drum_style": tp.get("drum_style"), "feel": tp.get("feel"),
                  "swing": tp.get("swing"), "live_drums": meta.get("live_drums"), "compose_version": meta.get("version"),
                  # Number of composer-labelled tension devices; None = the track has no such labels (club genres).
                  "tension_devices": (meta.get("tension") or {}).get("n_devices"), **extra_track},
        "hierarchy": {"tatum_per_beat": score.tatum_per_beat, "beats_per_bar": grid.bpb,
                      "phrase_len_per_section": [s["phrase_len"] for s in sections],
                      "note": "periods: tatum = beat / tatum_per_beat; beat = beats.t; bar = downbeats.t; phrase / section in bars"},
        "beats": beats,
        "downbeats": downbeats,
        "bars": bars,
        "sections": sections,
        "chords": [{"t": _r(c["t"]), "t_end": _r(c["t_end"]), "sample": smp(c["t"]), "root": c["root"],
                    "quality": c["quality"], "symbol": c["symbol"], "numeral": c.get("numeral")} for c in chords],
        "chord_per_beat": cpb,
        "layers": layers_out,
        "groups": groups,
        "events": events,
        "principles": principles,
    }


# ── Frame labels ─────────────────────────────────────────────────────────────

TENSION_SHAPE = 1.5  # ramp exponent of `device_tension` (same as pattern/tension.py)


def device_tension(events: list[dict[str, Any]], fps: float, T: int) -> np.ndarray:
    """Reference tension curve of the composer's `tension_device` events (LABELS.md): noisy-or
    of all devices, a "ramp" rising as u ** 1.5 to its strength at the release point, a "hold"
    at its strength from its first frame; 0 from the release frame on."""
    idx = np.arange(T)
    keep = np.ones(T, dtype=np.float64)
    for e in events:
        if e.get("type") != "tension_device":
            continue
        a, b = int(round(e["t"] * fps)), int(round(e["t_end"] * fps))
        if b <= a:
            continue
        u = (idx - a) / (b - a)
        inside = (u >= 0) & (u < 1)
        level = np.clip(u, 0, 1) ** TENSION_SHAPE if e.get("shape") != "hold" else np.ones(T)
        keep *= 1.0 - min(float(e["strength"]), 1.0) * np.where(inside, level, 0.0)
    return (1.0 - keep).astype(np.float32)



def n_frames(score: Score, fps: float) -> int:
    """Frame count: hop-1024 @ 22050 Hz like features.py, else 1 + floor(duration * fps)."""
    n44 = int(round(score.duration_s * score.sr))
    if abs(fps - 22050 / 1024) < 1e-9:
        n22 = int(np.ceil(n44 * 22050 / score.sr))
        return 1 + n22 // 1024
    return 1 + int(np.floor(n44 / score.sr * fps))


def frame_labels(score: Score, fps: float) -> dict[str, np.ndarray]:
    """Frame-wise labels (frame i <-> time i / fps); see LABELS.md for the fields."""
    T = n_frames(score, fps)
    grid = _Grid(score)
    nb = grid.n_bars
    t = np.arange(T) / fps
    plan = score.meta.get("sections_plan", [])

    def impulses(times) -> np.ndarray:
        out = np.zeros(T, dtype=np.uint8)
        idx = np.round(np.asarray(times, dtype=np.float64) * fps).astype(np.int64)
        out[idx[(idx >= 0) & (idx < T)]] = 1
        return out

    beat = impulses(grid.bt[:-1])
    downbeat = impulses(grid.db[:-1])
    boundary = impulses([s.t_start for s in score.sections[1:]])

    # Sounding activity per layer (for silence and layer activity).
    L = len(score.layers)
    act = np.zeros((L, T), dtype=np.uint8)
    onset = np.zeros((L, T), dtype=np.uint8)
    for li, lay in enumerate(score.layers):
        for n in lay.notes:
            a = int(np.floor(n.t * fps))
            b = int(np.ceil((n.t + max(n.dur, 0.05)) * fps))
            act[li, max(0, a):min(T, b)] = 1
            k = int(round(n.t * fps))
            if 0 <= k < T:
                onset[li, k] = 1
    sounding = np.zeros(T, dtype=bool)
    rel = int(np.ceil(SILENCE_RELEASE_S * fps))
    any_act = act.any(axis=0) if L else np.zeros(T, dtype=bool)
    idx = np.flatnonzero(any_act)
    sounding[:] = any_act
    if len(idx):  # extend by the release allowance
        ext = np.zeros(T + rel + 1, dtype=np.int64)
        ext[idx] += 1
        ext[idx + rel + 1] -= 1
        sounding = np.cumsum(ext)[:T] > 0

    # Bar / beat position of every frame.
    bpos = grid.bar_pos(t)
    bar_idx = np.floor(bpos + 1e-9).astype(np.int64)
    in_grid = (bar_idx >= 0) & (bar_idx < nb)
    bar_c = np.clip(bar_idx, 0, nb - 1)
    sec_of_bar = np.zeros(nb, dtype=np.int64)
    for i, s in enumerate(score.sections):
        sec_of_bar[s.start_bar:s.start_bar + s.n_bars] = i
    sec_id = np.where(in_grid, sec_of_bar[bar_c], -1).astype(np.int16)

    state = np.zeros(T, dtype=np.uint8)
    tension = np.zeros(T, dtype=np.float32)
    bars_to_drop = np.full(T, -1.0, dtype=np.float32)
    for i, s in enumerate(score.sections):
        p = plan[i] if i < len(plan) else {}
        st = p.get("state", "groove")
        m = sec_id == i
        if st == "breakdown":
            state[m] = STATES["breakdown"]
        elif st == "buildup":
            state[m] = STATES["buildup"]
        if p.get("drop"):
            end_bar = s.start_bar + min(DROP_BARS, s.n_bars)
            state[m & (bpos < end_bar)] = STATES["drop"]
        if st == "buildup":
            nxt_drop = i + 1 < len(plan) and plan[i + 1].get("drop")
            # Frames whose time i / fps lies inside the section (same rule as `state`).
            a, b = int(np.ceil(s.t_start * fps - 1e-9)), int(np.ceil(s.t_end * fps - 1e-9))
            a, b = max(0, a), min(T, b)
            if b > a:
                tension[a:b] = np.linspace(0.0, 1.0, b - a, endpoint=False) + 1.0 / (b - a)
                if nxt_drop:
                    drop_bar = s.start_bar + s.n_bars
                    bars_to_drop[a:b] = np.minimum(drop_bar - bpos[a:b], BARS_TO_DROP_CAP)
    state[~sounding] = STATES["silence"]
    tension[~sounding] = 0.0
    bars_to_drop[~sounding] = -1.0

    # Phases.
    gbeat = grid.beat_pos(t)
    beat_phase = np.where(in_grid, gbeat - np.floor(gbeat), 0.0).astype(np.float32)
    bar_phase = np.where(in_grid, bpos - np.floor(bpos), 0.0).astype(np.float32)
    phrase_phase = np.zeros(T, dtype=np.float32)
    section_phase = np.zeros(T, dtype=np.float32)
    for i, s in enumerate(score.sections):
        m = sec_id == i
        pl = (plan[i].get("phrase_len") if i < len(plan) else 4) or s.n_bars
        rel_b = bpos[m] - s.start_bar
        phrase_phase[m] = (rel_b % pl) / pl
        section_phase[m] = rel_b / s.n_bars

    # Chords.
    chord_root = np.full(T, -1, dtype=np.int8)
    qual = sorted({c["quality"] for c in score.chords})
    chord_q = np.full(T, -1, dtype=np.int8)
    for c in score.chords:
        a, b = max(0, int(round(c["t"] * fps))), min(T, int(round(c["t_end"] * fps)))
        chord_root[a:b] = c["root"]
        chord_q[a:b] = qual.index(c["quality"])

    # Groups.
    gnames = sorted({lay.group for lay in score.layers})
    gact = np.zeros((len(gnames), T), dtype=np.uint8)
    for li, lay in enumerate(score.layers):
        gact[gnames.index(lay.group)] |= act[li]

    # Facet change flags (bitmask per layer: 1 rhythm, 2 pitch, 4 timbre, 8 dynamics, 16 density).
    lab = build_labels(score)
    switch = np.zeros((L, T), dtype=np.uint8)
    deviation = np.zeros((L, T), dtype=np.uint8)
    gradual = np.zeros((L, T), dtype=np.uint8)
    lid_index = {lay.id: i for i, lay in enumerate(score.layers)}
    bar_frames = np.round(grid.db * fps).astype(np.int64)
    for lo in lab["layers"]:
        li = lid_index[lo["id"]]
        for f in FACETS:
            ch = lo["facets"][f]["change"]
            for b, c in enumerate(ch):
                a, e = max(0, bar_frames[b]), min(T, bar_frames[b + 1])
                if c == "switch" and a < T:
                    switch[li, a] |= FACET_BIT[f]
                elif c == "deviation":
                    deviation[li, a:e] |= FACET_BIT[f]
    for ev in score.events:
        if ev["type"] == "gradual_start" and ev.get("layer") in lid_index:
            a, e = max(0, int(round(ev["t"] * fps))), min(T, int(round(ev["t_end"] * fps)))
            gradual[lid_index[ev["layer"]], a:e] |= FACET_BIT.get(ev["facet"], 0)

    energy = np.zeros(T, dtype=np.float32)
    for i, s in enumerate(score.sections):
        energy[sec_id == i] = s.energy
    energy[~sounding] = 0.0

    return {
        "fps": np.float64(fps), "bpm": np.float64(score.tempo_bpm), "genre": np.array(score.genre),
        "beat": beat, "downbeat": downbeat, "boundary": boundary, "state": state, "tension": tension,
        "bars_to_drop": bars_to_drop, "section_energy": energy,
        "device_tension": device_tension(score.events, fps, T),
        "beat_phase": beat_phase, "bar_phase": bar_phase, "phrase_phase": phrase_phase, "section_phase": section_phase,
        "bar_index": np.where(in_grid, bar_idx, -1).astype(np.int32), "section_id": sec_id,
        "chord_root": chord_root, "chord_quality": chord_q, "chord_qualities": np.array(qual),
        "layer_ids": np.array([lay.id for lay in score.layers]), "layer_active": act, "layer_onset": onset,
        "group_ids": np.array(gnames), "group_active": gact, "n_active_layers": act.sum(axis=0).astype(np.uint8),
        "facet_switch": switch, "facet_deviation": deviation, "facet_gradual": gradual,
        "facet_names": np.array(FACETS),
    }


# ── Exports ──────────────────────────────────────────────────────────────────


def score_to_midi(score: Score, path: str) -> None:
    """Type-1 MIDI file with tempo map (see compose/midi.py)."""
    from gen.compose.midi import write_midi

    write_midi(score, path)


def save_score_json(score: Score, path: str) -> None:
    """score.json (Score.to_dict(), compact)."""
    with open(path, "w") as fh:
        json.dump(score.to_dict(), fh, separators=(",", ":"))
