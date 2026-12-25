"""Tests of the tension devices of pop / hip-hop / band (tension*.py) and their labels.

Every `tension_device` event is checked against the notes and automation of the score: a stop
is silent, a crescendo gets louder, a build gets denser, a strip removes its layers, a filter
moves the way its label says, and the release point is a bar line. Plus determinism, variety
(lengths, absent devices), club tracks untouched, and the label guarantees of test_labels.py.

Run: $PY -m pytest src/training/gen/compose/test_tension.py -q
Size: PMGEN_TENSION_SEEDS (default 40 seeds per genre).
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np
import pytest

import gen.test_labels as label_tests
from gen.compose import compose
from gen.compose import tension as TS
from gen.compose.tension_recipes import MAIN
from gen.labels import _auto_value, build_labels, device_tension, frame_labels

N = int(os.environ.get("PMGEN_TENSION_SEEDS", "40"))
SEEDS = list(range(3000, 3000 + N))
SONG = ("pop", "hiphop", "band")
HX = 22050 / 1024
EPS = 1e-6


@pytest.fixture(scope="module")
def tracks():
    """(score, labels) of all test tracks, composed once."""
    return {(g, s): (lambda sc: (sc, build_labels(sc)))(compose(g, s)) for g in SONG for s in SEEDS}


def _devices(lab):
    return [e for e in lab["events"] if e["type"] == "tension_device"]


def _all(tracks, device=None):
    """(score, labels, device event) of every device (of one kind) in the test tracks."""
    return [(sc, lab, d) for sc, lab in tracks.values() for d in _devices(lab) if device in (None, d["device"])]


def _onsets(lab, lid, t0, t1):
    """Indices of the layer's notes whose grid time lies in [t0, t1)."""
    on = next(la for la in lab["layers"] if la["id"] == lid)["onsets"]
    return on, [i for i, t in enumerate(on["grid_t"]) if t0 - EPS <= t < t1 - EPS]


# ── Basics ───────────────────────────────────────────────────────────────────


def test_strength_grading():
    """Length grading: longer ramps are stronger, a short hole is weaker than a silent bar."""
    assert TS.length_factor(1) == pytest.approx(0.4) and TS.length_factor(4) == pytest.approx(0.7)
    assert TS.length_factor(16) == 1.0 and TS.length_factor(64) == 1.0
    assert TS.hold_factor(0.25) < TS.hold_factor(0.5) < TS.hold_factor(1.0) == 1.0 == TS.hold_factor(4)
    assert set(TS.HOLD) <= set(TS.BASE) and all(0 < v <= 1 for v in TS.BASE.values())
    for table in MAIN.values():
        assert abs(sum(table.values()) - 1.0) < 1e-9 and 0.15 <= table["none"] <= 0.45


@pytest.mark.parametrize("genre", SONG)
def test_deterministic(genre):
    """Same seed, same track (devices included); the devices do not touch form, key or tempo."""
    a, b, off = compose(genre, 77), compose(genre, 77), compose(genre, 77, tension=False)
    assert json.dumps(a.to_dict(), default=str) == json.dumps(b.to_dict(), default=str)
    assert [(s.name, s.n_bars) for s in a.sections] == [(s.name, s.n_bars) for s in off.sections]
    assert a.key == off.key and a.tempo_bpm == off.tempo_bpm and a.meta["template"] == off.meta["template"]
    assert not [e for e in off.events if e["type"] in ("tension_device", "key_change") or "device_id" in e]
    assert "tension" not in off.meta


def test_env_switch(monkeypatch):
    """PMGEN_TENSION=off switches the devices off for a whole run."""
    monkeypatch.setenv("PMGEN_TENSION", "off")
    assert "tension" not in compose("band", 5).meta
    monkeypatch.delenv("PMGEN_TENSION")
    assert "tension" in compose("band", 5).meta


@pytest.mark.parametrize("genre", ("house", "techno", "dnb"))
def test_club_untouched(genre):
    """Club tracks carry no composer devices and do not depend on the switch."""
    a, b = compose(genre, 11), compose(genre, 11, tension=False)
    assert json.dumps(a.to_dict(), default=str) == json.dumps(b.to_dict(), default=str)
    lab = build_labels(a)
    assert lab["track"]["tension_devices"] is None and not _devices(lab)
    assert not frame_labels(a, HX)["device_tension"].any()


# ── Event fields ─────────────────────────────────────────────────────────────


def test_event_fields(tracks):
    """Every device: span on the grid, release on a bar line, strength graded, layers real."""
    assert len(_all(tracks)) > 3 * N
    for sc, lab, d in _all(tracks):
        bars = lab["bars"]
        assert d["t"] < d["t_end"] and 0 <= d["bar"] < d["bar_end"] <= len(bars), d
        end = bars[d["bar_end"]]["t"] if d["bar_end"] < len(bars) else bars[-1]["t_end"]
        assert abs(d["t_end"] - end) < 1e-5, d  # the release point is a bar line
        assert bars[d["bar"]]["t"] - 1e-5 <= d["t"] < bars[d["bar"]]["t_end"], d
        assert d["shape"] == ("hold" if d["device"] in TS.HOLD else "ramp") and d["device"] in TS.BASE
        assert 0.05 <= d["strength"] <= 1.0 and d["strength"] <= TS.BASE[d["device"]] * 1.15 + 1e-6, d
        assert abs(d["bars"] - (d["t_end"] - d["t"]) / np.mean([b["t_end"] - b["t"] for b in bars[d["bar"]:d["bar_end"]]])) < 0.2
        ids = {la["id"] for la in lab["layers"]}
        assert d["layers"] and set(d["layers"]) <= ids | {"drums.kick"}, d
        starts = {s["start_bar"]: s["kind"] for s in lab["sections"]}
        assert d["release"] == starts.get(d["bar_end"], "end" if d["bar_end"] == len(bars) else "reentry"), d
    for sc, lab in tracks.values():
        devs = _devices(lab)
        assert [d["id"] for d in devs] == sorted(d["id"] for d in devs) or len({d["id"] for d in devs}) == len(devs)
        assert lab["track"]["tension_devices"] == len(devs) == sc.meta["tension"]["n_devices"]
        # Ramps that belong to a device point at it and lie inside its span, on its layers.
        by_id = {d["id"]: d for d in devs}
        for e in lab["events"]:
            if "device_id" in e:
                d = by_id[e["device_id"]]
                t0, t1 = (e["t"], e["t_end"]) if e["type"] == "gradual_start" else (e["t_start"], e["t"])
                assert d["t"] - 1e-5 <= t0 < t1 <= d["t_end"] + 1e-5 and e["layer"] in d["layers"], (e, d)


# ── Holds: stops, cuts, strips ───────────────────────────────────────────────


def test_stops_are_silent(tracks):
    """stop / beat_cut / tag_stop / tacet: the device's layers have no onset and no ringing note
    in the span (a band 'stop' taken from the arrangement lists the kit as drums.kick)."""
    n = 0
    for dev in ("stop", "beat_cut", "tag_stop", "tacet"):
        for sc, lab, d in _all(tracks, dev):
            n += 1
            for lid in d["layers"]:
                lids = [lid] if lid != "drums.kick" or d.get("source") != "band_dynamics" else \
                    [la["id"] for la in lab["layers"] if la["group"] == "drums" and not la["oneshot"] and la["role"] != "tambourine"]
                for x in lids:
                    if x not in {la["id"] for la in lab["layers"]}:
                        continue
                    on, idx = _onsets(lab, x, d["t"], d["t_end"])
                    assert not idx, (sc.genre, sc.seed, d["device"], x)
                    if not x.startswith("drums.") and d.get("source") is None:
                        before = [i for i, t in enumerate(on["grid_t"]) if t < d["t"] - EPS]
                        assert all(on["grid_t"][i] + on["dur"][i] <= d["t"] + 0.06 for i in before[-12:]), (sc.seed, d["device"], x)
    assert n > N


def test_strips_remove_layers(tracks):
    """strip / thin / breakdown_chorus: the layers are out of the arrangement for the span."""
    n = 0
    for dev in ("strip", "thin", "breakdown_chorus"):
        for sc, lab, d in _all(tracks, dev):
            n += 1
            for lid in d["layers"]:
                la = next((x for x in lab["layers"] if x["id"] == lid), None)
                if la is None:
                    continue  # (the layer had no other notes in the track)
                keep = {"snare_build": ("drums.snare", "drums.clap")}  # a build may be written into the hole
                if lid in keep["snare_build"] and any(x["device"] == "snare_build" and x["bar"] < d["bar_end"] and x["bar_end"] > d["bar"]
                                                      for x in _devices(lab)):
                    continue
                assert not any(la["active"][d["bar"]:d["bar_end"]]), (sc.genre, sc.seed, dev, lid)
                assert not _onsets(lab, lid, d["t"], d["t_end"])[1]
    assert n > 0.3 * N


# ── Ramps ────────────────────────────────────────────────────────────────────


def test_crescendos_get_louder(tracks):
    """crescendo: every layer has a velocity ramp label; its notes are louder at the end."""
    diffs = []
    for sc, lab, d in _all(tracks, "crescendo"):
        ramps = [e for e in lab["events"] if e["type"] == "gradual_start" and e.get("device_id") == d["id"]]
        assert ramps and all(e["param"] == "velocity" and e["to"] > e["from"] for e in ramps)
        assert {e["layer"] for e in ramps} == set(d["layers"])
        mid = (d["t"] + d["t_end"]) / 2
        for lid in d["layers"]:
            on, a = _onsets(lab, lid, d["t"], mid)
            _, b = _onsets(lab, lid, mid, d["t_end"])
            if len(a) >= 4 and len(b) >= 4:
                diffs.append(np.mean([on["vel"][i] for i in b]) - np.mean([on["vel"][i] for i in a]))
    assert len(diffs) > N and np.mean(np.array(diffs) > 0) > 0.85 and np.median(diffs) > 0.05


def test_builds_get_denser(tracks):
    """snare_build / build_fill / hat_roll: rising density and velocity, labelled as roll ramps."""
    n = 0
    for dev in ("snare_build", "build_fill", "hat_roll"):
        for sc, lab, d in _all(tracks, dev):
            n += 1
            rolls = [e for e in lab["events"] if e["type"] == "gradual_start" and e.get("device_id") == d["id"] and e["param"] == "roll"]
            assert len(rolls) == 1 and rolls[0]["to"] > rolls[0]["from"], (sc.seed, dev)
            lid = rolls[0]["layer"]
            mid = (rolls[0]["t"] + rolls[0]["t_end"]) / 2
            on, a = _onsets(lab, lid, rolls[0]["t"], mid)
            _, b = _onsets(lab, lid, mid, rolls[0]["t_end"])
            assert len(b) > len(a) >= 1, (sc.genre, sc.seed, dev, len(a), len(b))
            assert np.mean([on["vel"][i] for i in b]) > np.mean([on["vel"][i] for i in a])
            tag = "fill" if dev == "build_fill" else "roll"
            assert all(tag in on["tags"][i] for i in a + b)
            assert d["has_fill"] == (dev != "snare_build")
            if dev == "build_fill":  # every bar of the fill is a labelled deviation of the kit
                la = next(x for x in lab["layers"] if x["id"] == lid)
                assert all(la["facets"]["rhythm"]["change"][k] == "deviation" for k in range(d["bar"], d["bar_end"]))
    assert n > N


def test_automation_ramps(tracks):
    """filter_open / underwater / swell / riser: the automation or fx note the label describes."""
    seen = Counter()
    for dev, param in (("filter_open", "cutoff"), ("underwater", "cutoff"), ("swell", "gain_db")):
        for sc, lab, d in _all(tracks, dev):
            seen[dev] += 1
            for lid in d["layers"]:
                curve = sc.layer(lid).automation[param]
                default = 1.0 if param == "cutoff" else 0.0
                v0, v1 = (_auto_value(curve, t, default) for t in (d["t"] + 1e-3, d["t_end"] - 1e-3))
                assert (v1 < v0 - 0.3) if dev == "underwater" else (v1 > v0 + (0.3 if param == "cutoff" else 6.0)), (dev, lid)
                assert abs(_auto_value(curve, d["t_end"] + 0.01, default) - default) < 0.05  # reset at the release
    for dev in ("riser", "reverse"):
        for sc, lab, d in _all(tracks, dev):
            seen[dev] += 1
            on, idx = _onsets(lab, d["layers"][0], d["t"], d["t_end"])
            assert len(idx) == 1 and abs(on["grid_t"][idx[0]] - d["t"]) < 1e-5
            assert abs(on["grid_t"][idx[0]] + on["dur"][idx[0]] - d["t_end"]) < 0.02
    assert seen["filter_open"] and seen["swell"] and seen["riser"] + seen["reverse"] > 5, seen


def test_pitch_devices(tracks):
    """bass_climb / vocal_climb / slide_808: the notes rise, labelled as a register ramp."""
    seen = Counter()
    for dev in ("bass_climb", "vocal_climb", "slide_808"):
        for sc, lab, d in _all(tracks, dev):
            seen[dev] += 1
            ramps = [e for e in lab["events"] if e["type"] == "gradual_start" and e.get("device_id") == d["id"]]
            assert ramps and all(e["param"] == "register" and e["facet"] == "pitch" and e["to"] > e["from"] for e in ramps)
            if dev == "vocal_climb":
                continue
            on, idx = _onsets(lab, ramps[0]["layer"], ramps[0]["t"], ramps[0]["t_end"])
            pit = [on["pitch"][i] for i in idx]
            if dev == "slide_808":  # the last note is tagged and sits above the note it is tied to
                assert "glide" in on["tags"][idx[-1]] and pit[-1] > on["pitch"][idx[-1] - 1], (dev, pit)
                assert on["grid_t"][idx[-1] - 1] + on["dur"][idx[-1] - 1] > on["grid_t"][idx[-1]]
                continue
            assert pit[-1] > pit[0] and all(b >= a for a, b in zip(pit, pit[1:])), (dev, pit)
    assert seen["bass_climb"] and seen["vocal_climb"], seen


def test_special_devices():
    """Half-time bridge, ritardando and key lift over a wide seed range (they are rare)."""
    seen = Counter()
    for seed in range(4000, 4000 + 6 * N):
        sc = compose("band", seed)
        kinds = {e["device"] for e in sc.events if e["type"] == "tension_device"}
        if not kinds & {"halftime", "ritardando"} and "key_lift" not in sc.meta:
            continue
        lab = build_labels(sc)
        for d in _devices(lab):
            if d["device"] == "halftime":
                seen["halftime"] += 1
                on, idx = _onsets(lab, "drums.snare", d["t"], d["t_end"])
                per_bar = {}
                for i in idx:
                    per_bar.setdefault(on["bar"][i], []).append(on["pos_beats"][i])
                # Snare on 3 only; the last bars may carry a fill or the lift into the chorus.
                assert np.mean([v == [2.0] for v in per_bar.values()]) >= 0.5, per_bar
            if d["device"] == "ritardando":
                seen["ritardando"] += 1
                bpm = [x for x, b in zip(lab["beats"]["bpm"], lab["beats"]["bar"]) if d["bar"] <= b < d["bar_end"]]
                after = [x for x, b in zip(lab["beats"]["bpm"], lab["beats"]["bar"]) if b == d["bar_end"]]
                assert bpm[-1] < bpm[0] and after[0] > bpm[-1] * 1.04
        if "key_lift" in sc.meta:
            seen["key_lift"] += 1
            k, bar = sc.meta["key_lift"]["semitones"], sc.meta["key_lift"]["bar"]
            ev = next(e for e in lab["events"] if e["type"] == "key_change")
            assert ev["bar"] == bar and ev["semitones"] == k and ev["tonic"] == (sc.key["tonic"] + k) % 12
            off = compose("band", seed, tension=False)
            n0 = sum(1 for c in sc.chords if c["t"] < lab["bars"][bar]["t"] - EPS)  # (a ritardando moves the times)
            assert [c["root"] for c in off.chords[:n0]] == [c["root"] for c in sc.chords[:n0]]
            assert [(c["root"] + k) % 12 for c in off.chords[n0:]] == [c["root"] for c in sc.chords[n0:]]
            for la in lab["layers"]:
                keys = [x for x in la["facets"]["pitch"].get("base") or [] if x]
                assert all(("^" in x.split("@")[0]) == (i >= bar) for i, x in enumerate(la["facets"]["pitch"].get("base") or []) if x), keys[:2]
            label_tests.test_facets({("band", seed): (sc, lab)}, "band", seed)
    assert seen["halftime"] and seen["ritardando"] and seen["key_lift"], seen


# ── Variety and frequencies ──────────────────────────────────────────────────


@pytest.mark.parametrize("genre", SONG)
def test_variety(tracks, genre):
    """Several lengths, several devices, some chorus entries without any device, not too many at once."""
    lens, kinds, per_entry = Counter(), Counter(), []
    for s in SEEDS:
        sc, lab = tracks[(genre, s)]
        devs = _devices(lab)
        for d in devs:
            lens[min(8, 2 ** int(round(np.log2(max(d["bars"], 0.5)))))] += 1
            kinds[d["device"]] += 1
        secs = lab["sections"]
        for p, q in zip(secs, secs[1:]):
            if q["kind"] in ("chorus", "drop") and p["kind"] not in ("chorus", "drop"):
                per_entry.append(sum(1 for d in devs if d["bar_end"] == q["start_bar"]))
    assert len(kinds) >= 6, kinds
    assert all(lens[k] >= 3 for k in (1, 2, 4)) and lens[8] >= 1, lens
    none = np.mean(np.array(per_entry) == 0)
    assert 0.03 <= none <= 0.55, none  # a realistic share of chorus entries has no device at all
    assert max(per_entry) <= 6 and np.mean(per_entry) <= 2.5, (max(per_entry), np.mean(per_entry))


# ── Frame labels and label guarantees ────────────────────────────────────────


def test_device_tension_frames(tracks):
    """`device_tension`: inside 0..1, zero outside all devices, high before a strong release."""
    for (g, s), (sc, lab) in list(tracks.items())[::5]:
        f = frame_labels(sc, HX)
        ten = f["device_tension"]
        assert ten.dtype == np.float32 and ten.shape == f["beat"].shape and 0.0 <= ten.min() and ten.max() <= 1.0
        assert np.array_equal(ten, device_tension(lab["events"], HX, ten.size))
        inside = np.zeros(ten.size, bool)
        for d in _devices(lab):
            a, b = int(round(d["t"] * HX)), int(round(d["t_end"] * HX))
            inside[a:b] = True
            if b - a >= 3:
                assert ten[b - 1] >= 0.85 * d["strength"] - 1e-6, (g, s, d)
        assert not ten[~inside].any()


@pytest.mark.parametrize("genre", SONG)
def test_labels_stay_exact(tracks, genre):
    """The guarantees of test_labels.py hold with devices (ids, base keys, deviations, frames)."""
    for s in SEEDS:
        cache = {(genre, s): tracks[(genre, s)]}
        label_tests.test_structure(cache, genre, s)
        label_tests.test_facets(cache, genre, s)
        if s % 4 == 0:
            label_tests.test_frames(cache, genre, s)
        sc, lab = tracks[(genre, s)]
        for k, sec in enumerate(lab["sections"]):  # no device may empty a whole section
            if any(sec["t_start"] - EPS <= t < sec["t_end"] - EPS for la in lab["layers"] for t in la["onsets"]["grid_t"]):
                continue
            # (Known older problem, ~1 hip-hop track in 200: an intro whose only arranged layer got
            # no notes. Then the section is silent without the devices too.)
            off = compose(genre, s, tension=False)
            a, b = off.sections[k].t_start, off.sections[k].t_end
            assert not any(a - EPS <= n.grid_t < b - EPS for lay in off.layers for n in lay.notes), (genre, s, sec["name"])
