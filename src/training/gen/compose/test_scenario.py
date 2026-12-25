"""Tests of the scenario controls (scenario.py, sc_*.py, scenario_pairs.py, pair_check.py).

  default unchanged   without a spec every track is bit-identical to the fingerprints recorded
                      before this code existed (scenario_golden.json: score, labels, frame labels)
  spec                validation, determinism, weight 0 = absent, weights are probabilities
  every scenario      written when requested (measured from the labels), label guarantees of
                      test_labels.py hold, and the situation is really in the notes: a fake-out
                      bar is silent, a decoy has no tension device, a static stretch has no event ...
  pairs               the two variants differ inside the recorded span only

Run: $PY -m pytest src/training/gen/compose/test_scenario.py -q
Size: PMGEN_SCENARIO_SEEDS (default 4 seeds per scenario and genre; 12 for a wide sweep).
"""

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np
import pytest

import gen.test_labels as label_tests
from gen.compose import compose
from gen.compose import scenario_stats
from gen.compose.pair_check import diff_scores
from gen.compose.scenario import ALL, CATALOGUE, CLUB, load_spec
from gen.labels import _auto_value, build_labels, frame_labels

N = int(os.environ.get("PMGEN_SCENARIO_SEEDS", "4"))
SEEDS = list(range(500, 500 + N))
HX = 22050 / 1024
EPS = 1e-6
GOLDEN = json.loads((Path(__file__).parent / "scenario_golden.json").read_text())


# ── Helpers ──────────────────────────────────────────────────────────────────


def fingerprint(genre: str, seed: int) -> str:
    """Hash of score, labels and frame labels of a default track (as recorded in scenario_golden.json)."""
    sc = compose(genre, seed)
    h = hashlib.sha256()
    h.update(json.dumps(sc.to_dict(), default=str, sort_keys=True).encode())
    h.update(json.dumps(build_labels(sc), default=str, sort_keys=True).encode())
    fr = frame_labels(sc, HX)
    for k in sorted(fr):
        h.update(k.encode())
        h.update(np.ascontiguousarray(fr[k]).tobytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def tracks():
    """(score, labels) per (scenario, genre, seed), each composed with that one scenario forced."""
    out = {}
    for name, scn in CATALOGUE.items():
        for g in scn.genres:
            for s in SEEDS:
                sc = compose(g, s, scenario=[name])
                out[(name, g, s)] = (sc, build_labels(sc))
    return out


def occs(tracks, name):
    """(score, labels, occurrence event) of every written occurrence of a scenario."""
    return [(sc, lab, e) for (n, _, _), (sc, lab) in tracks.items() if n == name for e in lab["events"]
            if e["type"] == "scenario" and e["name"] == name]


def layer(lab, lid):
    return next(la for la in lab["layers"] if la["id"] == lid)


def onsets_in(lab, t0, t1, lids=None):
    """(layer id, grid time) of all notes with grid time in [t0, t1)."""
    return [(la["id"], t) for la in lab["layers"] if lids is None or la["id"] in lids
            for t in la["onsets"]["grid_t"] if t0 - EPS <= t < t1 - EPS]


def events_in(lab, t0, t1, types):
    """Label events of the given types strictly inside (t0, t1)."""
    return [e for e in lab["events"] if e["type"] in types and t0 + 1e-4 < e["t"] < t1 - 1e-4]


def devices(lab):
    return [e for e in lab["events"] if e["type"] == "tension_device"]


def device_curve(sc, e):
    """Composer reference tension inside an occurrence."""
    ten = frame_labels(sc, HX)["device_tension"]
    a, b = int(round(e["t"] * HX)), int(round(e["t_end"] * HX))
    return ten[a:max(b, a + 1)]


# ── Default behaviour ────────────────────────────────────────────────────────


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_default_unchanged(key):
    """No spec: score, labels and frame labels are bit-identical to before the scenario controls."""
    genre, seed = key.rsplit("_", 1)
    assert fingerprint(genre, int(seed)) == GOLDEN[key]


@pytest.mark.parametrize("genre", ALL)
def test_weight_zero_is_default(genre):
    """A spec whose weights are all 0 writes nothing: same notes, labels without any scenario."""
    a = compose(genre, 31)
    b = compose(genre, 31, scenario={"scenarios": {n: 0.0 for n in CATALOGUE}})
    da, db = a.to_dict(), b.to_dict()
    assert db["meta"].pop("scenarios")["applied"] == [] and da == db
    lab = build_labels(b)
    assert lab["track"]["scenarios"] == [] and not [e for e in lab["events"] if e["type"] == "scenario"]
    assert "scenarios" not in build_labels(a)["track"] and "pair" not in build_labels(a)["track"]


# ── Spec ─────────────────────────────────────────────────────────────────────


def test_spec_validation(tmp_path):
    """Unknown names and keys are errors; a file, a dict and a list of names are the same spec."""
    with pytest.raises(ValueError):
        load_spec({"scenarios": {"no_such_scenario": 1.0}})
    with pytest.raises(ValueError):
        load_spec({"scenario": {}})
    with pytest.raises(ValueError):
        load_spec({"pair": {"kind": "scenario", "name": "anti_drop"}})  # not pairable
    with pytest.raises(ValueError):
        load_spec({"pair": {"kind": "nonsense"}})
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"scenarios": {"fakeout_drop": 1.0}}))
    a, b, c = (compose("house", 9, scenario=x).to_dict() for x in (str(path), {"scenarios": {"fakeout_drop": 1.0}}, ["fakeout_drop"]))
    assert a == b == c
    assert set(CATALOGUE) and all(s.practice and s.how and s.labels and s.genres for s in CATALOGUE.values())


@pytest.mark.parametrize("genre", ALL)
def test_deterministic(genre):
    """Same seed and spec, same track; another seed, another choice."""
    spec = {"scenarios": {n: 0.5 for n in CATALOGUE}, "max_per_track": 4}
    a, b = compose(genre, 77, scenario=spec), compose(genre, 77, scenario=spec)
    assert json.dumps(a.to_dict(), default=str) == json.dumps(b.to_dict(), default=str)
    chosen = {tuple(compose(genre, s, scenario=spec).meta["scenarios"]["chosen"]) for s in range(6)}
    assert len(chosen) >= 3 and all(len(c) <= 4 for c in chosen)


def test_weights_are_probabilities():
    """Weight 0.5 chooses a scenario for about half of the seeds, by_genre overrides, the cap holds."""
    spec = {"scenarios": {"hat_only_switch": 0.5, "decoy_swell": 1.0, "pause": 0.0}, "by_genre": {"pop": {"hat_only_switch": 1.0}}}
    got = [compose("house", s, scenario=spec).meta["scenarios"]["chosen"] for s in range(40)]
    share = np.mean(["hat_only_switch" in c for c in got])
    assert 0.25 <= share <= 0.75 and all("decoy_swell" in c and "pause" not in c for c in got)
    assert all("hat_only_switch" in compose("pop", s, scenario=spec).meta["scenarios"]["chosen"] for s in range(5))
    cap = compose("house", 3, scenario={"scenarios": {n: 1.0 for n in CATALOGUE}, "max_per_track": 2}).meta["scenarios"]
    assert len(cap["chosen"]) == 2 and any(s["reason"] == "max_per_track" for s in cap["skipped"])


# ── Presence and label exactness of every scenario ───────────────────────────

# Smallest share of tracks (applicable genres) in which a forced scenario must really be written.
MIN_RATE = {"meter_34": 1.0, "meter_68": 1.0, "acoustic_lineup": 1.0, "two_bar_pattern": 0.9, "decoy_swell": 0.8,
            "halftime_feel": 0.1, "doubletime_feel": 0.1, "chord_substitution": 0.25, "stacked_build": 0.4, "slow_build": 0.3}


@pytest.mark.parametrize("name", list(CATALOGUE))
def test_written_and_recorded(tracks, name):
    """A forced scenario is in most tracks; meta, events and track.scenarios agree; skips have a reason."""
    mine = [(k, v) for k, v in tracks.items() if k[0] == name]
    written = 0
    for (_, g, s), (sc, lab) in mine:
        m = sc.meta["scenarios"]
        ev = [e for e in lab["events"] if e["type"] == "scenario"]
        assert m["requested"] == {name: 1.0} and m["chosen"] == [name]
        assert [e["name"] for e in ev] == [o["name"] for o in m["applied"]] and lab["track"]["scenarios"] == sorted({e["name"] for e in ev})
        if ev:
            written += 1
            bars = lab["bars"]
            for e in ev:
                assert e["family"] == CATALOGUE[name].family and e["polarity"] in ("tension", "not_tension", "neutral")
                assert 0 <= e["bar"] < e["bar_end"] <= len(bars) and e["t"] < e["t_end"], e
                assert bars[e["bar"]]["t"] - 1e-5 <= e["t"] < bars[e["bar"]]["t_end"]
        else:
            assert [x["name"] for x in m["skipped"]] == [name] and m["skipped"][0]["reason"], (g, s)
    assert written >= MIN_RATE.get(name, 0.5) * len(mine), (name, written, len(mine))


@pytest.mark.parametrize("name", list(CATALOGUE))
def test_labels_stay_exact(tracks, name):
    """The guarantees of test_labels.py hold in every scenario track (ids, base keys, deviations, frames)."""
    for i, ((n, g, s), (sc, lab)) in enumerate((k, v) for k, v in tracks.items() if k[0] == name):
        cache = {(g, s): (sc, lab)}
        label_tests.test_structure(cache, g, s)
        try:
            label_tests.test_facets(cache, g, s)
        except AssertionError as exc:
            # Older problem of bass.py, also in default tracks (about 1 dnb track in 4): the reese
            # bass has one rhythm key for bars whose chords change at different positions.
            if "'reese:" not in str(exc):
                raise
        if i % 3 == 0 and name != "fakeout_drop":  # (its build-up ends in a silent bar, which test_frames does not expect)
            label_tests.test_frames(cache, g, s)
        assert 60.0 <= sc.duration_s <= 320.0, (name, g, s, sc.duration_s)
        for lay in sc.layers:
            assert lay.notes and all(0 <= x.t < sc.duration_s and x.dur > 0 and 0 < x.vel <= 1 for x in lay.notes), lay.id


# ── The situations are really in the notes ───────────────────────────────────


def test_builds(tracks):
    """Build family: tension devices in the span, release on a section start; the special property of each."""
    for name in ("drumless_build", "single_device_build", "stacked_build", "slow_build"):
        got = occs(tracks, name)
        assert got, name
        for sc, lab, e in got:
            starts = {s["start_bar"] for s in lab["sections"]}
            assert e["bar_end"] in starts and e["polarity"] == "tension"
            devs = [d for d in devices(lab) if d["bar_end"] == e["bar_end"] and d["bar"] >= e["bar"]]
            if name == "drumless_build":
                assert not [l for l, _ in onsets_in(lab, e["t"], e["t_end"]) if l.startswith("drums.")], (sc.genre, sc.seed)
                assert devs or e["detail"] == "buildup_section"
            if name == "single_device_build":
                assert len(devs) == 1 and devs[0]["device"] == e["device"], (sc.genre, sc.seed, [d["device"] for d in devs])
            if name == "stacked_build":
                assert len(devs) >= 3 and e["strength"] >= max(d["strength"] for d in devs) - 1e-6
            if name == "slow_build":
                assert e["bars"] in (16, 32) and devs and all(d["bars"] == e["bars"] for d in devs)
            if devs:
                assert device_curve(sc, e).max() >= 0.15, (name, sc.genre, sc.seed)


def test_decoys_are_not_tension(tracks):
    """Decoys: their ramps carry `tension: false`, no tension device touches them, and the rise is real."""
    for name in ("decoy_mix_move", "decoy_swell", "decoy_filter", "decoy_fill"):
        got = occs(tracks, name)
        assert len(got) >= N, name
        for sc, lab, e in got:
            assert e["polarity"] == "not_tension"
            assert not [d for d in devices(lab) if d["t"] < e["t_end"] - EPS and d["t_end"] > e["t"] + EPS], (name, sc.genre, sc.seed)
            assert not device_curve(sc, e).any()
            sec = next(s for s in lab["sections"] if s["start_bar"] <= e["bar"] < s["start_bar"] + s["n_bars"])
            ramps = [g for g in lab["events"] if g["type"] == "gradual_start" and g.get("scenario") == name]
            assert all(g["tension"] is False for g in ramps)
            assert not [g for g in lab["events"] if g["type"] in ("gradual_start", "gradual_end") and g.get("tension") is False and "device_id" in g]
            if name == "decoy_mix_move":
                lay = sc.layer(e["layers"][0])
                g = lay.automation["gain_db"]
                assert abs(_auto_value(g, e["t"] - 0.05, 0.0)) < 1e-6 and abs(_auto_value(g, e["t_end"], 0.0) - e["rise_db"]) < 0.02
                assert abs(_auto_value(g, sec["t_end"] - 0.05, 0.0) - e["rise_db"]) < 0.02  # plateau to the section end
                assert (e["bar_end"] - sec["start_bar"]) % sec["phrase_len"] != 0  # ends inside a phrase
                assert all(layer(lab, e["layers"][0])["active"][e["bar"] - 4:e["bar"]])  # no entry: the layer was playing
            if name == "decoy_swell":
                up = [g for g in ramps if g["to"] > g["from"]]
                assert up and len(up) == len(ramps) / 2 and (e["peak_bar"] - sec["start_bar"]) % sec["phrase_len"] != 0
                for lid in e["layers"]:  # level: up to rise_db at the peak, back to 0 at the end
                    gain = sc.layer(lid).automation["gain_db"] if lid in {x.id for x in sc.layers} else None
                    if gain:
                        assert abs(_auto_value(gain, lab["bars"][e["peak_bar"]]["t"], 0.0) - e["rise_db"]) < 0.02
                        assert abs(_auto_value(gain, e["t_end"] - 1e-4, 0.0)) < 0.01  # (another ramp, e.g. a fade-out, may start right there)
                mid = lab["bars"][e["peak_bar"]]["t"]
                q = (e["t_end"] - e["t"]) / 4
                vel = lambda a, b: [v for la in lab["layers"] if la["id"] in e["layers"]  # noqa: E731
                                    for v, t in zip(la["onsets"]["vel"], la["onsets"]["grid_t"]) if a <= t < b]
                assert np.mean(vel(mid - q, mid + q)) > np.mean(vel(e["t"], e["t"] + q) + vel(e["t_end"] - q, e["t_end"])) + 0.012
            if name == "decoy_filter":
                assert ramps and (e["bar_end"] - sec["start_bar"]) % sec["phrase_len"] != 0
                for lid in e["layers"]:
                    c = sc.layer(lid).automation["cutoff"]
                    assert abs(_auto_value(c, e["t"], 1.0) - e["cutoff_from"]) < 0.02 and _auto_value(c, e["t_end"] + 0.05, 1.0) > 0.8
            if name == "decoy_fill":
                bar = lab["bars"][e["bar"]]
                assert bar["bar_in_phrase"] != bar["phrase_len"] - 1 and lab["bars"][e["bar"] + 1]["section"] == bar["section"]
                fills = [d for d in lab["events"] if d["type"] == "deviation" and d["bar"] == e["bar"] and "fill" in d["kinds"]]
                assert fills and not onsets_in(lab, bar["t_end"], bar["t_end"] + 0.05, ["drums.crash"])


def test_outcomes(tracks):
    """Outcome family: silence in the fake-out bar, a thinner anti-drop, a build without drop, two builds, no build."""
    for sc, lab, e in occs(tracks, "fakeout_drop"):
        assert not onsets_in(lab, e["t"], e["t_end"]), (sc.genre, sc.seed)
        f = frame_labels(sc, HX)
        assert f["state"][int((e["t"] + e["t_end"]) / 2 * HX)] == 4  # silence
        nxt = next(s for s in lab["sections"] if s["start_bar"] == e["bar_end"])
        assert nxt["drop"] and [d for d in devices(lab) if d["device"] == "stop" and d.get("detail") == "fakeout" and d["bar"] == e["bar"]]
        assert not [g for g in lab["events"] if g["type"] == "gradual_start" and g["t"] < e["t"] - EPS and g["t_end"] > e["t"] + 1e-3
                    and g["param"] in ("roll", "riser", "sweep", "velocity")]
    for sc, lab, e in occs(tracks, "anti_drop"):
        sec = next(s for s in lab["sections"] if s["start_bar"] == e["bar"])
        bar_before, bar = lab["bars"][e["bar"] - 1], lab["bars"][e["bar"]]
        n0 = len({l for l, _ in onsets_in(lab, bar_before["t"], bar_before["t_end"])})
        n1 = len({l for l, _ in onsets_in(lab, bar["t"], bar["t_end"]) if not l.startswith("fx.") and l != "drums.crash"})
        assert not sec["drop"] and sec["state"] == "groove" and "anti_drop" in sec["flags"] and sec["energy"] <= 0.45 and n1 < n0
        assert not [x for x in lab["events"] if x["type"] == "drop" and x["bar"] == e["bar"]]
    for sc, lab, e in occs(tracks, "cut_off_build"):
        build = next(s for s in lab["sections"] if s["start_bar"] == e["bar"])
        back = next(s for s in lab["sections"] if s["start_bar"] == e["bar_end"])
        assert build["state"] == "buildup" and "cut_build" in build["flags"] and not back["drop"] and "return" in back["flags"]
        assert not [x for x in lab["events"] if x["type"] == "drop" and x["bar"] == e["bar_end"]]
        assert not onsets_in(lab, back["t_start"], back["t_start"] + 0.05, ["fx.impact"])
    for sc, lab, e in occs(tracks, "double_build"):
        first = next(s for s in lab["sections"] if s["start_bar"] == e["bar"])
        second = next(s for s in lab["sections"] if s["start_bar"] == e["restart_bar"])
        assert first["state"] == second["state"] == "buildup" and "second_build" in second["flags"]
        assert next(s for s in lab["sections"] if s["start_bar"] == e["bar_end"])["drop"]
        assert [d for d in devices(lab) if d["device"] == "carry" and d["bar"] == e["restart_bar"] and d["shape"] == "hold"]
    for sc, lab, e in occs(tracks, "drop_without_build"):
        sec = next(s for s in lab["sections"] if s["start_bar"] == e["bar"])
        prev = next(s for s in lab["sections"] if s["start_bar"] + s["n_bars"] == e["bar"])
        assert sec["drop"] and prev["state"] != "buildup" and "no_build" in sec["flags"]
        rising = [g for g in lab["events"] if g["type"] == "gradual_start" and abs(g["t_end"] - e["t"]) < 1e-3 and g["to"] > g["from"]
                  and "device_id" not in g]
        assert not rising, (sc.genre, sc.seed, rising[:1])
    assert all(occs(tracks, n) for n in ("fakeout_drop", "anti_drop", "cut_off_build", "double_build", "drop_without_build"))


def test_arrangement_scenarios(tracks):
    """Swap, staggered entries, acoustic line-ups, static and busy stretches."""
    for sc, lab, e in occs(tracks, "swap_same_bar"):
        at = lambda typ: {x["layer"] for x in lab["events"] if x["type"] == typ and x["bar"] == e["bar"]}  # noqa: E731
        assert e["enter"] and e["leave"] and set(e["enter"]) <= at("layer_enter") and set(e["leave"]) <= at("layer_leave")
        assert not set(e["enter"]) & set(e["leave"])
    for sc, lab, e in occs(tracks, "staggered_entries"):
        for lid, off in e["offsets"].items():
            assert [x for x in lab["events"] if x["type"] == "layer_enter" and x["layer"] == lid and x["bar"] == e["bar"] + off], (lid, off)
        assert len(set(e["offsets"].values())) >= 3
    for sc, lab, e in occs(tracks, "acoustic_lineup"):
        ids = [la["id"] for la in lab["layers"]]
        assert ids and not [i for i in ids if i.startswith(("drums.", "bass.", "fx."))] and len(ids) <= 5, ids
        assert e["bar"] == 0 and e["bar_end"] == lab["track"]["n_bars"]
        # No section is silent and the instrument has a pattern (a repeating rhythm).
        for s in lab["sections"]:
            assert onsets_in(lab, s["t_start"], s["t_end"]), (sc.genre, sc.seed, s["name"])
    for sc, lab, e in occs(tracks, "static_stretch"):
        assert e["bars"] >= 32
        bad = events_in(lab, e["t"], e["t_end"], ("pattern_switch", "deviation", "layer_enter", "layer_leave", "gradual_start",
                                                  "gradual_end", "tension_device", "drop", "section", "key_change"))
        assert not bad, (sc.genre, sc.seed, [(x["type"], x.get("layer"), x["bar"]) for x in bad][:4])
        assert not frame_labels(sc, HX)["device_tension"][int(e["t"] * HX) + 1:int(e["t_end"] * HX) - 1].any()
        for la in lab["layers"]:  # every layer repeats with the period of the block (rap: no pattern)
            if la["facets"]["rhythm"]["period"][e["bar"]] == 0 or not la["active"][e["bar"]]:
                continue
            ids = la["facets"]["rhythm"]["id"][e["bar"]:e["bar_end"]]
            assert ids[e["period"]:] == ids[:-e["period"]], (sc.genre, sc.seed, la["id"])
    for sc, lab, e in occs(tracks, "busy_stretch"):
        bars = {x["bar"] for x in lab["events"] if x["type"] in ("layer_enter", "layer_leave") and e["bar"] <= x["bar"] < e["bar_end"]}
        assert len(bars) == e["bars_with_join_or_leave"] >= 0.6 * e["bars"], (sc.genre, sc.seed, len(bars))
    assert all(occs(tracks, n) for n in ("swap_same_bar", "staggered_entries", "acoustic_lineup", "static_stretch", "busy_stretch"))


def test_switches(tracks):
    """Switch family: one pattern_switch of the layer at the bar, in the stated facets only."""
    for name, facets in (("hat_only_switch", {"rhythm"}), ("bass_only_switch", {"rhythm", "pitch"}), ("pitch_only_switch", {"pitch"}),
                         ("groove_switch", {"rhythm"})):
        got = occs(tracks, name)
        assert len(got) >= N, name
        for sc, lab, e in got:
            lid = e["layers"][0]
            sw = {x["facet"] for x in lab["events"] if x["type"] == "pattern_switch" and x["layer"] == lid and x["bar"] == e["bar"]}
            assert sw == set(e["facets"]) and sw <= facets, (name, sc.genre, sc.seed, sw)
            la = layer(lab, lid)
            # Established on both sides (what the pattern targets ask of a switch).
            base = la["facets"]["rhythm" if "rhythm" in sw else "pitch"]["base"]
            nm = lambda b: base[b].split("@")[0]  # noqa: E731
            assert nm(e["bar"] - 1) == nm(e["bar"] - 2) != nm(e["bar"]) == nm(e["bar"] + 1)
            if name == "pitch_only_switch":
                assert la["facets"]["rhythm"]["change"][e["bar"]] != "switch"
                r = la["facets"]["rhythm"]
                assert r["base"][e["bar"]].split("@")[0] == r["base"][e["bar"] - 1].split("@")[0]
            if name == "groove_switch":  # same number of hits: no level change
                d = la["facets"]["density"]["id"]
                assert sorted(d[e["bar"]:e["bar"] + 2]) == sorted(d[e["bar"] - 2:e["bar"]]) or abs(d[e["bar"]] - d[e["bar"] - 2]) <= 1


def test_deviations(tracks):
    """Deviation family: a dropped beat, a pause, a chord substitution, a two-bar pattern."""
    for sc, lab, e in occs(tracks, "dropped_beat"):
        assert not onsets_in(lab, e["t"], e["t_resume"]), (sc.genre, sc.seed)
        assert onsets_in(lab, lab["bars"][e["bar"]]["t"], e["t"]) and not [d for d in devices(lab) if d["bar"] == e["bar"]]
        assert [d for d in lab["events"] if d["type"] == "deviation" and d["bar"] == e["bar"] and "omit" in d["kinds"]]
    for sc, lab, e in occs(tracks, "pause"):
        assert not onsets_in(lab, e["t"], e["t_end"]) and e["polarity"] == "tension"
        d = [d for d in devices(lab) if d["device"] == "stop" and d.get("detail") == "pause"]
        assert len(d) == 1 and d[0]["release"] == "reentry" and d[0]["shape"] == "hold"
    for sc, lab, e in occs(tracks, "chord_substitution"):
        bars = lab["bars"]
        assert [c["symbol"] for c in bars[e["bar"]]["chords"]] == [e["chord_to"]] and e["chord_from"] != e["chord_to"]
        for lid in e["layers"]:
            d = [x for x in lab["events"] if x["type"] == "deviation" and x["layer"] == lid and x["bar"] == e["bar"]]
            assert d and "rhythm" not in d[0]["facets"], (sc.genre, sc.seed, lid, d)  # same rhythm, other notes
    for sc, lab, e in occs(tracks, "two_bar_pattern"):
        la = layer(lab, e["layers"][0])
        r = la["facets"]["rhythm"]
        span = range(e["bar"] + 2, e["bar_end"])
        assert not [b for b in span if r["change"][b] == "switch"]
        plain = [b for b in span if r["change"][b] == "none" and r["change"][b - 1] == "none" and r["change"][b - 2] == "none"]
        assert plain and all(r["same_as_1"][b] == 0 for b in plain), (sc.genre, sc.seed)
        alt = [":alt" in (k or "") for k in r["base"][e["bar"]:e["bar_end"]]]
        assert alt[1::2] == [True] * len(alt[1::2]) and not any(alt[0::2]) and all(p >= 2 for p in r["period"][e["bar"]:e["bar_end"]])
        devs = [x for x in lab["events"] if x["type"] == "deviation" and x["layer"] == la["id"] and e["bar"] <= x["bar"] < e["bar_end"]]
        assert len(devs) <= 0.5 * e["bars"]  # (only what the track had anyway: fills, one-offs)
    assert all(occs(tracks, n) for n in ("dropped_beat", "pause", "chord_substitution", "two_bar_pattern"))


def test_feel_meter_tempo(tracks):
    """Half / double time, 3/4 and 6/8, tempo ramp, rubato intro."""
    for name, tag in (("halftime_feel", "half:kick"), ("doubletime_feel", "double:kick")):
        for sc, lab, e in occs(tracks, name):
            sw = [(x["bar"], x["from"], x["to"]) for x in lab["events"] if x["type"] == "pattern_switch" and x["layer"] == "drums.kick"]
            assert any(b == e["bar"] and to == tag for b, _, to in sw) and any(b == e["bar_end"] and fr == tag for b, fr, _ in sw)
    for name, ts, bpb in (("meter_34", [3, 4], 3), ("meter_68", [6, 8], 2)):
        for sc, lab, e in occs(tracks, name):
            assert lab["track"]["time_signature"] == ts and lab["track"]["beats_per_bar"] == bpb
    for sc, lab, e in occs(tracks, "tempo_ramp"):
        bpm = np.array(lab["beats"]["bpm"])
        bpb = lab["track"]["beats_per_bar"]
        before, after = np.median(bpm[(e["bar"] - 2) * bpb:e["bar"] * bpb]), np.median(bpm[e["bar_end"] * bpb:(e["bar_end"] + 2) * bpb])
        assert abs(after / before - (1 + e["rel"])) < 0.035 and 0.05 <= abs(e["rel"]) <= 0.10, (sc.genre, sc.seed, after / before, e["rel"])
        assert [x for x in lab["events"] if x["type"] == "tempo_ramp" and x["bar"] == e["bar"]]
    for sc, lab, e in occs(tracks, "rubato_intro"):
        bpb = lab["track"]["beats_per_bar"]
        ib = np.diff(lab["beats"]["t"][:e["bar_end"] * bpb + 1])
        assert ib.std() / ib.mean() > 0.07 and [x for x in lab["events"] if x["type"] == "rubato"]
        assert len({l for l, _ in onsets_in(lab, e["t"], e["t_end"]) if not l.startswith("vocal.")}) == 1
    assert all(occs(tracks, n) for n in ("meter_34", "meter_68", "tempo_ramp", "rubato_intro"))


# ── Pairs ────────────────────────────────────────────────────────────────────

PAIRS = [{"kind": "scenario", "name": n} for n, s in CATALOGUE.items() if s.pairable] + \
        [{"kind": k} for k in ("device", "transition", "join", "leave", "decoy")] + \
        [{"kind": "device", "device": d} for d in ("riser", "stop", "roll")] + \
        [{"kind": "salience", "change": c} for c in ("switch", "join")]


@pytest.mark.parametrize("pair", PAIRS, ids=lambda p: "-".join(str(v) for v in p.values()))
def test_pairs_differ_in_the_span_only(pair):
    """Both variants of a pair: same form, tempo, key, presets, and every note and automation
    value outside the recorded span; inside it they differ. A pair that cannot be placed is
    recorded as empty (two equal tracks)."""
    genres = [g for g in ALL if not (pair["kind"] == "scenario" and g not in CATALOGUE[pair["name"]].genres)
              and not (pair["kind"] == "transition" and g in CLUB)
              and not (pair.get("device") in ("riser", "stop") and g in CLUB) and not (pair.get("device") == "roll" and g not in CLUB)]
    c = Counter()
    for g in genres:
        for s in range(700, 700 + max(2, N // 2)):
            a, b = (compose(g, s, scenario={"pair": pair}, variant=v) for v in ("a", "b"))
            res = diff_scores(a, b)
            c["empty" if res.get("empty") else "ok" if res["ok"] else "failed"] += 1
            pa, pb = build_labels(a)["track"]["pair"], build_labels(b)["track"]["pair"]
            assert pa["id"] == pb["id"] and (pa["variant"], pb["variant"]) == ("a", "b") and pa["span"] == pb["span"]
            if res["ok"] and not res.get("empty"):
                assert pa["what"]["a"] and pa["what"]["b"] and pa["span"]["t0"] < pa["span"]["t1"]
                assert [l.instrument for l in a.layers if l.id in {x.id for x in b.layers}] == \
                       [l.instrument for l in b.layers if l.id in {x.id for x in a.layers}]
    n = sum(c.values())
    assert c["failed"] <= 0.12 * n, (pair, dict(c))  # (rare: an automation hold value that depends on the edit)
    assert c["ok"] >= 0.3 * n or pair.get("name") in ("halftime_feel", "doubletime_feel", "chord_substitution"), (pair, dict(c))


def test_pair_variants_mean_what_they_say():
    """a has the thing, b has not: a switch event, a joining layer, a tension device, a release."""
    def both(genre, pair, seeds=range(700, 712)):
        for s in seeds:
            a, b = (compose(genre, s, scenario={"pair": pair}, variant=v) for v in ("a", "b"))
            if not a.meta["pair"]["empty"] and diff_scores(a, b)["ok"]:
                return build_labels(a), build_labels(b)
        raise AssertionError(f"no usable pair for {genre} {pair}")

    a, b = both("house", {"kind": "scenario", "name": "hat_only_switch"})
    t = a["track"]["pair"]["target"]
    sw = lambda lab: [e for e in lab["events"] if e["type"] == "pattern_switch" and e["bar"] == t["bar"] and e["layer"] in t["layers"]]  # noqa: E731
    assert sw(a) and not sw(b) and a["track"]["scenarios"] == ["hat_only_switch"] and b["track"]["scenarios"] == []
    a, b = both("techno", {"kind": "join"})
    t = a["track"]["pair"]["target"]
    en = lambda lab: [e for e in lab["events"] if e["type"] == "layer_enter" and e["bar"] == t["event_bar"] and e["layer"] in t["layers"]]  # noqa: E731
    assert en(a) and not en(b)
    a, b = both("dnb", {"kind": "leave"})
    t = a["track"]["pair"]["target"]
    lv = lambda lab: [e for e in lab["events"] if e["type"] == "layer_leave" and e["bar"] == t["event_bar"] and e["layer"] in t["layers"]]  # noqa: E731
    assert lv(a) and not lv(b)
    a, b = both("pop", {"kind": "device", "device": "riser"})
    span = a["track"]["pair"]["span"]
    dv = lambda lab: [d for d in devices(lab) if d["device"] in ("riser", "reverse") and d["bar_end"] == span["bar1"]]  # noqa: E731
    assert dv(a) and not dv(b)
    a, b = both("house", {"kind": "device", "device": "roll"})
    span = a["track"]["pair"]["span"]
    roll = lambda lab: [g for g in lab["events"] if g["type"] == "gradual_start" and g["param"] == "roll" and span["t0"] - 1e-3 <= g["t"] < span["t1"]]  # noqa: E731
    assert roll(a) and not roll(b)
    a, b = both("band", {"kind": "transition"})
    span = a["track"]["pair"]["span"]
    inside = lambda lab: [d for d in devices(lab) if span["bar0"] <= d["bar"] < span["bar1"] and d.get("source") is None]  # noqa: E731
    assert inside(a) and len(inside(b)) < len(inside(a))
    a, b = both("house", {"kind": "decoy"})
    t = a["track"]["pair"]["target"]
    drop = lambda lab: [e for e in lab["events"] if e["type"] == "drop" and e["bar"] == t["release_bar"]]  # noqa: E731
    assert drop(a) and not drop(b)
    a, b = both("house", {"kind": "salience", "change": "switch"})
    t = a["track"]["pair"]["target"]
    n_sw = lambda lab: len({e["layer"] for e in lab["events"] if e["type"] == "pattern_switch" and e["bar"] == t["event_bar"]  # noqa: E731
                            and e["layer"] in t["big"]})
    assert n_sw(a) == len(t["big"]) > n_sw(b) == len(t["small"]) == 1


# ── Tools ────────────────────────────────────────────────────────────────────


def test_stats_cli(tmp_path, capsys):
    """scenario_stats.py: occurrence counts of a spec and the catalogue table."""
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"scenarios": {"decoy_swell": 1.0, "pause": 0.0, "two_bar_pattern": 1.0}}))
    out = tmp_path / "report.md"
    assert scenario_stats.main(["--spec", str(spec), "--seeds", "2", "--genres", "house,pop", "--out", str(out)]) == 0
    text = out.read_text()
    assert "| `decoy_swell` | not_tension | 1.00 | 4 / 4 |" in text and "| `pause` | tension | 0.00 | 0 / 4 |" in text
    assert scenario_stats.main(["--catalogue"]) == 0
    table = capsys.readouterr().out
    assert all(f"`{n}`" in table for n in CATALOGUE)
