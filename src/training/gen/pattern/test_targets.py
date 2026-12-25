"""Tests of the label -> target construction (synthetic mini labels)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np

from gen.pattern import salience as S
from gen.pattern import tension as TN
from gen.pattern.common import CHANNELS, EVENTS, FPS, N_OUT, REGS, late_frames
from gen.pattern.targets import bar_changes, build_targets, frame_of, salience_window, soft_events

BAR = 2.0  # seconds per bar in the mini track
N_BARS = 8


def facets(base: list, same1: list | None = None) -> dict:
    """Facet block of a layer with the given rhythm base keys (pitch follows the rhythm)."""
    n = len(base)
    s1 = same1 or [1 if i and base[i] == base[i - 1] and base[i] else 0 for i in range(n)]
    s4 = [1 if i >= 4 and base[i] == base[i - 4] and base[i] else 0 for i in range(n)]
    block = {"base": base, "period": [1] * n, "same_as_1": s1, "same_as_4": s4}
    return {"rhythm": block, "pitch": dict(block)}


def layer(lid: str, role: str, active: list, base: list, onsets: dict | None = None, oneshot: bool = False) -> dict:
    """Minimal labels.json layer."""
    return {"id": lid, "group": lid.split(".")[0], "role": role, "oneshot": oneshot, "active": active,
            "velocity": {"mean": 0.7}, "facets": facets(base), "onsets": onsets or {}}


def mini_labels() -> dict:
    """Eight bars of 2 s. Kick: pattern a for 4 bars, then b (switch at bar 4), fill in bar 3.
    Hat: one omitted note in bar 2. Vocal enters at bar 4, pad leaves at bar 4.
    Bars 2-3 are a build-up with a riser; a pad fades out over bars 6-7."""
    bars = [{"index": i, "t": i * BAR, "t_end": (i + 1) * BAR, "section": 0 if i < 2 else 1 if i < 4 else 2,
             "bar_in_phrase": i % 4, "phrase_len": 4} for i in range(N_BARS)]
    kick_on = {"t": [7.0, 7.5], "dur": [0.1, 0.1], "bar": [3, 3], "tags": [["fill"], ["fill"]]}
    return {
        "bars": bars,
        "sections": [{"state": "groove", "t_start": 0.0, "t_end": 4.0}, {"state": "buildup", "t_start": 4.0, "t_end": 8.0},
                     {"state": "drop", "t_start": 8.0, "t_end": 16.0}],
        "layers": [
            layer("drums.kick", "kick", [1] * 8, ["a@0"] * 4 + ["b@0"] * 4, kick_on),
            layer("drums.hat_closed", "hat_closed", [1] * 8, ["h@0"] * 8),
            layer("vocal.lead", "vocal", [0, 0, 0, 0, 1, 1, 1, 1], [None] * 4 + ["v@0"] * 4),
            layer("keys.pad", "pad", [1, 1, 1, 1, 0, 0, 0, 0], ["p@0"] * 4 + [None] * 4),
            layer("fx.riser", "fx_riser", [0, 0, 1, 1, 0, 0, 0, 0], [None] * 8, oneshot=True),
        ],
        "events": [
            {"t": 0.0, "bar": 0, "type": "layer_enter", "layer": "drums.kick"},
            {"t": 0.0, "bar": 0, "type": "layer_enter", "layer": "drums.hat_closed"},
            {"t": 0.0, "bar": 0, "type": "layer_enter", "layer": "keys.pad"},
            {"t": 4.0, "bar": 2, "type": "deviation", "layer": "drums.hat_closed", "kinds": ["omit"], "facets": ["rhythm"]},
            {"t": 4.0, "bar": 2, "type": "gradual_start", "layer": "fx.riser", "param": "riser", "t_end": 8.0, "from": 0.0, "to": 1.0},
            {"t": 6.0, "bar": 3, "type": "deviation", "layer": "drums.kick", "kinds": ["fill"], "facets": ["rhythm"]},
            {"t": 6.0, "bar": 3, "type": "deviation", "layer": "drums.hat_closed", "kinds": ["fill"], "facets": []},
            {"t": 8.0, "bar": 4, "type": "layer_enter", "layer": "vocal.lead"},
            {"t": 8.0, "bar": 4, "type": "layer_leave", "layer": "keys.pad"},
            {"t": 8.0, "bar": 4, "type": "pattern_switch", "layer": "drums.kick", "facet": "rhythm"},
            {"t": 12.0, "bar": 6, "type": "gradual_start", "layer": "vocal.lead", "param": "gain_db", "t_end": 16.0, "from": 0.0, "to": -18.0},
        ],
    }


def mini_targets() -> tuple[dict, int]:
    """Targets of the mini track."""
    n = int(N_BARS * BAR * FPS) + 1
    frames = {"state": np.zeros(n, np.uint8), "section_energy": np.full(n, 0.5)}
    return build_targets(mini_labels(), n, frames), n


def test_layout() -> None:
    """Channel list is consistent and has no instrument-specific output."""
    assert len(CHANNELS) == N_OUT == len(set(CHANNELS))
    assert not any(g in c for c in CHANNELS for g in ("drums", "bass", "vocal", "harmony", "melody"))


def test_events_are_merged_and_graded() -> None:
    """One event per type and bar; salience follows the audible share of what changed."""
    ch = bar_changes(mini_labels())
    assert set(ch["switch"]) == {4} and set(ch["enter"]) == {0, 4} and set(ch["leave"]) == {4}
    # Bar 0: everything enters at once -> one event with full salience.
    assert abs(ch["enter"][0][1] - 1.0) < 1e-9
    # Kick fill (bar 3) is a clear deviation; one omitted hi-hat note (bar 2) is below MIN_SALIENCE: no event.
    assert ch["deviation"][3][1] > 0.4 and 2 not in ch["deviation"]
    # Deviation time = first fill note, not the bar line; an event without deviating facets is ignored.
    assert ch["deviation"][3][0] == 7.0 and ch["fills"] == [(7.0, 8.0, 3)]
    # Switch salience = kick weight / weight of everything playing around the bar line.
    total = S.ROLE_WEIGHT["kick"] + S.ROLE_WEIGHT["hat_closed"] + S.ROLE_WEIGHT["vocal"]
    assert abs(ch["switch"][4][1] - S.ROLE_WEIGHT["kick"] / total) < 1e-6


def test_established_rules() -> None:
    """A switch needs two bars of the old pattern and the new one to stay."""
    lab = mini_labels()
    kick = lab["layers"][0]
    assert S.switch_is_established(kick, "rhythm", 4)
    kick["facets"]["rhythm"]["base"] = ["a@0", "b@0", "a@0", "c@0", "b@0", "b@0", "b@0", "b@0"]
    assert not S.switch_is_established(kick, "rhythm", 4)  # old pattern never repeated
    kick["facets"]["rhythm"]["base"] = ["a@0"] * 4 + ["b@0", "c@0", "c@0", "c@0"]
    assert not S.switch_is_established(kick, "rhythm", 4)  # new pattern does not stay
    kick["facets"]["rhythm"]["base"] = ["a@0", "a@1", "a@0", "a@1", "b@0", "b@1", "b@0", "b@1"]
    assert S.switch_is_established(kick, "rhythm", 4)  # phases of a multi-bar clip are one pattern
    assert S.deviation_is_established(kick, 3) and not S.deviation_is_established(lab["layers"][2], 4)


def test_impulses_and_frame_targets() -> None:
    """Impulses carry the salience at round(t * FPS); fade, repetition and age follow their bars."""
    tg, n = mini_targets()
    imp = {name: tg["imp"][i] for i, name in enumerate(EVENTS)}
    f = lambda t: frame_of(t, n)  # noqa: E731
    assert np.nonzero(imp["switch"])[0].tolist() == [f(8.0)] and np.nonzero(imp["leave"])[0].tolist() == [f(8.0)]
    assert np.nonzero(imp["enter"])[0].tolist() == [0, f(8.0)] and imp["enter"][0] == 255
    assert np.nonzero(imp["deviation"])[0].tolist() == [f(7.0)]
    reg = {name: tg["reg"][i] for i, name in enumerate(REGS)}
    assert tg["act"][0][f(13.0)] == 1 and tg["act"][0][f(5.0)] == 0  # fade only while the falling ramp runs
    assert reg["same1"][f(3.0)] == 255 and reg["same1"][f(9.0)] < 128  # bar 1 repeats bar 0; bar 4 is new
    assert reg["age"][f(1.0)] == 0 and reg["age"][f(7.0)] > reg["age"][f(3.0)] and reg["age"][f(9.0)] == 0
    assert reg["energy"][0] == 128


def test_tension_is_graded_and_resets() -> None:
    """Tension rises over the build-up, is higher with more devices, and collapses at the release."""
    tg, n = mini_targets()
    ten = tg["reg"][REGS.index("tension")].astype(float) / 255
    f = lambda t: frame_of(t, n)  # noqa: E731
    assert ten[f(3.0)] == 0 and 0 < ten[f(5.0)] < ten[f(7.9)] and ten[f(8.2)] == 0
    # 2-bar build + riser + fill at the end: clearly above a lone one-bar fill, below a long full build.
    lone_fill = TN.BASE["fill"] * TN.length_factor(0.5)
    assert lone_fill < 0.2 < ten[f(7.9)] < 0.8
    rel = np.nonzero(tg["imp"][EVENTS.index("release")])[0]
    assert rel.tolist() == [f(8.0)] and abs(tg["imp"][EVENTS.index("release")][rel[0]] / 255 - ten[f(8.0) - 1]) < 0.02
    assert TN.length_factor(1) == 0.4 and TN.length_factor(16) == 1.0 and TN.length_factor(4) < TN.length_factor(8)


def test_soft_targets() -> None:
    """Soft detection target: peak at the event, half one frame before, 20 % at the allowed lateness;
    the salience window holds the event's salience over the same frames."""
    imp = np.zeros((len(EVENTS), 200), np.uint8)
    imp[:, 50] = 100
    soft, win = soft_events(imp), salience_window(imp)
    for c, name in enumerate(EVENTS):
        late = late_frames(name)
        assert soft[c, 50] == 255 and soft[c, 49] == 128 and soft[c, 48] == 0
        assert soft[c, 50 + late] == 51 and soft[c, 50 + late + 1] == 0
        assert np.all(np.diff(soft[c, 50 : 50 + late + 1].astype(int)) < 0)
        assert np.all(win[c, 49 : 50 + late + 1] == 100) and win[c, 48] == 0 and win[c, 50 + late + 1] == 0


def test_measured_loudness_changes_salience() -> None:
    """With layer_levels the salience follows the measured levels, not the role prior."""
    lab = mini_labels()
    ids = np.array([la["id"] for la in lab["layers"]])
    quiet_kick = {"layer_ids": ids, "rms_db": np.full((5, N_BARS), -20.0), "peak_db": np.full((5, N_BARS), -10.0)}
    quiet_kick["rms_db"][0] = -60.0
    quiet_kick["peak_db"][0] = -40.0
    prior = bar_changes(lab)["switch"][4][1]
    measured = bar_changes(lab, quiet_kick)["switch"].get(4, (0, 0.0))[1]
    assert measured < 0.5 * prior  # a barely audible kick switching is a small change
    loud = dict(quiet_kick, rms_db=np.full((5, N_BARS), -20.0), peak_db=np.full((5, N_BARS), -10.0))
    assert abs(bar_changes(lab, loud)["switch"][4][1] - 1 / 3) < 1e-6  # three equally loud layers play around bar 4


def test_composer_devices_match_reference_curve() -> None:
    """tension_device events alone give exactly the composer's reference curve (gen.labels.device_tension);
    their gradual ramps (device_id) and covered fills are not counted again; ornaments are no tension."""
    from gen.labels import device_tension

    lab = mini_labels()
    lab["sections"] = [{"state": "groove", "t_start": 0.0, "t_end": 16.0}]
    n = int(N_BARS * BAR * FPS) + 1
    ev = [
        {"type": "tension_device", "id": 0, "device": "crescendo", "shape": "ramp", "t": 4.0, "t_end": 8.0, "strength": 0.6, "has_fill": True},
        {"type": "tension_device", "id": 1, "device": "stop", "shape": "hold", "t": 7.5, "t_end": 8.0, "strength": 0.5, "has_fill": False},
        {"type": "tension_device", "id": 2, "device": "underwater", "shape": "ramp", "t": 12.0, "t_end": 16.0, "strength": 0.4, "has_fill": False},
        {"type": "gradual_start", "t": 4.0, "t_end": 8.0, "param": "velocity", "from": 0.4, "to": 0.9, "device_id": 0, "layer": "drums.kick"},
        {"type": "gradual_start", "t": 12.0, "t_end": 16.0, "param": "cutoff", "from": 1.0, "to": 0.3, "device_id": 2, "layer": "keys.pad"},
    ]
    lab["events"] = [e for e in lab["events"] if e["type"] not in ("gradual_start",)] + ev
    fills = bar_changes(lab)["fills"]
    devs = TN.devices(lab, fills)
    assert sorted(d["kind"] for d in devs) == ["crescendo", "stop", "underwater"]  # the fill in bar 3 is inside the crescendo
    assert np.allclose(TN.tension_curve(devs, n), device_tension(ev, FPS, n), atol=1e-6)
    f8 = frame_of(8.0, n)
    curve = TN.tension_curve(devs, n)
    assert curve[f8 - 1] > 0.75 and curve[f8] == 0  # ramp 0.6 and hold 0.5 combine, both reset at the release
    tg = build_targets(lab, n, {"state": np.zeros(n, np.uint8), "section_energy": np.zeros(n)})
    assert tg["act"][0].sum() == 0  # the closing filter of `underwater` is tension, not a fade
    # A fill in the middle of a phrase is an ornament: no device.
    assert TN.boundary_fills(lab, [(10.5, 12.0, 5)]) == [] and TN.boundary_fills(lab, [(15.0, 16.0, 7)]) == [(15.0, 16.0)]


def test_scenario_rules() -> None:
    """Round 4: decoy ramps (tension: false) are no tension and no fade; a device with release "none"
    and a build that the old groove answers get no release; an omitted beat sits where the hole starts."""
    lab = mini_labels()
    n = int(N_BARS * BAR * FPS) + 1
    frames = {"state": np.zeros(n, np.uint8), "section_energy": np.zeros(n)}
    lab["sections"] = [{"state": "groove", "t_start": 0.0, "t_end": 16.0, "flags": []}]
    lab["events"] = [e for e in lab["events"] if e["type"] not in ("gradual_start", "buildup_start", "drop")]
    decoy = [{"type": "gradual_start", "t": 2.0, "t_end": 6.0, "param": "gain_db", "from": 0.0, "to": 6.0, "tension": False,
              "scenario": "decoy_mix_move", "layer": "keys.pad"},
             {"type": "gradual_start", "t": 8.0, "t_end": 12.0, "param": "cutoff", "from": 1.0, "to": 0.3, "tension": False,
              "scenario": "decoy_filter", "layer": "keys.pad"}]
    tg = build_targets({**lab, "events": lab["events"] + decoy}, n, frames)
    ten = tg["reg"][REGS.index("tension")]
    f = lambda t: frame_of(t, n)  # noqa: E731
    assert ten[f(2.0) : f(6.0)].max() == 0 and tg["act"][0].sum() == 0
    # A device that nothing answers: tension while it runs, no release at its end.
    unpaid = {"type": "tension_device", "id": 0, "device": "riser", "shape": "ramp", "t": 4.0, "t_end": 8.0, "strength": 0.6,
              "release": "none", "has_fill": False, "bar": 2}
    tg = build_targets({**lab, "events": lab["events"] + [unpaid]}, n, frames)
    assert tg["reg"][REGS.index("tension")][f(7.9)] > 100 and tg["imp"][EVENTS.index("release")][f(8.0) - 2 : f(8.0) + 3].sum() == 0
    paid = {**unpaid, "release": "chorus"}
    tg = build_targets({**lab, "events": lab["events"] + [paid]}, n, frames)
    assert tg["imp"][EVENTS.index("release")][f(8.0)] > 100
    # A build section followed by a section flagged `return` (cut-off build): no release.
    cut = {**lab, "sections": [{"state": "groove", "t_start": 0.0, "t_end": 4.0, "flags": []}, {"state": "buildup", "t_start": 4.0, "t_end": 8.0, "flags": ["cut_build"]},
                               {"state": "groove", "t_start": 8.0, "t_end": 16.0, "flags": ["return"]}]}
    tg = build_targets(cut, n, frames)
    assert tg["reg"][REGS.index("tension")][f(7.9)] > 80 and tg["imp"][EVENTS.index("release")].sum() == 0  # a 2-bar build: 0.55 * 0.55
    # Dropped beat in bar 5 (10..12 s): the deviation sits at the hole (10.5 s), not at the bar line.
    hat = lab["layers"][1]
    drop = [{"type": "deviation", "t": 10.0, "bar": 5, "layer": "drums.kick", "kinds": ["omit"], "facets": ["rhythm"]},
            {"type": "deviation", "t": 10.0, "bar": 5, "layer": hat["id"], "kinds": ["omit"], "facets": ["rhythm"]},
            {"type": "scenario", "name": "dropped_beat", "t": 10.5, "t_end": 11.0, "bar": 5, "t_resume": 11.0}]
    ch = bar_changes({**lab, "events": lab["events"] + drop})
    assert ch["deviation"][5][0] == 10.5


def test_fakeout_hole_is_no_release() -> None:
    """Ramps ending where the fake-out silence begins are no release; the release comes when the drop lands."""
    lab = mini_labels()
    n = int(N_BARS * BAR * FPS) + 1
    frames = {"state": np.zeros(n, np.uint8), "section_energy": np.zeros(n)}
    lab["sections"] = [{"state": "groove", "t_start": 0.0, "t_end": 2.0, "flags": []}, {"state": "groove", "t_start": 2.0, "t_end": 10.0, "flags": []},
                       {"state": "drop", "t_start": 10.0, "t_end": 16.0, "flags": []}]
    lab["events"] = [e for e in lab["events"] if e["type"] not in ("gradual_start", "buildup_start", "drop")] + [
        {"type": "gradual_start", "t": 2.0, "t_end": 8.0, "param": "riser", "from": 0.0, "to": 1.0, "layer": "fx.riser"},
        {"type": "tension_device", "id": 0, "device": "stop", "shape": "hold", "t": 8.0, "t_end": 10.0, "strength": 0.56, "release": "drop", "bar": 4},
        {"type": "drop", "t": 10.0, "bar": 5}]
    tg = build_targets(lab, n, frames)
    rel = np.nonzero(tg["imp"][EVENTS.index("release")])[0]
    assert rel.tolist() == [frame_of(10.0, n)]
