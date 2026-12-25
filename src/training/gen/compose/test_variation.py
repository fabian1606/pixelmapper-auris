"""Tests of the pattern give-away fixes: chord placement (pushes, held chords), variation inside
the groove (clips, one-offs), staggered arrangement, band line-up changes, sung vocal phrasing.

Run: $PY -m pytest src/training/gen/compose/test_variation.py -q
Size: PMGEN_VARIATION_SEEDS (default 12 seeds per genre).
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np
import pytest

from gen.compose import GENRES, compose
from gen.compose import symcheck, variation, vocal
from gen.compose.drums_lib import LIB
from gen.compose.harmony import ChordSpan, ChordTrack, comp_onsets
from gen.compose.keys import PAD_HOLD_BARS
from gen.labels import build_labels

N = int(os.environ.get("PMGEN_VARIATION_SEEDS", "12"))
SEEDS = list(range(500, 500 + N))


@pytest.fixture(scope="module")
def scores():
    """All test scores, composed once (also measures the compose time)."""
    out, times = {}, []
    for g in GENRES:
        for s in SEEDS:
            t0 = time.process_time()
            out[(g, s)] = compose(g, s)
            times.append(time.process_time() - t0)
    out["times"] = times
    return out


def _of(scores, genre):
    return [scores[(genre, s)] for s in SEEDS]


# ── Chord placement ──────────────────────────────────────────────────────────


def test_comp_onsets_push_and_tie():
    """A pushed chord gets a hit that is held; the tied bar drops its hit on the 1."""
    spans = [ChordSpan(0.0, 3.5, 0, "maj", "I"), ChordSpan(3.5, 4.5, 7, "maj", "V", push=0.5),
             ChordSpan(8.0, 4.0, 5, "maj", "IV")]
    ct = ChordTrack(spans, 4)
    assert ct.pushes(0) == [3.5] and ct.pushes(1) == [] and ct.tied(1) and not ct.tied(0) and not ct.tied(2)
    ons, sig, hold = comp_onsets(ct, 0, [0.0, 1.0, 2.0, 3.0], tie=True)
    assert ons == [0.0, 1.0, 2.0, 3.0, 3.5] and "p3.5" in sig and hold == {3.5: 1.0}
    ons, sig, _ = comp_onsets(ct, 1, [0.0, 1.0, 2.0, 3.0], tie=True)
    assert ons == [1.0, 2.0, 3.0] and sig.startswith("t")
    # Struck again instead of tied; a part that did not play the push keeps its 1.
    assert comp_onsets(ct, 1, [0.0, 2.0], tie=False)[:2] == ([0.0, 2.0], "0")
    assert comp_onsets(ct, 1, [0.0, 2.0], tie=True, on_prev=False)[0] == [0.0, 2.0]
    # Hits after the push are dropped, a mid-bar arrival gets a hit, plain bars are untouched.
    assert comp_onsets(ct, 0, [0.0, 3.75], tie=False)[0] == [0.0, 3.5]
    assert comp_onsets(ct, 2, [0.0, 2.0], tie=True)[:2] == ([0.0, 2.0], "0")
    mid = ChordTrack([ChordSpan(0.0, 2.0, 0, "maj", "I"), ChordSpan(2.0, 2.0, 7, "maj", "V")], 4)
    assert comp_onsets(mid, 0, [0.0], tie=True)[:2] == ([0.0, 2.0], "a2")


@pytest.mark.parametrize("genre", ["pop", "band", "house", "dnb", "hiphop"])
def test_chords_off_the_bar_line(scores, genre):
    """Chords tile the track; a good share of the changes is off the bar line; pushes are played."""
    off, total, played, pushes, shares = 0, 0, 0, 0, []
    for sc in _of(scores, genre):
        db = np.asarray(sc.downbeat_times)
        ch = sc.chords
        assert abs(ch[0]["t"] - db[0]) < 1e-6
        for a, b in zip(ch, ch[1:]):
            assert abs(a["t_end"] - b["t"]) < 1e-6 and b["t"] > a["t"]
        on_line = [float(np.min(np.abs(db - c["t"]))) < 1e-6 for c in ch[1:]]
        total += len(on_line)
        off += len(on_line) - sum(on_line)
        if on_line:
            shares.append(1.0 - float(np.mean(on_line)))
        # No chord is pushed across a section start (one-chord vamps simply continue).
        beat = 60.0 / sc.tempo_bpm
        for sec in sc.sections:
            assert not any(1e-6 < sec.t_start - c["t"] < 0.9 * beat for c in ch), (genre, sc.seed, sec.name)
        # Every anticipated chord is struck at its arrival when a chord-playing layer (bass, keys,
        # strummed guitar) is arranged in that bar; under drums or a melody alone it is not heard.
        grid = {round(n.grid_t, 4) for lay in sc.layers if lay.group not in ("drums", "fx") for n in lay.notes}
        comp = [f["on"] for f in sc.meta["facets"].values()
                if f["role"] in ("bass", "sub_bass", "chords", "pad", "piano", "organ", "guitar_strum")]
        for c in ch[1:]:
            d = float(np.min(np.abs(db - c["t"])))
            bar = int(np.searchsorted(db, c["t"] + 1e-6) - 1)
            if 1e-6 < d < 0.6 * beat and np.any((db - c["t"] > 0) & (db - c["t"] < 0.6 * beat)) and any(o[bar] for o in comp):
                pushes += 1
                played += round(c["t"], 4) in grid
    assert total > 0
    assert 0.2 < off / total < 0.8, (genre, off / total)
    assert max(shares) - min(shares) > 0.3 or N < 10  # tracks differ: straight ones and pushed ones
    assert pushes > 0 and played / pushes > 0.85, (genre, played, pushes)


def test_chord_labels_follow_placement(scores):
    """Harmony labels are exact with pushed chords: the bar's chord list names the arrival position."""
    for g in ("pop", "band"):
        for sc in _of(scores, g)[:4]:
            lab = build_labels(sc)
            bt = np.array(lab["beats"]["t"])
            for b in lab["bars"]:
                for c in b["chords"]:
                    assert 0.0 <= c["pos"] < lab["track"]["beats_per_bar"]
            for t, sym in zip(bt, lab["chord_per_beat"]):
                cur = [c for c in lab["chords"] if c["t"] <= t + 1e-6 < c["t_end"]]
                assert cur and cur[-1]["symbol"] == sym


# ── Variation inside the groove ──────────────────────────────────────────────


def test_expand_cycle():
    """Clips keep their bar length and the kick's four-on-the-floor; same rng -> same clip."""
    four = "x...x...x...x..."
    for seed in range(30):
        a = variation.expand_cycle(np.random.default_rng(seed), "kick", [four])
        assert a == variation.expand_cycle(np.random.default_rng(seed), "kick", [four])
        assert len(a) in (1, 4, 8) and all(len(b) == 16 for b in a)
        assert all(b[i] == "x" for b in a for i in (0, 4, 8, 12))
        h = variation.expand_cycle(np.random.default_rng(seed), "hat_closed", ["x.x.x.x.x.x.x.x."])
        assert len(h) in (1, 2, 4, 8) and all(len(b) == 16 and set(b) <= set(".xXg") for b in h)
        c = variation.comp_clip(np.random.default_rng(seed), "x..x..x...x..x..")
        assert len(c) in (1, 2, 4) and all(len(b) == 16 and b.count("x") >= 2 for b in c)
    assert variation.expand_cycle(np.random.default_rng(0), "crash", [four]) == [four]


def test_techno_time_keeper():
    """No 3-over-16 closed hat (beat-tracker give-away); percussion sits under the kit."""
    assert all("3_16" not in name for name, _, _ in LIB["techno"]["hat_closed"])
    for s in SEEDS[:6]:
        sc = compose("techno", s)
        for lid in ("drums.perc", "drums.rim"):
            if lid in sc.meta["facets"]:
                assert sc.meta["facets"][lid]["info"]["vel_scale"] < 0.95


def test_club_bars_vary(scores):
    """Fewer exact bar copies than a looped bar: symbolic check on house / techno / dnb."""
    for g in ("house", "techno", "dnb"):
        st = [symcheck.bar_stats(sc) for sc in _of(scores, g)]
        assert np.median([x["bars.copies"] for x in st]) < 0.75, g  # 0.85-0.88 before the variation layer
        assert np.median([x["bars.sim_lag1"] for x in st]) < 0.92, g
        # Layers with a velocity movement or deviations exist in most tracks.
        n_lfo = sum(any("vel_lfo" in f.get("info", {}) for f in sc.meta["facets"].values()) for sc in _of(scores, g))
        assert n_lfo >= 0.6 * N


def test_symcheck_runs(scores):
    """The symbolic check returns finite core statistics for every genre."""
    for g in GENRES:
        st = symcheck.track_stats(scores[(g, SEEDS[0])])
        for k in ("bars.sim_lag1", "bars.copies", "layers.run_median", "chord.changes_per_bar"):
            assert np.isfinite(st[k]), (g, k)


# ── Arrangement ──────────────────────────────────────────────────────────────


def test_arrangement_invariants(scores):
    """No silent section; club build-ups have a sustained layer; pads are held at most PAD_HOLD_BARS."""
    for g in GENRES:
        for sc in _of(scores, g):
            f = sc.meta["facets"]
            for sec in sc.sections:
                a, b = sec.start_bar, sec.start_bar + sec.n_bars
                assert any(any(x["on"][a:b]) for lid, x in f.items() if not x["oneshot"]), (g, sc.seed, sec.name)
            if g in ("house", "techno", "dnb"):
                beds = [lid for lid in ("keys.pad", "keys.chords", "synth.arp", "keys.piano", "bass.main", "synth.lead", "bass.sub")
                        if lid in f]
                for sec, plan in zip(sc.sections, sc.meta["sections_plan"]):
                    if plan["state"] == "buildup" and beds:
                        a, b = sec.start_bar, sec.start_bar + sec.n_bars
                        assert any(all(f[lid]["on"][a:b]) for lid in beds), (g, sc.seed)
            bar_s = sc.meta["bar_beats"] * 60.0 / sc.tempo_bpm
            for lay in sc.layers:
                if lay.role in ("pad", "organ") and g != "band":
                    assert max(n.dur for n in lay.notes) <= PAD_HOLD_BARS * bar_s * 1.02 + 0.05


def test_band_line_up_changes(scores):
    """Band tracks change their line-up inside sections (recorded in meta, visible in the labels)."""
    n_dyn = 0
    for sc in _of(scores, "band"):
        log = sc.meta["band_dynamics"]
        n_dyn += bool(log)
        f = sc.meta["facets"]
        for e in log:
            a, b = e["bars"]
            lids = [e["layer"]] if e["layer"] != "drums.kick" else [l for l in f if l.startswith("drums.") and not f[l]["oneshot"]]
            for lid in lids:
                if lid in f and f[lid]["role"] != "tambourine":
                    assert not any(f[lid]["on"][a:b]), (sc.seed, e)
    assert n_dyn >= 0.7 * N


# ── Vocals ───────────────────────────────────────────────────────────────────


def test_vocal_bar_shape():
    """Sung bars: on the grid, inside the bar, a breath at the end, longer notes in choruses."""
    rng = np.random.default_rng(1)
    med = {}
    for chorus in (False, True):
        durs = []
        for bpm in (80, 100, 120, 150):
            for _ in range(60):
                bar = vocal.vocal_bar(rng, 4.0, bpm, chorus, 0.5)
                assert len(bar) >= 1 and bar[0][0] <= 1.0 + 1e-9
                assert all(abs(p * 4 - round(p * 4)) < 1e-9 for p, _ in bar)  # 16th grid
                assert bar[-1][0] + bar[-1][1] <= 4.0 - 0.25 + 1e-9  # breath
                cad = vocal.cadence_bar(bar, 4.0, 0.5)
                assert cad[-1][1] >= 1.0 and cad[-1][0] + cad[-1][1] <= 4.0
                durs += [d * 60.0 / bpm for _, d in bar]
        med[chorus] = float(np.median(durs))
    assert 0.22 < med[False] < 0.5 and med[True] > med[False]
    six = vocal.vocal_bar(rng, 2.0, 52, False, 1 / 3)  # 6/8
    assert six and six[-1][0] + six[-1][1] < 2.0


def test_vocal_lines_are_sung(scores):
    """Sung vocal layers: median note 0.25-0.8 s, at most ~3 notes per second; doubles are quieter."""
    for g in ("pop", "band"):
        meds, rates = [], []
        for sc in _of(scores, g):
            st = symcheck.vocal_stats(sc)
            if st:
                meds.append(st["vocal.note_s_median"])
                rates.append(st["vocal.notes_per_s"])
            lay = {lay.id: lay for lay in sc.layers}
            if "vocal.double" in lay and "vocal.lead" in lay:
                assert lay["vocal.double"].gain_db <= lay["vocal.lead"].gain_db - 1.5
                assert lay["vocal.double"].gain_db <= -1.0
        assert 0.25 < np.median(meds) < 0.8, (g, np.median(meds))
        assert 0.8 < np.median(rates) < 3.2, (g, np.median(rates))


# ── Speed ────────────────────────────────────────────────────────────────────


def test_compose_time(scores):
    """Composing stays well under a second per track (CPU time; median and worst)."""
    t = scores["times"]
    assert np.median(t) < 0.6 and max(t) < 1.5, (np.median(t), max(t))
