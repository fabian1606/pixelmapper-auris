"""Label consistency tests (run: $PY -m pytest src/training/gen/test_labels.py -q).

Checks that the labels agree with the notes they describe: every onset is
listed, beat / downbeat / section structure is consistent, bars_to_drop and
tension follow the build-ups, facet pattern ids match the notes and the
composer's base pattern keys, MIDI export round-trips.
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # -> src/training

import numpy as np
import pytest

from gen.compose import GENRES, compose
from gen.labels import SCHEMA, build_labels, frame_labels, n_frames, score_to_midi

SEEDS = [int(x) for x in os.environ.get("PMGEN_LABEL_SEEDS", "0,1,2,3,4,5").split(",")]
HX = 22050 / 1024


def _cases():
    return [(g, s) for g in GENRES for s in SEEDS]


@pytest.fixture(scope="module")
def cache():
    return {}


def _get(cache, g, s):
    if (g, s) not in cache:
        sc = compose(g, s)
        cache[(g, s)] = (sc, build_labels(sc))
    return cache[(g, s)]


@pytest.mark.parametrize("genre,seed", _cases())
def test_structure(cache, genre, seed):
    """Schema, onsets, beats, downbeats, sections, events."""
    sc, lab = _get(cache, genre, seed)
    json.dumps(lab)  # JSON serialisable
    assert lab["schema"] == SCHEMA
    sr = sc.sr
    # Every onset is listed, with exact sample positions and micro-timing.
    for lay, lo in zip(sc.layers, lab["layers"]):
        assert lo["id"] == lay.id and lo["n_notes"] == len(lay.notes) == len(lo["onsets"]["t"])
        for n, smp, dt in zip(lay.notes, lo["onsets"]["sample"], lo["onsets"]["dt_ms"]):
            assert smp == int(round(n.t * sr))
            assert abs(dt - (n.t - n.grid_t) * 1000) < 1e-2
    bt = np.array(lab["beats"]["t"])
    assert np.all(np.diff(bt) > 0)
    db = set(lab["downbeats"]["t"])
    assert db <= set(bt.tolist())
    assert all(bib == 1 for t, bib in zip(bt, lab["beats"]["beat_in_bar"]) if t in db)
    assert len(db) == lab["track"]["n_bars"]
    # Sections tile the track's bars and times.
    secs = lab["sections"]
    assert secs[0]["start_bar"] == 0 and abs(secs[0]["t_start"] - bt[0]) < 1e-6
    for a, b in zip(secs, secs[1:]):
        assert a["start_bar"] + a["n_bars"] == b["start_bar"]
        assert abs(a["t_end"] - b["t_start"]) < 1e-6
    assert secs[-1]["start_bar"] + secs[-1]["n_bars"] == lab["track"]["n_bars"]
    assert secs[-1]["t_end"] <= lab["track"]["duration_s"]
    # Events sorted, inside the track, section events at every section start.
    ts = [e["t"] for e in lab["events"]]
    assert ts == sorted(ts) and all(0 <= t <= lab["track"]["duration_s"] for t in ts)
    sec_ev = [e for e in lab["events"] if e["type"] == "section"]
    assert [e["bar"] for e in sec_ev] == [s["start_bar"] for s in secs]
    # Drops follow build-ups when the plan says so.
    for i, s in enumerate(secs):
        if s["state"] == "buildup" and i + 1 < len(secs) and secs[i + 1]["drop"]:
            assert any(e["type"] == "drop" and e["bar"] == secs[i + 1]["start_bar"] for e in lab["events"])
    # Chord per beat matches the chord list.
    for t, sym in zip(bt, lab["chord_per_beat"]):
        c = [c for c in lab["chords"] if c["t"] <= t + 1e-6 < c["t_end"]]
        assert (sym is None and not c) or (c and c[-1]["symbol"] == sym)


@pytest.mark.parametrize("genre,seed", _cases())
def test_facets(cache, genre, seed):
    """Facet ids agree with the notes and with the composer's base keys."""
    sc, lab = _get(cache, genre, seed)
    bpb = lab["track"]["beats_per_bar"]
    for lay, lo in zip(sc.layers, lab["layers"]):
        fb = sc.meta["facets"][lay.id]
        on = lo["active"]
        rid = lo["facets"]["rhythm"]["id"]
        pid = lo["facets"]["pitch"]["id"]
        # Independent recomputation of the onset grid per bar from the notes.
        grid_sets: dict[int, set] = {}
        for b, p in zip(lo["onsets"]["bar"], lo["onsets"]["pos_beats"]):
            assert 0 <= p < bpb + 1e-9
            grid_sets.setdefault(b, set()).add(round(p * 48))
        by_id: dict[int, set] = {}
        for b, s in grid_sets.items():
            assert rid[b] >= 0
            if rid[b] in by_id:
                assert by_id[rid[b]] == s, (lay.id, b)  # equal id <=> equal onset grid
            by_id[rid[b]] = s
        assert len({frozenset(s) for s in by_id.values()}) == len(by_id)
        # Notes only in arranged bars or in deviation bars.
        for b in grid_sets:
            assert on[b] or fb["dev"][b], (lay.id, b)
        # Same base key and no deviation -> same pattern id (rhythm and pitch).
        for facet, ids in (("rhythm", rid), ("pitch", pid)):
            seen: dict[str, int] = {}
            for b, key in enumerate(fb[facet]):
                if key is None or fb["dev"][b] or not on[b]:
                    continue
                if key in seen:
                    assert seen[key] == ids[b], (lay.id, facet, b, key)
                seen[key] = ids[b]
        # Density id = number of distinct onset positions.
        for b, s in grid_sets.items():
            if on[b]:
                assert lo["facets"]["density"]["id"][b] == len(s)
        # Repetition flags agree with ids.
        same1 = lo["facets"]["rhythm"]["same_as_1"]
        for b in range(1, len(rid)):
            if rid[b] >= 0 and rid[b - 1] >= 0:
                assert same1[b] == int(rid[b] == rid[b - 1])


@pytest.mark.parametrize("genre,seed", _cases())
def test_frames(cache, genre, seed):
    """Frame labels: lengths, impulses, state / tension / bars_to_drop logic."""
    sc, lab = _get(cache, genre, seed)
    for fps in (HX, 100.0):
        f = frame_labels(sc, fps)
        T = n_frames(sc, fps)
        for k in ("beat", "downbeat", "boundary", "state", "tension", "bars_to_drop", "beat_phase", "section_id"):
            assert f[k].shape == (T,), k
        assert f["layer_active"].shape == (len(sc.layers), T)
        assert f["beat"].dtype == np.uint8 and f["state"].max() <= 4
        assert np.all(f["downbeat"] <= f["beat"])  # downbeats subset of beats
        assert f["boundary"].sum() == len(sc.sections) - 1
        btd = f["bars_to_drop"]
        st = f["state"]
        for i, s in enumerate(lab["sections"]):
            if s["state"] != "buildup" or not (i + 1 < len(lab["sections"]) and lab["sections"][i + 1]["drop"]):
                continue
            a, b = int(np.ceil(s["t_start"] * fps - 1e-9)), int(np.ceil(s["t_end"] * fps - 1e-9))
            seg = btd[a:b]
            live = seg[seg >= 0]
            assert len(live) > 0.9 * (b - a)
            assert abs(live[0] - min(16.0, s["n_bars"])) < 0.2
            assert live[-1] < 0.2 and np.all(np.diff(live) <= 1e-4)
            assert np.all(st[a:b][seg >= 0] == 2)
            assert f["tension"][b - 1] > 0.95
            # The drop state starts right at the next section.
            d = int(round(lab["sections"][i + 1]["t_start"] * fps))
            assert st[min(d + 1, T - 1)] in (3, 4)
        assert np.all(btd[(st != 2)] == -1)
        assert np.all(f["tension"][(st != 2)] == 0)
        # Silence at the very start (lead-in) only when nothing sounds.
        assert st[0] == 4 or f["layer_active"][:, 0].any()


def test_midi_roundtrip(tmp_path):
    """MIDI export parses (mido when installed) and keeps note counts."""
    sc = compose("band", 3)
    path = tmp_path / "x.mid"
    score_to_midi(sc, str(path))
    data = path.read_bytes()
    assert data[:4] == b"MThd"
    try:
        import mido
    except ImportError:
        return
    mf = mido.MidiFile(str(path))
    assert len(mf.tracks) == len(sc.layers) + 1
    n_on = sum(1 for tr in mf.tracks[1:] for m in tr if m.type == "note_on" and m.velocity > 0)
    assert n_on == sum(len(lay.notes) for lay in sc.layers)
    # Absolute time of the first note equals the score time (tempo map exact to ~1 ms).
    t = 0.0
    first = None
    tempo = 500000  # MIDI default until the first set_tempo
    for m in mido.merge_tracks(mf.tracks):
        t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
        if m.type == "set_tempo":
            tempo = m.tempo
        if m.type == "note_on" and m.velocity > 0 and first is None:
            first = t
    t_first = min(n.t for lay in sc.layers for n in lay.notes)
    assert abs(first - t_first) < 2e-3
