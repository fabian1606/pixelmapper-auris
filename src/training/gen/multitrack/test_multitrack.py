"""Tests of the label rules on made-up stems and of the hand-over mask."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np
import pytest

from gen.multitrack.activity import make_grid
from gen.multitrack.label import label_song
from gen.multitrack.names import group_of, is_stem, pair_sides
from gen.multitrack.stem_features import FPS_S, SR, measure

BAR = 2.0  # 120 bpm


def tone(freq: float, spans: list[tuple[float, float]], dur: float, amp: float = 0.2) -> np.ndarray:
    """Eighth-note tone pattern that plays in the given spans (seconds)."""
    t = np.arange(int(dur * SR)) / SR
    env = np.exp(-6 * (t % 0.25))
    on = np.zeros_like(t)
    for a, b in spans:
        on[(t >= a) & (t < b)] = 1
    return (amp * np.sin(2 * np.pi * freq * t) * env * on)[:, None].astype(np.float32)


def song(stems: dict[str, tuple[str, float, list]], dur: float = 64.0) -> dict:
    """Labels of a song made of tone stems {id: (group, frequency, spans)}."""
    rows = [measure(tone(f, sp, dur), int(dur * FPS_S)) for _, f, sp in stems.values()]
    feat = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    feat["ids"], feat["groups"] = np.array(list(stems)), np.array([g for g, _, _ in stems.values()])
    return label_song(feat, make_grid(np.arange(0, dur, BAR / 4), np.arange(0, dur, BAR), dur))


BED = {"keys": ("other", 440.0, [(0, 64)])}


def test_join_and_drop_out_times():
    r = song({**BED, "bass": ("bass", 110.0, [(16, 40)])})
    assert [round(e["t"], 1) for e in r["enter"] if e["stems"] == ["bass"]] == [16.0]
    leave = [e["t"] for e in r["leave"] if e["stems"] == ["bass"]]
    assert len(leave) == 1 and 39.5 < leave[0] <= 40.1
    assert 0.3 < r["enter"][-1]["sal"] < 0.7  # one of two equally loud parts


def test_short_rests_and_vocal_phrases_are_no_events():
    r = song({**BED, "vocals": ("vocals", 660.0, [(8, 12), (16, 20), (24, 28), (32, 36), (40, 44)])})
    assert len([e for e in r["enter"] if e["stems"] == ["vocals"]]) == 1


def test_vocals_after_a_long_pause_enter_again():
    r = song({**BED, "vocals": ("vocals", 660.0, [(8, 20), (32, 48)])})
    assert [round(e["t"]) for e in r["enter"] if e["stems"] == ["vocals"]] == [8, 32]


def test_one_shots_and_effects_are_no_joins():
    r = song({**BED, "hit": ("other", 900.0, [(20, 21)]), "riser": ("fx", 1500.0, [(24, 32)])})
    assert all(set(e["stems"]) <= {"keys"} for e in r["enter"] + r["leave"])


def test_simultaneous_changes_are_one_event():
    r = song({**BED, "bass": ("bass", 110.0, [(16, 64)]), "lead": ("other", 1200.0, [(16.5, 64)])})
    assert [sorted(e["stems"]) for e in r["enter"]][1:] == [["bass", "lead"]]


def test_singing_that_moves_to_another_track_is_no_event():
    r = song({**BED, "vox-1": ("vocals", 660.0, [(16, 32)]), "vox-2": ("vocals", 700.0, [(32, 48)])})
    assert [round(e["t"]) for e in r["enter"] if "keys" not in e["stems"]] == [16]
    assert [round(e["t"]) for e in r["leave"]] == [48]


def test_end_of_the_song_is_no_drop_out():
    r = song({"keys": ("other", 440.0, [(0, 56)]), "bass": ("bass", 110.0, [(0, 56)])})
    assert r["leave"] == []
    assert any(t == "leave" and a < 56 < b for a, b, t in r["unsure"])


def test_bleed_is_not_playing():
    dur = 64.0
    keys, leak = tone(440.0, [(0, 64)], dur), tone(440.0, [(0, 64)], dur, 0.004)
    rows = [measure(x, int(dur * FPS_S)) for x in (keys, leak + tone(880.0, [(32, 64)], dur, 0.1))]
    feat = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    feat["ids"], feat["groups"] = np.array(["keys", "lead"]), np.array(["other", "other"])
    r = label_song(feat, make_grid(np.arange(0, dur, 0.5), np.arange(0, dur, BAR), dur))
    assert [round(e["t"]) for e in r["enter"] if e["stems"] == ["lead"]] == [32]


@pytest.mark.parametrize(("name", "group"), [("01 Kick In.wav", "drums"), ("Lead Vox.wav", "vocals"), ("Sub Bass.wav", "bass"), ("OVERCLOCK_Track07_48k24.wav", "other"),
                                              ("Guitar rhythm L.wav", "other"), ("White Noise Riser.wav", "fx"), ("backing_vocals.wav", "vocals"), ("Crash 16.wav", "fx")])
def test_groups(name: str, group: str):
    assert group_of(name) == group


def test_mixes_are_no_stems_and_sides_are_joined():
    assert is_stem("Noobish_Bossman_12_Track12_48k24.wav") and is_stem("Kick Click.flac") and is_stem("full vox.flac")
    assert not is_stem("BUS Drums.wav") and not is_stem("mix.mp3") and not is_stem("Master Section.wav") and not is_stem("instrumental.mp3")
    assert pair_sides(["a/Gtr.L.wav", "a/Gtr.R.wav", "a/Bass.wav"]) == {"Gtr": ["a/Gtr.L.wav", "a/Gtr.R.wav"], "Bass": ["a/Bass.wav"]}


def test_missing_downbeats_are_filled():
    down = [b for b in np.arange(0, 60, 2.0) if b not in (20.0, 22.0)]
    g = make_grid(np.arange(0, 60, 0.5), down, 60.0)
    assert np.allclose(np.diff(g.bars), 2.0)


def test_frame_mask_survives_the_sampler_encoding():
    import torch

    from gen.multitrack.multitrack_data import MASK_BIT, frame_mask
    from gen.pattern.common import EVENTS
    from gen.pattern.pattern_data import COL, N_COLS

    lab = np.zeros((2, 10, N_COLS), np.uint8)
    lab[0, :, COL["state"]] = 4  # the sampler's padding: nothing is labelled
    lab[1, 3:, COL["state"]] = 1 << (MASK_BIT + EVENTS.index("leave"))
    for m in (frame_mask(lab), frame_mask(torch.from_numpy(lab)).numpy()):
        assert m.shape == (2, len(EVENTS), 10)
        assert m[0].sum() == 0 and m[1].sum() == 7 and m[1, EVENTS.index("leave"), 3:].all()


def test_loss_ignores_unlabelled_events_and_frames():
    import torch

    from gen.multitrack.multitrack_data import MASK_BIT
    from gen.multitrack.multitrack_loss import multitrack_loss
    from gen.pattern.common import EVENTS, N_OUT, SL_EVENT
    from gen.pattern.pattern_data import COL, N_COLS

    k = EVENTS.index("enter")
    lab = torch.zeros(1, 20, N_COLS, dtype=torch.uint8)
    lab[0, 10:, COL["state"]] = 1 << (MASK_BIT + k)
    z = torch.zeros(1, N_OUT, 20, requires_grad=True)
    multitrack_loss(z, lab).backward()
    g = z.grad[0]
    assert (g[SL_EVENT.start + k, 10:] != 0).all()
    g[SL_EVENT.start + k, 10:] = 0
    assert (g == 0).all()
