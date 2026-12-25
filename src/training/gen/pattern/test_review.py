"""Tests of the review mode: votes, session selection, append-only storage, statistics."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
from collections import Counter

import numpy as np
import pytest

from gen.pattern import review_split as SP
from gen.pattern import review_store as RS
from gen.pattern.common import CHANNELS, FPS
from gen.pattern.review_rules import QUESTIONS, agrees, ch, vote


def fake_prob() -> np.ndarray:
    """60 s of predictions: a switch at 20 s (p 0.9, salience 0.8) and at 40 s (p 0.6, salience 0.2), tension 30-36 s."""
    p = np.zeros((len(CHANNELS), int(60 * FPS)), np.float32)
    for t, pr, sal in ((20.0, 0.9, 0.8), (40.0, 0.6, 0.2)):
        f = int(t * FPS)
        p[ch("switch"), f] = pr
        p[ch("sal.switch"), f - 2 : f + 3] = sal
    p[ch("tension"), int(30 * FPS) : int(36 * FPS)] = 0.6
    return p


def test_votes() -> None:
    """A version's answer follows its threshold; pairs compare the salience; tension compares with the track median."""
    p = fake_prob()
    assert vote("switch", p, {"switch": 0.8}, {"t": 20.3})["answer"] == "yes"
    assert vote("switch", p, {"switch": 0.8}, {"t": 40.0})["answer"] == "no" and vote("switch", p, {"switch": 0.5}, {"t": 40.0})["answer"] == "yes"
    assert vote("switch", p, {"switch": 0.5}, {"t": 30.0})["answer"] == "no"
    assert vote("salience", p, {}, {"a": 20.0, "b": 40.0, "type": "switch"})["answer"] == "a"
    assert vote("tension", p, {}, {"t0": 30.0, "t1": 36.0})["answer"] == "yes" and vote("tension", p, {}, {"t0": 10.0, "t1": 16.0})["answer"] == "no"
    assert agrees("switch", "unsure", "yes") is None and agrees("switch", "yes", "yes") and not agrees("salience", "a", "b")


def table(n_tracks: int = 30) -> dict:
    """A candidate table with every question type on many tracks, some random."""
    cands = []
    rng = np.random.default_rng(0)
    for i in range(n_tracks):
        for q in QUESTIONS:
            for k in range(4):
                t = 20.0 + 30 * k
                mark = {"t0": t, "t1": t + 6} if q in ("tension", "deviation") else {"a": t, "b": t + 15, "type": "switch"} if q == "salience" else {"t": t}
                cands.append({"id": f"c{len(cands)}", "track": f"t{i}", "genre": ("house", "pop", "band")[i % 3], "group": "fma", "question": q,
                              "mark": mark, "random": k == 3, "frame_p": 0.05, "votes": {"m1": {"answer": "yes", "score": 0.6},
                              "m2": {"answer": "no" if k % 2 else "yes", "score": 0.4}}, "disagreement": float(k % 2), "uncertainty": float(rng.random()),
                              "agree_with_best": 1.0})
    return {"runs": ["m1", "m2"], "best": "m1", "thresholds": {"m1": {"switch": 0.5}, "m2": {"switch": 0.6}}, "candidates": cands}


@pytest.fixture
def patched(tmp_path, monkeypatch):
    """Sessions without the real track list / mel cache."""
    monkeypatch.setattr(RS, "envelope", lambda track, clip, n=160: [])
    (tmp_path / "tracks.json").write_text(json.dumps(
        [{"id": f"t{i}", "audio": f"a/{i}.mp3", "group": "fma", "genre": ("house", "pop", "band")[i % 3]} for i in range(30)]))
    monkeypatch.setattr(RS, "REAL", tmp_path)
    monkeypatch.setattr(SP, "REAL", tmp_path)
    monkeypatch.setattr(SP, "SPLIT", tmp_path / "split.json")
    return tmp_path / "fb"


def test_session_mix_and_spread(patched) -> None:
    """25 items: 5 random, all question types, at most 2 per track, reasons and probabilities recorded."""
    s = RS.build_session(table(), 25, patched, seed=1)
    items = s["items"]
    assert len(items) == 25 and len({i["item"] for i in items}) == 25
    assert Counter(i["reason"] for i in items)["random"] == 5
    # The random share comes from the held-out test songs, everything else from train songs.
    assert all((i["reason"] == "random") == SP.is_test(i["track"]) == (i["split"] == "test") for i in items)
    assert set(QUESTIONS) == {i["question"] for i in items}
    assert max(Counter(i["track"] for i in items).values()) <= RS.MAX_PER_TRACK
    assert all(i["p"] and 0 < i["p"] <= 1 for i in items) and all(i["reason"] in ("random", "disagreement", "uncertain") for i in items)
    assert all(len(i["clip"]) == 2 for i in items) and items[0]["audio"].startswith("/a/")


def test_answers_are_append_only_and_not_asked_again(patched) -> None:
    """Each answer is its own file; answered spots do not come back; repeats appear only after 20 answers."""
    tab = table()
    s1 = RS.build_session(tab, 25, patched, seed=2)
    for it in s1["items"]:
        RS.save_answer({**it, "session": s1["session"], "answer": "yes" if it["question"] != "salience" else "a", "response_ms": 1500,
                        "replays": 0, "best": "m1", "thresholds": {}}, patched)
    files = sorted((patched / "review").glob("*/*.json"))
    assert len(files) == 25 and len(RS.load_answers(patched)) == 25
    before = {f: f.read_text() for f in files}
    s2 = RS.build_session(tab, 25, patched, seed=3)
    fresh = [i for i in s2["items"] if i["reason"] != "repeat"]
    assert not {i["item"] for i in fresh} & {i["item"] for i in s1["items"]}
    assert Counter(i["reason"] for i in s2["items"])["repeat"] == 2 and s2["session"].endswith("#2")
    assert {f: f.read_text() for f in files} == before  # nothing was rewritten
    with pytest.raises(ValueError):
        RS.save_answer({"track": "../x", "question": "switch", "mark": {"t": 1}, "answer": "yes"}, patched)
    with pytest.raises(ValueError):
        RS.save_answer({"track": "t1", "question": "switch", "mark": {"t": 1}, "answer": "maybe"}, patched)


def test_viewer_feedback_counts_as_answered(patched) -> None:
    """A spot judged in the viewer is not asked again in review mode."""
    patched.mkdir(parents=True)
    (patched / "t0.json").write_text(json.dumps({"track": "t0", "items": [{"kind": "event", "type": "switch", "t": 21.0, "verdict": "ok"}]}))
    s = RS.build_session(table(1), 25, patched, seed=1)
    assert not any(i["question"] == "switch" and abs(i["mark"]["t"] - 20.0) < 3 for i in s["items"])


def test_stats(patched) -> None:
    """Agreement per version, the random share separately, consistency on repeats."""
    base = {"track": "t1", "genre": "pop", "mark": {"t": 5.0}, "votes": {"m1": {"answer": "yes", "score": 1}, "m2": {"answer": "no", "score": 0}}}
    ans = [{**base, "item": "c1", "question": "switch", "answer": "yes", "reason": "random"},
           {**base, "item": "c2", "question": "switch", "answer": "no", "reason": "disagreement"},
           {**base, "item": "c3", "question": "enter", "answer": "unsure", "reason": "uncertain"},
           {**base, "item": "c1", "question": "switch", "answer": "yes", "reason": "repeat"}]
    st = RS.stats(ans)
    assert st["runs"]["m1"]["all"] == {"n": 3, "agree": 0.667} and st["runs"]["m1"]["random"] == {"n": 1, "agree": 1.0}
    assert st["runs"]["m2"]["random"]["agree"] == 0.0 and st["per_type"]["switch"]["n"] == 3
    assert st["consistency"] == {"n": 1, "same_answer": 1.0} and st["unsure_by_genre"]["pop"]["unsure"] == 0.25
