"""Tests of the foundation session (plan, blocks, split, resumability, re-ranking) and the tap-along scoring."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
from collections import Counter

import numpy as np
import pytest

from gen.pattern import review_foundation as RF
from gen.pattern import review_split as SP
from gen.pattern import review_store as RS
from gen.pattern import review_tap as TAP
from gen.pattern.common import FPS
from gen.pattern.review_rules import QUESTIONS

GENRES = ("house", "techno", "dnb", "hiphop", "pop", "band")


def table(n_tracks: int = 120) -> dict:
    """Candidate table: every question type on many tracks, with a random frame."""
    cands = []
    rng = np.random.default_rng(0)
    for i in range(n_tracks):
        for q in QUESTIONS:
            for k in range(8):
                t = 20.0 + 12 * k
                mark = {"t0": t, "t1": t + 6} if q in ("tension", "deviation") else {"a": t, "b": t + 15, "type": "switch"} if q == "salience" else {"t": t}
                score = float(rng.random())
                cands.append({"id": f"c{len(cands)}", "track": f"t{i}", "genre": GENRES[i % 6], "group": "fma", "question": q, "mark": mark,
                              "random": k >= 5 and q != "salience", "frame_p": 0.05, **({"frame": "cue" if k >= 6 else "bar"} if q == "light" and k >= 5 else {}), "disagreement": float(k % 2), "uncertainty": float(rng.random()),
                              "votes": {"m1": {"answer": "yes" if score > 0.5 else "no", "score": score}, "m2": {"answer": "no", "score": 0.1}}})
    return {"runs": ["m1", "m2"], "best": "m1", "thresholds": {"m1": {q: 0.5 for q in QUESTIONS}, "m2": {}}, "candidates": cands}


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Plan, candidates and track list in a temp folder; no mel cache."""
    tracks = [{"id": f"t{i}", "audio": f"a/{i}.mp3", "group": "fma", "genre": GENRES[i % 6], "frames": int(200 * FPS)} for i in range(120)]
    tracks += [{"id": f"0{i}-song{i}", "audio": f"0{i}.wav", "group": "rec", "genre": "", "frames": int(75 * FPS)} for i in range(1, 9)]
    (tmp_path / "tracks.json").write_text(json.dumps(tracks))
    (tmp_path / "candidates.json").write_text(json.dumps(table()))
    monkeypatch.setattr(RS, "REAL", tmp_path)
    monkeypatch.setattr(RF, "REAL", tmp_path)
    monkeypatch.setattr(SP, "REAL", tmp_path)
    monkeypatch.setattr(SP, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(RS, "REVIEW", tmp_path)
    monkeypatch.setattr(RF, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(RS, "envelope", lambda track, clip, n=160: [])
    return tmp_path / "fb"


def answer_all(st: dict, fb, answer: str = "yes") -> None:
    """Stores an answer for every item of a question block state."""
    for it in st["items"]:
        RS.save_answer({**it, "session": RF.SESSION, "answer": "a" if it["question"] == "salience" else answer, "best": "m1"}, fb)


def tap_all(st: dict, fb) -> None:
    """Stores a take for every track of a tap block state."""
    for t in st["tracks"]:
        TAP.save_take({**t, "session": RF.SESSION, "block": st["block"], "events": [], "complete": True, "lag_ms": 150}, fb)


def test_plan_composition(env) -> None:
    """Test part = the stated random allocation; tap tracks cover his recordings and the weak genres; budget near two hours."""
    plan = RF.create_plan(table(), seed=1)
    test = list(plan["test_items"].values())
    assert Counter(c["question"] for c in test) == Counter(RF.TEST) and all(c["random"] and c["split"] == "test" for c in test)
    light = [c for c in test if c["question"] == "light"]
    assert Counter(c["reason"] for c in light) == {"reference_cue": 20, "random": 10}
    assert Counter((c["reason"], c["genre"] in RF.WEAK_GENRES) for c in light) == {("reference_cue", True): 10, ("reference_cue", False): 10, ("random", True): 5, ("random", False): 5}
    assert len(Counter(c["genre"] for c in test)) == 6 and all(SP.is_test(c["track"]) for c in test)
    assert max(Counter(c["track"] for c in test).values()) <= 4 and len({c["id"] for c in test}) == 100  # at most 4 test items per song
    assert [b["kind"] for b in plan["blocks"]] == ["tap", "questions"] * 4
    tap = [t for b in plan["blocks"] if b["kind"] == "tap" for t in b["tracks"]]
    assert sum(t["genre"] == "recording" for t in tap if t["reason"] != "repeat") == 8
    assert Counter(t["split"] for t in tap if t["reason"] != "repeat")["test"] == 6 and sum(t["reason"] == "repeat" for t in tap) == 2
    assert all(t["clip"][1] <= TAP.TAP_MAX_S for t in tap)
    assert 90 <= plan["budget"]["total_minutes"] <= 135 and plan["budget"]["excerpts"] == 232 + 12


def test_full_session_is_resumable_and_split_is_kept(env) -> None:
    """Walk through all eight blocks: nothing is asked twice except marked repeats, test items stay test,
    a reload in the middle of a block continues with the rest."""
    RF.save_plan(RF.create_plan(table(), seed=1))
    seen: list[tuple[str, str]] = []
    for step in range(8):
        st = RF.state(env)
        assert st["block"] == step and st["kind"] == ("tap" if step % 2 == 0 else "questions")
        if st["kind"] == "tap":
            assert st["calibrate"] == (step == 0)
            tap_all(st, env)
            continue
        if step == 1:  # answer half, "reload", get the other half
            half = {**st, "items": st["items"][: len(st["items"]) // 2]}
            answer_all(half, env)
            rest = RF.state(env)
            assert rest["block"] == 1 and len(rest["items"]) == len(st["items"]) - len(half["items"])
            assert not {i["item"] for i in rest["items"]} & {i["item"] for i in half["items"]}
            seen += [(i["item"], i["reason"]) for i in half["items"]]
            st = rest
        answer_all(st, env)
        seen += [(i["item"], i["reason"]) for i in st["items"]]
        runs = [i["question"] for i in st["items"]]
        assert runs == sorted(runs, key=RF.ORDER.index)  # runs of one type, hardest first
    assert RF.state(env)["done"]
    # Split by SONG: no song has both a test and a train record, across questions and taps.
    sides: dict[str, set] = {}
    for rec in RS.load_answers(env) + TAP.load_takes(env):
        sides.setdefault(SP.song_of(rec["track"]), set()).add(rec["split"])
    assert all(len(v) == 1 for v in sides.values()) and {"test", "train"} == set().union(*sides.values())
    assert all((rec["split"] == "test") == SP.is_test(rec["track"]) for rec in RS.load_answers(env) + TAP.load_takes(env))
    fresh = [i for i, r in seen if r != "repeat"]
    assert len(fresh) == len(set(fresh)) == 232 and sum(r == "repeat" for _, r in seen) == 12
    answers = RS.load_answers(env)
    plan = json.loads(RF.PLAN.read_text())
    by_split = Counter(a["split"] for a in answers if a["reason"] != "repeat")
    assert by_split == {"test": 100, "train": 132}
    assert {a["item"] for a in answers if a["split"] == "test"} == set(plan["test_items"])
    assert Counter(a["reason"] for a in answers if a["split"] == "train" and a["reason"] != "repeat")["random"] >= 20
    assert Counter(a["reason"] for a in answers if a["split"] == "test" and a["reason"] != "repeat") == {"random": 80, "reference_cue": 20}


def test_split_is_by_song_and_training_on_test_songs_is_refused(env) -> None:
    """Two recordings of one song are one song; a quarter of every genre is test; training code must refuse test songs."""
    assert SP.song_of("05-passenger-let-her-go") == SP.song_of("06-passenger-let-her-go-live") != SP.song_of("01-techno")
    split = SP.load_split()
    assert split == SP.load_split()  # made once, stable
    tracks = json.loads((SP.REAL / "tracks.json").read_text())
    per_genre = Counter(t["genre"] or "recording" for t in tracks if t["id"] in split["test_tracks"])
    assert per_genre["recording"] == 2 and all(per_genre[g] == 5 for g in GENRES)  # 20 songs per genre -> 5 test
    test_track, train_track = split["test_tracks"][0], next(t["id"] for t in tracks if t["id"] not in split["test_tracks"])
    SP.assert_trainable([train_track])
    with pytest.raises(ValueError):
        SP.assert_trainable([train_track, test_track])
    assert SP.train_only([{"track": test_track}, {"track": train_track}]) == [{"track": train_track}]


def test_recalibration_uses_train_answers_only(env) -> None:
    """The decision point moves towards what he says — from answers on train songs, never from test songs or test items."""
    split = SP.load_split()
    train_track = next(f"t{i}" for i in range(120) if f"t{i}" not in split["test_tracks"])

    def rows(split_name: str, n: int = 40) -> list[dict]:
        track = split["test_tracks"][0] if split_name == "test" else train_track
        return [{"question": "switch", "track": track, "split": split_name, "answer": "yes" if s > 0.8 else "no",
                 "votes": {"m1": {"answer": "yes", "score": s}}} for s in np.linspace(0.3, 1.0, n)]
    # Even a record that claims "train" is ignored when its song is a test song.
    assert RF.recalibrate([{**r, "split": "train"} for r in rows("test")], "m1", {"switch": 0.5})["switch"] == 0.5
    thr = {"switch": 0.5}
    assert RF.recalibrate(rows("test"), "m1", thr)["switch"] == 0.5
    moved = RF.recalibrate(rows("train"), "m1", thr)["switch"]
    assert 0.7 < moved < 0.82
    tab = table(2)
    RF.rerank(tab, {q: (moved if q == "switch" else RF.default_point(q, thr)) for q in QUESTIONS})
    c = next(c for c in tab["candidates"] if c["question"] == "switch")
    assert c["uncertainty"] == round(max(0.0, 1 - abs(c["votes"]["m1"]["score"] - moved) / 0.25), 3)


def test_tap_curve_lag_and_scoring(env) -> None:
    """Holds become a curve (corrected by the reaction lag); a model that follows it scores high, a flat one at chance."""
    n = int(60 * FPS)
    take = {"track": "t1", "clip": [0.0, 60.0], "lag_ms": 200, "events": [
        {"key": "build", "type": "down", "audio_t": 10.2}, {"key": "strong", "type": "down", "audio_t": 20.2},
        {"key": "strong", "type": "up", "audio_t": 30.2}, {"key": "build", "type": "up", "audio_t": 30.2},
        {"key": "release", "type": "down", "audio_t": 30.3}, {"key": "release", "type": "up", "audio_t": 30.4}]}
    level, releases, heard = TAP.tap_curve(take, n)
    assert level[int(9.5 * FPS)] == 0 and level[int(10.5 * FPS)] == 0.5 and level[int(25 * FPS)] == 1.0 and level[int(31 * FPS)] == 0
    assert abs(releases[0] - 30.1) < 1e-6 and heard.all()
    good = np.where(level > 0, 0.2 + 0.6 * level, 0.02).astype(np.float32)
    s = TAP.score_tap(good, np.array([30.0]), take)
    assert s["auc"] > 0.99 and s["r"] > 0.9 and s["rises_hit"] == 1.0 and s["releases_hit"] == 1.0
    flat = TAP.score_tap(np.full(n, 0.05, np.float32), np.array([]), take)
    assert abs(flat["auc"] - 0.5) < 0.01 and flat["rises_hit"] == 0.0 and flat["releases_hit"] == 0.0
    assert TAP.self_consistency(take, {**take, "lag_ms": 200}, n)["same_state"] == 1.0


def test_takes_are_append_only_and_redo_replaces_in_reading_only(env) -> None:
    """A redone take stays on disk; reading returns the newest valid one."""
    a = TAP.save_take({"track": "t1", "clip": [0, 10], "events": [], "complete": True}, env)
    b = TAP.save_take({"track": "t1", "clip": [0, 10], "events": [], "complete": True, "redo_of": a["id"]}, env)
    assert len(TAP.load_takes(env, valid_only=False)) == 2 and [t["id"] for t in TAP.load_takes(env)] == [b["id"]]
    with pytest.raises(ValueError):
        TAP.save_take({"track": "t1", "events": [{"key": "x", "type": "down", "audio_t": 1}]}, env)
