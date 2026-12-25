"""Tests of the real song forms (Harmonix skeletons): extraction rules, split safety, drawing,
determinism, form modes and label exactness over many seeds.

Run: $PY -m pytest src/training/gen/compose/test_skeleton.py -q
Sizes: PMGEN_SKELETON_SEEDS (default 40 seeds per genre for the label checks).
Tests that need the extracted library (data/gen/forms/) or the Harmonix annotations
are skipped when those are missing (fresh checkout); the extraction unit tests always run.
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import collections

import numpy as np
import pytest

import gen.test_labels as label_tests
from gen.compose import compose, form_extract, skeleton
from gen.compose.composer import FORM_ENV, plan
from gen.compose.roster import KINDS
from gen.labels import build_labels

N_SEEDS = int(os.environ.get("PMGEN_SKELETON_SEEDS", "40"))
GENRES = skeleton.SKELETON_GENRES
FNS = {"intro", "verse", "prechorus", "chorus", "postchorus", "bridge", "solo", "inst", "break", "build", "outro", "other"}

needs_library = pytest.mark.skipif(not skeleton.available(), reason="skeleton library not built (form_extract.py)")
SPLITS = form_extract.HARMONIX_CACHE / "splits.json"
needs_harmonix = pytest.mark.skipif(not (SPLITS.exists() and form_extract.ANNOTATIONS.exists()),
                                    reason="Harmonix annotations / splits.json not on this machine")


# ── Extraction (synthetic annotations, always runs) ──────────────────────────


def _write_song(root, name: str, beats_per_bar: list[int], bpm: float, segments: list[tuple[float, str]]) -> None:
    """Write a fake Harmonix song: `beats_per_bar` = beat count of each bar; segment times are in bars
    (fractions allowed) and converted with the 4-beat bar length of the tempo."""
    (root / "beats_and_downbeats").mkdir(exist_ok=True)
    (root / "segments").mkdir(exist_ok=True)
    beat = 60.0 / bpm
    lines, t, starts = [], 0.5, []
    for n in beats_per_bar:
        starts.append(t)
        for k in range(n):
            lines.append(f"{t:.6f}\t{k + 1}\t0")
            t += beat
    starts.append(t)
    (root / "beats_and_downbeats" / f"{name}.txt").write_text("\n".join(lines) + "\n")

    def at(bar: float) -> float:
        i = int(bar)
        return starts[i] + (bar - i) * (starts[min(i + 1, len(starts) - 1)] - starts[i])

    seg = ["0.0 silence"] + [f"{at(b):.6f} {lab}" for b, lab in segments]
    (root / "segments" / f"{name}.txt").write_text("\n".join(seg) + "\n")


def test_label_normalisation():
    """Digits / letters are stripped, variants map to their function, unknown labels are `other`."""
    n = form_extract.normalise
    assert n("verse2") == ("verse", ()) and n("Chorus") == ("chorus", ())
    assert n("transition2a") == ("transition", ()) and n("intropt2") == ("intro", ())
    assert n("instchorus") == ("chorus", ("inst",)) and n("quietchorus") == ("chorus", ("quiet",))
    assert n("guitarsolo")[0] == "solo" and n("mainriff2")[0] == "inst" and n("breakdown2")[0] == "break"
    assert n("worstthingever") == ("other", ()) and n("end")[0] == "end" and n("silence")[0] == "silence"


def test_extract_bars_from_downbeats(tmp_path, monkeypatch):
    """Bars come from the downbeats; pickups snap; transitions and 1-bar sections merge."""
    monkeypatch.setattr(form_extract, "ANNOTATIONS", tmp_path)
    # 4 intro + 8 verse + 1 transition + 8 chorus (annotated one beat early) + 7 verse + 9 chorus + 4 outro.
    segs = [(0, "intro"), (4, "verse"), (12, "transition"), (12.75, "chorus"), (21, "verse2"), (28, "chorus"),
            (37, "outro"), (41, "end")]
    _write_song(tmp_path, "song", [4] * 41, 120.0, segs)
    counts = collections.Counter()
    sk, reason = form_extract.skeleton_of("song", {"Genre": "Pop"}, counts)
    assert reason == "" and sk["bucket"] == "pop" and sk["ts"] == [4, 4]
    assert abs(sk["bpm"] - 120.0) < 1e-6 and sk["irregular_bars"] == 0
    # The transition bar joins the verse (9 bars); the early chorus boundary snaps to bar 13.
    assert [(x["fn"], x["bars"]) for x in sk["sections"]] == \
        [("intro", 4), ("verse", 9), ("chorus", 8), ("verse", 7), ("chorus", 9), ("outro", 4)]
    assert sk["bars"] == 41 and abs(sk["duration_s"] - 41 * 2.0) < 1e-6
    assert counts["merged_transition"] == 1 and counts["boundaries_off_downbeat"] == 1


def test_extract_meters_and_drops(tmp_path, monkeypatch):
    """6/8 is counted in dotted quarters; a few odd bars are regularised; meter changes are dropped."""
    monkeypatch.setattr(form_extract, "ANNOTATIONS", tmp_path)
    segs = [(0, "intro"), (4, "verse"), (12, "chorus"), (20, "verse"), (28, "chorus"), (36, "end")]
    _write_song(tmp_path, "six", [6] * 36, 180.0, segs)
    sk, _ = form_extract.skeleton_of("six", {"Genre": "Rock"}, collections.Counter())
    assert sk["ts"] == [6, 8] and abs(sk["bpm"] - 60.0) < 1e-6 and sk["bucket"] == "band"
    assert sum(x["bars"] for x in sk["sections"]) == 36
    # One 2/4 bar in a 4/4 song: still one bar, flagged.
    _write_song(tmp_path, "odd", [4] * 10 + [2] + [4] * 25, 100.0, segs)
    sk, _ = form_extract.skeleton_of("odd", {"Genre": "Pop"}, collections.Counter())
    assert sk["irregular_bars"] == 1 and sk["bars"] == 36
    # Alternating 4 / 3 beats: no stable meter.
    _write_song(tmp_path, "mix", [4, 3] * 18, 100.0, segs)
    assert form_extract.skeleton_of("mix", {"Genre": "Pop"}, collections.Counter()) == (None, "meter_changes")
    _write_song(tmp_path, "five", [5] * 36, 100.0, segs)
    assert form_extract.skeleton_of("five", {"Genre": "Pop"}, collections.Counter()) == (None, "unsupported_meter")


# ── Split safety ─────────────────────────────────────────────────────────────


@needs_library
def test_no_heldout_track_in_library():
    """HARD RULE: no Harmonix val / test track may be a skeleton (stored held-out list)."""
    with open(os.path.join(skeleton.FORMS_DIR, "skeletons.json")) as fh:
        ids = {s["id"] for s in json.load(fh)["skeletons"]}
    with open(os.path.join(skeleton.FORMS_DIR, "heldout.json")) as fh:
        heldout = set(json.load(fh)["ids"])
    assert heldout, "heldout.json is empty: the check would be vacuous"
    assert not ids & heldout, sorted(ids & heldout)[:10]
    assert {s["id"] for s in skeleton.library()} <= ids


@needs_library
@needs_harmonix
def test_library_matches_probe_split():
    """The same against the split file the probe / training code reads: every skeleton id is in
    `train`, none in `val` or `test`, and heldout.json is exactly val + test of that file."""
    splits = json.loads(SPLITS.read_text())
    with open(os.path.join(skeleton.FORMS_DIR, "skeletons.json")) as fh:
        ids = {s["id"] for s in json.load(fh)["skeletons"]}
    assert ids <= set(splits["train"])
    assert not ids & set(splits["test"]) and not ids & set(splits["val"])
    with open(os.path.join(skeleton.FORMS_DIR, "heldout.json")) as fh:
        assert set(json.load(fh)["ids"]) == set(splits["test"]) | set(splits["val"])
    # The probe loads its splits through train/data.py from this very folder.
    from gen.probe import common
    assert common.HARMONIX_CACHE / "splits.json" == SPLITS


def test_loader_rejects_heldout_ids(tmp_path, monkeypatch):
    """The loader itself refuses a library with a held-out id (and one without a held-out list)."""
    sk = {"id": "0004_abc", "bucket": "pop", "ts": [4, 4], "bpm": 100.0, "bars": 8, "duration_s": 120.0,
          "usable": True, "sections": [{"fn": "verse", "bars": 8, "flags": []}]}
    (tmp_path / "skeletons.json").write_text(json.dumps({"skeletons": [sk]}))
    monkeypatch.setattr(skeleton, "FORMS_DIR", str(tmp_path))
    skeleton.library.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="heldout.json is missing"):
            skeleton.library()
        (tmp_path / "heldout.json").write_text(json.dumps({"ids": ["0004_abc"]}))
        with pytest.raises(RuntimeError, match="held-out"):
            skeleton.library()
        (tmp_path / "heldout.json").write_text(json.dumps({"ids": ["0005_again"]}))
        assert [s["id"] for s in skeleton.library()] == ["0004_abc"]
    finally:
        skeleton.library.cache_clear()
        skeleton.pool.cache_clear()


@needs_library
@needs_harmonix
def test_extraction_reproducible():
    """Re-running the extraction gives exactly the library on disk (rerunnable, up to date)."""
    skeletons, extra = form_extract.build()
    with open(os.path.join(skeleton.FORMS_DIR, "skeletons.json")) as fh:
        disk = json.load(fh)
    assert json.loads(json.dumps(skeletons)) == disk["skeletons"]
    assert disk["split_sha256"] == extra["sha"]


@needs_library
def test_library_content():
    """Every skeleton is well-formed; each genre has a usable pool."""
    lib = skeleton.library()
    for sk in lib:
        assert sum(x["bars"] for x in sk["sections"]) == sk["bars"]
        assert all(x["fn"] in FNS and x["bars"] >= 2 for x in sk["sections"]), sk["id"]
        assert tuple(sk["ts"]) in ((4, 4), (3, 4), (6, 8)) and 90.0 <= sk["duration_s"] <= 300.0
    assert len(skeleton.pool("pop", "pop", (4, 4))) >= 200
    assert len(skeleton.pool("band", "band", (4, 4))) >= 60
    assert len(skeleton.pool("hiphop", "boombap", (4, 4))) >= 40
    assert len(skeleton.pool("hiphop", "trap", (4, 4))) >= 25
    # Trap pool: slow songs enter at double tempo with doubled bars.
    assert any(mult == 2 for _, _, mult in skeleton.pool("hiphop", "trap", (4, 4)))


# ── Composer ─────────────────────────────────────────────────────────────────


@needs_library
@pytest.mark.parametrize("genre", GENRES)
def test_form_modes(genre, monkeypatch):
    """Default = skeleton forms, recorded in the meta; `rules` = the old forms; the environment
    variable sets the default; all modes are deterministic."""
    monkeypatch.delenv(FORM_ENV, raising=False)
    seed = next(s for s in range(100) if compose(genre, s).meta["form"]["source"] == "harmonix")
    a = compose(genre, seed)
    f = a.meta["form"]
    lib = {s["id"]: s for s in skeleton.library()}
    sk = lib[f["skeleton_id"]]
    assert [s.n_bars for s in a.sections] == [x["bars"] * f["bar_multiplier"] for x in sk["sections"]]
    assert abs(a.tempo_bpm / (sk["bpm"] * f["bar_multiplier"]) - f["tempo_jitter"]) < 1e-9
    assert abs(f["tempo_jitter"] - 1.0) <= 0.0513  # exp(0.05)
    assert a.to_dict() == compose(genre, seed).to_dict()
    strict = compose(genre, seed, form="skeleton").to_dict()  # same track, only the recorded mode differs
    assert strict["meta"]["form"].pop("mode") == "skeleton" and f["mode"] == "auto"
    assert strict == {**a.to_dict(), "meta": {**a.to_dict()["meta"], "form": {k: v for k, v in f.items() if k != "mode"}}}
    r = compose(genre, seed, form="rules")
    assert r.meta["form"] == {"mode": "rules", "source": "rules"}
    assert r.to_dict() == compose(genre, seed, form="rules").to_dict() and r.to_dict() != a.to_dict()
    monkeypatch.setenv(FORM_ENV, "rules")
    assert compose(genre, seed).to_dict() == r.to_dict()
    with pytest.raises(ValueError):
        compose(genre, seed, form="nonsense")


@pytest.mark.parametrize("genre", ("house", "techno", "dnb"))
def test_club_genres_ignore_form_mode(genre):
    """Club genres keep the rule-based forms in every mode."""
    a, b = compose(genre, 5, form="auto").to_dict(), compose(genre, 5, form="rules").to_dict()
    assert a["meta"]["form"]["source"] == b["meta"]["form"]["source"] == "rules"
    a["meta"].pop("form"), b["meta"].pop("form")
    assert a == b


def test_missing_library_falls_back(tmp_path, monkeypatch):
    """Without the library: `auto` uses the rules (recorded), `skeleton` raises."""
    monkeypatch.setattr(skeleton, "FORMS_DIR", str(tmp_path))
    monkeypatch.delenv(FORM_ENV, raising=False)
    _, _, info = plan(np.random.default_rng([1, 0]), "pop")
    assert info["source"] == "rules" and info["fallback"] == "library_missing"
    with pytest.raises(FileNotFoundError):
        plan(np.random.default_rng([1, 0]), "pop", "skeleton")


@needs_library
@pytest.mark.parametrize("genre", GENRES)
def test_draws_stay_in_windows(genre):
    """500 draws: tempo inside the style window, music span 1.5-5 min, valid kinds, build-ups
    lead to a drop, several different songs are used."""
    used = set()
    for seed in range(500):
        params, secs, info = plan(np.random.default_rng([seed, 0]), genre, "auto")
        assert all(s.kind in KINDS and s.n_bars >= 2 and 1 <= s.phrase_len <= s.n_bars for s in secs)
        assert [s.start_bar for s in secs] == list(np.cumsum([0] + [s.n_bars for s in secs[:-1]]))
        if info["source"] != "harmonix":
            assert info["fallback"] == "too_few_skeletons" and tuple(params.ts) == (3, 4)
            continue
        used.add(info["skeleton_id"])
        ts = tuple(params.ts)
        lo, hi = skeleton.TEMPO_WINDOW[ts] if ts != (4, 4) else \
            skeleton.TEMPO_WINDOW[params.drum_style if params.drum_style in skeleton.TEMPO_WINDOW else genre]
        assert lo - 1e-6 <= params.bpm <= hi + 1e-6, (seed, params.bpm)
        assert skeleton.MIN_S - 1e-6 <= params.target_s <= skeleton.MAX_S + 1e-6, (seed, params.target_s)
        for a, b in zip(secs, secs[1:]):
            if a.state == "buildup":
                assert b.drop, (seed, a.name, b.name)
        assert secs[-1].state != "buildup"
    assert len(used) >= 60, len(used)


@needs_library
@pytest.mark.parametrize("genre", GENRES)
def test_labels_exact_with_real_forms(genre):
    """Label exactness (the checks of test_labels.py) and arrangement sanity over many seeds."""
    n_real = 0
    for seed in range(1000, 1000 + N_SEEDS):
        sc = compose(genre, seed, form="auto")
        cache = {(genre, seed): (sc, build_labels(sc))}
        label_tests.test_structure(cache, genre, seed)
        label_tests.test_facets(cache, genre, seed)
        label_tests.test_frames(cache, genre, seed)
        assert 85.0 <= sc.duration_s <= 320.0, (seed, sc.duration_s)
        n_real += sc.meta["form"]["source"] == "harmonix"
        for sec, pl in zip(sc.sections, sc.meta["sections_plan"]):
            lids = {lay.id for lay in sc.layers for n in lay.notes if sec.t_start - 1e-6 <= n.grid_t < sec.t_end - 1e-6}
            assert lids, (seed, pl["name"], "silent section")
            if "inst" in pl["flags"]:
                assert not any(lid.startswith("vocal.") for lid in lids), (seed, pl["name"], "vocal in an instrumental section")
    assert n_real >= 0.8 * N_SEEDS
