"""Tests for the external-reference code: loader, annotation normalising, split zip, MusiLux parsing.

Run: $PY -m pytest src/training/gen/extref -q
Tests on built data are skipped when the data has not been downloaded.
"""
import json
import os
import struct
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref import load  # noqa: E402
from gen.extref.musilux_build import SequenceState, event_kind  # noqa: E402
from gen.extref.musilux_parse import parse_sequences, parse_timecodes  # noqa: E402
from gen.extref.musilux_stats import infer_tempo  # noqa: E402
from gen.extref.split_zip import SplitZip  # noqa: E402
from gen.extref.ssme_build import normalise  # noqa: E402

NS = 'xmlns="http://schemas.malighting.de/grandma2/xml/MA"'


# ── SSME annotations ─────────────────────────────────────────────────────────
def test_normalise_pairs_spans_and_drops_placeholders():
    mat = {"drop": np.array([[87], [0]]), "build_start": np.array([[70], [0]]), "build_end": np.array([[85], [0]]),
           "break_start": np.array([[0]]), "break_end": np.array([[0]]), "drop_tc": np.array([[100, 240]]),
           "build_tc": np.zeros((0, 0)), "break_tc": np.array([[178]])}
    ann = normalise(mat, "x")
    expert = [e for e in ann["events"] if e["annotator"] == "expert"]
    assert [(e["type"], e["time"], e["end"]) for e in expert] == [("build", 70.0, 85.0), ("drop", 87.0, None)]
    assert ann["placeholders_removed"] == 3
    inverted = normalise({"drop": np.zeros((0, 1)), "build_start": np.array([[335]]), "build_end": np.array([[186]]),
                          "break_start": np.zeros((0, 1)), "break_end": np.zeros((0, 1))}, "y")
    assert inverted["events"][0]["invalid"] and inverted["problems"]
    assert sum(e["type"] == "drop_comment" for e in ann["events"]) == 2
    assert all(e["agreement"] is None for e in ann["events"])


def test_normalise_keeps_unpaired_times_as_points():
    mat = {"drop": np.zeros((0, 1)), "build_start": np.array([[10], [50]]), "build_end": np.array([[20]]),
           "break_start": np.zeros((0, 1)), "break_end": np.zeros((0, 1))}
    ann = normalise(mat, "x")
    assert [e["type"] for e in ann["events"]] == ["build", "build_start"]
    assert ann["problems"]


# ── split zip ────────────────────────────────────────────────────────────────
def _make_split_zip(tmp_path, files: dict[str, bytes], part_size: int) -> str:
    """Write a deflated archive cut into parts the way zip -s does (members may cross part borders)."""
    blob, central, entries = b"", b"", []
    for name, data in files.items():
        comp = zlib.compressobj(6, zlib.DEFLATED, -15)
        raw = comp.compress(data) + comp.flush()
        crc = zlib.crc32(data) & 0xFFFFFFFF
        entries.append((name, crc, len(raw), len(data), len(blob)))
        blob += struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, 8, 0, 0, crc, len(raw), len(data),
                            len(name), 0) + name.encode() + raw
    n_data_parts = max(1, -(-len(blob) // part_size))
    base = str(tmp_path / "arc")
    for i in range(n_data_parts):
        with open(f"{base}.z{i + 1:02d}", "wb") as f:
            f.write(blob[i * part_size:(i + 1) * part_size])
    for name, crc, csize, usize, off in entries:
        central += struct.pack("<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 20, 20, 0, 8, 0, 0, crc, csize, usize,
                               len(name), 0, 0, off // part_size, 0, 0, off % part_size) + name.encode()
    eocd = struct.pack("<4sHHHHIIH", b"PK\x05\x06", n_data_parts, n_data_parts, len(entries), len(entries),
                       len(central), 0, 0)
    with open(base + ".zip", "wb") as f:
        f.write(central + eocd)
    return base + ".zip"


def test_split_zip_reads_members_across_parts(tmp_path):
    noise = np.random.default_rng(0).integers(0, 256, 3000, dtype=np.uint8).tobytes()  # does not compress
    files = {"d/a.mat": b"hello" * 50, "d/a.mp3": noise, "d/b.mat": b"x" * 1000}
    last = _make_split_zip(tmp_path, files, part_size=700)
    z = SplitZip(last)
    assert z.n_parts >= 3
    for m in z.members:
        assert z.available(m)
        assert z.read(m) == files[m.name]


def test_split_zip_reports_missing_part_and_bad_crc(tmp_path):
    noise = np.random.default_rng(1).integers(0, 256, 4000, dtype=np.uint8).tobytes()
    files = {"a": noise, "b": b"y" * 3000}
    last = _make_split_zip(tmp_path, files, part_size=900)
    z = SplitZip(last)
    assert z.n_parts >= 4
    with open(z.parts[0], "r+b") as f:  # damage the first member's data
        f.seek(40)
        f.write(b"\x00\x00\x00\x00")
    with pytest.raises(Exception):
        z.read(z.members[0])
    os.remove(z.parts[1])
    z2 = SplitZip(last)
    assert not all(z2.available(m) for m in z2.members)


# ── MusiLux parsing ──────────────────────────────────────────────────────────
TIMECODE_XML = f"""<?xml version="1.0"?><MA {NS}><Timecodes index="1"><Timecode index="3" name="Song 2H" lenght="900"
 frame_format="25 FPS" offset="216000"><Track index="0"><Object name="Song 1.2"><No>30</No><No>1</No><No>1</No><No>2</No>
 </Object><SubTrack index="0"><Event index="0" command="Goto" pressed="true" step="1"><Cue name="Intro 1"><No>1</No>
 <No>5</No><No>1</No></Cue></Event><Event index="1" time="60" command="Go" pressed="true" step="2"><Cue name="Verse 2">
 <No>1</No><No>5</No><No>2</No></Cue></Event></SubTrack><SubTrack index="1" fader_command="Master"><Event index="0"
 time="30" fader_level="1"/></SubTrack></Track><Track index="1"><Object name="Punch 1.3"/><SubTrack index="0">
 <Event index="0" time="90" command="Temp" pressed="true"/><Event index="1" time="96" command="Temp"/></SubTrack></Track>
 </Timecode><Timecode index="4"/></Timecodes></MA>"""

SEQUENCE_XML = f"""<?xml version="1.0"?><MA {NS}><Sequ index="4" name="Song"><Cue index="1"><Number number="1"
 sub_number="0"/><CuePart index="0" name="Intro"/><CueDatas><CueData><Channel fixture_id="1" attribute_name="DIM"/>
 <Value>100</Value></CueData><CueData><Channel fixture_id="2" attribute_name="DIM"/><Value>0</Value></CueData></CueDatas>
 </Cue><Cue index="2"><Number number="2" sub_number="0"/><CuePart index="0" name="Verse" basic_fade="2"/><CueDatas>
 <CueData><Channel fixture_id="2" attribute_name="DIM"/><Value>50</Value></CueData><CueData>
 <Channel fixture_id="1" attribute_name="DIM"/><Value>100</Value></CueData></CueDatas></Cue></Sequ></MA>"""


def test_parse_timecodes_reads_ticks_commands_and_cues(tmp_path):
    path = tmp_path / "tc.xml"
    path.write_text(TIMECODE_XML, encoding="utf-8")
    tcs = parse_timecodes(str(path))
    assert [t["index"] for t in tcs] == [3, 4]
    tc = tcs[0]
    assert (tc["name"], tc["length_ticks"], tc["frame_format"], tc["offset_ticks"]) == ("Song 2H", 900, "25 FPS", 216000)
    events = tc["tracks"][0]["events"]
    assert [e["tick"] for e in events] == [0, 60, 30]  # a missing time is tick 0
    assert events[1]["cue_no"] == [1, 5, 2] and events[1]["cue_name"] == "Verse 2"
    kinds = [event_kind(e) for tr in tc["tracks"] for e in tr["events"]]
    assert kinds == ["cue", "cue", "fader", "bump_on", "bump_off"]


def test_sequence_state_counts_only_real_changes(tmp_path):
    path = tmp_path / "seq.xml"
    path.write_text(SEQUENCE_XML, encoding="utf-8")
    seqs = parse_sequences(str(path))
    assert list(seqs) == [4] and seqs[4]["cues"][2]["fade"] == 2.0
    state = SequenceState(seqs[4]["cues"])
    first = state.goto(1)
    assert first["n_values_changed"] == 2 and first["dim_delta"] == pytest.approx(1.0)
    second = state.goto(2)
    # Fixture 1 is stored again with the same value: only fixture 2 changes.
    assert second["fixtures_changed"] == {"2"} and second["dim_delta"] == pytest.approx(0.5)
    back = state.goto(1)
    assert back["fixtures_changed"] == {"2"}
    assert state.goto(99) is None


def test_infer_tempo_finds_a_beat_grid_and_rejects_random_times():
    rng = np.random.default_rng(1)
    period = 60.0 / 128.0
    beats = np.sort(rng.choice(np.arange(8, 600), 60, replace=False)) * period + 1.3
    ticks = np.round(beats * 30) / 30  # console resolution
    tempo = infer_tempo(ticks, rng)
    assert abs(tempo["bpm"] - 128.0) < 0.1 and tempo["score"] > 1.5 * tempo["null95"]
    assert tempo["share_on_beat"] > 0.9
    random_tempo = infer_tempo(np.sort(rng.uniform(0, 280, 60)), rng)
    assert random_tempo["score"] < 1.25 * max(random_tempo["null95"], 0.3)


# ── loader on a tiny made-up data folder ─────────────────────────────────────
@pytest.fixture
def tiny_root(tmp_path):
    ssme = tmp_path / "ssme"
    (ssme / "annotations").mkdir(parents=True)
    (ssme / "audio").mkdir()
    (ssme / "audio" / "7.mp3").write_bytes(b"x")
    ann = {"events": [
        {"type": "build", "time": 10.0, "end": 20.0, "annotator": "expert", "agreement": None},
        {"type": "drop", "time": 21.0, "end": None, "annotator": "expert", "agreement": None},
        {"type": "drop_comment", "time": 25.0, "end": None, "annotator": "listener comment", "agreement": None}]}
    (ssme / "annotations" / "7.json").write_text(json.dumps(ann))
    (ssme / "manifest.json").write_text(json.dumps({"tracks": [
        {"id": "7", "audio": "audio/7.mp3", "annotation": "annotations/7.json", "duration_s": 60.0,
         "licence": "CC", "source_url": "u", "genre": "EDM"},
        {"id": "8", "audio": "audio/8.mp3", "annotation": "annotations/7.json", "duration_s": 60.0}]}))
    mus = tmp_path / "musilux"
    (mus / "shows").mkdir(parents=True)
    program = {"id": "s#1", "duplicate_of": None, "last_event_s": 9.0, "events": [
        {"t": 1.0, "kind": "cue", "command": "Goto", "track": 0, "cue_name": "A 1", "strength": 0.5, "dim_jump": 0.2},
        {"t": 2.0, "kind": "bump_on", "command": "Temp", "track": 1, "dur_s": 0.5},
        {"t": 2.5, "kind": "bump_off", "command": "Temp", "track": 1},
        {"t": 4.0, "kind": "fader", "command": None, "track": 0},
        {"t": 9.0, "kind": "cue", "command": "Go", "track": 0, "cue_name": "B 2", "strength": None}]}
    other = dict(program, id="s#2")
    copy = dict(program, id="s#3", duplicate_of="s#1")
    (mus / "shows" / "s.json").write_text(json.dumps({"programs": [program, other, copy]}))
    (mus / "manifest.json").write_text(json.dumps({"shows": [
        {"show": "s", "title": "Song", "artist": "A", "primary_program": "s#1", "duration_csv_s": 12.0}]}))
    return tmp_path


def test_load_ssme_common_structure(tiny_root):
    tracks = load.load_ssme(str(tiny_root / "ssme"))
    assert [t.id for t in tracks] == ["7", "8"]
    t = tracks[0]
    assert t.source == "ssme" and t.audio_path.endswith("7.mp3") and t.time_zero == "audio start"
    assert tracks[1].audio_path is None  # file missing on disk
    assert [e.type for e in t.events] == ["build", "drop"]
    assert t.events[0].is_span and t.events[0].end == 20.0 and not t.events[1].is_span
    with_comments = load.load_ssme(str(tiny_root / "ssme"), include_comments=True)[0]
    assert load.count_events([with_comments]) == {"build": 1, "drop": 1, "drop_comment": 1}


def test_load_musilux_common_structure(tiny_root):
    root = str(tiny_root / "musilux")
    tracks = load.load_musilux(root)
    assert [t.id for t in tracks] == ["s#1"]
    t = tracks[0]
    assert t.audio_path is None and t.duration_s == 12.0 and t.time_zero == "timecode start"
    assert [(e.type, e.time) for e in t.events] == [("cue", 1.0), ("bump", 2.0), ("cue", 9.0)]
    assert t.events[0].strength == 0.5 and t.events[0].extra["hold_s"] == 8.0
    assert t.events[1].end == 2.5 and t.events[2].extra["hold_s"] is None
    assert [x.id for x in load.load_musilux(root, primary_only=False)] == ["s#1", "s#2"]
    os.makedirs(os.path.join(root, "audio"))
    open(os.path.join(root, "audio", "s.wav"), "wb").close()
    assert load.load_musilux(root)[0].audio_path.endswith("s.wav")


def test_loaders_return_empty_without_data(tmp_path):
    assert load.load_ssme(str(tmp_path)) == [] and load.load_musilux(str(tmp_path)) == []


# ── the real data, when present ──────────────────────────────────────────────
def test_real_ssme_matches_the_readme_numbers():
    tracks = load.load_ssme()
    if len(tracks) < 402:
        pytest.skip("SSME not downloaded / built")
    counts = load.count_events(load.load_ssme(include_invalid=True))
    assert (len(tracks), counts["drop"], counts["build"], counts["break"]) == (402, 435, 596, 372)
    assert all(t.audio_path and os.path.exists(t.audio_path) for t in tracks)
    # Spans the dataset stores with the end before the start are left out by default.
    assert all(e.end >= e.time for t in tracks for e in t.events if e.is_span)


def test_real_musilux_has_one_program_per_show():
    tracks = load.load_musilux()
    if not tracks:
        pytest.skip("MusiLux not downloaded / built")
    assert len({t.meta["show"] for t in tracks}) == len(tracks) >= 44
    assert all(t.audio_path is None or os.path.exists(t.audio_path) for t in tracks)
    for t in tracks:
        times = [e.time for e in t.events]
        assert times == sorted(times) and all(e.strength is None or 0 <= e.strength <= 1 for e in t.events)
