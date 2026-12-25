"""Loader for the external real-world yardsticks (SSME and MusiLux) in one common structure.

    import sys; sys.path.insert(0, "src/training")
    from gen.extref.load import load_ssme, load_musilux, load_all

    for track in load_ssme():                      # 402 EDM tracks WITH audio
        track.audio_path                           # absolute path of the mp3
        track.events_of("drop")                    # points: .time (s)
        track.events_of("build")                   # spans:  .time .. .end (s)

    for show in load_musilux():                    # lighting programs, NO audio
        show.audio_path                            # None (put your own copy there, see below)
        show.events_of("cue")                      # lasting changes with .strength (0..1)

Both sources return `RefTrack` objects with `RefEvent` lists sorted by time. All times are
seconds. For SSME, time 0 is the start of the mp3. For MusiLux it is the start of the
console timecode, which is close to but not proven to be the start of the song: estimate
one constant offset per song when audio is available (see README.md).

Terms: SSME audio and both annotation sets are for internal measurement only. Do not
redistribute them and do not train on them (MusiLux is CC BY-NC 4.0).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from gen.extref.common import DATA_ROOT

# Event types per source (what `RefEvent.type` can be).
SSME_EXPERT_TYPES = ("drop", "build", "break")
SSME_COMMENT_TYPES = ("drop_comment", "build_comment", "break_comment")
MUSILUX_TYPES = ("cue", "bump", "off")
AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".m4a", ".ogg")


@dataclass
class RefEvent:
    """One reference mark set by a human.

    type      SSME: "drop" (point), "build" / "break" (spans); with include_comments also
              "drop_comment" / "build_comment" / "break_comment" (listener comments, noisy).
              MusiLux: "cue" (the look changes and stays), "bump" (a temporary accent while a
              key is held; `end` = release), "off" (something is switched off).
    time      seconds; start of the span for span types
    end       seconds or None for point events
    strength  0..1 or None. MusiLux cues: share of the show's fixtures whose stored values
              change with the cue. SSME has no strength.
    annotator who set the mark ("expert", "listener comment", "lighting designer")
    agreement number of annotators who agree, None when the source does not say (both sources)
    extra     source-specific details (MusiLux: dim_jump, hold_s, fade_s, cue_name, command, track)
    """

    type: str
    time: float
    end: float | None = None
    strength: float | None = None
    annotator: str | None = None
    agreement: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def is_span(self) -> bool:
        return self.end is not None


@dataclass
class RefTrack:
    """One track / show with its reference events.

    source      "ssme" or "musilux"
    id          SSME: SoundCloud track id. MusiLux: "<show>#<timecode index>"
    audio_path  absolute path or None (MusiLux ships no audio)
    duration_s  length of the audio (SSME) or of the programmed span (MusiLux), None if unknown
    time_zero   what second 0 means: "audio start" or "timecode start"
    title / artist / genre / licence / source_url   from the manifest (None when unknown)
    events      list[RefEvent], sorted by time
    meta        the full manifest row
    """

    source: str
    id: str
    audio_path: str | None
    duration_s: float | None
    time_zero: str
    title: str | None = None
    artist: str | None = None
    genre: str | None = None
    licence: str | None = None
    source_url: str | None = None
    events: list[RefEvent] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def events_of(self, *types: str) -> list[RefEvent]:
        """Events of the given types, in time order."""
        return [e for e in self.events if e.type in types]


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── SSME ─────────────────────────────────────────────────────────────────────
def load_ssme(root: str | None = None, include_comments: bool = False,
              include_invalid: bool = False) -> list[RefTrack]:
    """The SSME tracks (TU Delft): EDM with audio and expert marks for drop, build, break.

    root              folder with manifest.json (default: data/gen/extref/ssme)
    include_comments  also return the listener-comment times (`*_comment`, temporally noisy)
    include_invalid   also return the two spans the dataset stores with the end before the start

    63 of the 402 tracks carry no expert mark at all (only listener comments): their event
    list is empty by default. `track.meta["sync_check"]["verdict"]` tells whether the marks
    fit the audio by measurement ("in sync", "doubtful", "misaligned", "no evidence").

    Expert times are whole seconds: use a tolerance of at least +-1 s. Returns [] when the
    data has not been built yet (run fetch_ssme.py and ssme_build.py).
    """
    root = root or os.path.join(DATA_ROOT, "ssme")
    manifest_path = os.path.join(root, "manifest.json")
    if not os.path.exists(manifest_path):
        return []
    sync = {}
    sync_path = os.path.join(root, "sync_check.json")
    if os.path.exists(sync_path):
        sync = {r["id"]: r for r in _read_json(sync_path).get("tracks", [])}
    tracks = []
    for row in _read_json(manifest_path)["tracks"]:
        ann = _read_json(os.path.join(root, row["annotation"]))
        events = []
        for e in ann["events"]:
            if e["type"].endswith("_comment") and not include_comments:
                continue
            if e.get("invalid") and not include_invalid:
                continue
            events.append(RefEvent(e["type"], float(e["time"]), None if e["end"] is None else float(e["end"]),
                                   None, e.get("annotator"), e.get("agreement")))
        audio = os.path.join(root, row["audio"])
        meta = dict(row)
        if row["id"] in sync:
            meta["sync_check"] = sync[row["id"]]
        tracks.append(RefTrack("ssme", row["id"], audio if os.path.exists(audio) else None, row.get("duration_s"),
                               "audio start", row.get("title"), row.get("artist"), row.get("genre"),
                               row.get("licence"), row.get("source_url"), events, meta))
    return tracks


# ── MusiLux ──────────────────────────────────────────────────────────────────
def _find_audio(root: str, show: str) -> str | None:
    """A copy of the song the user placed at musilux/audio/<show>.<ext> (none is shipped)."""
    for ext in AUDIO_EXTENSIONS:
        path = os.path.join(root, "audio", show + ext)
        if os.path.exists(path):
            return path
    return None


def load_musilux(root: str | None = None, primary_only: bool = True, identified_only: bool = False) -> list[RefTrack]:
    """The MusiLux lighting programs (grandMA2 timecode shows by lighting designers), no audio.

    root             folder with manifest.json (default: data/gen/extref/musilux)
    primary_only     one program per show (the one that matches the song); False returns every
                     distinct timecode program found in the exports
    identified_only  only shows whose song is known (title in the manifest)

    Events: "cue" with strength and extra["hold_s"] (time until the next cue), "bump" with
    `end`, "off". Colours, positions and fixtures are not kept. `audio_path` is None unless
    the user put his own copy at <root>/audio/<show>.mp3 (or .wav / .flac / .m4a / .ogg).
    """
    root = root or os.path.join(DATA_ROOT, "musilux")
    manifest_path = os.path.join(root, "manifest.json")
    if not os.path.exists(manifest_path):
        return []
    tracks = []
    for row in _read_json(manifest_path)["shows"]:
        if identified_only and not row.get("title"):
            continue
        show = _read_json(os.path.join(root, "shows", row["show"] + ".json"))
        for program in show["programs"]:
            if program["duplicate_of"] or (primary_only and program["id"] != row.get("primary_program")):
                continue
            events = []
            cue_times = sorted({e["t"] for e in program["events"] if e["kind"] == "cue"})
            for e in program["events"]:
                extra = {"command": e["command"], "track": e["track"], "cue_name": e.get("cue_name")}
                if e["kind"] == "cue":
                    later = [t for t in cue_times if t > e["t"]]
                    extra.update({"hold_s": round(later[0] - e["t"], 4) if later else None,
                                  "dim_jump": e.get("dim_jump"), "dim_level": e.get("dim_level"),
                                  "fade_s": e.get("fade_s"), "n_fixtures_changed": e.get("n_fixtures_changed")})
                    events.append(RefEvent("cue", e["t"], None, e.get("strength"), "lighting designer", None, extra))
                elif e["kind"] == "bump_on":
                    end = e["t"] + e["dur_s"] if e.get("dur_s") is not None else None
                    events.append(RefEvent("bump", e["t"], end, None, "lighting designer", None, extra))
                elif e["kind"] == "off":
                    events.append(RefEvent("off", e["t"], None, None, "lighting designer", None, extra))
            events.sort(key=lambda ev: ev.time)
            meta = dict(row, program={k: v for k, v in program.items() if k != "events"})
            duration = row.get("duration_csv_s") if program["id"] == row.get("primary_program") else None
            tracks.append(RefTrack("musilux", program["id"], _find_audio(root, row["show"]),
                                   duration or program.get("last_event_s"), "timecode start",
                                   row.get("title"), row.get("artist"), row.get("genre"),
                                   "CC BY-NC 4.0 (lighting data)", "https://huggingface.co/datasets/JoeyyyD/MusiLux",
                                   events, meta))
    return tracks


def load_all(**kwargs) -> dict[str, list[RefTrack]]:
    """Both sources with their defaults: {"ssme": [...], "musilux": [...]}."""
    return {"ssme": load_ssme(), "musilux": load_musilux()}


def count_events(tracks: list[RefTrack]) -> dict[str, int]:
    """Number of events per type over a list of tracks."""
    out: dict[str, int] = {}
    for t in tracks:
        for e in t.events:
            out[e.type] = out.get(e.type, 0) + 1
    return dict(sorted(out.items()))
