"""Track discovery: turns the benchmark inputs into a flat list of `TrackRef`s.

Sources (all optional):
  gen:<set>  generated set dir, either the generator layout
             <set>/<track_id>/mix.flac + labels.json, or a flat directory of audio
             files with an optional sibling <stem>.json (same label keys)
  fma        data/gen/real/fma/audio/*.mp3 + manifest.csv
             (track_id, bucket = genre key, split a/b, optional artist column)
  harmonix   mel spectrograms + human beats / downbeats (no audio)
  local      the 8 mic recordings data/0*.wav (sanity only)

The label parser is tolerant (LABELS.md was written in parallel): beats may be
a list of times, of [time, beat_in_bar] pairs or of dicts with a time key;
downbeats come from "downbeats" or from beat_in_bar == 1.
"""

from __future__ import annotations

import csv
import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np

from gen.realism.genres import genre_from_track_id, harmonix_keys

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SAMPLES = os.path.join(ROOT, "data")
FMA_DIR = os.path.join(SAMPLES, "gen", "real", "fma")
HARMONIX_DIR = os.path.join(SAMPLES, "train", "harmonix")
BENCH_DIR = os.path.join(SAMPLES, "gen", "bench")
AUDIO_EXT = (".flac", ".wav", ".mp3", ".ogg")

# ── Track reference ──────────────────────────────────────────────────────────


@dataclass
class TrackRef:
    """One input track. `audio` or `mel` is set (Harmonix has mel only).
    `beats` / `downbeats` are ground truth (generator) or human (Harmonix)."""

    source: str  # "gen:<set>", "fma", "harmonix", "local"
    track_id: str
    genre: str | None
    group: str  # grouping key for cross-validation (artist or track)
    split: str | None = None  # FMA split "a" / "b"
    audio: str | None = None
    mel: str | None = None
    beats: np.ndarray | None = None
    downbeats: np.ndarray | None = None
    extra_genres: tuple[str, ...] = ()  # further keys (Harmonix EDM -> house + techno)
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Unique id inside a benchmark run."""
        return f"{self.source}/{self.track_id}"

    def genres(self) -> tuple[str, ...]:
        """All genre keys this track counts for."""
        g = (self.genre,) if self.genre else ()
        return g + tuple(x for x in self.extra_genres if x not in g)


# ── Label parsing ────────────────────────────────────────────────────────────

_TIME_KEYS = ("time", "t", "start", "start_s", "onset", "sec", "s")
_POS_KEYS = ("beat", "pos", "position", "beat_in_bar", "index")


def _event_time_pos(ev) -> tuple[float | None, int | None]:
    """(time, beat_in_bar) of one beat entry in any supported format."""
    if isinstance(ev, (int, float)):
        return float(ev), None
    if isinstance(ev, (list, tuple)) and ev:
        pos = int(ev[1]) if len(ev) > 1 and ev[1] is not None else None
        return float(ev[0]), pos
    if isinstance(ev, dict):
        t = next((float(ev[k]) for k in _TIME_KEYS if ev.get(k) is not None), None)
        p = next((int(ev[k]) for k in _POS_KEYS if ev.get(k) is not None), None)
        return t, p
    return None, None


def _unwrap(ev):
    """pmgen-labels/1 stores event lists as {"t": [...], ...}: return the times."""
    if isinstance(ev, dict):
        for k in ("t", "time", "times"):
            if k in ev:
                return ev[k]
        return None
    return ev


def parse_labels(lab: dict) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Label dict -> (beats, downbeats, genre); missing parts are None."""
    genre = lab.get("genre")
    if genre is None and isinstance(lab.get("track"), dict):  # pmgen-labels/1: track.genre
        genre = lab["track"].get("genre")
    if isinstance(genre, dict):
        genre = genre.get("key") or genre.get("name")
    beats_raw = lab.get("beats")
    if beats_raw is None and isinstance(lab.get("grid"), dict):
        beats_raw = lab["grid"].get("beats")
    beats_raw = _unwrap(beats_raw)
    beats = downbeats = None
    if beats_raw:
        tp = [_event_time_pos(e) for e in beats_raw]
        beats = np.array([t for t, _ in tp if t is not None], dtype=np.float64)
        pos_db = [t for t, p in tp if t is not None and p == 1]
        if pos_db:
            downbeats = np.array(pos_db, dtype=np.float64)
    db_raw = lab.get("downbeats")
    if db_raw is None and isinstance(lab.get("grid"), dict):
        db_raw = lab["grid"].get("downbeats")
    db_raw = _unwrap(db_raw)
    if db_raw:
        downbeats = np.array([t for t, _ in map(_event_time_pos, db_raw) if t is not None], dtype=np.float64)
    if beats is not None:
        beats = np.sort(beats)
    if downbeats is not None:
        downbeats = np.sort(downbeats)
    return beats, downbeats, (str(genre) if genre else None)


# ── Generated sets ───────────────────────────────────────────────────────────


def discover_gen(set_dir: str, limit: int | None = None) -> list[TrackRef]:
    """Generator layout or flat directory of audio files (+ optional JSON)."""
    name = os.path.basename(os.path.normpath(set_dir))
    refs: list[TrackRef] = []
    for d in sorted(glob.glob(os.path.join(set_dir, "*", "mix.flac"))):
        tdir = os.path.dirname(d)
        refs.append(_gen_ref(name, os.path.basename(tdir), d, os.path.join(tdir, "labels.json")))
    if not refs:  # flat layout
        for f in sorted(os.listdir(set_dir)):
            stem, ext = os.path.splitext(f)
            if ext.lower() in AUDIO_EXT:
                refs.append(_gen_ref(name, stem, os.path.join(set_dir, f), os.path.join(set_dir, stem + ".json")))
    return refs[:limit] if limit else refs


def _gen_ref(set_name: str, tid: str, audio: str, label_path: str) -> TrackRef:
    """One generated track; genre from labels or from the "<genre>_<seed>" id."""
    beats = downbeats = genre = None
    if os.path.exists(label_path):
        try:
            with open(label_path) as fh:
                beats, downbeats, genre = parse_labels(json.load(fh))
        except Exception as e:  # noqa: BLE001 - a broken label file must not stop the run
            print(f"[sources] cannot parse {label_path}: {e}")
    genre = genre or genre_from_track_id(tid)
    return TrackRef(f"gen:{set_name}", tid, genre, group=f"gen:{tid}", audio=audio, beats=beats, downbeats=downbeats,
                    meta={"form": _score_form(os.path.join(os.path.dirname(label_path), "score.json"))})


def _score_form(score_path: str) -> dict:
    """meta.form of a generated track's score.json ({} if absent). The composer may
    take the song form from a Harmonix training song (source == "harmonix",
    skeleton_id == Harmonix file id); such tracks are not independent of Harmonix."""
    try:
        with open(score_path) as fh:
            form = (json.load(fh).get("meta") or {}).get("form")
        return form if isinstance(form, dict) else {}
    except (OSError, ValueError):
        return {}


def harmonix_form_genres(refs: list[TrackRef]) -> set[str]:
    """Genres that contain generated refs whose song form was copied from Harmonix."""
    return {r.genre for r in refs if (r.meta.get("form") or {}).get("source") == "harmonix" and r.genre}


def harmonix_form_sources(refs: list[TrackRef]) -> set[str]:
    """Harmonix file ids whose song form was copied into one of the generated refs."""
    return {str(r.meta["form"]["skeleton_id"]) for r in refs
            if (r.meta.get("form") or {}).get("source") == "harmonix" and r.meta["form"].get("skeleton_id")}


# ── FMA ──────────────────────────────────────────────────────────────────────


PLAUSIBLE_FLAGS = ("ok", "octave")  # tempo flags of realdata/plausibility.py that fit the genre


def fma_plausibility(fma_dir: str = FMA_DIR) -> dict[str, str]:
    """track_id -> tempo flag (ok / octave / outlier) from workstream D's
    plausibility.csv; empty when the file does not exist."""
    path = os.path.join(fma_dir, "plausibility.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as fh:
        return {str(r.get("track_id", "")).strip(): (r.get("flag") or "").strip() for r in csv.DictReader(fh)}


def discover_fma(fma_dir: str = FMA_DIR, limit_per_genre: int | None = None,
                 plausible_only: tuple[str, ...] = ()) -> list[TrackRef]:
    """FMA reference tracks that are present on disk (download may be partial).
    `plausible_only`: genres whose tracks must carry a plausible tempo flag
    (FMA "Drum & Bass" is about half trip-hop / breakbeat at 100-140 BPM);
    tracks without a flag are kept."""
    man = os.path.join(fma_dir, "manifest.csv")
    if not os.path.exists(man):
        return []
    flags = fma_plausibility(fma_dir)
    refs: list[TrackRef] = []
    counts: dict[str, int] = {}
    with open(man, newline="") as fh:
        for row in csv.DictReader(fh):
            tid = str(row.get("track_id", "")).strip()
            genre = (row.get("bucket") or row.get("genre") or "").strip() or None
            path = row.get("path") or row.get("audio") or ""
            path = path if os.path.isabs(path) else os.path.join(fma_dir, path) if path else ""
            if not path or not os.path.exists(path):
                cands = glob.glob(os.path.join(fma_dir, "audio", f"{tid}.*")) + glob.glob(
                    os.path.join(fma_dir, "audio", f"{int(tid):06d}.*") if tid.isdigit() else []
                )
                path = cands[0] if cands else ""
            if not path or str(row.get("decode_ok", "True")).strip() == "False":
                continue
            flag = flags.get(tid, "")
            if genre in plausible_only and flag and flag not in PLAUSIBLE_FLAGS:
                continue
            if limit_per_genre and counts.get(genre or "", 0) >= limit_per_genre:
                continue
            counts[genre or ""] = counts.get(genre or "", 0) + 1
            artist = (row.get("artist_id") or row.get("artist") or row.get("artist_name") or "").strip()
            refs.append(
                TrackRef(
                    "fma", tid, genre, group=f"fma-artist:{artist}" if artist else f"fma:{tid}",
                    split=(row.get("split") or "").strip() or None, audio=path, meta={"tempo_flag": flag},
                )
            )
    return refs


# ── Harmonix ────────────────────────────────────────────────────────────────


def read_harmonix_beats(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Harmonix beats_and_downbeats file: "time beat_in_bar bar" per line."""
    a = np.loadtxt(path, ndmin=2)
    beats = a[:, 0].astype(np.float64)
    downbeats = beats[a[:, 1].astype(int) == 1]
    return beats, downbeats


def discover_harmonix(hx_dir: str = HARMONIX_DIR, limit_per_genre: int | None = None) -> list[TrackRef]:
    """Harmonix tracks with mel + beats whose genre maps to a key."""
    meta = os.path.join(hx_dir, "annotations", "metadata.csv")
    if not os.path.exists(meta):
        return []
    refs: list[TrackRef] = []
    counts: dict[str, int] = {}
    with open(meta, newline="") as fh:
        for row in csv.DictReader(fh):
            f = row["File"]
            mel = os.path.join(hx_dir, "melspecs", f"{f}-mel.npy")
            bt = os.path.join(hx_dir, "annotations", "beats_and_downbeats", f"{f}.txt")
            if not (os.path.exists(mel) and os.path.exists(bt)):
                continue
            try:
                bpm = float(row.get("BPM") or "nan")
            except ValueError:
                bpm = float("nan")
            keys = harmonix_keys(row.get("Genre", ""), None if np.isnan(bpm) else bpm)
            if not keys:
                continue
            if limit_per_genre and counts.get(keys[0], 0) >= limit_per_genre:
                continue
            counts[keys[0]] = counts.get(keys[0], 0) + 1
            beats, downbeats = read_harmonix_beats(bt)
            refs.append(
                TrackRef(
                    "harmonix", f, keys[0], group=f"hx-artist:{row.get('Artist', f)}", mel=mel,
                    beats=beats, downbeats=downbeats, extra_genres=keys[1:],
                    meta={"hx_genre": row.get("Genre"), "time_signature": row.get("Time Signature")},
                )
            )
    return refs


# ── Local mic recordings ─────────────────────────────────────────────────────

# Rough genre of the 8 local recordings (sanity check only, never a reference).
LOCAL_GENRES = {"01": "techno", "02": "band", "03": "house", "04": "pop", "05": "pop", "06": "band", "07": None, "08": None}


def discover_local(samples: str = SAMPLES) -> list[TrackRef]:
    """The local mic recordings data/0*.wav."""
    refs = []
    for p in sorted(glob.glob(os.path.join(samples, "0*.wav"))):
        tid = os.path.splitext(os.path.basename(p))[0]
        refs.append(TrackRef("local", tid, LOCAL_GENRES.get(tid[:2]), group=f"local:{tid}", audio=p))
    return refs
