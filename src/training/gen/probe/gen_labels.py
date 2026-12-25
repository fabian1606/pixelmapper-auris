"""Reading event times from a generated track's labels.json (schema
pmgen-labels/1, src/training/gen/LABELS.md) and turning them into the
Harmonix cache impulse trains.

The parser is tolerant about the section format because LABELS.md was still
being written when the probe was built: sections may be dicts with a start
time under `start` / `start_s` / `time` / `t` / `onset`, or `[time, label]`
pairs; an explicit `boundary_times` list is used when present.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gen.probe.common import FPS

START_KEYS = ("t_start", "start", "start_s", "start_time", "time", "t", "onset")  # score.py Section: t_start
END_LABELS = {"end", "END", "silence_end"}
EDGE_TOL_S = 0.25  # boundaries this close to t=0 or the track end are dropped


@dataclass
class EventTimes:
    """Event times (seconds) of one track."""

    beats: np.ndarray
    downbeats: np.ndarray
    boundaries: np.ndarray  # section starts, excluding t=0 and the end
    bpm: float
    genre: str


def _section_start(sec) -> tuple[float | None, str]:
    """(start time, label) of one section entry in any supported format."""
    if isinstance(sec, dict):
        label = str(sec.get("label", sec.get("name", sec.get("kind", sec.get("type", "")))))
        for k in START_KEYS:
            if k in sec and sec[k] is not None:
                return float(sec[k]), label
        return None, label
    if isinstance(sec, (list, tuple)) and sec:
        return float(sec[0]), str(sec[1]) if len(sec) > 1 else ""
    return None, ""


def parse_labels(lab: dict, duration_s: float, track_id: str = "") -> EventTimes:
    """labels.json dict -> event times. Boundaries follow the Harmonix cache
    rule (labels.py): section starts with t > 0, no `end` marker, and also
    nothing within EDGE_TOL_S of the track end."""
    beats = np.asarray(lab.get("beat_times", lab.get("beats", [])), dtype=np.float64)
    downs = np.asarray(lab.get("downbeat_times", lab.get("downbeats", [])), dtype=np.float64)
    if "boundary_times" in lab:
        starts = [float(t) for t in lab["boundary_times"]]
    else:
        starts = []
        for sec in lab.get("sections", []):
            t, label = _section_start(sec)
            if t is not None and label not in END_LABELS:
                starts.append(t)
    bnd = np.array(sorted(set(starts)), dtype=np.float64)
    bnd = bnd[(bnd > EDGE_TOL_S) & (bnd < duration_s - EDGE_TOL_S)]
    bpm = lab.get("bpm", lab.get("tempo_bpm", lab.get("tempo")))
    if isinstance(bpm, dict):  # e.g. {"mean": ..} for tempo curves
        bpm = bpm.get("mean", bpm.get("start"))
    if bpm is None:
        bpm = 60.0 / float(np.median(np.diff(beats))) if beats.size > 1 else 120.0
    genre = str(lab.get("genre", track_id.split("_")[0] if "_" in track_id else ""))
    return EventTimes(beats, downs, bnd, float(bpm), genre)


def impulses(times: np.ndarray, n_frames: int) -> np.ndarray:
    """uint8 impulse train: 1 at the frame nearest to each time inside the
    track (identical to train/labels.py `_impulses`)."""
    out = np.zeros(n_frames, dtype=np.uint8)
    idx = np.round(np.asarray(times) * FPS).astype(np.int64)
    out[idx[(idx >= 0) & (idx < n_frames)]] = 1
    return out
