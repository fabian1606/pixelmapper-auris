"""Real-music check: the songs of MUSDB that come from MedleyDB have MedleyDB's own activation annotations
(github.com/marl/medleydb, one confidence curve per instrument, 46 ms steps).

Reports, over all such songs that are prepared:
1. frames: how often "this group sounds" agrees between our rule and MedleyDB (confidence >= 0.5 of any instrument
   of the group);
2. events: joins / drop-outs from OUR audible frames against those from MEDLEYDB's activations, both through the same
   bar rules (so it checks what counts as audible, not the bar rules);
3. granularity: how many joins / drop-outs of single instruments happen inside a group that keeps playing, i.e. what
   four stems cannot show.

Usage (repo root): $PY src/training/gen/multitrack/check_medleydb.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import collections
import json
import re

import numpy as np
from scipy.ndimage import maximum_filter1d

from gen.multitrack.activity import audible_frames, make_grid, spans_of
from gen.multitrack.check_generated import match
from gen.multitrack.common import BEATS, CATALOG, OUT, RAW, STEMS, write_json
from gen.multitrack.stem_features import FPS_S

FILES = RAW / "medleydb" / "files"
DRUMS = re.compile(r"drum|cymbal|snare|kick|tambourine|percussion|shaker|bongo|conga|maraca|tabla|claps|timpani|toms|guiro|cowbell|gong|darbuka|doumbek|castanet|claves|triangle|bell|chimes|beatbox", re.I)
VOCALS = re.compile(r"singer|vocal|rapper|speaker|choir|screamer", re.I)


def norm(s: str) -> str:
    """Letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def group(instrument: str) -> str:
    """MUSDB group of a MedleyDB instrument."""
    if VOCALS.search(instrument):
        return "vocals"
    if DRUMS.search(instrument):
        return "drums"
    return "bass" if re.search(r"(electric|double|synth\w*|upright|acoustic) bass|^bass( guitar)?$", instrument, re.I) else "other"


def activations(song: dict) -> tuple[dict[str, str], np.ndarray, list[str]] | None:
    """(stem id -> group, (T at FPS_S, stems) confidence, stem ids) of one song."""
    key = norm(song["artist"] + song["title"])
    lab = [f for f in sorted(FILES.glob("*ACTIVATION_CONF.lab"), reverse=True) if norm(f.name.split("_", 1)[1].replace("_ACTIVATION_CONF.lab", "")) == key]
    meta = [f for f in FILES.glob("*METADATA.yaml") if norm(f.name.split("_", 1)[1].replace("_METADATA.yaml", "")) == key]
    if not lab or not meta:
        return None
    # The metadata file is simple YAML: "  S01:" followed by four-space keys.
    inst, cur = {}, None
    for line in meta[0].read_text().splitlines():
        if m := re.match(r"  (S\d+):", line):
            cur = m[1]
        elif cur and cur not in inst and (m := re.match(r"    instrument: (.+)", line)):
            inst[cur] = m[1].strip("'\" ")
    head = lab[0].read_text().splitlines()[0].split(",")[1:]
    a = np.loadtxt(lab[0], delimiter=",", skiprows=1)
    t = np.arange(int(a[-1, 0] * FPS_S)) / FPS_S
    conf = np.stack([np.interp(t, a[:, 0], a[:, i + 1]) for i in range(len(head))], 1)
    return {s: group(inst.get(s, "")) for s in head}, conf, head


def joins(frames: np.ndarray, grid, grp: str) -> tuple[list[float], list[float]]:
    """(joins, drop-outs) in seconds by the bar rules, without the start and end of the song."""
    spans, _ = spans_of(frames, grid, grp)
    n = len(frames)
    return [a / FPS_S for a, _ in spans if a > 2 * FPS_S], [b / FPS_S for _, b in spans if b < n - 8 * FPS_S]


def main() -> int:
    """CLI entry point."""
    agree, ev, hidden, shown, minutes = collections.defaultdict(list), collections.defaultdict(lambda: [0, 0, 0]), 0, 0, 0.0
    lags = []
    n_songs = 0
    for s in json.loads(CATALOG.read_text()):
        if s["source"] != "musdb" or not (BEATS / f"{s['id']}.json").exists():
            continue
        r = activations(s)
        if r is None:
            continue
        groups, conf, head = r
        b = json.loads((BEATS / f"{s['id']}.json").read_text())
        grid = make_grid(b["beats"], b["downbeats"], b["dur"])
        with np.load(STEMS / f"{s['id']}.npz") as z:
            feat = {k: z[k] for k in ("rms", "band", "groups")}
        ours, _ = audible_frames(feat["rms"], feat["band"])
        n = min(ours.shape[1], len(conf))
        n_songs, minutes = n_songs + 1, minutes + n / FPS_S / 60
        act = conf[:n] >= 0.5
        # Same time line? MUSDB may have trimmed a song: best lag of the "how many groups sound" curves.
        both = {}
        for i, g in enumerate(feat["groups"]):
            cols = [j for j, h in enumerate(head) if groups[h] == str(g)]
            if cols:
                both[str(g)] = (ours[i, :n], act[:, cols].any(1), cols)
        if not both:
            continue
        lag = max(range(-100, 101, 2), key=lambda k: np.mean([(np.roll(m, k)[200:-200] == o[200:-200]).mean() for o, m, _ in both.values()]))
        lags.append(lag / FPS_S)
        for g, (o, m, cols) in both.items():
            m = maximum_filter1d(np.roll(m, lag), 5)
            agree[g].append((o == m).mean())
            for name, x, y in zip(("enter", "leave"), joins(m, grid, g), joins(o, grid, g)):
                c = ev[f"{name}.{g}"]
                c[0] += len(match(x, y, grid.bar_s)); c[1] += len(x); c[2] += len(y)  # noqa: E702
            if len(cols) > 1:  # single instruments against their group
                gx = joins(m, grid, g)
                for j in cols:
                    jx = joins(maximum_filter1d(np.roll(act[:, j], lag), 5), grid, g)
                    for whole, single in zip(gx, jx):
                        k = len(match(whole, single, grid.bar_s))
                        shown, hidden = shown + k, hidden + len(single) - k
    res = {"songs": n_songs, "minutes": round(minutes, 1), "lags_s": sorted(set(lags)), "frame_agreement": {g: round(float(np.mean(v)), 3) for g, v in agree.items()},
           "events": {k: {"both": h, "medleydb": n, "ours": m, "found": round(h / max(n, 1), 2), "right": round(h / max(m, 1), 2)} for k, (h, n, m) in sorted(ev.items())},
           "single_instrument_changes_hidden_in_a_group_per_minute": round(hidden / max(minutes, 0.1), 2), "visible_in_the_group_per_minute": round(shown / max(minutes, 0.1), 2)}
    write_json(OUT / "check_medleydb.json", res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
