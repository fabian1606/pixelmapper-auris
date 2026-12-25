"""MusiLux -> per show: when does the designer change something, and how strongly.

Reads raw/original_timecode/*.xml (+ raw/original_cue/*.xml for the strength of a cue) and
writes  musilux/shows/<show>.json  and  musilux/manifest.json. Colours, positions and
fixture identities are dropped; kept per event: time, kind, strength proxies.

Usage (repo root): $PY src/training/gen/extref/musilux_build.py [--only show ...] [--force]
Resumable: finished shows are skipped. Needs < 2 GB RAM for the largest export.
"""
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.common import DATA_ROOT, write_json_atomic  # noqa: E402
from gen.extref.musilux_parse import TICKS_PER_SECOND, dim_of, parse_sequences, parse_timecodes  # noqa: E402

ROOT = os.path.join(DATA_ROOT, "musilux")
RAW = os.path.join(ROOT, "raw")
OUT = os.path.join(ROOT, "shows")

# Commands that move a cue list to a cue (a lasting change of the look).
CUE_COMMANDS = {"Goto", "Go", "Go Back", "Top", "Load", "On"}
# Commands that add something only while a key is held / toggled (accents, bumps).
BUMP_COMMANDS = {"Temp", "Flash Up", "Flash Down", "Flash", "Swop", "Toggle"}
OFF_COMMANDS = {"Off", "FastOff", "Kill"}


def event_kind(ev: dict) -> str:
    """Reduce a console command to what matters for us."""
    cmd = ev["command"]
    if ev["fader"]:
        return "fader"
    if cmd in CUE_COMMANDS:
        return "cue"
    if cmd in BUMP_COMMANDS:
        return "bump_on" if ev["pressed"] else "bump_off"
    if cmd in OFF_COMMANDS:
        return "off"
    return "other" if cmd else "release"  # an event without command ends the track's last key press


def _trailing_number(name: str | None) -> float | None:
    """Cue number at the end of a timecode cue name ("Drum In 1", "Cue 3.1")."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*$", name or "")
    return float(m.group(1)) if m else None


def resolve_sequences(programs: list[dict], seqs: dict) -> dict[int, int | None]:
    """Timecode sequence number -> index in the sequence export.

    The exports number sequences either as-is or shifted by one (documented by the dataset
    authors as "export-dependent"); the candidate whose cue numbers agree best wins.
    """
    refs: dict[int, list] = {}
    for prog in programs:
        for ev in prog["events"]:
            if ev["cue_no"] and len(ev["cue_no"]) >= 2:
                refs.setdefault(ev["cue_no"][-2], []).append((ev["cue_no"][-1], _trailing_number(ev["cue_name"])))
    out = {}
    for seq_no, items in refs.items():
        best, best_score = None, 0
        for cand in (seq_no - 1, seq_no):
            cues = seqs.get(cand, {}).get("cues")
            if not cues:
                continue
            score = sum(1 for idx, num in items
                        if idx in cues and (num is None or abs((cues[idx]["number"] or 0) - num) < 2e-3))
            if score > best_score:
                best, best_score = cand, score
        out[seq_no] = best
    return out


class SequenceState:
    """Tracked look of one cue list while the timecode jumps through it."""

    def __init__(self, cues: dict):
        self.cues, self.order = cues, sorted(cues)
        self.pos, self.state = None, {}

    def goto(self, idx: int) -> dict | None:
        """Move to cue `idx`; return what changed against the look before (None: cue unknown)."""
        if idx not in self.cues:
            return None
        before = self.state
        if self.pos is not None and idx > self.pos:
            # Forward: apply the cues in between on a copy-on-write basis.
            after = dict(before)
            for i in self.order:
                if self.pos < i <= idx:
                    after.update(self.cues[i]["data"])
        else:
            # First cue or a jump back: rebuild the tracked look from the top of the list.
            after = {}
            for i in self.order:
                if i <= idx:
                    after.update(self.cues[i]["data"])
        changed = [k for k in after if before.get(k) != after[k]]
        dim_delta, dim_sum, dim_n = 0.0, 0.0, 0
        for k, tok in after.items():
            if k[1] != "DIM":
                continue
            new = dim_of(tok)
            if new is None:
                continue
            dim_sum, dim_n = dim_sum + new, dim_n + 1
            if before.get(k) != tok:
                dim_delta += abs(new - (dim_of(before.get(k, "0||")) or 0.0))
        self.pos, self.state = idx, after
        cue = self.cues[idx]
        return {"n_values_changed": len(changed), "fixtures_changed": {k[0] for k in changed},
                "dim_delta": dim_delta, "dim_level": dim_sum / dim_n if dim_n else None,
                "n_stored": len(cue["data"]), "fade_s": cue["fade"], "cue_number": cue["number"],
                "cue_label": cue["name"]}


def aligned_strength(show: str, events: list[dict]) -> None:
    """Fallback for shows without a sequence export (jueai, wangfei): the authors' aligned JSON.

    train/cue_aligned/<show>.json lists the stored values of the cue of every timecode event.
    Without the cue list the tracked look is unknown, so strength here is the share of
    fixtures STORED in the cue (`strength_basis` = "stored"), not the share that changes.
    """
    path = os.path.join(RAW, "train", "cue_aligned", show + ".json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        aligned = json.load(f)
    by_tick: dict[int, set] = {}
    fixtures = set()
    for item in aligned:
        fx = {str(c.get("fixture_id") or c.get("channel_id")) + "." + str(c.get("subfixture_id") or "")
              for c in item.get("CueDatas") or []}
        fixtures |= fx
        try:
            by_tick.setdefault(int(item["time"] or 0), set()).update(fx)
        except (TypeError, ValueError):
            continue
    for e in events:
        if e["kind"] == "cue" and e["tick"] in by_tick and fixtures:
            e["n_fixtures_changed"] = len(by_tick[e["tick"]])
            e["strength"] = round(len(by_tick[e["tick"]]) / len(fixtures), 4)
            e["strength_basis"] = "stored"


def build_show(show: str, meta: dict) -> dict:
    """All non-empty timecode programs of one show with normalised events."""
    timecodes = parse_timecodes(os.path.join(RAW, "original_timecode", show + ".xml"))
    programs = []
    for tc in timecodes:
        events = [dict(ev, track=tr["index"], object=tr["object"]) for tr in tc["tracks"] for ev in tr["events"]]
        if events:
            programs.append(dict(tc, events=events))
    cue_xml = os.path.join(RAW, "original_cue", show + ".xml")
    seqs = parse_sequences(cue_xml) if os.path.exists(cue_xml) else {}
    seq_map = resolve_sequences(programs, seqs)
    # Fixture universe of the show: every fixture any sequence of the export touches.
    fixtures, dim_fixtures = set(), set()
    for s in seqs.values():
        for cue in s["cues"].values():
            for (fix, attr) in cue["data"]:
                fixtures.add(fix)
                if attr == "DIM":
                    dim_fixtures.add(fix)
    out_programs, seen = [], {}
    for prog in programs:
        signature = tuple((e["tick"], e["command"], tuple(e["cue_no"] or ())) for e in prog["events"])
        states: dict = {}
        events = []
        for ev in sorted(prog["events"], key=lambda e: e["tick"]):
            kind = event_kind(ev)
            row = {"t": round(ev["tick"] / TICKS_PER_SECOND, 4), "tick": ev["tick"], "track": ev["track"],
                   "kind": kind, "command": ev["command"], "cue_name": ev["cue_name"], "strength": None}
            if kind == "cue" and ev["cue_no"] and len(ev["cue_no"]) >= 2:
                seq_idx = seq_map.get(ev["cue_no"][-2])
                if seq_idx is not None:
                    key = (ev["track"], seq_idx)
                    if key not in states:
                        states[key] = SequenceState(seqs[seq_idx]["cues"])
                    ch = states[key].goto(ev["cue_no"][-1])
                    if ch is not None:
                        n_fix = len(ch.pop("fixtures_changed"))
                        dim_delta = ch.pop("dim_delta")
                        row.update(ch)
                        row["n_fixtures_changed"] = n_fix
                        # Strength: share of the show's fixtures whose stored values change with this cue.
                        row["strength"] = round(n_fix / len(fixtures), 4) if fixtures else None
                        # Intensity jump: mean absolute dimmer change over all fixtures with a dimmer.
                        row["dim_jump"] = round(dim_delta / len(dim_fixtures), 4) if dim_fixtures else None
                        if row["dim_level"] is not None:
                            row["dim_level"] = round(row["dim_level"], 4)
            events.append(row)
        if not seqs:
            aligned_strength(show, events)
        # A bump lasts until the next release on its track: keep that as its duration.
        open_bumps: dict = {}
        for e in events:
            if e["kind"] == "bump_on":
                open_bumps[e["track"]] = e
            elif e["kind"] in ("bump_off", "release") and e["track"] in open_bumps:
                on = open_bumps.pop(e["track"])
                on["dur_s"] = round(e["t"] - on["t"], 4)
        ticks = [e["tick"] for e in events]
        # Hour-based timecodes ("song 3 starts at 03:00:00"): move the origin to the full hour.
        origin = 3600.0 * int(min(ticks) / TICKS_PER_SECOND // 3600)
        if origin:
            for e in events:
                e["t"] = round(e["t"] - origin, 4)
        pid = f"{show}#{prog['index']}"
        out_programs.append({
            "id": pid, "show": show, "timecode_index": prog["index"], "timecode_name": prog["name"],
            "frame_format": prog["frame_format"], "offset_ticks": prog["offset_ticks"],
            "length_s": prog["length_ticks"] / TICKS_PER_SECOND if prog["length_ticks"] else None,
            "origin_shift_s": origin, "first_event_s": events[0]["t"], "last_event_s": events[-1]["t"],
            "n_tracks": len(prog["tracks"]),
            "tracks": [{"index": tr["index"], "object": tr["object"]} for tr in prog["tracks"]],
            "duplicate_of": seen.get(signature), "events": events,
        })
        seen.setdefault(signature, pid)
    return {"show": show, "meta": meta, "n_fixtures": len(fixtures), "n_dim_fixtures": len(dim_fixtures),
            "has_cue_xml": bool(seqs),
            "sequences": {str(k): {"name": v["name"], "n_cues": len(v["cues"])} for k, v in seqs.items()},
            "sequence_map": {str(k): v for k, v in seq_map.items()}, "programs": out_programs}


def main() -> None:
    args = sys.argv[1:]
    force = "--force" in args
    only = [a for a in args if not a.startswith("--")]
    with open(os.path.join(RAW, "metadata", "songs.csv"), encoding="utf-8") as f:
        meta = {r["name"]: r for r in csv.DictReader(f)}
    shows = sorted(f[:-4] for f in os.listdir(os.path.join(RAW, "original_timecode")) if f.endswith(".xml"))
    for show in shows:
        dest = os.path.join(OUT, show + ".json")
        if (only and show not in only) or (os.path.exists(dest) and not force):
            continue
        data = build_show(show, meta.get(show, {}))
        write_json_atomic(dest, data)
        n_cue = sum(1 for p in data["programs"] for e in p["events"] if e["kind"] == "cue")
        n_res = sum(1 for p in data["programs"] for e in p["events"] if e["strength"] is not None)
        print(f"{show:16s} programs {len(data['programs']):2d}  cue events {n_cue:4d}  with strength {n_res:4d}"
              f"  fixtures {data['n_fixtures']}", flush=True)


if __name__ == "__main__":
    main()
