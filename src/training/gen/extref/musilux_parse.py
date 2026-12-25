"""Parsers for grandMA2 XML exports as shipped in MusiLux (Timecode and Sequence exports).

What the files contain (worked out from the files themselves, see README.md):
* Timecode export: one file may hold SEVERAL timecode objects (a designer's whole pool).
  Each has tracks (one per executor / sequence) with events: `time`, `command`
  (Goto, Go, Temp, Flash Up, Off, ...), `pressed` and, for cue-list commands, the cue.
* Event times are console ticks of 1/30 s, whatever `frame_format` says (25-FPS shows
  only fit their song length when divided by 30). A missing `time` is tick 0.
* Sequence export: per cue only the values STORED in that cue (tracking console), so the
  look on stage after a cue is the accumulation of all cues up to it.
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

# Console ticks per second in grandMA2 timecode events.
TICKS_PER_SECOND = 30.0


def _local(el) -> str:
    """Tag name without the XML namespace."""
    return el.tag.rsplit("}", 1)[-1]


def _int(text, default=None):
    try:
        return int(text)
    except (TypeError, ValueError):
        return default


# ── Timecode export ──────────────────────────────────────────────────────────
def parse_timecodes(path: str) -> list[dict]:
    """All timecode objects of one export, including empty ones (tracks == [])."""
    root = ET.parse(path).getroot()
    out = []
    for tc in root.iter():
        # Skip the `xsi:nil` placeholder entries (they carry only a namespaced attribute).
        if _local(tc) != "Timecode" or all(k.startswith("{") for k in tc.attrib):
            continue
        tracks = []
        for tr in tc:
            if _local(tr) != "Track":
                continue
            obj_name, obj_no, events = None, [], []
            for child in tr:
                tag = _local(child)
                if tag == "Object":
                    obj_name = child.attrib.get("name")
                    obj_no = [_int(n.text) for n in child]
                elif tag == "SubTrack":
                    fader = child.attrib.get("fader_command")
                    for ev in child:
                        if _local(ev) != "Event":
                            continue
                        cue = next((c for c in ev if _local(c) == "Cue"), None)
                        events.append({
                            "tick": _int(ev.attrib.get("time"), 0),
                            "command": ev.attrib.get("command"),
                            "pressed": ev.attrib.get("pressed") == "true",
                            "step": _int(ev.attrib.get("step")),
                            "fader": fader if "fader_level" in ev.attrib else None,
                            "fader_level": ev.attrib.get("fader_level"),
                            "cue_name": cue.attrib.get("name") if cue is not None else None,
                            "cue_no": [_int(n.text) for n in cue] if cue is not None else None,
                        })
            tracks.append({"index": _int(tr.attrib.get("index")), "object": obj_name, "object_no": obj_no,
                           "events": events})
        out.append({
            "index": _int(tc.attrib.get("index")),
            "name": (tc.attrib.get("name") or "").strip() or None,
            "length_ticks": _int(tc.attrib.get("lenght")),  # sic: the console spells it "lenght"
            "frame_format": tc.attrib.get("frame_format"),
            "offset_ticks": _int(tc.attrib.get("offset")),
            "slot": tc.attrib.get("slot"),
            "tracks": tracks,
        })
    return out


# ── Sequence export ──────────────────────────────────────────────────────────
def parse_sequences(path: str) -> dict[int, dict]:
    """Sequences of one export: {sequ_index: {"name", "cues": {cue_index: cue}}}.

    A cue is {"number": float, "name": str | None, "fade": float | None, "data": {key: token}};
    key = (fixture, attribute) as interned strings, token = the stored value (number, preset
    name and an effect marker). Streaming parse: the big exports are several hundred MB.
    """
    seqs: dict[int, dict] = {}
    cur_seq = None
    intern = sys.intern
    for event, el in ET.iterparse(path, events=("start", "end")):
        tag = _local(el)
        if event == "start":
            if tag == "Sequ":
                cur_seq = {"name": el.attrib.get("name"), "cues": {}}
                seqs[_int(el.attrib.get("index"), len(seqs))] = cur_seq
            continue
        if tag == "Cue" and cur_seq is not None and "index" in el.attrib:
            number, name, fade, data = None, None, None, {}
            for child in el:
                ctag = _local(child)
                if ctag == "Number":
                    number = _int(child.attrib.get("number"), 0) + _int(child.attrib.get("sub_number"), 0) / 1000.0
                elif ctag == "CuePart" and name is None and fade is None:
                    name = child.attrib.get("name")
                    try:
                        fade = float(child.attrib["basic_fade"])
                    except (KeyError, ValueError):
                        fade = None
            for cd in el.iter():
                if _local(cd) != "CueData":
                    continue
                key, value, preset, effect = None, "", "", ""
                for part in cd:
                    ptag = _local(part)
                    if ptag == "Channel":
                        fix = part.attrib.get("fixture_id") or ("c" + part.attrib.get("channel_id", "?"))
                        sub = part.attrib.get("subfixture_id")
                        key = (intern(fix + ("." + sub if sub else "")), intern(part.attrib.get("attribute_name", "?")))
                    elif ptag == "Value":
                        value = part.text or ""
                    elif ptag == "Preset":
                        preset = part.attrib.get("name") or "preset"
                    elif ptag.startswith("Effect"):
                        effect = "fx"
                if key is not None:
                    data[key] = intern(f"{value}|{preset}|{effect}")  # the last entry per key wins, as on the console
            cur_seq["cues"][_int(el.attrib["index"])] = {"number": number, "name": name, "fade": fade, "data": data}
            el.clear()
        elif tag == "Sequ":
            cur_seq = None
            el.clear()
    return seqs


def dim_of(token: str) -> float | None:
    """Dimmer level 0..1 of a stored DIM value, None when only a preset / effect is stored."""
    value = token.split("|", 1)[0]
    try:
        return max(0.0, min(1.0, float(value) / 100.0))
    except ValueError:
        return None
