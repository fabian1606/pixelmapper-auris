"""Minimal SFZ parser: flat list of regions with inherited opcodes.

Supports what free sample libraries use for mapping: comments, `#define`,
`#include`, `<control>` (default_path, octave_offset, note_offset),
`<global>` / `<master>` / `<group>` / `<region>` inheritance, note names
(c4 = 60) and the opcodes needed to place a sample (sample, pitch_keycenter,
key, lokey/hikey, lovel/hivel, seq_position, trigger, tune, transpose).
Everything else is kept as raw strings in the region dict.
"""

from __future__ import annotations

import os
import re

_NOTE = re.compile(r"^([a-gA-G])(#|b)?(-?\d+)$")
_PC = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_HEADER = re.compile(r"<(\w+)>")
_OPCODE = re.compile(r"(?:^|\s)([A-Za-z_][\w$]*)=")


def note_value(v: str | int | None, octave_offset: int = 0, note_offset: int = 0) -> int | None:
    """MIDI number of an SFZ key value ("60", "c4", "c#4", "eb3"), else None."""
    if v is None:
        return None
    s = str(v).strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    m = _NOTE.match(s)
    if not m:
        return None
    pc = _PC[m.group(1).lower()] + {"#": 1, "b": -1}.get(m.group(2) or "", 0)
    return 12 * (int(m.group(3)) + 1 + octave_offset) + pc + note_offset


def _strip_comments(text: str) -> str:
    """Remove /* */ block and // line comments."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _expand(path: str, root_dir: str, defines: dict[str, str], depth: int = 0) -> str:
    """Text of an SFZ file with #include expanded and $defines substituted."""
    if depth > 10:
        return ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = _strip_comments(fh.read())
    out = []
    for line in text.splitlines():
        m = re.match(r'\s*#define\s+(\$\w+)\s+(.*?)\s*$', line)
        if m:
            defines[m.group(1)] = m.group(2)
            continue
        m = re.match(r'\s*#include\s+"([^"]+)"', line)
        if m:
            inc = os.path.join(root_dir, m.group(1).replace("\\", "/"))
            if os.path.exists(inc):
                out.append(_expand(inc, root_dir, defines, depth + 1))
            continue
        # Longest names first so $VAR10 is not replaced by $VAR1.
        for k in sorted(defines, key=len, reverse=True):
            line = line.replace(k, defines[k])
        out.append(line)
    return "\n".join(out)


def _opcodes(body: str) -> dict[str, str]:
    """Opcodes of one header body; values run until the next opcode."""
    ms = list(_OPCODE.finditer(body))
    ops = {}
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(body)
        ops[m.group(1)] = body[m.end() : end].strip()
    return ops


def parse_sfz(path: str) -> list[dict]:
    """Regions of an SFZ file with resolved `sample_path` and integer key/vel fields.

    Each region dict holds all inherited opcodes plus: `sample_path`
    (absolute), `keycenter`, `lokey`, `hikey`, `lovel`, `hivel` (ints),
    `seq` (seq_position, default 1) and `trigger` ("attack" default).
    """
    root_dir = os.path.dirname(os.path.abspath(path))
    text = _expand(path, root_dir, {})
    parts = _HEADER.split(text)
    ctrl: dict[str, str] = {}
    levels = {"global": {}, "master": {}, "group": {}}
    regions = []
    for i in range(1, len(parts), 2):
        hdr, ops = parts[i].lower(), _opcodes(parts[i + 1])
        if hdr == "control":
            ctrl.update(ops)
        elif hdr == "global":
            levels = {"global": ops, "master": {}, "group": {}}
        elif hdr == "master":
            levels["master"], levels["group"] = ops, {}
        elif hdr == "group":
            levels["group"] = ops
        elif hdr == "region":
            r = {**levels["global"], **levels["master"], **levels["group"], **ops}
            if "sample" in r and not r["sample"].startswith("*"):
                regions.append(_resolve(r, ctrl, root_dir))
    return regions


def _resolve(r: dict, ctrl: dict, root_dir: str) -> dict:
    """Add resolved path and numeric mapping fields to a region."""
    oo, no = int(ctrl.get("octave_offset", 0) or 0), int(ctrl.get("note_offset", 0) or 0)
    sample = (ctrl.get("default_path", "") + r["sample"]).replace("\\", "/")
    key = note_value(r.get("key"), oo, no)
    kc = note_value(r.get("pitch_keycenter"), oo, no)
    kc = kc if kc is not None else key
    lo = note_value(r.get("lokey"), oo, no)
    hi = note_value(r.get("hikey"), oo, no)
    r = dict(r)
    r.update(
        sample_path=os.path.normpath(os.path.join(root_dir, sample)),
        keycenter=kc,
        lokey=key if lo is None else lo,
        hikey=key if hi is None else hi,
        # Crossfaded layers (xfin/xfout) stand in for missing lovel/hivel.
        lovel=int(r.get("lovel") or r.get("xfin_lovel") or 1),
        hivel=int(r.get("hivel") or r.get("xfout_hivel") or 127),
        seq=int(r.get("seq_position", 1) or 1),
        # Default CC values of the instrument (for amplitude_oncc mic faders).
        set_cc={int(k[6:]): float(v) for k, v in ctrl.items() if re.fullmatch(r"set_cc\d+", k)},
        trigger=r.get("trigger", "attack"),
    )
    return r
