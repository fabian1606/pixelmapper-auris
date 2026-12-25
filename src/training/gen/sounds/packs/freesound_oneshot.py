"""Freesound One-Shot Percussive Sounds (Ramires et al. 2020, Zenodo 4687854).

10,254 one-shots from Freesound, 16 kHz mono (bandwidth <= 8 kHz: tagged
"sr16k"), cut/padded to 1 s and normalised by the dataset authors. Each
sound keeps its own Freesound licence (`licenses.txt`): only CC0 and CC BY
are used (CC BY-NC and Sampling+ are dropped). Roles come from the Freesound
sound names; kits are per uploader (one consistent source each).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Iterable

from gen.sounds.classify import role_from_name
from gen.sounds.packs.base import Download, Item, Pack

_LICENCES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "http://creativecommons.org/licenses/by/3.0/": ("CC-BY-3.0", "https://creativecommons.org/licenses/by/3.0/"),
    "http://creativecommons.org/licenses/by/4.0/": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
}
MAX_PER_UPLOADER_ROLE = 150
_ELECTRONIC = r"(808|909|707|606|727|linn|drum ?machine|electro|synth|analog|edm|techno|house|trap|dubstep|chip|8 ?bit|lofi|lo-fi|electronic|digital|tr-?\d)"
_ACOUSTIC = r"(acoustic|ludwig|tama|pearl|gretsch|zildjian|sabian|paiste|brush|live|real|mic|wood|tom tom)"

# Freesound tags -> style votes / roles (used when the name is not conclusive).
_TAG_808 = {"808", "tr-808", "tr808"}
_TAG_909 = {"909", "tr-909", "tr909"}
_TAG_ELECTRONIC = {
    "electronic", "analog", "house", "techno", "synth", "dubstep", "electro", "dance", "trance", "synthetic",
    "synthesized", "synthesizer", "synthesis", "digital", "edm", "hip-hop", "hiphop", "drum-machine",
    "drums-digital", "modular", "drum-synthesis", "dnb", "drumnbass", "jungle", "hardcore", "industrial",
    "minimal", "psy", "goa", "club", "trap", "korg", "roland", "zynaddsubfx", "vst", "ableton", "8bit",
    "chiptune", "lofi", "lo-fi", "machine",
}
_TAG_ACOUSTIC = {
    "acoustic", "real", "realistic", "tama", "pearl", "mapex", "ludwig", "drumset", "drumkit", "studio", "live",
    "room", "sm57", "shure", "akg", "audix", "beyer", "electrovoice", "sticks", "maple", "artwood", "zildjian",
    "sabian", "recording", "field-recording", "vsco-2", "bateria",
}
_TAG_ROLE = {
    "kick": "kick", "kickdrum": "kick", "kick-drum": "kick", "bassdrum": "kick", "bass-drum": "kick", "bd": "kick",
    "snare": "snare", "snaredrum": "snare", "snare-drum": "snare", "hihat": "hat_closed", "hi-hat": "hat_closed",
    "hats": "hat_closed", "clap": "clap", "handclap": "clap", "crash": "crash", "ride": "ride", "tom": "tom_mid",
    "toms": "tom_mid", "rimshot": "snare", "sidestick": "rim", "shaker": "shaker", "tambourine": "tambourine",
    "cowbell": "perc", "conga": "perc", "bongo": "perc", "clave": "perc", "claves": "perc", "woodblock": "perc",
    "djembe": "perc", "tabla": "perc", "cajon": "perc",
}


def style_of(name: str, tags: list[str] | tuple = ()) -> str:
    """Style tag from a Freesound sound name, then its tags (majority vote)."""
    n = name.lower()
    if "808" in n:
        return "electronic-808"
    if "909" in n:
        return "electronic-909"
    if re.search(_ELECTRONIC, n):
        return "electronic"
    t = set(tags)
    if t & _TAG_808:
        return "electronic-808"
    if t & _TAG_909:
        return "electronic-909"
    e, a = len(t & _TAG_ELECTRONIC), len(t & _TAG_ACOUSTIC)
    if re.search(_ACOUSTIC, n):
        a += 1
    if e > a:
        return "electronic"
    if a > e:
        return "acoustic"
    return "unknown"


def role_from_tags(tags: list[str]) -> str | None:
    """Drum role when the tags name exactly one role (open hats via an 'open' tag)."""
    roles = {_TAG_ROLE[t] for t in tags if t in _TAG_ROLE}
    if roles == {"hat_closed"} and "open" in tags:
        return "hat_open"
    return roles.pop() if len(roles) == 1 else None


def load_tags(raw: str) -> dict[str, list[str]]:
    """Freesound tags per sound id from sound_info_analysis.json ({} if missing)."""
    import ast

    path = os.path.join(raw, "sound_info_analysis.json")
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        data = json.load(fh)
    out = {}
    for e in data:
        tags = e.get("tags") or []
        if isinstance(tags, str):
            try:
                tags = ast.literal_eval(tags)
            except (ValueError, SyntaxError):
                tags = []
        out[str(e["id"])] = [str(t).lower() for t in tags]
    return out


class FreesoundOneShotPack(Pack):
    """Per-sound CC0 / CC BY one-shots grouped into per-uploader kits."""

    name = "fsos"
    title = "Freesound One-Shot Percussive Sounds (Ramires et al., Zenodo 4687854)"
    licence = "per-sound"  # replaced per item from licenses.txt
    licence_url = ""
    source_url = "https://zenodo.org/records/4687854"
    attribution = "Freesound One-Shot Percussive Sounds dataset (Ramires, Chandna, Favory, Gomez, Serra, ICASSP 2020)"
    date_checked = "2026-12-19"
    use = "drum one-shots of all roles (16 kHz, many uploaders / styles)"
    approx_size_mb = 114.0
    downloads = [
        Download(
            "https://zenodo.org/api/records/4687854/files/one_shot_percussive_sounds.zip/content",
            "one_shot_percussive_sounds.zip",
            "md5:278994c2a7b92a24a4daad99f40c13db",
        ),
        Download(
            "https://zenodo.org/api/records/4687854/files/licenses.txt/content",
            "licenses.txt",
            "md5:25f95a0e38d3ac4ae868f56c378fbccb",
            extract=False,
        ),
        Download(  # Freesound tags (style hints, role fallback)
            "https://zenodo.org/api/records/4687854/files/sound_info_analysis.json/content",
            "sound_info_analysis.json",
            "md5:b51913a801bd59c2583d5f0e6f3c05b9",
            extract=False,
        ),
    ]

    def items(self, raw: str) -> Iterable[Item]:
        """One item per CC0 / CC BY sound whose name maps to a drum role."""
        with open(os.path.join(raw, "licenses.txt")) as fh:
            lic = json.load(fh)
        tags = load_tags(raw)
        base = os.path.join(raw, "x", "one_shot_percussive_sounds")
        per_kit_role: dict[tuple[str, str], int] = {}
        files = sorted(
            (os.path.join(dp, fn) for dp, _, fns in os.walk(base) for fn in fns),
            # Deterministic pseudo-random order, so the per-uploader cap below
            # keeps a spread-out subset rather than the first ids.
            key=lambda p: hashlib.md5(os.path.basename(p).encode()).hexdigest(),
        )
        for path in files:
            dp, fn = os.path.split(path)
            sid = fn.rsplit(".", 1)[0]
            meta = lic.get(sid)
            if not fn.endswith(".wav") or meta is None or meta["license"] not in _LICENCES:
                continue
            role = role_from_name(meta["name"], depth=0) or role_from_tags(tags.get(sid, []))
            if role is None:
                continue
            code, url = _LICENCES[meta["license"]]
            user = meta["username"]
            # Cap one uploader's share of a role (one big snare library
            # would otherwise dominate the snare pool).
            n = per_kit_role.get((user, role), 0)
            if n >= MAX_PER_UPLOADER_ROLE:
                continue
            per_kit_role[(user, role)] = n + 1
            yield Item(
                src=os.path.join(dp, fn),
                id=f"fsos/{sid}",
                original_file=os.path.relpath(os.path.join(dp, fn), os.path.join(raw, "x")),
                role=role,
                kit=f"fsos:{re.sub(r'[^a-z0-9]+', '-', user.lower())}",
                style=style_of(meta["name"], tags.get(sid, [])),
                max_s=1.0,
                mono=True,
                tags=["sr16k"],
                licence=code,
                licence_url=url,
                attribution=f'"{meta["name"]}" by {user} (freesound.org/s/{sid}/), {code}; via Freesound One-Shot Percussive Sounds (Ramires et al. 2020)',
                source_url=f"https://freesound.org/s/{sid}/",
            )
