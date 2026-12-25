"""VCSL — Versilian Community Sample Library (CC0), selected instruments.

Pitched: pianos, harpsichords, organs, FM keys (TX81Z), saxophones,
harmonica, recorders, harps, plucked idiophones, mallets (sustain samples
only, first round robin). Percussion: kit-like hits (snares, toms, hi-hat,
cymbals, claps, shakers, tambourines, hand percussion) as one acoustic kit
"vcsl:perc" (no kick: VCSL only has a concert bass drum).
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Iterable

from gen.sounds.packs.base import Item
from gen.sounds.packs.github import GitHubTreePack
from gen.sounds.packs.util import dense_layers, find_dynamic, find_int_tag, find_note, slug

# Pitched instruments: repo dir -> (family, style, max seconds, path filter regex).
_PITCHED: dict[str, tuple[str, str, float, str]] = {
    "Chordophones/Zithers/Grand Piano, Kawai": ("piano", "acoustic", 8.0, r"^Sustains/"),
    "Chordophones/Zithers/Upright Piano, Yamaha": ("piano", "acoustic", 8.0, r"^Sustains/"),
    "Chordophones/Zithers/Harpsichord, French": ("harpsichord", "acoustic", 6.0, r"^Sustains/"),
    "Chordophones/Zithers/Harpsichord, Flemish": ("harpsichord", "acoustic", 6.0, r"^Sustains/"),
    "Aerophones/Edge-blown Aerophones/Pipe Organ": ("organ", "acoustic", 6.0, r"^(Loud Pedal|Quiet|Loud)[^/]*/"),
    "Aerophones/Edge-blown Aerophones/Renaissance Organ": ("organ", "acoustic", 6.0, r"^(Full|8')/"),
    "Electrophones/TX81Z/FM Piano": ("epiano", "fm", 6.0, r"."),
    "Electrophones/TX81Z/Piano 1": ("epiano", "fm", 6.0, r"."),
    "Electrophones/TX81Z/Clavisynth": ("clav", "fm", 4.0, r"."),
    "Aerophones/Reed Aerophones/Tenor Saxophone": ("reed", "acoustic", 6.0, r"^Non-Vibrato/"),
    "Aerophones/Reed Aerophones/Saxello": ("reed", "acoustic", 6.0, r"^Non-Vibrato/"),
    "Aerophones/Free Aerophones/Harmonica-Hohner-Super64": ("reed", "acoustic", 6.0, r"^Sustains/Normal/"),
    "Aerophones/Edge-blown Aerophones/Baroque Alto Recorder": ("flute", "acoustic", 6.0, r"^Sustain/"),
    "Aerophones/Edge-blown Aerophones/Baroque Tenor Recorder": ("flute", "acoustic", 6.0, r"^Sustain/"),
    "Chordophones/Composite Chordophones/Concert Harp": ("harp", "acoustic", 6.0, r"."),
    "Chordophones/Composite Chordophones/Folk Harp": ("harp", "acoustic", 6.0, r"."),
    "Chordophones/Composite Chordophones/Strumstick": ("pluck", "acoustic", 6.0, r"."),
    "Idiophones/Plucked Idiophones/Kalimba, Tanzania": ("pluck", "acoustic", 4.0, r"."),
    "Idiophones/Struck Idiophones/Vibraphone": ("mallet", "acoustic", 6.0, r"^(Hard|Medium|Soft)"),
    "Idiophones/Struck Idiophones/Marimba": ("mallet", "acoustic", 4.0, r"."),
    "Idiophones/Struck Idiophones/Xylophone": ("mallet", "acoustic", 3.0, r"^Hard"),
    "Idiophones/Struck Idiophones/Glockenspiel": ("mallet", "acoustic", 4.0, r"."),
    "Idiophones/Struck Idiophones/Balafon": ("mallet", "acoustic", 3.0, r"^Hard"),
    "Idiophones/Struck Idiophones/Tubular Bells 2": ("mallet", "acoustic", 6.0, r"."),
}

# Sub-folders that do not distinguish timbres (articulation filter only).
_PLAIN_SUBDIRS = {"", "Sustains", "Sus", "Sustain", "Non-Vibrato", "Finger", "Sustains/Normal"}

# Percussion: (repo dir regex, file-name regex, role). First match wins.
_PERC: list[tuple[str, str, str]] = [
    (r"Snare Drum, Modern \d$", r"_HitSN_", "snare"),  # HitNS = snares off (tom-like)
    (r"Snare Drum, Modern \d$", r"_rim", "rim"),
    (r"Snare Drum, Rope Tension$", r"_(sn|nosn)_Main", "snare"),
    (r"Snare Drum, Rope Tension$", r"_stick_", "rim"),
    (r"Legacy Snares/(OldSnare|drum\d)$", r"^snare\d?_(rimshot_)?(p+|mp|mf|f+)\d*(_rr\d)?\.", "snare"),
    (r"Tom 1/Stick$", r"^TomH_HitS", "tom_high"),
    (r"Tom 2/Stick$", r"^TomL_HitS", "tom_low"),
    (r"Legacy Toms/tenor_higher$", r".", "tom_mid"),
    (r"Legacy Toms/tenor_lower$", r".", "tom_low"),
    (r"Hi-Hat Cymbal$", r"_(Close|HitC|Pedal|Foot)", "hat_closed"),
    (r"Hi-Hat Cymbal$", r"_(HitO|HitLoose)", "hat_open"),
    (r"Clash Cymbals \d$", r"_(f|ff|fff|mf)\d", "crash"),
    (r"Claps$", r".", "clap"),
    (r"Shaker, Small$", r".", "shaker"),
    (r"Shaker, Large$", r"_(Hit|Shake)", "shaker"),
    (r"Tambourine \d$", r"_(Hit|Shake)", "tambourine"),
    (r"Tambourine \d - Legacy$", r"(_rr\d|_up_|_down_)", "tambourine"),
    (r"(Cowbells|Claves|Agogo Bells|Woodblock|Cajon|Slit Drum)$", r"^(?!Legacy/)", "perc"),
    (r"(Bongos|Conga|Darbuka|Frame Drum)$", r"(Hit|_hit)", "perc"),
    (r"Triangles$", r"^Triangle\d_Hit", "perc"),
]


class VcslPack(GitHubTreePack):
    """Selected VCSL instruments, downloaded file by file at a pinned commit."""

    name = "vcsl"
    title = "Versilian Community Sample Library (selection)"
    repo = "sgossner/VCSL"
    commit = "c1ea7bcc3c7309650ab0da9d15c9cd1fbc4a4c7e"
    licence = "CC0-1.0"
    licence_url = "https://creativecommons.org/publicdomain/zero/1.0/"
    source_url = "https://github.com/sgossner/VCSL"
    attribution = "Versilian Community Sample Library (VCSL) by Versilian Studios LLC, CC0 1.0"
    date_checked = "2026-12-19"
    use = "pitched keys/organ/reed/flute/harp/mallets; orchestral-style percussion (snare, toms, hat, cymbals, hand perc)"
    approx_size_mb = 2500.0
    pitched_table = _PITCHED
    perc_table = _PERC
    plain_subdirs = _PLAIN_SUBDIRS

    def _perc_role(self, path: str) -> str | None:
        """Drum role of a percussion file, or None when not used."""
        d, f = os.path.dirname(path), os.path.basename(path)
        if re.search(r"(roll|scrape|rub|bow|cresc|_rel)", f, re.IGNORECASE):
            return None
        for drx, frx, role in self.perc_table:
            if re.search(drx, d) and re.search(frx, f):
                return role
        return None

    def _pitched_dir(self, path: str) -> str | None:
        """Instrument dir of a pitched file (only sustain samples), else None."""
        for d, (_, _, _, frx) in self.pitched_table.items():
            if path.startswith(d + "/"):
                rel = path[len(d) + 1 :]
                if not re.search(frx, rel) or re.search(r"(_rel|Rel_|release)", rel, re.IGNORECASE):
                    return None
                rr = find_int_tag(os.path.basename(rel).rsplit(".", 1)[0], ("rr", "RR", "r"))
                if rr not in (None, 1):  # first round robin only for pitched instruments
                    return None
                return d
        return None

    def wanted(self, path: str) -> bool:
        """Audio files of the selected instruments / percussion."""
        if not path.lower().endswith(".wav"):
            return False
        return self._pitched_dir(path) is not None or self._perc_role(path) is not None

    def items(self, raw: str) -> Iterable[Item]:
        """Pitched zones (with note / velocity from names) and percussion hits."""
        files = sorted(e["path"] for e in self.tree(raw) if self.wanted(e["path"]))
        by_inst: dict[tuple[str, str], list[str]] = defaultdict(list)
        for p in files:
            d = self._pitched_dir(p)
            if d:
                # Sub-folders are stops / mallets / registers: one instrument each.
                sub = os.path.dirname(p[len(d) + 1 :])
                sub = "" if sub in self.plain_subdirs else sub
                by_inst[(d, sub)].append(p)
                continue
            role = self._perc_role(p)
            stem = os.path.basename(p).rsplit(".", 1)[0]
            vel = find_int_tag(stem, ("v", "vl"))
            yield Item(
                src=os.path.join(raw, "files", p),
                id=f"{self.name}/perc/{slug(os.path.dirname(p).split('/')[-1])}/{slug(stem)}",
                original_file=p,
                role=role,
                kit=f"{self.name}:perc",
                style="acoustic",
                velocity_layer=None if vel is None else vel - 1,
                max_s=6.0 if role == "crash" else 3.0,
            )
        for (d, sub), paths in sorted(by_inst.items()):
            family, style, max_s, _ = self.pitched_table[d]
            inst = f"{self.name}/" + slug(d.split("/")[-1]) + (f"-{slug(sub)}" if sub else "")
            raw_vel = {}
            for p in paths:
                stem = os.path.basename(p).rsplit(".", 1)[0]
                v = find_int_tag(stem, ("vl", "v"))
                raw_vel[p] = v if v is not None else find_dynamic(stem) if find_dynamic(stem) is not None else 0
            layers = dense_layers(list(raw_vel.values()))
            for p in paths:
                stem = os.path.basename(p).rsplit(".", 1)[0]
                midi = find_note(stem)
                if midi is None:
                    continue
                yield Item(
                    src=os.path.join(raw, "files", p),
                    id=f"{inst}/{slug(stem)}",
                    original_file=p,
                    role="pitched",
                    style=style,
                    family=family,
                    instrument=inst,
                    pitch_midi=midi,
                    velocity_layer=layers[raw_vel[p]],
                    n_velocity_layers=len(layers),
                    max_s=max_s,
                )


# ── VSCO-2 Community Edition ────────────────────────────────────────────────

_VSCO_PITCHED: dict[str, tuple[str, str, float, str]] = {
    "Strings/Violin Section": ("strings", "acoustic", 6.0, r"^susVib/"),
    "Strings/Viola Section": ("strings", "acoustic", 6.0, r"^susvib/"),
    "Strings/Cello Section": ("strings", "acoustic", 6.0, r"^(susvib|pizzT)/"),
    "Strings/Solo Contrabass": ("bass", "acoustic", 5.0, r"^Pizz/"),
    "Brass/F Horn": ("brass", "acoustic", 6.0, r"^sus/"),
    "Brass/Tenor Trombone": ("brass", "acoustic", 6.0, r"^sus/"),
    "Brass/Trumpet": ("brass", "acoustic", 6.0, r"^(sus|stac)/"),
    "Brass/Tuba": ("brass", "acoustic", 6.0, r"^sus/"),
    "Woodwinds/Flute": ("flute", "acoustic", 6.0, r"^susNV/"),
    "Woodwinds/Clarinet": ("reed", "acoustic", 6.0, r"^susLong/"),
    "Woodwinds/Oboe": ("reed", "acoustic", 6.0, r"^Sus/"),
}


class VscoPack(VcslPack):
    """VSCO-2 CE strings, brass and woodwinds (sustains; pizzicato; trumpet staccato)."""

    name = "vsco2"
    title = "VSCO-2 Community Edition (strings, brass, woodwinds)"
    repo = "sgossner/VSCO-2-CE"
    commit = "440300901dfe9275fd84e0b7763af1f8443ae62e"
    source_url = "https://github.com/sgossner/VSCO-2-CE"
    attribution = "Versilian Studios Chamber Orchestra 2 Community Edition (VSCO-2-CE) by Versilian Studios LLC, CC0 1.0"
    use = "strings (sections, cello pizz), contrabass pizz (bass), brass, flute, clarinet, oboe"
    approx_size_mb = 800.0
    pitched_table = _VSCO_PITCHED
    perc_table: list = []
    plain_subdirs = {"", "susVib", "susvib", "sus", "susNV", "susLong", "Sus", "Pizz"}
