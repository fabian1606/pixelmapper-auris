"""DrumGizmo kits (drumgizmo.org, CC BY 4.0): multichannel acoustic drum hits.

Each instrument has an XML file listing its hits (`<sample power=...>`) and,
per hit, one multichannel WAV (one channel per microphone). We pick a few
hits per instrument spread over the `power` range (= velocity layers) and
mix all microphone channels down to stereo (ambience / overhead L/R panned,
close mics centred). Only the chosen files are fetched (HTTP Range).
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from typing import Iterable

from gen.sounds import paths
from gen.sounds.packs.base import Item, Pack
from gen.sounds.remote_zip import extract_members, list_members


def _pan(channel: str) -> float:
    """Pan of a microphone channel: only room / overhead pairs are spread."""
    if not re.match(r"(?i)(amb|oh|over|room)", channel):
        return 0.0
    if re.search(r"(L|_l|-l|left|Left)$", channel):
        return -0.8
    if re.search(r"(R|_r|-r|right|Right)$", channel):
        return 0.8
    return 0.0


def parse_instrument(xml_path: str) -> list[dict]:
    """Hits of one DrumGizmo instrument: [{power, file, channels: [(name, idx0)]}]."""
    root = ET.parse(xml_path).getroot()
    hits = []
    for s in root.iter("sample"):
        files = {}
        for af in s.iter("audiofile"):
            f = af.get("file")
            files.setdefault(f, []).append((af.get("channel", ""), int(af.get("filechannel", "1")) - 1))
        if len(files) != 1:
            continue  # all DrumGizmo kits used here store one multichannel file per hit
        (f, chans), = files.items()
        hits.append({"power": float(s.get("power", 0) or 0), "file": f, "channels": chans})
    return sorted(hits, key=lambda h: h["power"])


class DrumGizmoPack(Pack):
    """Base: subclasses set `zip_url`, `kit` and `roles` (instrument regex -> role)."""

    licence = "CC-BY-4.0"
    licence_url = "https://creativecommons.org/licenses/by/4.0/"
    date_checked = "2026-12-19"
    zip_url = ""
    kit = ""
    style = "acoustic"
    roles: list[tuple[str, str | None]] = []  # first match wins; role None = skip
    per_instrument = 5  # hits kept per instrument (spread over power)

    def role_of(self, xml_rel: str) -> str | None:
        """Drum role of an instrument XML path (None = not used)."""
        name = os.path.splitext(os.path.basename(xml_rel))[0]
        for rx, role in self.roles:
            if re.search(rx, name, re.IGNORECASE):
                return role
        return None

    def _instrument_xmls(self, names: list[str]) -> list[str]:
        """Instrument XML members (not kit / midimap XMLs) with a role."""
        out = []
        for n in names:
            if n.endswith(".xml") and "midimap" not in n.lower() and self.role_of(n):
                out.append(n)
        return sorted(out)

    def _chosen(self, xdir: str, xmls: list[str]) -> list[tuple[str, str, int, int, dict]]:
        """(xml, role, layer, n_layers, hit) for the selected hits of every instrument."""
        out = []
        for x in xmls:
            path = os.path.join(xdir, x)
            if not os.path.exists(path):
                continue
            try:
                hits = parse_instrument(path)
            except ET.ParseError:
                continue  # kit-level XML without samples
            if not hits:
                continue
            k = min(self.per_instrument, len(hits))
            idx = sorted({round(i * (len(hits) - 1) / max(1, k - 1)) for i in range(k)})
            for layer, i in enumerate(idx):
                out.append((x, self.role_of(x), layer, len(idx), hits[i]))
        return out

    def fetch(self, root: str | None = None) -> str:
        """Instrument XMLs first, then only the WAVs of the chosen hits."""
        raw = paths.raw_dir(self.name, root)
        xdir = os.path.join(raw, "x")
        names = [i.filename for i in list_members(self.zip_url) if not i.is_dir()]
        xmls = self._instrument_xmls(names)
        extract_members(self.zip_url, xdir, lambda n: n in set(xmls))
        want = {os.path.normpath(os.path.join(os.path.dirname(x), h["file"])) for x, _, _, _, h in self._chosen(xdir, xmls)}
        print(f"[{self.name}] {len(want)} hit files selected", flush=True)
        extract_members(self.zip_url, xdir, lambda n: os.path.normpath(n) in want)
        with open(os.path.join(raw, "members.txt"), "w") as fh:
            fh.write("\n".join(names))
        return raw

    def items(self, raw: str) -> Iterable[Item]:
        """One stereo mixdown per chosen hit."""
        with open(os.path.join(raw, "members.txt")) as fh:
            names = fh.read().split("\n")
        xdir = os.path.join(raw, "x")
        for x, role, layer, n, hit in self._chosen(xdir, self._instrument_xmls(names)):
            wav = os.path.normpath(os.path.join(xdir, os.path.dirname(x), hit["file"]))
            if not os.path.exists(wav):
                continue
            inst = re.sub(r"[^a-z0-9]+", "-", os.path.splitext(os.path.basename(x))[0].lower()).strip("-")
            mix = [(wav, idx, 1.0, _pan(ch)) for ch, idx in hit["channels"]]
            yield Item(
                src=wav,
                id=f"{self.name}/{inst}-v{layer}",
                original_file=os.path.relpath(wav, xdir),
                role=role,
                kit=f"{self.name}:{self.kit}",
                style=self.style,
                velocity_layer=layer,
                n_velocity_layers=n,
                max_s=6.0 if role in ("crash", "ride", "hat_open") else 3.0,
                mix=mix,
                tags=[f"mics:{len(mix)}", f"power:{hit['power']:.4g}", f"instrument:{inst}"],
            )


class DRSKitPack(DrumGizmoPack):
    name = "dg_drskit"
    title = "DrumGizmo DRSKit 2.1"
    zip_url = "https://drumgizmo.org/kits/DRSKit/DRSKit2_1.zip"
    source_url = "https://drumgizmo.org/wiki/doku.php?id=kits:drskit"
    attribution = "DRSKit by DrumGizmo.org, CC BY 4.0"
    use = "drums: acoustic jazz/rock kit, 13 mics mixed down"
    approx_size_mb = 2800.0
    kit = "drskit"
    roles = [
        (r"whisker|chain|rest", None),
        (r"^Kdrum", "kick"), (r"^Snare_rim$", "rim"), (r"^Snare$", "snare"),
        (r"^Tom1$", "tom_high"), (r"^Tom2$", "tom_mid"), (r"^Tom3$", "tom_low"),
        (r"^Hihat_(closed|closed_shank|foot)$", "hat_closed"), (r"^Hihat_(open|open_tip|semi_open)$", "hat_open"),
        (r"^Ride_(tip|shank|tip_bell|shank_bell)$", "ride"), (r"^Crash_(left|right)_(tip|shank)$", "crash"),
    ]


class MuldjordKitPack(DrumGizmoPack):
    name = "dg_muldjord"
    title = "DrumGizmo MuldjordKit 3"
    zip_url = "https://drumgizmo.org/kits/MuldjordKit/MuldjordKit3.zip"
    source_url = "https://drumgizmo.org/wiki/doku.php?id=kits:muldjordkit"
    attribution = "MuldjordKit by Lars Muldjord / DrumGizmo.org, CC BY 4.0 (drum samples provided by DrumGizmo.org)"
    use = "drums: acoustic Tama Superstar kit, 16 mics mixed down"
    approx_size_mb = 2540.0
    kit = "muldjord"
    per_instrument = 4
    roles = [
        (r"rest", None), (r"^Kdrum", "kick"), (r"^Snare$", "snare"),
        (r"^Tom1$", "tom_high"), (r"^Tom2$", "tom_mid"), (r"^Tom[34]$", "tom_low"),
        (r"^HihatClosed$", "hat_closed"), (r"^HihatOpen$", "hat_open"),
        (r"^Ride", "ride"), (r"^(Crash|China)", "crash"),
    ]


class ShittyKitPack(DrumGizmoPack):
    name = "dg_shittykit"
    title = "DrumGizmo ShittyKit 1.2"
    zip_url = "https://drumgizmo.org/kits/ShittyKit/ShittyKit1_2.zip"
    source_url = "https://drumgizmo.org/wiki/doku.php?id=kits:shittykit"
    attribution = "ShittyKit by DrumGizmo.org, CC BY 4.0"
    use = "drums: cheap acoustic kit, 8 mics mixed down"
    approx_size_mb = 370.0
    kit = "shittykit"
    style = "lofi"
    roles = [
        (r"^kick$", "kick"), (r"RmClk", "rim"), (r"^snare", "snare"),
        (r"^Tom-", "tom_mid"), (r"^Floor-", "tom_low"),
        (r"^HH-(closed|pdl)$", "hat_closed"), (r"^HH-open$", "hat_open"),
        (r"^Ride", "ride"), (r"^Crash", "crash"),
    ]


class SommerhackPack(DrumGizmoPack):
    name = "dg_sommerhack"
    title = "DrumGizmo Sommerhack 2016 kit (found objects)"
    zip_url = "http://www.drumgizmo.org/kits/sommerhack-kit.zip"
    source_url = "https://drumgizmo.org/wiki/doku.php?id=kits:sommerhack-kit"
    attribution = "Sommerhack 2016 kit by DrumGizmo.org, CC BY 4.0"
    use = "drums: claps, snaps and found-object percussion (2 mics)"
    approx_size_mb = 12.0
    kit = "sommerhack"
    style = "found"
    per_instrument = 8
    roles = [(r"^clap$", "clap"), (r"^snap$", "clap"), (r"^(cup|mug|glass|log|chair|camera)$", "perc")]
