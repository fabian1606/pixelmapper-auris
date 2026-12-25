"""Small drum sources: electronic one-shots and compact acoustic kits.

- Beckstrom Korg Volca Modular drum samples (archive.org, CC BY 4.0)
- Sonic Pi bundled samples (GitHub, CC0; mostly Freesound CC0 originals)
- Hydrogen kits with an explicit CC licence in drumkit.xml (Denon CRB-90
  rhythm box: CC BY-SA; rumpf analog kit: CC BY 3.0)
- AVL Drumkits (bandshed.net, CC BY-SA 3.0): five acoustic kits
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Iterable

from gen.sounds import paths
from gen.sounds.classify import role_from_name
from gen.sounds.download import USER_AGENT, download, extract
from gen.sounds.packs.base import Download, Item, Pack
from gen.sounds.packs.github import GitHubTreePack
from gen.sounds.packs.sfzpack import GM_DRUMS
from gen.sounds.packs.util import slug, walk_audio

# ── archive.org ─────────────────────────────────────────────────────────────


class ArchiveOrgPack(Pack):
    """Files of one archive.org item (md5 from the item metadata)."""

    identifier = ""

    def wanted(self, name: str) -> bool:
        return name.lower().endswith((".wav", ".flac"))

    def fetch(self, root: str | None = None) -> str:
        raw = paths.raw_dir(self.name, root)
        os.makedirs(raw, exist_ok=True)
        meta_path = os.path.join(raw, "metadata.json")
        if not os.path.exists(meta_path):
            req = urllib.request.Request(f"https://archive.org/metadata/{self.identifier}", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)
            with open(meta_path + ".tmp", "w") as fh:
                json.dump(data, fh)
            os.replace(meta_path + ".tmp", meta_path)
        with open(meta_path) as fh:
            meta = json.load(fh)
        lic = meta["metadata"].get("licenseurl", "")
        if self.licence_url.rstrip("/").split("//")[-1] not in lic:
            raise RuntimeError(f"{self.identifier}: licence changed to {lic!r}")
        for f in meta["files"]:
            if self.wanted(f["name"]):
                url = f"https://archive.org/download/{self.identifier}/{urllib.parse.quote(f['name'])}"
                download(url, os.path.join(raw, "files", f["name"]), f"md5:{f['md5']}", quiet=True)
        return raw


class VolcaModularPack(ArchiveOrgPack):
    name = "volca_modular"
    title = "Beckstrom - Korg Volca Modular drum kit samples"
    identifier = "beckstrom-volca-modular-drum-samples-1"
    licence = "CC-BY-4.0"
    licence_url = "https://creativecommons.org/licenses/by/4.0/"
    source_url = "https://archive.org/details/beckstrom-volca-modular-drum-samples-1"
    attribution = "Korg Volca Modular drum samples by Chris Beckstrom (chrisbeckstrom.com), CC BY 4.0"
    date_checked = "2026-12-19"
    use = "drums: electronic (modular synth) kick, snare, clap, hats, toms, rim, perc"
    approx_size_mb = 23.0

    def wanted(self, name: str) -> bool:
        """The item has every sound as .wav and .flac: take the WAVs only."""
        return name.lower().endswith(".wav")

    def items(self, raw: str) -> Iterable[Item]:
        for path in walk_audio(os.path.join(raw, "files"), exts=(".wav",)):
            fn = os.path.basename(path)
            if "NoisyHit" in fn:
                continue
            role = role_from_name(fn, depth=0)
            if role is None:
                continue
            yield Item(
                src=path,
                id=f"volca_modular/{slug(fn.rsplit('.', 1)[0])}",
                original_file=fn,
                role=role,
                kit="volca_modular:volca",
                style="electronic",
                max_s=4.0,
            )


# ── Sonic Pi ────────────────────────────────────────────────────────────────

# Sonic Pi sample name -> (kit, style, role).
_SP = [
    (r"^drum_(heavy_kick|bass_(hard|soft))$", "acoustic", "acoustic", "kick"),
    (r"^drum_snare_(hard|soft)$", "acoustic", "acoustic", "snare"),
    (r"^drum_tom_hi_", "acoustic", "acoustic", "tom_high"),
    (r"^drum_tom_mid_", "acoustic", "acoustic", "tom_mid"),
    (r"^drum_tom_lo_", "acoustic", "acoustic", "tom_low"),
    (r"^drum_cymbal_(closed|pedal)$", "acoustic", "acoustic", "hat_closed"),
    (r"^drum_cymbal_open$", "acoustic", "acoustic", "hat_open"),
    (r"^drum_(cymbal_(hard|soft)|splash_(hard|soft))$", "acoustic", "acoustic", "crash"),
    (r"^drum_cowbell$", "acoustic", "acoustic", "perc"),
    (r"^elec_(soft_kick|hollow_kick)$", "elec", "electronic", "kick"),
    (r"^elec_(snare|lo_snare|hi_snare|mid_snare|filt_snare)$", "elec", "electronic", "snare"),
    (r"^elec_cymbal$", "elec", "electronic", "crash"),
    (r"^elec_fuzz_tom$", "elec", "electronic", "tom_mid"),
    (r"^elec_(tick|wood|pop|triangle)$", "elec", "electronic", "perc"),
    (r"^bd_808$", "bd808", "electronic-808", "kick"),
    (r"^bd_", "mixed", "electronic", "kick"),
    (r"^sn_", "mixed", "electronic", "snare"),
    (r"^hat_", "mixed", "electronic", "hat_closed"),
    (r"^ride_", "mixed", "electronic", "ride"),
    (r"^perc_snap2?$", "mixed", "electronic", "clap"),
]


def _sonicpi_role(stem: str) -> tuple[str, str, str] | None:
    """(kit, style, role) of a Sonic Pi sample name, else None."""
    for rx, kit, style, role in _SP:
        if re.search(rx, stem):
            return kit, style, role
    return None


class SonicPiPack(GitHubTreePack):
    name = "sonicpi"
    title = "Sonic Pi bundled samples (drum subset)"
    repo = "sonic-pi-net/sonic-pi"
    commit = "7f479a73a98903887ee76e54e208d809a628daca"
    licence = "CC0-1.0"
    licence_url = "https://creativecommons.org/publicdomain/zero/1.0/"
    source_url = "https://github.com/sonic-pi-net/sonic-pi/tree/dev/etc/samples"
    attribution = "Sonic Pi samples (etc/samples, CC0; originals from freesound.org, see its README), CC0 1.0"
    date_checked = "2026-12-19"
    use = "drums: small electronic + acoustic one-shot sets (incl. bd_808)"
    approx_size_mb = 5.0

    def wanted(self, path: str) -> bool:
        stem = os.path.basename(path).rsplit(".", 1)[0]
        return path.startswith("etc/samples/") and path.endswith(".flac") and _sonicpi_role(stem) is not None

    def items(self, raw: str) -> Iterable[Item]:
        for e in sorted(self.tree(raw), key=lambda e: e["path"]):
            if not self.wanted(e["path"]):
                continue
            stem = os.path.basename(e["path"]).rsplit(".", 1)[0]
            kit, style, role = _sonicpi_role(stem)
            yield Item(
                src=os.path.join(raw, "files", e["path"]),
                id=f"sonicpi/{stem}",
                original_file=e["path"],
                role=role,
                kit=f"sonicpi:{kit}",
                style=style,
                max_s=4.0,
            )


# ── Hydrogen kits ───────────────────────────────────────────────────────────


class HydrogenKitPack(Pack):
    """One .h2drumkit (tar.gz with drumkit.xml); roles from instrument names."""

    kit = ""
    style = "electronic"
    expect_licence = ""  # substring the drumkit.xml <license> must contain

    def items(self, raw: str) -> Iterable[Item]:
        xdir = os.path.join(raw, "x")
        xml = next((os.path.join(dp, f) for dp, _, fs in os.walk(xdir) for f in fs if f == "drumkit.xml"), None)
        if xml is None:
            raise RuntimeError(f"{self.name}: drumkit.xml missing")
        text = open(xml, encoding="utf-8", errors="replace").read()
        text = re.sub(r'\sxmlns="[^"]+"', "", text, count=1)  # drop the default namespace
        root = ET.fromstring(text)
        lic = (root.findtext("license") or "").strip()
        if self.expect_licence.lower() not in lic.lower():
            raise RuntimeError(f"{self.name}: unexpected licence {lic!r}")
        base = os.path.dirname(xml)
        for inst in root.iter("instrument"):
            name = (inst.findtext("name") or "").strip()
            role = role_from_name(name, depth=0)
            if role is None:
                continue
            layers = [ly.findtext("filename") for ly in inst.iter("layer") if ly.findtext("filename")]
            layers = layers or [inst.findtext("filename")] if inst.findtext("filename") else layers
            for li, fn in enumerate(layers):
                path = os.path.join(base, fn)
                if not os.path.exists(path):
                    continue
                yield Item(
                    src=path,
                    id=f"{self.name}/{slug(name)}-l{li}",
                    original_file=os.path.relpath(path, xdir),
                    role=role,
                    kit=f"{self.name}:{self.kit}",
                    style=self.style,
                    velocity_layer=li,
                    n_velocity_layers=len(layers),
                    max_s=4.0,
                    tags=[f"instrument:{name}"],
                )


class DenonCRB90Pack(HydrogenKitPack):
    name = "h2_denon_crb90"
    title = "Hydrogen kit: Denon CRB-90 rhythm box"
    licence = "CC-BY-SA-3.0"
    licence_url = "https://creativecommons.org/licenses/by-sa/3.0/"
    source_url = "http://hydro.smoors.de/Denon%20CRB-90.h2drumkit"
    attribution = "Denon CRB-90 Hydrogen drumkit (samples of the original Denon CRB-90 rhythm box), CC BY-SA"
    date_checked = "2026-12-19"
    use = "drums: vintage analog rhythm box"
    approx_size_mb = 0.3
    kit = "denon-crb90"
    style = "electronic-vintage"
    expect_licence = "cc-by-sa"
    downloads = [Download("http://hydro.smoors.de/Denon%20CRB-90.h2drumkit", "denon_crb90.tar.gz")]


class RumpfKitPack(HydrogenKitPack):
    name = "h2_rumpf"
    title = "Hydrogen kit: rumpf_kit_z01 (analog samples)"
    licence = "CC-BY-3.0"
    licence_url = "https://creativecommons.org/licenses/by/3.0/"
    source_url = "http://hydro.smoors.de/rumpf_kit_z01_h2.h2drumkit"
    attribution = "rumpf_kit_z01 Hydrogen drumkit (analog samples), CC BY 3.0"
    date_checked = "2026-12-19"
    use = "drums: analog electronic kit"
    approx_size_mb = 7.4
    kit = "rumpf"
    style = "electronic"
    expect_licence = "creativecommons.org/licenses/by/3.0"
    downloads = [Download("http://hydro.smoors.de/rumpf_kit_z01_h2.h2drumkit", "rumpf.tar.gz")]


# ── AVL Drumkits ────────────────────────────────────────────────────────────

_AVL = ["BLACK_PEARL_2023_repack", "BLONDE_BOP_SFZ", "BLONDE_BOP_HR_SFZ", "BUSKMANS_HOLIDAY_SFZ", "RED_ZEPPELIN_2023_repack"]


class AVLDrumkitsPack(Pack):
    """AVL Drumkits SFZ zips: files '<GM note>-<description>-<layer>.wav'."""

    name = "avl_drumkits"
    title = "AVL Drumkits (Glen MacArthur, bandshed.net)"
    licence = "CC-BY-SA-3.0"
    licence_url = "https://creativecommons.org/licenses/by-sa/3.0/"
    source_url = "https://www.bandshed.net/avldrumkits/"
    attribution = "AVL Drumkits by Glen MacArthur (bandshed.net), CC BY-SA 3.0"
    date_checked = "2026-12-19"
    use = "drums: five acoustic kits with 5-10 velocity layers"
    approx_size_mb = 90.0
    downloads = [Download(f"https://www.bandshed.net/sounds/AVLDrumkits_SFZ/{k}.zip", f"{k}.zip") for k in _AVL]

    def items(self, raw: str) -> Iterable[Item]:
        for k in _AVL:
            files = walk_audio(os.path.join(raw, "x", k))
            groups: dict[str, list[tuple[int, str]]] = {}
            for path in files:
                m = re.match(r"^(\d+)-(.+)-(\d+)$", os.path.basename(path).rsplit(".", 1)[0])
                if not m:
                    continue
                groups.setdefault(f"{m.group(1)}-{m.group(2)}", []).append((int(m.group(3)), path))
            kit = slug(k.replace("_SFZ", "").replace("_2023_repack", ""))
            for key, layers in sorted(groups.items()):
                note, desc = key.split("-", 1)
                role = role_from_name(desc, depth=0) or GM_DRUMS.get(int(note))
                if role is None or re.search(r"(?i)(stickclick|brush|roll|choke|mute)", desc):
                    continue
                layers.sort()
                for li, (_, path) in enumerate(layers):
                    yield Item(
                        src=path,
                        id=f"avl_drumkits/{kit}/{slug(key)}-v{li}",
                        original_file=os.path.relpath(path, os.path.join(raw, "x")),
                        role=role,
                        kit=f"avl_drumkits:{kit}",
                        style="acoustic",
                        velocity_layer=li,
                        n_velocity_layers=len(layers),
                        max_s=6.0 if role in ("crash", "ride", "hat_open") else 3.0,
                        tags=[f"gm_note:{note}"],
                    )
