"""Downloaded-archive piano/guitar/bass packs: FreePats (freepats.zenvoid.org)
CC0 instruments (SFZ + FLAC in 7z archives) and Salamander Grand Piano V3.

Electric guitar FSBS (Fender, direct input), Yamaha RBX bass (finger and
picked), Spanish classical guitar, old upright piano FB. All are published
under CC0 1.0 (FreePats pages / GitHub repo licence, checked 2026-12-19).
"""

from __future__ import annotations

import os
import re
from typing import Iterable

from gen.sounds.packs.base import Download, Item, Pack
from gen.sounds.packs.sfzpack import SfzArchivePack, SfzSpec
from gen.sounds.packs.util import note_to_midi, walk_audio

_GH = "https://github.com/freepats"


class _FreePats(SfzArchivePack):
    licence = "CC0-1.0"
    licence_url = "https://creativecommons.org/publicdomain/zero/1.0/"
    date_checked = "2026-12-19"

    @property
    def attribution(self) -> str:  # type: ignore[override]
        return f"{self.title} (FreePats project, freepats.zenvoid.org), CC0 1.0"


class FreePatsGuitarPack(_FreePats):
    name = "fp_guitars"
    title = "FreePats electric guitar FSBS (direct) + Spanish classical guitar"
    source_url = "https://freepats.zenvoid.org/ElectricGuitar/clean-electric-guitar.html"
    use = "guitar: electric guitar DI (Fender), nylon classical guitar"
    approx_size_mb = 82.0
    downloads = [
        Download(f"{_GH}/electric-guitar-FSBS-direct/releases/download/2022-09-11/EGuitarFSBS-direct-SFZ%2BFLAC-20220911.7z",
                 "EGuitarFSBS.7z", "sha256:7ab2a4551bb8847342d6fd10cc56e0642fcaf43f3be8d665269c4dc9bfbbd599"),
        Download("https://freepats.zenvoid.org/Guitar/SpanishClassicalGuitar/SpanishClassicalGuitar-SFZ+FLAC-20190618.7z",
                 "SpanishClassicalGuitar.7z"),
    ]
    specs = [
        SfzSpec("EGuitarFSBS/*.sfz", family="guitar", name="fsbs-electric-di", style="electric-di", max_s=5.0),
        SfzSpec("SpanishClassicalGuitar/*.sfz", family="guitar", name="spanish-classical", style="acoustic", max_s=5.0),
    ]


class FreePatsBassPack(_FreePats):
    name = "fp_bass_yr"
    title = "FreePats Yamaha RBX electric bass (finger + picked)"
    source_url = "https://freepats.zenvoid.org/ElectricGuitar/clean-electric-bass.html"
    use = "bass: electric bass, finger and pick"
    approx_size_mb = 6.0
    downloads = [
        Download(f"{_GH}/electric-bass-YR/releases/download/2019-09-30/FingerBassYR-SFZ%2BFLAC-20190930.7z", "FingerBassYR.7z"),
        Download(f"{_GH}/electric-bass-YR/releases/download/2019-09-30/PickedBassYR-SFZ%2BFLAC-20190930.7z", "PickedBassYR.7z"),
    ]
    specs = [
        SfzSpec("FingerBassYR/*.sfz", family="bass", name="finger-bass-yr", style="electric", max_s=5.0),
        SfzSpec("PickedBassYR/*.sfz", family="bass", name="picked-bass-yr", style="electric", max_s=5.0),
    ]


class FreePatsOldPianoPack(_FreePats):
    name = "fp_oldpiano"
    title = "FreePats Old Piano FB (honky-tonk upright)"
    source_url = "https://freepats.zenvoid.org/Piano/honky-tonk-piano.html"
    use = "piano: old / honky-tonk upright"
    approx_size_mb = 36.0
    downloads = [Download(f"{_GH}/old-piano-FB/releases/download/2020-04-01/PianoFB-SFZ%2BFLAC-20200401.7z", "PianoFB.7z")]
    specs = [SfzSpec("PianoFB/*.sfz", family="piano", name="old-piano-fb", style="acoustic", max_s=8.0)]


# ── Salamander Grand Piano V3 (archive.org) ─────────────────────────────────


class SalamanderPianoPack(Pack):
    """Yamaha C5 grand, 44.1 kHz/16 bit, every minor third; 4 of 16 velocity layers kept."""

    name = "salamander_piano"
    title = "Salamander Grand Piano V3 (Alexander Holm)"
    licence = "CC-BY-3.0"
    licence_url = "https://creativecommons.org/licenses/by/3.0/"
    source_url = "https://archive.org/details/SalamanderGrandPianoV3"
    attribution = "Salamander Grand Piano V3 by Alexander Holm, CC BY 3.0"
    date_checked = "2026-12-19"
    use = "piano: concert grand (Yamaha C5)"
    approx_size_mb = 489.0
    keep_layers = (4, 8, 12, 16)
    downloads = [
        Download("https://archive.org/download/SalamanderGrandPianoV3/SalamanderGrandPianoV3_44.1khz16bit.tar.bz2",
                 "SalamanderGrandPianoV3.tar.bz2", "md5:bf8a7782f4e995a7beecd1e9110bb16f"),
    ]

    def fetch(self, root: str | None = None) -> str:
        """Download the tarball, extract only the kept velocity layers."""
        from gen.sounds import paths
        from gen.sounds.download import download, extract

        raw = paths.raw_dir(self.name, root)
        dest = download(self.downloads[0].url, os.path.join(raw, self.downloads[0].filename), self.downloads[0].checksum)
        extract(dest, os.path.join(raw, "x", "salamander"), members=self._keep)
        return raw

    def _keep(self, name: str) -> bool:
        m = _SAL_RX.match(os.path.basename(name))
        return bool(m) and int(m.group(3)) in self.keep_layers

    def items(self, raw: str) -> Iterable[Item]:
        for path in walk_audio(os.path.join(raw, "x", "salamander")):
            m = _SAL_RX.match(os.path.basename(path))
            if not m or int(m.group(3)) not in self.keep_layers:
                continue
            note, octave, layer = m.group(1), int(m.group(2)), int(m.group(3))
            midi = note_to_midi(note[0], "#" if len(note) > 1 else None, octave)
            vl = self.keep_layers.index(layer)
            yield Item(
                src=path,
                id=f"salamander_piano/c5/{midi:03d}-v{vl}",
                original_file=os.path.relpath(path, os.path.join(raw, "x")),
                role="pitched",
                style="acoustic",
                family="piano",
                instrument="salamander_piano/yamaha-c5",
                pitch_midi=midi,
                velocity_layer=vl,
                n_velocity_layers=len(self.keep_layers),
                max_s=8.0,
            )


# Salamander names: "A0v1.wav", "D#4v16.wav" (note, octave, velocity layer 1..16).
_SAL_RX = re.compile(r"^([A-G]#?)(\d)v(\d+)\.(wav|flac)$")
