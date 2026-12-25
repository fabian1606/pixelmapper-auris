"""Karoryfer Samples libraries (CC0, via the sfzinstruments GitHub org).

Each library's LICENSE file and Karoryfer's free-samples page state CC0;
some older READMEs still say "royalty-free", the LICENSE file governs.
Only the samples referenced by the chosen SFZ programs are downloaded
(HTTP Range on the release zip, see `remote_zip`).
"""

from __future__ import annotations

from gen.sounds.packs.sfzpack import SfzSpec, SfzZipPack

_GH = "https://github.com/sfzinstruments"


class _Karoryfer(SfzZipPack):
    """Common licence metadata of the Karoryfer packs."""

    licence = "CC0-1.0"
    licence_url = "https://creativecommons.org/publicdomain/zero/1.0/"
    date_checked = "2026-12-19"

    @property
    def attribution(self) -> str:  # type: ignore[override]
        return f"{self.title} by Karoryfer Samples (karoryfer.com), CC0 1.0"


class GrowlybassPack(_Karoryfer):
    name = "kar_growlybass"
    title = "Karoryfer Growlybass"
    zip_url = f"{_GH}/karoryfer.growlybass/releases/download/v1.002/Karoryfer.Growlybass.v1.002.zip"
    source_url = f"{_GH}/karoryfer.growlybass"
    use = "bass: electric bass (sustain)"
    approx_size_mb = 167.0
    specs = [SfzSpec("Growlybass/growlybass_clean.sfz", family="bass", name="growlybass", max_s=5.0)]


class SwagbassPack(_Karoryfer):
    name = "kar_swagbass"
    title = "Karoryfer Swagbass"
    zip_url = f"{_GH}/karoryfer.swagbass/releases/download/v1.001/Karoryfer.Swagbass.v1.001.zip"
    source_url = f"{_GH}/karoryfer.swagbass"
    use = "bass: electric bass"
    approx_size_mb = 145.0
    specs = [SfzSpec("Swagbass/swagbass_clean.sfz", family="bass", name="swagbass", max_s=5.0)]


class BlackAndBlueBassesPack(_Karoryfer):
    name = "kar_bbbasses"
    title = "Karoryfer Black And Blue Basses"
    zip_url = f"{_GH}/karoryfer.black-and-blue-basses/releases/download/v1.002/Black_And_Blue_Basses_1002.zip"
    source_url = f"{_GH}/karoryfer.black-and-blue-basses"
    use = "bass: two 5-string electric basses (finger / pluck)"
    approx_size_mb = 1009.0
    specs = [
        SfzSpec("Programs/05-darkblack_pluck.sfz", family="bass", name="darkblack-pluck", max_s=5.0),
        SfzSpec("Programs/04-babyblue_warm.sfz", family="bass", name="babyblue", max_s=5.0),
    ]


class EmilyguitarPack(_Karoryfer):
    name = "kar_emilyguitar"
    title = "Karoryfer Emilyguitar"
    zip_url = f"{_GH}/karoryfer.emilyguitar/releases/download/v1.001/Karoryfer.Emilyguitar.v1.001.zip"
    source_url = f"{_GH}/karoryfer.emilyguitar"
    use = "guitar: electric guitar, direct recording"
    approx_size_mb = 103.0
    specs = [SfzSpec("Emilyguitar/emily_basic.sfz", family="guitar", name="emilyguitar", style="electric-di", max_s=5.0)]


class BlackAndGreenGuitarsPack(_Karoryfer):
    name = "kar_bgguitars"
    title = "Karoryfer Black And Green Guitars"
    zip_url = f"{_GH}/karoryfer.black-and-green-guitars/releases/download/v1.000/Karoryfer_Black_And_Green_Guitars_1000.zip"
    source_url = f"{_GH}/karoryfer.black-and-green-guitars"
    use = "guitar: two hollow-body electric guitars (ordinario)"
    approx_size_mb = 482.0
    specs = [
        SfzSpec("Programs/04-green_twang.sfz", family="guitar", name="green", style="electric-di", max_s=5.0),
        SfzSpec("Programs/07-black_twang.sfz", family="guitar", name="black", style="electric-di", max_s=5.0),
    ]

