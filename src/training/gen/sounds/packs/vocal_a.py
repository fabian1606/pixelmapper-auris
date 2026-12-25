"""Legato vocal tutorial (sfzinstruments): sustained female "a" vowel, CC0."""

from __future__ import annotations

from gen.sounds.packs.sfzpack import SfzSpec, SfzZipPack


class VocalAPack(SfzZipPack):
    """Sustained "a" vowel samples (polyphonic program, no legato transitions)."""

    name = "vocal_a"
    title = "SFZ legato vocal tutorial (Hadzi-Fia 'a' vowel)"
    zip_url = "https://github.com/sfzinstruments/legato_vocal_tutorial/releases/download/v0.100/sfz_legato_vocal_tutorial_0100.zip"
    licence = "CC0-1.0"
    licence_url = "https://creativecommons.org/publicdomain/zero/1.0/"
    source_url = "https://github.com/sfzinstruments/legato_vocal_tutorial"
    attribution = "SFZ legato vocal tutorial (sfzinstruments), vocals by Hadzi-Fia, CC0 1.0"
    date_checked = "2026-12-19"
    use = "vocal: sustained 'a' vowel zones"
    approx_size_mb = 164.0
    specs = [SfzSpec("Programs/01-no_legato_polyphonic_only_no_vibrato_a*.sfz", family="vocal", name="hadzi-fia-a", max_s=8.0)]
