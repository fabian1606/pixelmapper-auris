"""Electric pianos: jRhodes3d (Rhodes Mk I, CC BY 4.0 samples) and Greg
Sullivan's E-Pianos (Yamaha CP80, Hohner Pianet T, Wurlitzer EP200, CC BY 3.0),
both from the sfzinstruments GitHub org (plain repo files, git-blob verified).
"""

from __future__ import annotations

from gen.sounds.packs.github import SfzGitHubPack
from gen.sounds.packs.sfzpack import SfzSpec


class JRhodesPack(SfzGitHubPack):
    """1977 Rhodes Mark I Stage 73, stereo, 5 velocity layers (no crossfade map)."""

    name = "jrhodes3d"
    title = "jRhodes3d (1977 Rhodes Mark I Stage 73)"
    repo = "sfzinstruments/jlearman.jRhodes3d"
    commit = "4508215a0ec6613a2af19d6f4dc7b329e0e7bba0"
    # LICENSE file: "License for samples: CC BY" -> CC BY 4.0 for distributing
    # the samples (an SFZ header comment says CC-SA-BY; the LICENSE governs).
    licence = "CC-BY-4.0"
    licence_url = "https://creativecommons.org/licenses/by/4.0/"
    source_url = "https://github.com/sfzinstruments/jlearman.jRhodes3d"
    attribution = "jRhodes3d samples by Jeff Learman, CC BY 4.0"
    date_checked = "2026-12-19"
    use = "epiano: Rhodes"
    approx_size_mb = 38.0
    specs = [SfzSpec("jRhodes3d-st/_jRhodes3d-st-no-xfade-flac.sfz", family="epiano", name="rhodes-mk1", style="electric", max_s=8.0)]


class SullivanEPianosPack(SfzGitHubPack):
    """Yamaha CP80, Hohner Pianet T, Wurlitzer EP200 by Greg Sullivan."""

    name = "sullivan_epianos"
    title = "Greg Sullivan's E-Pianos (CP80, Pianet T, Wurlitzer EP200)"
    repo = "sfzinstruments/GregSullivan.E-Pianos"
    commit = "8c3e581acda3594b553948ff0222d4f84a698376"
    licence = "CC-BY-3.0"
    licence_url = "https://creativecommons.org/licenses/by/3.0/"
    source_url = "https://github.com/sfzinstruments/GregSullivan.E-Pianos"
    attribution = "E-Pianos (Yamaha CP80, Hohner Pianet T, Wurlitzer EP200) by Greg Sullivan, sfz mapping by kinwie, CC BY 3.0"
    date_checked = "2026-12-19"
    use = "epiano: CP80 electric grand, Pianet, Wurlitzer"
    approx_size_mb = 21.0
    specs = [
        SfzSpec("CP80/CP80.sfz", family="epiano", name="cp80", style="electric", max_s=8.0),
        SfzSpec("Pianet T/Pianet T.sfz", family="epiano", name="pianet-t", style="electric", max_s=6.0),
        SfzSpec("Wurlitzer EP200/Wurlitzer EP200.sfz", family="epiano", name="wurlitzer-ep200", style="electric", max_s=6.0),
    ]
