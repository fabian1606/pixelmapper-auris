"""Registry of sound packs (name -> module:class), imported lazily."""

from __future__ import annotations

import importlib

from gen.sounds.packs.base import Pack

# Order = default processing order of `fetch.py --all`.
PACKS: dict[str, str] = {
    "fsos": "gen.sounds.packs.freesound_oneshot:FreesoundOneShotPack",
    "kar_bigrusty": "gen.sounds.packs.layoutdrums:BigRustyDrumsPack",
    "kar_unruly": "gen.sounds.packs.layoutdrums:UnrulyDrumsPack",
    "kar_swirly": "gen.sounds.packs.layoutdrums:SwirlyDrumsPack",
    "virtuosity": "gen.sounds.packs.layoutdrums:VirtuosityDrumsPack",
    "kar_gogodze2": "gen.sounds.packs.layoutdrums:GogodzePhu2Pack",
    "volca_modular": "gen.sounds.packs.smalldrums:VolcaModularPack",
    "sonicpi": "gen.sounds.packs.smalldrums:SonicPiPack",
    "h2_denon_crb90": "gen.sounds.packs.smalldrums:DenonCRB90Pack",
    "h2_rumpf": "gen.sounds.packs.smalldrums:RumpfKitPack",
    "avl_drumkits": "gen.sounds.packs.smalldrums:AVLDrumkitsPack",
    "dg_sommerhack": "gen.sounds.packs.drumgizmo:SommerhackPack",
    "dg_shittykit": "gen.sounds.packs.drumgizmo:ShittyKitPack",
    "dg_drskit": "gen.sounds.packs.drumgizmo:DRSKitPack",
    "dg_muldjord": "gen.sounds.packs.drumgizmo:MuldjordKitPack",
    "vcsl": "gen.sounds.packs.vcsl:VcslPack",
    "vsco2": "gen.sounds.packs.vcsl:VscoPack",
    "fp_guitars": "gen.sounds.packs.freepats:FreePatsGuitarPack",
    "fp_bass_yr": "gen.sounds.packs.freepats:FreePatsBassPack",
    "fp_oldpiano": "gen.sounds.packs.freepats:FreePatsOldPianoPack",
    "salamander_piano": "gen.sounds.packs.freepats:SalamanderPianoPack",
    "nsynth_valid": "gen.sounds.packs.nsynth:NSynthValidPack",
    "vocal_a": "gen.sounds.packs.vocal_a:VocalAPack",
    "jrhodes3d": "gen.sounds.packs.epianos:JRhodesPack",
    "sullivan_epianos": "gen.sounds.packs.epianos:SullivanEPianosPack",
    "kar_growlybass": "gen.sounds.packs.karoryfer:GrowlybassPack",
    "kar_swagbass": "gen.sounds.packs.karoryfer:SwagbassPack",
    "kar_bbbasses": "gen.sounds.packs.karoryfer:BlackAndBlueBassesPack",
    "kar_emilyguitar": "gen.sounds.packs.karoryfer:EmilyguitarPack",
    "kar_bgguitars": "gen.sounds.packs.karoryfer:BlackAndGreenGuitarsPack",
}


def get_pack(name: str) -> Pack:
    """Instantiate a pack by name (KeyError for unknown names)."""
    mod, cls = PACKS[name].split(":")
    return getattr(importlib.import_module(mod), cls)()
