"""NSynth (Engel et al. 2017, Magenta), validation split, CC BY 4.0.

4 s notes at 16 kHz (bandwidth <= 8 kHz, tagged "sr16k") from 1,006
instruments rendered from commercial sample libraries; filenames encode
everything: `<family>_<source>_<id>-<pitch>-<velocity>.wav`. We keep, per
instrument, every 3rd semitone at velocities 75 and 127 (two layers) to
bound the size. Families are mapped to the library's family names; the
NSynth source (acoustic / electronic / synthetic) becomes the style.
"""

from __future__ import annotations

import os
import re
from typing import Iterable

from gen.sounds.packs.base import Download, Item, Pack

_RX = re.compile(r"^([a-z_]+?)_(acoustic|electronic|synthetic)_(\d+)-(\d+)-(\d+)\.wav$")
_FAMILY = {
    "bass": "bass", "brass": "brass", "flute": "flute", "guitar": "guitar", "mallet": "mallet",
    "organ": "organ", "reed": "reed", "string": "strings", "synth_lead": "synth_lead", "vocal": "vocal",
}
_KEEP_VEL = (75, 127)


def keep(name: str) -> bool:
    """Member filter: every 3rd pitch (C, D#, F#, A), two velocities."""
    m = _RX.match(os.path.basename(name))
    return bool(m) and int(m.group(5)) in _KEEP_VEL and int(m.group(4)) % 3 == 0


class NSynthValidPack(Pack):
    name = "nsynth_valid"
    title = "NSynth dataset, validation split (subset)"
    licence = "CC-BY-4.0"
    licence_url = "https://creativecommons.org/licenses/by/4.0/"
    source_url = "https://magenta.tensorflow.org/datasets/nsynth"
    attribution = "NSynth Dataset by Google Inc. (Engel et al. 2017), CC BY 4.0"
    date_checked = "2026-12-19"
    use = "pitched timbres incl. electronic/synthetic (synth lead, e-organ, synth bass), 16 kHz"
    approx_size_mb = 1069.0
    downloads = [
        Download("http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-valid.jsonwav.tar.gz", "nsynth-valid.tar.gz",
                 "md5:87e94a00a19b6dbc99cf6d4c0c0cae87"),
    ]

    def fetch(self, root: str | None = None) -> str:
        """Download the tarball, extract only the kept notes."""
        from gen.sounds import paths
        from gen.sounds.download import download, extract

        raw = paths.raw_dir(self.name, root)
        dest = download(self.downloads[0].url, os.path.join(raw, self.downloads[0].filename), self.downloads[0].checksum)
        extract(dest, os.path.join(raw, "x", "nsynth-valid"), members=keep)
        return raw

    def items(self, raw: str) -> Iterable[Item]:
        base = os.path.join(raw, "x", "nsynth-valid")
        for dp, _, fns in sorted(os.walk(base)):
            for fn in sorted(fns):
                m = _RX.match(fn)
                if not m or not keep(fn):
                    continue
                fam, src, iid, pitch, vel = m.group(1), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))
                if fam == "keyboard":
                    family = {"acoustic": "piano", "electronic": "epiano", "synthetic": "synth_keys"}[src]
                else:
                    family = _FAMILY.get(fam)
                if family is None:
                    continue
                inst = f"nsynth_valid/{fam}-{src}-{iid}"
                yield Item(
                    src=os.path.join(dp, fn),
                    id=f"{inst}/{pitch:03d}-v{_KEEP_VEL.index(vel)}",
                    original_file=fn,
                    role="pitched",
                    style=src,
                    family=family,
                    instrument=inst,
                    pitch_midi=pitch,
                    velocity_layer=_KEEP_VEL.index(vel),
                    n_velocity_layers=len(_KEEP_VEL),
                    max_s=4.0,
                    mono=True,
                    tags=["sr16k", f"nsynth_family:{fam}"],
                )
