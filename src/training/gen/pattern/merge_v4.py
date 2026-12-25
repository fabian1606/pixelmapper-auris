"""Set v4 = tracks_v3 + the scenario tracks tracks_v4x + the first set's pop /
hip-hop / band training tracks (`<id>_v1`: other music than v3 under the same
seeds; training only), as one set of links
(data/gen/pattern/v4/{tracks,mel}). The v3 tracks keep their
train / val / test split; scenario tracks are split by a hash of their name.
Targets are built afterwards with `PATTERN_SET=v4 build_targets.py`.

Usage (repo root): $PY src/training/gen/pattern/merge_v4.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import hashlib
import json

from gen.pattern.common import DATA, GEN_SETS, SAMPLES

SOURCES = [(GEN_SETS["v3"][0], GEN_SETS["v3"][1]), (SAMPLES / "gen" / "tracks_v4x", DATA / "cache" / "tracks_v4x")]


def main() -> int:
    """Creates the links and splits.json; safe to run again when more tracks exist."""
    tracks, mel = GEN_SETS["v4"][0], GEN_SETS["v4"][1]
    tracks.mkdir(parents=True, exist_ok=True)
    mel.mkdir(parents=True, exist_ok=True)
    splits = json.loads((SOURCES[0][1] / "splits.json").read_text())
    known = {n for names in splits.values() for n in names}
    for tdir, mdir in SOURCES:
        for f in sorted(mdir.glob("*.npz")):
            if not (tdir / f.stem / "labels.json").exists():
                continue
            for link, target in ((mel / f.name, f), (tracks / f.stem, tdir / f.stem)):
                if not link.is_symlink():
                    link.symlink_to(target)
            if f.stem not in known:
                h = int(hashlib.sha1(f.stem.encode()).hexdigest(), 16) % 100
                splits["test" if h < 15 else "val" if h < 22 else "train"].append(f.stem)
    # First set: same seeds, but the composer has changed since for these genres, so it is extra music.
    old_tracks, old_mel = GEN_SETS["v1"][0], GEN_SETS["v1"][1]
    for n in [x for x in splits["train"] if x in known and x.split("_")[0] in ("pop", "hiphop", "band")]:
        if (old_mel / f"{n}.npz").exists() and (old_tracks / n / "labels.json").exists():
            for link, target in ((mel / f"{n}_v1.npz", old_mel / f"{n}.npz"), (tracks / f"{n}_v1", old_tracks / n)):
                if not link.is_symlink():
                    link.symlink_to(target)
            splits["train"].append(f"{n}_v1")
    (mel / "splits.json").write_text(json.dumps(splits))
    print({k: len(v) for k, v in splits.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
