"""Print a summary of the sound library: counts per role / style / family / pack, kits, size.

Usage: $PY src/training/gen/sounds/stats.py [--root DIR]
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse  # noqa: E402
from collections import Counter  # noqa: E402

from gen.score import DRUM_ROLES  # noqa: E402
from gen.sounds.library import PITCHED, SampleLibrary  # noqa: E402


def _du(path: str) -> float:
    """Size of a directory tree in GB."""
    total = 0
    for dp, _, fns in os.walk(path):
        for f in fns:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total / 1e9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    lib = SampleLibrary(args.root)
    rows = lib.all()
    print(f"samples: {len(rows)}  (root {lib.root})")
    print(f"size: samples/ {_du(os.path.join(lib.root, 'samples')):.2f} GB, raw/ {_du(os.path.join(lib.root, 'raw')):.2f} GB")
    print("\n## drum roles (all / by style)")
    styles = sorted({s.style for s in rows if s.role != PITCHED and s.style})
    print("role".ljust(12) + "all".rjust(6) + "".join(st[:14].rjust(15) for st in styles))
    for role in DRUM_ROLES:
        c = Counter(s.style for s in rows if s.role == role)
        print(role.ljust(12) + str(sum(c.values())).rjust(6) + "".join(str(c.get(st, 0)).rjust(15) for st in styles))
    kits = lib.kits()
    full = [k for k, v in kits.items() if {"kick", "snare"} <= set(v) and ({"hat_closed", "hat_open"} & set(v))]
    print(f"\nkits: {len(kits)} ({len(full)} with kick + snare + hat)")
    for k in full:
        print(f"  {k:40s} {lib.kit_style(k)!s:16s} " + " ".join(f"{r}:{len(ids)}" for r, ids in kits[k].items()))
    print("\n## pitched instruments by family")
    for fam in lib.families():
        insts = lib.instruments(fam)
        print(f"  {fam:12s} {len(insts):3d} instruments, {sum(len(i.zones) for i in insts):5d} zones: "
              + ", ".join(i.id for i in insts[:8]) + (" ..." if len(insts) > 8 else ""))
    print("\n## per pack")
    for pack, n in sorted(Counter(s.source_pack for s in rows).items()):
        print(f"  {pack:18s} {n:6d}")
    print("\n## licences")
    for lic, n in sorted(Counter(s.licence for s in rows).items()):
        print(f"  {lic:14s} {n:6d}")


if __name__ == "__main__":
    main()
