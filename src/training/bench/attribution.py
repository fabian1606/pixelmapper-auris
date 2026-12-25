"""Credits for every song the released model was trained on, taken from the training loaders themselves.

Writes ATTRIBUTION.csv: source, id, artist, title, licence, link, networks (pattern = tension and changes, grid = beat).

Usage (repo root): PATTERN_SET=v4 $PY src/training/bench/attribution.py
"""

from __future__ import annotations

import collections
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gen.multitrack.common import CATALOG
from gen.multitrack.multitrack_data import load_multitrack
from gen.pattern.beat_wide import load_rwc_beats, load_teacher_songs
from gen.pattern.common import RUNS, SAMPLES
from gen.pattern.distill import load_taught
from gen.pattern.pattern_data import load_real
from gen.pattern.rwc import load_rwc, pieces

ROOT = Path(__file__).resolve().parents[3]
FMA = SAMPLES / "gen" / "real"


def short(url: str) -> str:
    """Licence URL -> short name, e.g. CC BY-NC-SA 3.0."""
    parts = [p for p in url.lower().split("/") if p]
    if "publicdomain" in parts:
        return "Public domain / CC0"
    k = parts.index("licenses")
    where = f" {parts[k + 3].upper()}" if len(parts) > k + 3 and len(parts[k + 3]) == 2 else ""
    return f"CC {parts[k + 1].upper()} {parts[k + 2]}{where}"


def fma() -> dict[str, dict]:
    """FMA track id -> credits."""
    out = {}
    for r in csv.DictReader((FMA / "fma" / "manifest.csv").open()):
        out[str(int(r["track_id"]))] = {"artist": r["artist"], "title": r["title"], "licence": short(r["licence_url"]), "link": r["track_url"]}
    for name in ("fma_extra", "fma_more"):
        for r in json.loads((FMA / name / "selection.json").read_text()):
            out[str(int(r["track_id"]))] = {"artist": r["artist"], "title": r["title"], "licence": short(r["license_url"]), "link": r["track_url"]}
    return out


def main() -> int:
    """CLI entry point."""
    used: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    behaviour = json.loads((RUNS / "v9-pattern" / "config.json").read_text())["train"]  # annotated + stem songs
    stems = {t.name for t in load_multitrack()[0]}
    for n in behaviour:
        used[("stems" if n in stems else "fma", n)].add("pattern")
    for t in load_taught("t1"):
        used[("fma", t.name.removeprefix("taught-"))].add("pattern")
    for t in load_rwc()[0]:
        used[("rwc", t.name.removeprefix("rwc-"))].add("pattern")
    for t in load_teacher_songs()[0]:
        used[("stems" if t.genre.startswith("stems-") else "fma", t.name)].add("grid")
    for t in load_rwc_beats()[0]:
        used[("rwc", t.name)].add("grid")
    tracks, splits = load_real()
    for n in splits["train"]:
        used[("harmonix", n)].add("grid")

    songs, catalog = fma(), {s["id"]: s for s in json.loads(CATALOG.read_text())}
    rwc = {p["RWCID"]: p for p in pieces()}
    meta = {r["File"]: r for r in csv.DictReader((SAMPLES / "train" / "harmonix" / "annotations" / "metadata.csv").open())}
    rows = []
    for (source, n), nets in sorted(used.items()):
        if source == "fma":
            c = songs[str(int("".join(ch for ch in n if ch.isdigit())))]
        elif source == "stems":
            s = catalog[n]
            c = {"artist": s["artist"], "title": s["title"], "licence": s["licence"], "link": s["url"]}
        elif source == "rwc":
            c = {"artist": rwc[n]["Artist"] or rwc[n]["Composer"], "title": rwc[n]["Title"], "licence": "CC BY-NC 4.0", "link": "https://zenodo.org/records/18656623"}
        else:
            c = {"artist": meta[n]["Artist"], "title": meta[n]["Title"], "licence": "mel features and annotations of the Harmonix Set only",
                 "link": "https://github.com/urinieto/harmonixset"}
        rows.append({"source": source, "id": n, **c, "networks": "+".join(sorted(nets))})
    with (ROOT / "ATTRIBUTION.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "songs", dict(collections.Counter(r["source"] for r in rows)))
    fam = collections.Counter(r["licence"].split(" ")[1] if r["licence"].startswith("CC ") else r["licence"][:20] for r in rows if r["source"] in ("fma", "stems"))
    print("licences of FMA and stem songs", dict(fam), "| without link", sum(not r["link"] for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
