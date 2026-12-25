"""Fetches real songs of kinds the first 503 hardly contain, for the listening model: quiet / acoustic songs with
voice, long slow builds (post-rock, psychedelic, krautrock, downtempo) and vocal soul / synth pop.

Same source, licence filter and checks as gen/realdata (FMA full archive, no ND licences), one song per artist, no
artist that is already in the set. Files: data/gen/real/fma_extra/. Adds the songs to the key of
astra_prep.py (kind "real", genre = the group below) and prepares their excerpts. Resumable.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/listener_extra.py [--per-group 24]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from gen.pattern.astra_prep import FMA, KEY, prepare
from gen.realdata import fetch_fma as F
from gen.realdata import paths
from gen.realdata import select_fma as S
from gen.realdata.fma_rules import licence_allowed

GROUPS = {
    "quiet": {"Folk", "Singer-Songwriter", "Indie-Folk", "Psych-Folk", "Freak-Folk", "Free-Folk", "Americana", "Acoustic"},
    "slowbuild": {"Post-Rock", "Krautrock", "Psych-Rock", "Space-Rock", "Shoegaze", "Downtempo", "Chill-out", "Progressive"},
    "vocal": {"Soul-RnB", "Synth Pop", "Electro-pop", "Disco", "Funk", "Trip-Hop", "Chiptune Pop"},
}
AVOID = {"Noise", "Drone", "Experimental", "Avant-Garde", "Field Recordings", "Spoken", "Lo-Fi", "Sound Collage", "Improv", "Free-Jazz", "Ambient"}
OUT = FMA.parent / "fma_extra"


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-group", type=int, default=24)
    args = ap.parse_args()
    plan = OUT / "selection.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if not plan.exists():
        df = S.load_candidates()
        import pandas as pd

        used = set(pd.read_csv(paths.SELECTION_CSV).artist_id)
        ok = df[df.license_url.fillna("").map(licence_allowed) & df.duration_s.between(120, 480) & (df.bit_rate >= 192000) & df.in_zip & ~df.artist_id.isin(used)]
        names = ok.fma_genres.str.split("|").map(set)
        rows = []
        for g, want in GROUPS.items():
            c = ok[names.map(lambda s, w=want: bool(s & w) and not s & AVOID)]
            c = c.assign(key=[S.seeded_key(7, g, i) for i in c.track_id]).sort_values("key").drop_duplicates("artist_id")
            c = c[~c.artist_id.isin([r["artist_id"] for r in rows])]
            print(f"[extra] {g}: {len(c)} candidates")
            for r in c.head(args.per_group).itertuples(index=False):
                d = r._asdict()
                rows.append({k: d[k] for k in ("track_id", "artist_id", "artist", "title", "fma_genres", "license_title", "license_url", "track_url", "member")} | {"group": g, "duration_s": float(d["duration_s"])})
        plan.write_text(json.dumps(rows, indent=1, default=str))
    rows = json.loads(plan.read_text())

    # ── Download with the fetcher of gen/realdata, into our own folder ──
    paths.AUDIO_DIR = OUT / "audio"
    paths.AUDIO_DIR.mkdir(exist_ok=True)
    reader = F.RangeReader(paths.FMA_FULL_URL)
    import pandas as pd

    index = pd.read_csv(paths.INDEX_CSV).set_index("name")

    def one(r: dict) -> dict:
        path = paths.AUDIO_DIR / f"{int(r['track_id'])}.mp3"
        if path.exists():
            return {**r, "ok": True}
        m = index.loc[r["member"]]
        member = F.Member(**{"name": r["member"], **{k: int(m[k]) for k in index.columns if k in F.Member.__annotations__}})
        res = F.fetch_one(reader, {**r, "bucket": "extra"}, member)
        return {**r, "ok": path.exists(), "note": str(res)[:120]}

    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(one, rows))
    bad = [d for d in done if not d["ok"]]
    print(f"[extra] {len(done) - len(bad)} songs, {len(bad)} failed {[b.get('note') for b in bad][:3]}")

    # ── Key entries + excerpts ──
    k = json.loads(KEY.read_text())
    have = {v["track"] for v in k["key"].values()}
    ids = [i for i in range(1000, 9999) if f"s{i}" not in k["key"]]
    random.Random(12).shuffle(ids)
    for d in done:
        if d["ok"] and str(d["track_id"]) not in have:
            k["key"][f"s{ids.pop()}"] = {"kind": "real", "track": str(d["track_id"]), "path": str(paths.AUDIO_DIR / f"{int(d['track_id'])}.mp3"), "genre": d["group"]}
    tmp = KEY.with_suffix(".tmp")
    tmp.write_text(json.dumps(k, indent=1))
    os.replace(tmp, KEY)
    for i, v in k["key"].items():
        if v["genre"] in GROUPS:
            prepare((i, v["path"]))
    print("[extra] excerpts ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
