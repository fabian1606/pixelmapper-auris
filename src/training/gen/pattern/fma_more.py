"""More real songs without labels, for the teacher (train_large.py --both-ways) to label: mostly club music from FMA.

Same source, licence filter and checks as listener_extra.py (FMA full archive, no ND licences). Only artists that occur in
none of our other sets, so no held-out song has a relative here; at most `PER_ARTIST` songs each. Files:
gen/real/fma_more/audio/<track>.mp3, features gen/pattern/external/mel_more/<track>.npz. Resumable.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/fma_more.py [--scale 1.0]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from gen.pattern.astra_prep import FMA
from gen.pattern.common import DATA
from gen.pattern.listener_extra import AVOID
from gen.realdata import fetch_fma as F
from gen.realdata import paths
from gen.realdata import select_fma as S
from gen.realdata.fma_rules import licence_allowed

GROUPS = {  # wanted songs, FMA genres
    "house": (330, {"House", "Deep House", "Tech House", "Minimal Electronic"}),
    "techno": (380, {"Techno"}),
    "trance": (140, {"Trance", "Progressive"}),
    "dnb": (200, {"Drum & Bass", "Jungle", "Breakbeat", "Dubstep"}),
    "downtempo": (90, {"Downtempo", "Chill-out", "Trip-Hop"}),
    "hiphop": (60, {"Hip-Hop", "Hip-Hop Beats", "Rap"}),
}
PER_ARTIST = 4
OUT, MEL = FMA.parent / "fma_more", DATA / "external" / "mel_more"


def select(scale: float) -> list[dict]:
    """The songs to fetch (fixed once written)."""
    import pandas as pd

    plan = OUT / "selection.json"
    if plan.exists():
        return json.loads(plan.read_text())
    df = S.load_candidates()
    used = set(pd.read_csv(paths.SELECTION_CSV).artist_id) | {r["artist_id"] for r in json.loads((FMA.parent / "fma_extra" / "selection.json").read_text())}
    ok = df[df.license_url.fillna("").map(licence_allowed) & df.duration_s.between(120, 600) & (df.bit_rate >= 192000) & df.in_zip & ~df.artist_id.isin({int(a) for a in used})]
    names = ok.fma_genres.str.split("|").map(set)
    rows: list[dict] = []
    for g, (n, want) in GROUPS.items():
        c = ok[names.map(lambda s, w=want: bool(s & w) and not s & (AVOID - {"Ambient", "Experimental"}))]
        c = c.assign(key=[S.seeded_key(11, g, i) for i in c.track_id]).sort_values("key")
        c = c[~c.track_id.isin([r["track_id"] for r in rows])].groupby("artist_id", sort=False).head(PER_ARTIST)
        print(f"[more] {g}: {len(c)} candidates")
        for r in c.head(round(n * scale)).itertuples(index=False):
            d = r._asdict()
            rows.append({k: d[k] for k in ("track_id", "artist_id", "artist", "title", "fma_genres", "license_title", "license_url", "track_url", "member")} | {"group": g, "duration_s": float(d["duration_s"])})
    OUT.mkdir(parents=True, exist_ok=True)
    plan.write_text(json.dumps(rows, indent=1, default=str))
    return json.loads(plan.read_text())


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    rows = select(args.scale)
    paths.AUDIO_DIR = OUT / "audio"
    paths.AUDIO_DIR.mkdir(exist_ok=True)
    MEL.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    import features

    reader, index = F.RangeReader(paths.FMA_FULL_URL), pd.read_csv(paths.INDEX_CSV).set_index("name")
    state = {"ok": 0, "bad": 0}

    def one(r: dict) -> None:
        path, mel = paths.AUDIO_DIR / f"{int(r['track_id'])}.mp3", MEL / f"{int(r['track_id'])}.npz"
        try:
            if not path.exists():
                m = index.loc[r["member"]]
                member = F.Member(**{"name": r["member"], **{k: int(m[k]) for k in index.columns if k in F.Member.__annotations__}})
                res = F.fetch_one(reader, {**r, "bucket": "more"}, member)
                if not path.exists():
                    raise RuntimeError(str(res)[:120])
            if not mel.exists():
                x, sr = features.load_mono(str(path))
                p = features.audio_to_logmel(x, sr, log=False)
                lv = features.frame_levels(p)
                g = float(np.clip(-20 - lv[lv > features.AGC_SILENT_DB].mean(), -40, 60))  # as listener_data._mel
                tmp = mel.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, mel=np.log1p(p * 10 ** (g / 10)).astype(np.float16))
                os.replace(tmp, mel)
            state["ok"] += 1
        except Exception as exc:  # one broken file must not stop the rest
            state["bad"] += 1
            print(f"[more] {r['track_id']}: {exc!r}"[:180], flush=True)
        if sum(state.values()) % 25 == 0:
            print(f"[more] {state['ok']} ready, {state['bad']} failed of {len(rows)}", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, rows))
    print(f"[more] done: {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
