"""Deterministic selection of FMA full-length tracks per genre bucket.

Usage (from repo root, after `fetch_fma.py --build-index`):
  $PY src/training/gen/realdata/select_fma.py [--target 100] [--seed 20261219]

Criteria (documented in README.md):
  * licence URL is CC BY / BY-SA / BY-NC / BY-NC-SA, CC0, PDM or CC public domain (no ND, no non-CC)
  * duration 90-420 s, bit rate >= 128 kbit/s, member present in fma_full.zip
  * genre tier per bucket (fma_rules.bucket_tier): tier 0 first, then 1, then 2
  * at most 2 tracks per artist per bucket, each track in at most one bucket
  * byte-identical audio (same crc32 + size in the zip) only once
  * tracks whose true decoded length (manifest.csv, after download) is outside 90-420 s
    are excluded and replaced by the next candidate (FMA duration metadata is sometimes wrong)
  * within a tier the order is a seeded hash (no popularity bias)
  * split "a"/"b": artists of a bucket shuffled with the seed, greedily assigned to the
    half with fewer tracks -> no artist is in both halves, halves balanced by count
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import ast
import hashlib

import pandas as pd

from gen.realdata import paths
from gen.realdata.fma_rules import BUCKET_GENRES, bucket_tier, licence_allowed, licence_family

MAX_PER_ARTIST = 2
MIN_S, MAX_S = 90.0, 420.0
MIN_BITRATE = 128000


def seeded_key(seed: int, *parts) -> str:
    """Stable pseudo-random sort key (independent of pandas / Python hash seeds)."""
    return hashlib.sha1(("|".join(map(str, (seed, *parts)))).encode()).hexdigest()


def load_candidates() -> pd.DataFrame:
    """Join tracks.csv + raw_tracks.csv + genres.csv + zip index into one flat table."""
    t = pd.read_csv(paths.FMA_META / "tracks.csv", index_col=0, header=[0, 1], low_memory=False)
    raw = pd.read_csv(
        paths.FMA_META / "raw_tracks.csv", index_col=0,
        usecols=["track_id", "license_title", "license_url", "track_url"],
    )
    gnames = pd.read_csv(paths.FMA_META / "genres.csv", index_col=0)["title"].to_dict()
    df = pd.DataFrame({
        "track_id": t.index.astype(int),
        "genres": t[("track", "genres")].map(lambda s: set(ast.literal_eval(s))).values,
        "artist_id": t[("artist", "id")].values,
        "artist": t[("artist", "name")].values,
        "title": t[("track", "title")].values,
        "duration_s": t[("track", "duration")].values,
        "bit_rate": t[("track", "bit_rate")].values,
    })
    df = df.join(raw, on="track_id")
    df["member"] = df.track_id.map(lambda i: f"fma_full/{i // 1000:03d}/{i:06d}.mp3")
    index = pd.read_csv(paths.INDEX_CSV, usecols=["name", "crc32", "usize"]).set_index("name")
    df["in_zip"] = df.member.isin(index.index)
    # (crc32, size) identifies byte-identical uploads under different track ids
    df["content_key"] = df.member.map(lambda m: tuple(index.loc[m]) if m in index.index else None)
    df["fma_genres"] = df.genres.map(lambda s: "|".join(gnames.get(g, str(g)) for g in sorted(s)))
    return df


def load_excluded() -> dict[int, str]:
    """Tracks rejected after download (true decoded length outside 90-420 s), from manifest.csv."""
    if not paths.MANIFEST_CSV.exists():
        return {}
    man = pd.read_csv(paths.MANIFEST_CSV)
    if "duration_in_range" not in man:
        return {}
    bad = man[man.decode_ok & ~man.duration_in_range.astype(bool)]
    return {int(t): f"decoded {d:.0f}s" for t, d in zip(bad.track_id, bad.duration_s)}


def select(df: pd.DataFrame, target: int, seed: int, excluded: dict[int, str] | None = None) -> pd.DataFrame:
    """Apply filters, tiers, artist cap, de-duplication and split; return the selection table."""
    excluded = excluded or {}
    seen_content: set = set()  # global: the same audio never appears twice, not even across buckets
    ok = (
        df.license_url.fillna("").map(licence_allowed)
        & df.duration_s.between(MIN_S, MAX_S)
        & (df.bit_rate >= MIN_BITRATE)
        & df.in_zip
        & ~df.track_id.isin(list(excluded))
    )
    base = df[ok]
    rows = []
    for bucket in BUCKET_GENRES:
        tiers = base.genres.map(lambda g, b=bucket: bucket_tier(b, g))
        cand = base[tiers.notna()].assign(bucket=bucket, tier=tiers[tiers.notna()].astype(int))
        cand = cand.assign(key=cand.track_id.map(lambda i, b=bucket: seeded_key(seed, b, i)))
        cand = cand.sort_values(["tier", "key"])
        per_artist: dict = {}
        picked = []
        for r in cand.itertuples(index=False):
            if len(picked) >= target:
                break
            n = per_artist.get(r.artist_id, 0)
            if n >= MAX_PER_ARTIST or r.content_key in seen_content:
                continue
            per_artist[r.artist_id] = n + 1
            seen_content.add(r.content_key)
            picked.append(r._asdict())
        rows.extend(picked)
        print(f"[select] {bucket}: {len(picked)}/{target} (pool {len(cand)}, artists {cand.artist_id.nunique()})")
    sel = pd.DataFrame(rows)
    sel["split"] = assign_split(sel, seed)
    sel["licence"] = sel.license_title
    sel["licence_url"] = sel.license_url
    sel["licence_family"] = sel.license_url.map(licence_family)
    cols = ["track_id", "bucket", "tier", "fma_genres", "artist_id", "artist", "title", "duration_s",
            "licence", "licence_url", "licence_family", "split", "track_url", "member"]
    return sel[cols].sort_values(["bucket", "track_id"]).reset_index(drop=True)


def assign_split(sel: pd.DataFrame, seed: int) -> pd.Series:
    """Artist-disjoint a/b halves per bucket, balanced by track count."""
    split = pd.Series("", index=sel.index)
    for bucket, grp in sel.groupby("bucket"):
        counts = grp.groupby("artist_id").size()
        order = sorted(counts.index, key=lambda a: seeded_key(seed, "split", bucket, a))
        sizes = {"a": 0, "b": 0}
        for a in order:
            half = "a" if sizes["a"] <= sizes["b"] else "b"
            sizes[half] += counts[a]
            split[grp.index[grp.artist_id == a]] = half
    return split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=100, help="tracks per bucket")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    if not paths.INDEX_CSV.exists():
        sys.exit(f"missing {paths.INDEX_CSV}: run fetch_fma.py --build-index first")
    excluded = load_excluded()
    if excluded:
        print(f"[select] excluding {len(excluded)} tracks rejected after download: {excluded}")
    sel = select(load_candidates(), args.target, args.seed, excluded)
    tmp = paths.SELECTION_CSV.with_suffix(".tmp")
    sel.to_csv(tmp, index=False)
    os.replace(tmp, paths.SELECTION_CSV)
    print(sel.groupby(["bucket", "tier"]).size().unstack(fill_value=0).to_string())
    print(sel.groupby(["bucket", "split"]).size().unstack(fill_value=0).to_string())
    print(sel.groupby(["bucket", "licence_family"]).size().unstack(fill_value=0).to_string())
    print(f"[select] {len(sel)} tracks -> {paths.SELECTION_CSV}")


if __name__ == "__main__":
    main()
