"""Resumable range download of selected FMA tracks from fma_full.zip.

Usage (from repo root):
  $PY src/training/gen/realdata/fetch_fma.py --build-index   # central directory -> cache/fma_full_index.csv
  $PY src/training/gen/realdata/fetch_fma.py --workers 2     # download selection.csv, write manifest.csv

Per track: fetch local header + data via HTTP Range, decompress, verify CRC32
against the central directory, write <track_id>.mp3 atomically (tmp + rename),
decode-check it with soundfile, append the result to fetch_state.jsonl.
Re-running skips tracks whose state says crc_ok and decode_ok and whose file exists.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import soundfile as sf

from gen.realdata import paths
from gen.realdata.zip_remote import Member, RangeReader, fetch_member, read_index

_state_lock = threading.Lock()

# ── Index ────────────────────────────────────────────────────────────────────


def build_index(reader: RangeReader) -> None:
    """Download the zip64 central directory once and store it as CSV."""
    members = read_index(reader)
    paths.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = paths.INDEX_CSV.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "method", "crc32", "csize", "usize", "offset"])
        for m in members:
            w.writerow([m.name, m.method, m.crc32, m.csize, m.usize, m.offset])
    os.replace(tmp, paths.INDEX_CSV)
    methods = pd.Series([m.method for m in members]).value_counts().to_dict()
    print(f"[fetch] index: {len(members)} members, methods {methods} -> {paths.INDEX_CSV}", flush=True)


# ── State ────────────────────────────────────────────────────────────────────


def load_state() -> dict[int, dict]:
    """Last recorded result per track id (later lines win)."""
    state: dict[int, dict] = {}
    if paths.STATE_JSONL.exists():
        for line in paths.STATE_JSONL.read_text().splitlines():
            try:
                rec = json.loads(line)
                state[int(rec["track_id"])] = rec
            except (ValueError, KeyError):
                continue  # a torn last line after a crash
    return state


def append_state(rec: dict) -> None:
    """Append one result line (thread-safe, flushed + fsynced)."""
    with _state_lock, open(paths.STATE_JSONL, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ── Verification ─────────────────────────────────────────────────────────────


def decode_check(path: str, expected_s: float) -> tuple[bool, float, str]:
    """Decode the whole mp3 in blocks; ok when it decodes and length roughly matches metadata."""
    # NOTE: libsndfile 1.2.2 header frame counts (sf.info().frames, also used by sf.blocks)
    # overestimate some FMA VBR mp3s by up to 33 %; sf.blocks then pads with zeros. Count the
    # frames actually decoded by reading until the decoder returns nothing.
    try:
        frames = 0
        with sf.SoundFile(path) as f:
            sr = f.samplerate
            while True:
                n = len(f.read(1 << 18, dtype="float32"))
                if n == 0:
                    break
                frames += n
        dur = frames / sr
    except Exception as exc:  # noqa: BLE001 - any decoder failure means not ok
        return False, 0.0, f"decode error: {exc}"
    if dur <= 0:
        return False, 0.0, "decoded 0 frames"
    # FMA metadata durations are occasionally wrong: decoding is still ok, but note it.
    mismatch = abs(dur - expected_s) > max(5.0, 0.05 * expected_s)
    return True, dur, f"note: decoded {dur:.1f}s vs metadata {expected_s:.1f}s" if mismatch else ""


def fetch_one(reader: RangeReader, row: dict, m: Member) -> dict:
    """Download + verify one track and return its state record."""
    tid = int(row["track_id"])
    out = paths.AUDIO_DIR / f"{tid}.mp3"
    tmp = out.with_suffix(".mp3.part")
    t0 = time.time()
    rec = {"track_id": tid, "bytes": 0, "crc32": f"{m.crc32:08x}", "crc_ok": False, "decode_ok": False, "error": ""}
    try:
        data, crc = fetch_member(reader, m)
        rec["bytes"] = len(data)
        rec["crc_ok"] = crc == m.crc32 and len(data) == m.usize
        if not rec["crc_ok"]:
            rec["error"] = f"crc {crc:08x} != {m.crc32:08x} or size {len(data)} != {m.usize}"
            return rec
        tmp.write_bytes(data)
        os.replace(tmp, out)
        ok, dur, err = decode_check(str(out), float(row["duration_s"]))
        rec.update(decode_ok=ok, decoded_s=round(dur, 2), error=err)
    except Exception as exc:  # noqa: BLE001 - recorded, retried on the next run
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if tmp.exists():
            tmp.unlink()
        rec["seconds"] = round(time.time() - t0, 1)
    return rec


def reverify(sel: pd.DataFrame, state: dict[int, dict], workers: int) -> None:
    """Re-run decode_check on CRC-verified local files (no network) and append new state."""
    rows = [
        r for r in sel.to_dict("records")
        if state.get(int(r["track_id"]), {}).get("crc_ok") and (paths.AUDIO_DIR / f"{r['track_id']}.mp3").exists()
    ]

    def one(r: dict) -> dict:
        rec = dict(state[int(r["track_id"])])
        ok, dur, err = decode_check(str(paths.AUDIO_DIR / f"{r['track_id']}.mp3"), float(r["duration_s"]))
        rec.update(decode_ok=ok, decoded_s=round(dur, 2), error=err)
        return rec

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in pool.map(one, rows):
            append_state(rec)
            state[rec["track_id"]] = rec
    print(f"[fetch] re-verified {len(rows)} local files", flush=True)


# ── Manifest ─────────────────────────────────────────────────────────────────

MANIFEST_COLS = [
    "track_id", "bucket", "fma_genres", "artist_id", "artist", "title", "duration_s", "licence", "licence_url",
    "bytes", "crc32", "crc_ok", "decode_ok", "split", "tier", "licence_family", "track_url", "meta_duration_s",
    "duration_in_range", "error",
]


def write_manifest(sel: pd.DataFrame, state: dict[int, dict]) -> pd.DataFrame:
    """Join selection with download state and write manifest.csv atomically."""
    st = pd.DataFrame([state[t] for t in sel.track_id if t in state])
    if st.empty:
        st = pd.DataFrame(columns=["track_id", "bytes", "crc32", "crc_ok", "decode_ok", "error", "decoded_s"])
    if "decoded_s" not in st:
        st["decoded_s"] = float("nan")
    keep = ["track_id", "bytes", "crc32", "crc_ok", "decode_ok", "error", "decoded_s"]
    man = sel.merge(st[keep], on="track_id", how="left")
    # duration_s = true decoded length when known (metadata is sometimes wrong), metadata kept alongside
    man["meta_duration_s"] = man["duration_s"]
    man["duration_s"] = man["decoded_s"].where(man["decoded_s"] > 0, man["duration_s"]).round(2)
    man["duration_in_range"] = man["duration_s"].between(90, 420)
    man["crc_ok"] = man["crc_ok"].fillna(False).astype(bool)
    man["decode_ok"] = man["decode_ok"].fillna(False).astype(bool)
    man["bytes"] = man["bytes"].fillna(0).astype(int)
    man["error"] = man["error"].fillna("not downloaded")
    tmp = paths.MANIFEST_CSV.with_suffix(".tmp")
    man[MANIFEST_COLS].to_csv(tmp, index=False)
    os.replace(tmp, paths.MANIFEST_CSV)
    return man


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-index", action="store_true", help="only download the central directory")
    ap.add_argument("--workers", type=int, default=2, help="parallel connections (be polite: 1-3)")
    ap.add_argument("--limit", type=int, default=0, help="download at most N pending tracks (testing)")
    ap.add_argument("--url", default=paths.FMA_FULL_URL)
    ap.add_argument("--reverify", action="store_true", help="re-run the decode check on downloaded files first")
    args = ap.parse_args()
    reader = RangeReader(args.url)

    if args.build_index:
        build_index(reader)
        return
    if not 1 <= args.workers <= 3:
        sys.exit("--workers must be 1..3 (polite to the FMA host)")

    sel = pd.read_csv(paths.SELECTION_CSV)
    index = pd.read_csv(paths.INDEX_CSV).set_index("name")
    paths.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    if args.reverify:
        reverify(sel, state, args.workers)
        write_manifest(sel, state)
        return

    # Prune audio of tracks no longer selected (after a re-selection); they are our own downloads.
    wanted = {f"{t}.mp3" for t in sel.track_id}
    for f in paths.AUDIO_DIR.glob("*.mp3"):
        if f.name not in wanted:
            print(f"[fetch] pruning {f.name} (not in selection.csv)", flush=True)
            f.unlink()

    # Pending = no verified state or the file vanished.
    todo = []
    for row in sel.to_dict("records"):
        rec = state.get(int(row["track_id"]))
        done = rec and rec.get("crc_ok") and rec.get("decode_ok")
        if done and (paths.AUDIO_DIR / f"{row['track_id']}.mp3").exists():
            continue
        todo.append(row)
    if args.limit:
        todo = todo[: args.limit]
    print(f"[fetch] {len(sel)} selected, {len(todo)} pending, workers={args.workers}", flush=True)

    t0 = time.time()
    nbytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for row in todo:
            r = index.loc[row["member"]]
            m = Member(row["member"], int(r.method), int(r.crc32), int(r.csize), int(r.usize), int(r.offset))
            futs[pool.submit(fetch_one, reader, row, m)] = row
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            append_state(rec)
            state[rec["track_id"]] = rec
            nbytes += rec["bytes"]
            rate = nbytes / max(time.time() - t0, 1e-6) / 1e6
            flag = "ok" if rec["crc_ok"] and rec["decode_ok"] else f"FAIL {rec['error']}"
            print(f"[fetch] {i}/{len(todo)} {rec['track_id']} {rec['bytes'] / 1e6:.1f}MB {flag} ({rate:.1f} MB/s)", flush=True)
            if i % 25 == 0:
                write_manifest(sel, state)

    man = write_manifest(sel, state)
    good = man.crc_ok & man.decode_ok
    print(f"[fetch] done: {good.sum()}/{len(man)} verified, {man.bytes[good].sum() / 1e9:.2f} GB", flush=True)
    print(man[good].groupby("bucket").size().to_string(), flush=True)
    bad = man[~good]
    if len(bad):
        # Show only the first 30 to keep logs readable; manifest.csv has all of them.
        shown = bad[["track_id", "bucket", "error"]].head(30).to_string(index=False)
        print(f"[fetch] {len(bad)} not verified (first 30):\n{shown}", flush=True)


if __name__ == "__main__":
    main()
