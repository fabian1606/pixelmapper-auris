"""Pack definition and the generic download -> preprocess -> manifest pipeline.

A pack module defines a `Pack` subclass with its licence metadata, the files
to download and an `items(raw_dir)` generator that yields one `Item` per
source file (with role / kit / pitch already decided from names / metadata).
`run_pack` then preprocesses every item (process pool, resumable: finished
items are appended to `packs/<pack>.partial.jsonl` and skipped on restart),
drops broken / misclassified files (logged with a reason to
`packs/<pack>.rejected.jsonl`) and finally writes `packs/<pack>.jsonl`.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Iterable

from gen.sounds import paths
from gen.sounds.download import download, extract, file_hash


@dataclass
class Download:
    """One file to download into `raw/<pack>/<filename>`."""

    url: str
    filename: str
    checksum: str | None = None  # "md5:..." / "sha256:..." when published
    extract: bool = True  # unpack zip/tar into raw/<pack>/x/<stem>/


@dataclass
class Item:
    """One source file to preprocess."""

    src: str  # absolute path of the source audio
    id: str  # unique sample id ("<pack>/<...>"), also the output stem
    original_file: str  # path inside the pack (for attribution / tracing)
    role: str  # drum role or "pitched"
    kit: str | None = None
    style: str | None = None
    family: str | None = None
    instrument: str | None = None
    pitch_midi: int | None = None
    velocity_layer: int | None = None
    n_velocity_layers: int | None = None
    round_robin: int | None = None
    max_s: float = 6.0  # length cap after the onset
    mono: bool = False
    # Multi-source mixdown [(path, channel|None, gain, pan)], e.g. drum mic layers.
    mix: list = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    # Per-file licence override (e.g. per-sound Freesound licences).
    licence: str | None = None
    licence_url: str | None = None
    attribution: str | None = None
    source_url: str | None = None


class Pack:
    """Base class: subclasses set the metadata and implement `items`."""

    name = ""  # short id, used in paths and sample ids
    title = ""
    licence = ""  # e.g. "CC0-1.0"
    licence_url = ""
    source_url = ""  # live page the licence was checked on
    attribution = ""
    date_checked = ""
    use = ""  # what the pack is used for (SOURCES.md)
    approx_size_mb = 0.0
    downloads: list[Download] = []

    def fetch(self, root: str | None = None) -> str:
        """Download (and extract) every file; returns the raw directory."""
        raw = paths.raw_dir(self.name, root)
        for d in self.downloads:
            dest = download(d.url, os.path.join(raw, d.filename), d.checksum)
            if d.extract:
                stem = d.filename.split(".")[0]
                extract(dest, os.path.join(raw, "x", stem))
        return raw

    def items(self, raw: str) -> Iterable[Item]:
        """Yield the source files to preprocess (implemented per pack)."""
        raise NotImplementedError


# ── Worker ──────────────────────────────────────────────────────────────────


def _process(item: Item, pack_meta: dict, root: str) -> dict:
    """Preprocess one item; returns a manifest dict or {"rejected": reason}."""
    from gen.sounds.classify import sanity_reject
    from gen.sounds.prep import estimate_midi, prepare, write_flac

    p = prepare(item.src, max_s=item.max_s, mono=item.mono, mix=getattr(item, "mix", None) or None)
    if p is None:
        return {"id": item.id, "rejected": "unreadable, silent or too short", "src": item.original_file}
    if item.role != "pitched":
        reason = sanity_reject(item.role, p)
        if reason:
            return {"id": item.id, "rejected": reason, "src": item.original_file}
    est = None
    if item.role == "pitched" and item.pitch_midi is not None:
        est = estimate_midi(p.audio, p.sr, expected=item.pitch_midi)
        # Mismatch by more than 0.6 semitones (octave errors of the estimator
        # are tolerated) means a wrong name / broken file: drop it. Above
        # MIDI 84 the estimate is coarser (few samples per period): wider tolerance.
        if est is not None:
            d = (est - item.pitch_midi) % 12
            tol = 0.6 + max(0.0, (est - 84) / 12 * 0.6)
            if min(d, 12 - d) > tol:
                return {"id": item.id, "rejected": f"pitch mismatch: name {item.pitch_midi}, est {est:.2f}", "src": item.original_file}
    rel = os.path.join("samples", item.id + ".flac")
    out = os.path.join(root, rel)
    write_flac(out, p.audio, p.sr)
    return {
        "id": item.id,
        "path": rel,
        "role": item.role,
        "kit": item.kit,
        "style": item.style,
        "source_pack": pack_meta["name"],
        "original_file": item.original_file,
        "licence": item.licence or pack_meta["licence"],
        "licence_url": item.licence_url or pack_meta["licence_url"],
        "attribution": item.attribution or pack_meta["attribution"],
        "source_url": item.source_url or pack_meta["source_url"],
        "sha256": file_hash(out),
        "sr": p.sr,
        "channels": int(p.audio.shape[1]),
        "duration_s": round(len(p.audio) / p.sr, 6),
        "onset_offset_s": round(p.onset_offset_s, 6),
        "peak_db": round(p.peak_db, 3),
        "loudness": round(p.loudness, 3),
        "pitch_midi": item.pitch_midi,
        "velocity_layer": item.velocity_layer,
        "family": item.family,
        "instrument": item.instrument,
        "n_velocity_layers": item.n_velocity_layers,
        "round_robin": item.round_robin,
        "pitch_est_midi": None if est is None else round(est, 3),
        "rms_db": round(p.rms_db, 3),
        "centroid_hz": round(p.centroid_hz, 1),
        "decay_s": round(p.decay_s, 4),
        "tags": item.tags,
    }


def _process_safe(args: tuple) -> dict:
    """Pool entry point: never raises (a crash becomes a rejection)."""
    item, meta, root = args
    try:
        return _process(item, meta, root)
    except Exception as exc:  # broken file must not kill the whole pack
        return {"id": item.id, "rejected": f"error: {exc!r}", "src": item.original_file}


# ── Pack runner ─────────────────────────────────────────────────────────────


def _read_jsonl(path: str) -> list[dict]:
    """All JSON lines of a file ([] when missing; a torn last line is skipped)."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def run_pack(pack: Pack, root: str | None = None, workers: int = 4, limit: int | None = None) -> dict:
    """Fetch + preprocess one pack (resumable). Returns counts."""
    root = paths.data_root(root)
    final = paths.pack_manifest(pack.name, root)
    if os.path.exists(final) and limit is None:
        return {"pack": pack.name, "status": "already done"}
    raw = pack.fetch(root)
    items = list(pack.items(raw))
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{pack.name}: duplicate sample ids")
    if limit is not None:
        items = items[:limit]
    os.makedirs(os.path.dirname(final), exist_ok=True)
    partial = final.replace(".jsonl", ".partial.jsonl")
    rejected = final.replace(".jsonl", ".rejected.jsonl")
    done = {d["id"] for d in _read_jsonl(partial)} | {d["id"] for d in _read_jsonl(rejected)}
    todo = [it for it in items if it.id not in done]
    meta = {k: getattr(pack, k) for k in ("name", "licence", "licence_url", "attribution", "source_url")}
    print(f"[{pack.name}] {len(items)} items, {len(todo)} to process", flush=True)
    with open(partial, "a") as ok_fh, open(rejected, "a") as bad_fh:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for n, res in enumerate(ex.map(_process_safe, [(it, meta, root) for it in todo], chunksize=4)):
                fh = bad_fh if "rejected" in res else ok_fh
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                if n % 200 == 0:
                    print(f"[{pack.name}] {n}/{len(todo)}", flush=True)
    keep = {it.id for it in items}
    rows = {d["id"]: d for d in _read_jsonl(partial) if d["id"] in keep}
    n_rej = len({d["id"] for d in _read_jsonl(rejected) if d["id"] in keep})
    _calibrate_octaves(rows)
    if limit is None:
        tmp = final + ".tmp"
        with open(tmp, "w") as fh:
            for k in sorted(rows):
                fh.write(json.dumps(rows[k]) + "\n")
        os.replace(tmp, final)
    return {"pack": pack.name, "kept": len(rows), "rejected": n_rej}


def _calibrate_octaves(rows: dict[str, dict]) -> None:
    """Fix whole-octave naming offsets per instrument (in place).

    Sample names use different octave conventions (C3 or C4 = MIDI 60). The
    per-instrument median of (estimated - named) pitch, rounded to 12,
    corrects the roots of all zones of that instrument consistently.
    """
    import statistics

    diffs: dict[str, list[float]] = {}
    for r in rows.values():
        if r.get("instrument") and r.get("pitch_midi") is not None and r.get("pitch_est_midi") is not None:
            diffs.setdefault(r["instrument"], []).append(r["pitch_est_midi"] - r["pitch_midi"])
    for inst, ds in diffs.items():
        off = 12 * round(statistics.median(ds) / 12)
        if off:
            print(f"[calibrate] {inst}: octave offset {off:+d} semitones ({len(ds)} zones)")
            for r in rows.values():
                if r.get("instrument") == inst and r.get("pitch_midi") is not None:
                    r["pitch_midi"] += off


def merge_manifest(root: str | None = None) -> int:
    """Merge all finished `packs/*.jsonl` into `manifest.jsonl` (sorted, atomic)."""
    root = paths.data_root(root)
    pdir = os.path.join(root, "packs")
    rows: dict[str, dict] = {}
    if os.path.isdir(pdir):
        for fn in sorted(os.listdir(pdir)):
            if fn.endswith(".jsonl") and not fn.endswith((".partial.jsonl", ".rejected.jsonl")):
                for d in _read_jsonl(os.path.join(pdir, fn)):
                    rows[d["id"]] = d
    out = paths.manifest_path(root)
    os.makedirs(root, exist_ok=True)
    with open(out + ".tmp", "w") as fh:
        for k in sorted(rows):
            fh.write(json.dumps(rows[k]) + "\n")
    os.replace(out + ".tmp", out)
    return len(rows)


def item_dict(item: Item) -> dict:
    """Debug helper: an Item as a plain dict."""
    return asdict(item)
