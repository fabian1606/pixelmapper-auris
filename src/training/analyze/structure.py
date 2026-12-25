"""
Song structure of a whole track: section boundaries + labels and build-up → drop.

`allin1` (Kim & Nam 2023) was evaluated as an option but not used: it needs
NATTEN's legacy 1-D/2-D neighbourhood-attention ops (removed in NATTEN ≥ 0.20,
older NATTEN has no macOS arm64 build) and madmom; its checkpoints are trained
on all of Harmonix, so they could not be evaluated on Harmonix either
(README.md § structure). Instead: SSM / novelty segmentation on bar-synchronous
features of the mix and the stems (`segment.py`), with future context, and
rule-based build-up / drop detection on stem levels (`buildup.py`).

API: `compute_structure(audio_path, track_id, grid) -> dict`
  {"sections": [{start, end, kind, label, conf}],   # kind = function (intro, verse, ...), label = letter
   "buildups": [{start, drop, conf}],             # start None = drop without build-up
   "events":   [{t, bar, type, conf}],             # section (+ kind) / buildup_start / drop
   "novelty":  [per bar]}
Cache: `cache/<track>/structure.json`.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import buildup  # noqa: E402
import segment  # noqa: E402
from audio_io import duration_of, load_audio, merge_json, read_json, write_json  # noqa: E402
from common import track_cache  # noqa: E402
from structure_feats import audio_features  # noqa: E402

#: Bump when the output changes.
STRUCTURE_VERSION = 5  # 4: generator names (section kind / label, "section" events); 5: drops from the low end
#: Weight of each feature group in the combined novelty.
GROUP_WEIGHTS = {"timbre": 1.0, "chroma": 0.7, "bands": 0.7, "stems": 1.2, "energy": 0.5}


def _rel(values: np.ndarray) -> np.ndarray:
    """Rank a per-segment value into [0, 1] by min/max."""
    lo, hi = values.min(), values.max()
    return (values - lo) / (hi - lo) if hi > lo else np.full(len(values), 0.5)


def rhythm_level(feats: dict[str, np.ndarray]) -> np.ndarray:
    """Per bar dB level of drums + bass (stems) or of the sub + bass bands (mel only)."""
    if "stems" in feats:
        names = list(feats["stem_names"])
        lv = feats["stems"][:, [names.index("drums"), names.index("bass")]]
        return 10 * np.log10((10 ** (lv / 10)).sum(axis=1) + 1e-12)
    b = feats["bands"][:, :2]
    return 10 * np.log10((10 ** (b / 10)).sum(axis=1) + 1e-12)


def structure_from_features(feats: dict[str, np.ndarray], bar_starts: list[float], bar_ends: list[float],
                            params: dict | None = None, weights: dict | None = None) -> dict:
    """Sections, build-ups and events from feature groups (audio or Harmonix mel)."""
    groups = {k: v for k, v in feats.items() if k != "stem_names"}
    nov = segment.combined_novelty(groups, params, weights or GROUP_WEIGHTS)
    picked = segment.pick_boundaries(nov, params)
    rhythm = rhythm_level(feats)
    # Low end of the mix (sub band < 90 Hz): its return defines a drop (see buildup.py). Without stems
    # (Harmonix mel) the rhythm level already is the sub + bass bands, so that path stays as evaluated.
    drops = buildup.detect(rhythm, feats["energy"], low_db=feats["bands"][:, 0] if "stems" in feats else None)
    # Drops are section starts too (merged with novelty boundaries closer than 2 bars).
    strength = dict(picked)
    for d in drops:
        for b in [d["drop_bar"], d["buildup_bar"]]:
            if b is None or b == 0:
                continue
            near = [k for k in strength if abs(k - b) < 2]
            for k in near:
                strength.pop(k)
            strength[b] = max([d["conf"]] + [s for k, s in picked if k in near])
    bounds = sorted(strength)
    clusters = segment.cluster_segments(groups, bounds, params)
    edges = [0, *bounds, len(bar_starts)]
    seg_energy = _rel(np.array([feats["energy"][a:b, 0].mean() for a, b in zip(edges[:-1], edges[1:])]))
    seg_rhythm = _rel(np.array([rhythm[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]))
    drop_segs = {edges.index(d["drop_bar"]) for d in drops if d["drop_bar"] in edges}
    build_segs = {edges.index(d["buildup_bar"]) for d in drops if d["buildup_bar"] in edges}
    labels = segment.functional_labels(seg_energy, seg_rhythm, clusters, drop_segs, build_segs)

    sections = []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        conf = 1.0 if a == 0 else strength[a]
        sections.append({"start": round(bar_starts[a], 3), "end": round(bar_ends[b - 1], 3), "kind": labels[i],
                         "label": chr(65 + clusters[i] % 26), "conf": round(float(conf) * 0.8, 3),
                         "start_bar": int(a)})
    events = [{"t": s["start"], "bar": s["start_bar"], "type": "section", "kind": s["kind"],
               "conf": s["conf"]} for s in sections[1:]]
    builds = []
    for d in drops:
        bu = d["buildup_bar"]
        builds.append({"start": round(bar_starts[bu], 3) if bu is not None else None,
                       "drop": round(bar_starts[d["drop_bar"]], 3), "conf": d["conf"], "jump_db": d["jump_db"]})
        if bu is not None:
            events.append({"t": round(bar_starts[bu], 3), "bar": int(bu), "type": "buildup_start", "conf": d["conf"]})
        events.append({"t": round(bar_starts[d["drop_bar"]], 3), "bar": int(d["drop_bar"]), "type": "drop", "conf": d["conf"]})
    events.sort(key=lambda e: (e["t"], e["type"]))
    return {"sections": sections, "buildups": builds, "events": events, "novelty": [round(float(v), 3) for v in nov]}


def compute_structure(audio_path: str, track_id: str, grid: dict, force: bool = False) -> dict:
    """Structure of one track from its audio, its grid and (if cached) its htdemucs_6s stems."""
    cache = track_cache(track_id)
    path = os.path.join(cache, "structure.json")
    bars = grid["bars"]
    cached = read_json(path)
    if cached and not force and cached.get("version") == STRUCTURE_VERSION and cached.get("n_bars") == len(bars):
        return cached["structure"]
    started = time.time()
    try:
        import separate

        stems = separate.cached_stems(track_id, "htdemucs_6s")
    except Exception:  # noqa: BLE001
        stems = None
    y, sr = load_audio(audio_path, sr=22050, mono=True)
    spans = [(b["start"], b["end"]) for b in bars]
    feats = audio_features(y, sr, spans, stems)
    result = structure_from_features(feats, [b["start"] for b in bars], [b["end"] for b in bars])
    result["inputs"] = "mix + htdemucs_6s stems" if stems else "mix only"
    took = time.time() - started
    write_json(path, {"version": STRUCTURE_VERSION, "n_bars": len(bars), "structure": result})
    dur = duration_of(audio_path)
    merge_json(os.path.join(cache, "timing.json"), "structure",
               {"seconds": round(took, 1), "audio_seconds": round(dur, 2), "rtf": round(took / dur, 3)})
    return result


if __name__ == "__main__":
    import grid as grid_mod

    for arg in [a for a in sys.argv[1:] if not a.startswith("--")]:
        tid = os.path.splitext(os.path.basename(arg))[0]
        g = grid_mod.compute_grid(arg, tid)
        st = compute_structure(arg, tid, g, force="--force" in sys.argv)
        secs = " | ".join(f"{s['start']:.0f} {s['kind']}/{s['label']}" for s in st["sections"])
        drops = ", ".join(f"{b['start']}→{b['drop']}" for b in st["buildups"])
        print(f"{tid}: {secs}\n   build-up→drop: {drops or '-'}", flush=True)
