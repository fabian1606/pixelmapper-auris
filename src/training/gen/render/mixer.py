"""Score -> stems, pre-master mix and mastered mix (`render_score`).

For every layer: engine (dry, from preset["engine"]; kicks without a click
get one, `kick_top.py`) -> mix level (`levels.layer_level_db`: peak-calibrated
drums, loudness-balanced pitched layers) -> layer fx chain
(`layer_fx.apply_layer_fx`, incl. automation, sidechain, pan, delay and
reverb send) -> hit-level staging of kick / snare / clap
(`levels.hit_trim_db`) -> float32 stem. The pre-master is the exact float64 sum of the
float32 stems (cast to float32); the master chain (`master.py`) turns it
into the final mix.

Determinism: layer RNG = default_rng([seed, crc32(layer id)]), master RNG =
default_rng([seed, crc32("master")]); no global RNG anywhere.
"""

from __future__ import annotations

import sys
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from gen.render import kick_top, layer_fx
from gen.render.engines import get_engine
from gen.render.engines.base import RenderContext
from gen.render.levels import hit_trim_db, layer_level_db, ring_out
from gen.render.master import master_chain
from gen.render.presets import make_preset
from gen.score import Score

_LIB_CACHE: dict = {}


@dataclass
class RenderResult:
    """Output of `render_score`."""

    sr: int
    stems: dict[str, np.ndarray]  # layer id -> float32 (n, 2)
    premaster: np.ndarray  # float32 (n, 2) == sum of stems
    mix: np.ndarray  # float32 (n, 2) after the master chain
    master_info: dict  # applied master params, gain reduction, LUFS
    layer_info: dict = field(default_factory=dict)  # per layer: engine report, timing


def default_library():
    """Lazily constructed per-process SampleLibrary, or None if unavailable."""
    if "lib" not in _LIB_CACHE:
        lib = None
        try:
            from gen.sounds.library import SampleLibrary  # workstream S

            lib = SampleLibrary()
        except Exception as e:  # missing module, no data yet, ...
            print(f"[render] sample library unavailable ({type(e).__name__}: {e}); synthesis only",
                  file=sys.stderr)
        _LIB_CACHE["lib"] = lib
    return _LIB_CACHE["lib"]


def layer_rng(seed: int, *keys: str) -> np.random.Generator:
    """Deterministic RNG from the score seed and string keys."""
    return np.random.default_rng([seed & 0xFFFFFFFF] + [zlib.crc32(k.encode()) for k in keys])


def _resolve_preset(layer, genre: str, seed: int) -> dict:
    """Layer preset; stub/missing presets are replaced by a fresh one."""
    preset = (layer.instrument or {}).get("preset") or {}
    if preset.get("engine") in (None, "stub"):
        preset = make_preset(layer.role, genre, layer_rng(seed, layer.id, "preset"))
    return preset


def render_layer(score: Score, layer, lib, n: int | None = None) -> tuple[np.ndarray, dict]:
    """Render one layer of `score` to its finished float32 stem `(n, 2)`.

    Engine -> mix level -> layer fx chain (incl. sidechain from another layer
    of the score). Returns (stem, layer info). Deterministic from the score
    seed and the layer id, independent of the other layers' audio, so single
    layers can be re-rendered (diag_beats.py does that for its variants).
    """
    sr = int(score.sr)
    n = int(round(score.duration_s * sr)) if n is None else n
    t0 = time.perf_counter()
    preset = _resolve_preset(layer, score.genre, score.seed)
    preset = ring_out(preset, layer.role, score.genre, layer_rng(score.seed, layer.id, "ring"))  # basses ring
    rng = layer_rng(score.seed, layer.id)
    ctx = RenderContext(sr=sr, n=n, tempo_bpm=float(score.tempo_bpm), style=score.genre,
                        layer_id=layer.id, score_seed=int(score.seed), rng=rng, library=lib)
    notes = sorted(layer.notes, key=lambda nt: nt.t)
    dry = get_engine(preset["engine"])(preset, notes, ctx)
    if layer.role == "kick":  # dull sub-only kicks get a click layer (kick_top.py)
        dry, top_info = kick_top.add_kick_top(dry, notes, sr, layer_rng(score.seed, layer.id, "top"), score.genre)
        ctx.info.update(top_info)
    t_eng = time.perf_counter() - t0
    duck = None
    sc = layer.sidechain
    src = next((lay for lay in score.layers if sc and lay.id == sc.get("source")), None)
    if src is not None:
        duck = layer_fx.sidechain_env(src, n, sr, float(sc.get("depth_db", 6.0)), float(sc.get("release_s", 0.2)))
    level_db, level_info = layer_level_db(layer.role, score.genre, dry, sr, layer.id)
    level_db += float(ctx.info.get("level_trim_db", preset.get("mix_trim_db", 0.0)))  # e.g. synthetic voice
    stem = layer_fx.apply_layer_fx(dry, layer, preset, sr, float(score.tempo_bpm),
                                   layer_rng(score.seed, layer.id, "fx"), duck, level_db)
    del dry
    stem32 = np.asarray(stem, dtype=np.float32)
    # Kick / snare / clap: stage by the level of the strong hits of the finished stem.
    fx = preset.get("fx", {}) or {}
    trim, hit_info = hit_trim_db(layer.role, score.genre, stem32, notes, sr,
                                 float(fx.get("level_db", 0.0)) + float(layer.gain_db))
    if trim != 0.0:
        stem32 *= np.float32(10.0 ** (trim / 20.0))
    level_info = {**level_info, **hit_info}
    dt = time.perf_counter() - t0
    info = {"engine": preset["engine"], "name": preset.get("name", ""), "n_notes": len(notes),
            "render_s": round(dt, 3), "engine_s": round(t_eng, 3), **level_info, **ctx.info}
    return stem32, info


def render_score(score: Score, library=None, progress: bool = False, stem_sink=None) -> RenderResult:
    """Render all layers of `score` and master them.

    `library`: a SampleLibrary, None (= default per-process library if
    available) or False (= synthesis only). `stem_sink`: optional callable
    `(layer_id, stem float32 (n,2))` that receives each stem as soon as it is
    rendered (e.g. to write it to disk); the stems are then NOT kept in
    `RenderResult.stems` (saves ~85 MB per layer of a 4-minute track).
    """
    sr = int(score.sr)
    n = int(round(score.duration_s * sr))
    lib = default_library() if library is None else (library or None)
    stems: dict[str, np.ndarray] = {}
    info: dict = {}
    pre = np.zeros((n, 2), dtype=np.float64)
    for layer in score.layers:
        stem32, li = render_layer(score, layer, lib, n)
        if stem_sink is not None:
            stem_sink(layer.id, stem32)
        else:
            stems[layer.id] = stem32
        pre += stem32
        n_notes = li.pop("n_notes")
        info[layer.id] = li
        if progress:
            print(f"[render] {layer.id:24s} {li['engine']:12s} {n_notes:5d} notes {li['render_s']:6.2f}s "
                  f"(engine {li['engine_s']:5.2f}s)", file=sys.stderr)
        del stem32
    premaster = pre.astype(np.float32)
    del pre
    t0 = time.perf_counter()
    mix, minfo = master_chain(premaster, sr, score.genre, layer_rng(score.seed, "master"), score.master)
    if progress:
        print(f"[render] master {time.perf_counter() - t0:.2f}s  lufs={minfo.get('lufs'):.2f}",
              file=sys.stderr)
    return RenderResult(sr=sr, stems=stems, premaster=premaster, mix=mix, master_info=minfo, layer_info=info)
