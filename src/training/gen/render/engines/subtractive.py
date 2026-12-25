"""Engine "subtractive": virtual-analog synth (bass, sub, pads, stabs, plucks,
arps, leads, acid 303, reese, supersaw).

Voice DSP lives in `synth_voice.py` (oscillators in `synth_osc.py`). This
module does voice allocation:
- poly presets (`params.mono` false): one voice per note via `place_voices`,
  cached as held sounds per (pitch, velocity bucket, accent); the note
  length is applied afterwards (`HeldCache`: copy + release envelope);
- mono presets: notes are grouped into legato chains (overlap or "slide"
  tag) rendered as one continuous voice with glide and without envelope
  retrigger; each chain cuts the previous one with a 4 ms fade. With
  `glide_mode: "always"` a new chain also glides from the previous pitch
  (portamento) when it follows within 0.3 s.
The whole stem is scaled so one vel=1 note peaks ~0.5 and DC-blocked.
"""

from __future__ import annotations

import numpy as np

from gen.render.engines.base import RenderContext, bucket_vel, place_voices, vel_bucket
from gen.render.engines.synth_common import (HeldCache, finish, legato_chains, median_pitch, normalise_gain,
                                             place_mono, sorted_notes, voice_seed)
from gen.render.engines.synth_voice import release_s, render_chain
from gen.score import Note

# Note tag requesting portamento from the previous note (see _render_mono)
# and the glide time used when the preset itself has none.
GLIDE_TAG = "glide"
DEFAULT_GLIDE_S = 0.08
# Velocity buckets of the held-voice cache.
VEL_BUCKETS = 10


def _accent(nt: Note) -> bool:
    """True for notes tagged as accents (303 accent)."""
    return "accent" in nt.tags


def _held_cache(p: dict, ctx: RenderContext) -> HeldCache:
    """Held-voice cache keyed by (pitch, velocity bucket, accent)."""
    def make(key: tuple, length_s: float) -> np.ndarray:
        pitch, vb, acc = key
        return render_chain(p, ctx.sr, [0.0], [pitch], [bucket_vel(vb, VEL_BUCKETS)], [acc], length_s, None,
                            voice_seed(ctx, "v", pitch, vb, acc), held=True)
    return HeldCache(make, ctx.sr)


def _key(nt: Note) -> tuple:
    """Held-cache key of a note."""
    return (nt.pitch, vel_bucket(nt.vel, VEL_BUCKETS), _accent(nt))


def _render_mono(p: dict, notes: list[Note], ctx: RenderContext, out: np.ndarray, cache: HeldCache) -> int:
    """Monophonic allocation with legato chains + glide; returns #voices rendered."""
    sr = ctx.sr
    chains = legato_chains(notes)
    starts: list[int] = []
    bufs: list[np.ndarray] = []
    prev_pitch: float | None = None
    prev_end = -1e9
    always = p.get("glide_mode", "legato") == "always"
    rendered = 0
    for ci, ch in enumerate(chains):
        ns = [notes[i] for i in ch]
        s0 = int(round(ns[0].t * sr))
        # Offsets in whole samples so every note lands on round(t * sr).
        offs = [(int(round(nt.t * sr)) - s0) / sr for nt in ns]
        gate = max(ns[-1].t + ns[-1].dur - ns[0].t, 0.01)
        # "glide" tag (composer: trap 808 slide): portamento from the previous
        # note's pitch even after a gap; envelopes still retrigger.
        tagged = any(GLIDE_TAG in nt.tags for nt in ns)
        sp = prev_pitch if (prev_pitch is not None and (
            (always and ns[0].t - prev_end < 0.3) or GLIDE_TAG in ns[0].tags)) else None
        pc = p if (not tagged or float(p.get("glide_s", 0.0)) > 0) else {**p, "glide_s": DEFAULT_GLIDE_S}
        if len(ns) == 1 and sp is None:
            buf = cache.note(_key(ns[0]), max(ns[0].dur, 0.01), release_s(p))
        else:
            buf = render_chain(pc, sr, offs, [nt.pitch for nt in ns], [nt.vel for nt in ns],
                               [_accent(nt) for nt in ns], gate, sp, voice_seed(ctx, "chain", ci))
            rendered += 1
        starts.append(s0)
        bufs.append(buf)
        prev_pitch = float(ns[-1].pitch)
        prev_end = ns[-1].t + ns[-1].dur
    place_mono(starts, bufs, ctx.n, out, sr)
    return rendered


def render(preset: dict, notes: list[Note], ctx: RenderContext) -> np.ndarray:
    """Render the dry stereo stem (ctx.n, 2) of a subtractive-synth layer."""
    p = preset.get("params", {})
    sr = ctx.sr
    out = np.zeros((ctx.n, 2))
    notes = sorted_notes(notes)
    if not notes:
        return out
    cache = _held_cache(p, ctx)
    ref_p = median_pitch(notes)
    # Reference note: the median note length, but at least long enough for the
    # attack to reach full level (slow-attack pads played staccato would
    # otherwise be boosted until their long notes clip).
    att = float(p.get("amp", {}).get("a", 0.002))
    ref_d = float(np.clip(max(np.median([nt.dur for nt in notes]), 1.2 * att + 0.05), 0.05, 3.0))
    # Free-running oscillator phases change a voice's peak; the reference is
    # the median over three phase draws so one unlucky draw does not bias the level.
    gain = float(np.median([normalise_gain(lambda s=s: render_chain(p, sr, [0.0], [ref_p], [1.0], [False],
                                                                    ref_d, None, s)) for s in (1, 2, 3)]))
    # Glide-tagged notes need a mono voice (portamento from the previous note).
    if p.get("mono", False) or any(GLIDE_TAG in nt.tags for nt in notes):
        chains = _render_mono(p, notes, ctx, out, cache)
    else:
        def voice(nt: Note, i: int) -> np.ndarray:
            return cache.note(_key(nt), max(nt.dur, 0.01), release_s(p))
        place_voices(notes, ctx, voice, out)
        chains = 0
    out *= gain
    ctx.info.update({"engine": "subtractive", "name": preset.get("name", ""), "gain": round(gain, 4),
                     "cached_voices": cache.renders, "chain_voices": chains})
    return finish(out, sr)
