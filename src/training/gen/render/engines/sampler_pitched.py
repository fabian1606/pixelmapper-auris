"""Pitched multi-sample playback (sampler mode "pitched").

Instrument choice (`choose_instrument`): `lib.instruments(family)` for the
query's `family` (a name or a list of names), optionally restricted to
`query.styles` (falls back to all styles when `any_style`) and without the
instruments whose id contains one of `query.exclude`. Instruments whose
sampled roots do not cover the layer's notes are dropped (mean distance of
the note pitches to the nearest root <= MAX_MEAN_SHIFT semitones; when none
fits, the best-fitting ones stay), so a cello section is not repitched two
octaves up. `pick` then selects one deterministically, with instruments from
16 kHz sources (tag "sr16k": NSynth, no content above 8 kHz) weighted
SR16K_WEIGHT against full-band ones — they are the majority of some families
and would make the mixes dull.

Per note: `inst.zone_for(pitch, vel, rr)` (the nearest root and velocity
layer; rr cycles per pitch), repitched with `dsp.resample_hermite` by
`pitch - root` semitones (attack stays at sample 0), held for `note.dur`,
then a cosine release fade of `release_s` that ends at exactly 0. Sustained
families (SUSTAIN_FAMILIES) are cross-fade looped when the note is longer
than the sample. Levels: one normalisation per instrument from the loudest
zone's manifest `peak_db` (keeps the natural velocity-layer levels), times
`vel ** vel_gamma`; single-layer instruments are also darkened at low
velocity.
"""

from __future__ import annotations

import zlib

import numpy as np

from gen.render.engines.base import RenderContext, VoiceCache, place_voices
from gen.render.engines.sampler_audio import prepared
from gen.score import Note

PEAK = 0.5
MAX_S = 12.0  # longest kept sample tail (s)
MAX_MEAN_SHIFT = 3.5  # semitones: mean |note - nearest root| an instrument may need
SR16K_WEIGHT = 0.3  # pick weight of band-limited (16 kHz source) instruments
SUSTAIN_FAMILIES = ("strings", "organ", "brass", "reed", "flute", "vocal")
LOOP_XFADE_S = 0.25  # cross-fade length of the sustain loop


def _is_sr16k(lib, inst) -> bool:
    """True when the instrument's samples come from a 16 kHz source."""
    tags = getattr(lib.info(inst.zones[0].sample_id), "tags", None) or ()
    return "sr16k" in tags


def _mean_shift(inst, pitches: np.ndarray, counts: np.ndarray) -> float:
    """Note-weighted mean distance (semitones) of `pitches` to the nearest root."""
    roots = np.unique([z.pitch_midi for z in inst.zones])
    d = np.abs(pitches[:, None] - roots[None, :]).min(axis=1)
    return float((d * counts).sum() / max(counts.sum(), 1))


def track_u(score_seed: int, key: str) -> float:
    """Uniform [0, 1) hash of (track, key): one decision for all layers of a track."""
    return zlib.crc32(f"{score_seed & 0xFFFFFFFF}:{key}".encode()) / 2 ** 32


def choose_instrument(p: dict, lib, notes: list[Note], score_seed: int = 0):
    """Deterministic instrument choice for the query and the layer's notes.

    Preset params beyond the query: `track_gate` (0..1): the sampled
    instrument is only used in that share of tracks (hash of the score seed
    and `gate_key`, so all layers with the same key decide alike; otherwise
    NoSamples -> fallback); `track_pick`: the pick comes from the score seed
    instead of the layer, so e.g. lead and double vocals share an instrument.
    Query `max_mean_shift`: NoSamples when even the best-fitting instrument
    needs more repitching than that (semitones, note-weighted mean).
    """
    from gen.render.engines.sampler import NoSamples

    q = p["query"]
    gate = p.get("track_gate")
    if gate is not None and track_u(score_seed, "gate:" + str(p.get("gate_key", "x"))) >= float(gate):
        raise NoSamples("track gate")
    fam = q.get("family")
    fams = list(fam) if isinstance(fam, (list, tuple)) else [fam]
    insts = [i for f in fams for i in lib.instruments(f)]
    styles = q.get("styles")
    if styles:
        pref = [i for i in insts if i.style in styles]
        insts = pref or (insts if q.get("any_style", True) else [])
    excl = [str(e) for e in q.get("exclude", [])]  # id substrings (e.g. "pizz" for pads)
    insts = sorted((i for i in insts if i.zones and not any(e in i.id for e in excl)), key=lambda i: i.id)
    if not insts:
        raise NoSamples(f"family {fam}")
    if notes:
        pitches, counts = np.unique([int(n.pitch) for n in notes], return_counts=True)
        shift = [_mean_shift(i, pitches, counts) for i in insts]
        if min(shift) > float(q.get("max_mean_shift", 1e9)):
            raise NoSamples(f"no instrument of {fam} fits the note range")
        limit = max(MAX_MEAN_SHIFT, min(shift) + 0.5)
        insts = [i for i, s in zip(insts, shift) if s <= limit]
    w = np.array([SR16K_WEIGHT if _is_sr16k(lib, i) else 1.0 for i in insts])
    cum = np.cumsum(w) / w.sum()
    pick = track_u(score_seed, "pick:" + str(p.get("gate_key", "x"))) if p.get("track_pick") else float(p.get("pick", 0.0))
    k = int(np.searchsorted(cum, pick, side="right"))
    return insts[min(k, len(insts) - 1)]


def loop_extend(x: np.ndarray, n_total: int, sr: int) -> np.ndarray:
    """Extend a sustained sample to `n_total` samples by cross-fade looping
    its second half (equal-power cross-fades of LOOP_XFADE_S). Samples that
    decay (staccato / pizzicato: last quarter > 12 dB below the second
    quarter) are returned unchanged."""
    n = x.shape[0]
    xf = min(int(LOOP_XFADE_S * sr), n // 4)
    if n >= n_total or xf < 16:
        return x
    q = n // 4
    if np.sqrt(np.mean(x[3 * q - xf:n - xf] ** 2)) < 0.25 * np.sqrt(np.mean(x[q:2 * q] ** 2)):
        return x
    a = n // 2  # loop start; loop body = x[a : n - xf], cross-faded with x[n - xf : n]
    body = n - xf - a
    out = np.zeros((n_total,) + x.shape[1:], dtype=x.dtype)
    out[:n - xf] = x[:n - xf]
    fo = np.cos(np.linspace(0.0, np.pi / 2, xf))
    fi = np.sin(np.linspace(0.0, np.pi / 2, xf))
    if x.ndim == 2:
        fo, fi = fo[:, None], fi[:, None]
    pos = n - xf
    tail = x[n - xf:] * fo  # fading end of the previous pass
    while pos < n_total:
        seg = np.concatenate([x[a - xf:a] * fi + tail, x[a:a + body]], axis=0)  # fade into the loop start
        m = min(seg.shape[0], n_total - pos)
        out[pos:pos + m] = seg[:m]
        pos += m
        tail = x[a + body:a + body + xf] * fo
    return out


def render_pitched(p: dict, notes: list[Note], ctx: RenderContext, lib) -> np.ndarray:
    """Render pitched notes from a multi-sample instrument."""
    from gen.render.dsp import resample_hermite
    from gen.render.engines.sampler import darken

    sr = ctx.sr
    inst = choose_instrument(p, lib, notes, ctx.score_seed)
    sustain = inst.family in SUSTAIN_FAMILIES
    peak_db = max(float(lib.info(z.sample_id).peak_db) for z in inst.zones)
    norm = PEAK / max(10 ** (peak_db / 20.0), 1e-6)
    gamma = float(p.get("vel_gamma", 0.8))
    rel = max(float(p.get("release_s", 0.2)), 0.01)
    single_layer = inst.n_velocity_layers <= 1
    shifted = VoiceCache(max_items=256)
    rr_count: dict[int, int] = {}
    used: set[str] = set()

    def voice_fn(note: Note, i: int) -> np.ndarray:
        """Nearest zone, repitched, gated by note.dur + release."""
        rr = rr_count.get(note.pitch, 0)
        rr_count[note.pitch] = rr + 1
        z = inst.zone_for(int(note.pitch), float(note.vel), rr)
        used.add(z.sample_id)

        def make() -> np.ndarray:
            """Cleaned zone sample resampled to the note pitch."""
            x = np.asarray(prepared(lib, z.sample_id, sr, MAX_S)[0], dtype=np.float64)
            return resample_hermite(x, 2.0 ** ((note.pitch - z.pitch_midi) / 12.0), sr)

        x = shifted.get((z.sample_id, int(note.pitch)), make)
        gate = int(max(note.dur, 0.02) * sr)
        if sustain and gate + int(rel * sr) > x.shape[0]:
            x = loop_extend(x, gate + int(rel * sr), sr)
        m = min(x.shape[0], gate + int(rel * sr))
        y = x[:m] * (max(note.vel, 0.0) ** gamma * norm)
        if m > gate:
            w = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, m - gate))
            y[gate:] *= w[:, None]
        if single_layer and note.vel < 0.85:
            y = darken(y, note.vel, sr)
        return y

    out = place_voices(notes, ctx, voice_fn)
    ctx.info["sampler"] = "samples"
    ctx.info["samples"] = sorted(used)
    ctx.info["instrument"] = inst.id
    return out
