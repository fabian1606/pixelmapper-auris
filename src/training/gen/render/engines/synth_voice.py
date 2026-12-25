"""One voice of the subtractive engine: oscillators -> filter -> drive -> VCA.

A voice renders a *chain* of notes (one note for poly presets, several
legato notes for mono presets): pitch glides between the chain's notes, the
envelopes are triggered once at the chain start (no retrigger on legato,
303-style), velocity / accent steps change the level per note.

Params schema (`preset["params"]`, all keys optional, see presets_synth*.py):
    oscs     [{"shape": saw|pulse|square|tri|sine, "level", "semi", "cents",
               "pw", "pwm_depth", "pwm_rate", "voices" (unison / supersaw count),
               "detune" (semitones between outer copies), "spread" (stereo 0..1),
               "drift_cents", "drift_rate" (slow detune LFO, reese phasing)}]
    sub      level of a sine/square one octave below; "sub_shape": sine|square
    noise    white noise level
    filter   {"mode": lp|bp|hp, "cutoff_hz", "res" 0..1, "stages" 1|2,
              "env_oct", "keytrack" 0..1, "vel_oct", "lfo_rate", "lfo_oct"}
    fenv/amp {"a", "d", "s", "r"} (seconds / sustain 0..1)
    vibrato  {"rate", "cents", "delay"}
    drive    0..1, "drive_kind" tanh|asym|fold
    accent   {"env_oct", "res", "gain_db"} extra amounts for notes tagged "accent"
    vel      {"sens", "curve"} level response; filter brightness via filter.vel_oct
    glide_s  portamento time (mono presets)
    phase_reset  oscillators start at phase 0 on every note (subs, 808s)
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from gen.render import dsp
from gen.render.engines.synth_common import vel_gain
from gen.render.engines.synth_osc import SHAPES, spread_pans, stack_osc, supersaw_offsets, white_noise

# Minimum attack (s): energy at the onset sample but no click.
MIN_ATTACK_S = 0.001
# Oscillators whose highest frequency exceeds this run at 2x sample rate.
OVERSAMPLE_ABOVE_HZ = 800.0


def _pitch_track(n: int, sr: int, starts: np.ndarray, pitches: np.ndarray, glide_s: float,
                 start_pitch: float | None) -> np.ndarray:
    """Per-sample MIDI pitch: steps to each note, gliding exponentially over
    ~glide_s from wherever the pitch currently is (no glide when glide_s=0)."""
    track = np.empty(n)
    cur = float(pitches[0]) if start_pitch is None else float(start_pitch)
    tau = max(glide_s, 1e-4) / 4.0  # ~98 % of the way after glide_s
    for k in range(len(starts)):
        a = int(starts[k])
        b = int(starts[k + 1]) if k + 1 < len(starts) else n
        if b <= a:
            continue
        tgt = float(pitches[k])
        if glide_s > 0 and abs(cur - tgt) > 1e-6:
            t = np.arange(b - a) / sr
            seg = tgt + (cur - tgt) * np.exp(-t / tau)
        else:
            seg = np.full(b - a, tgt)
        track[a:b] = seg
        cur = float(seg[-1])
    return track


def _steps(n: int, sr: int, starts: np.ndarray, values: np.ndarray, ramp_s: float = 0.003) -> np.ndarray:
    """Step function changing to values[k] at starts[k] with short linear ramps."""
    if len(values) == 1:
        return np.full(n, float(values[0]))
    r = ramp_s * sr
    xs, ys = [0.0], [float(values[0])]
    for k in range(1, len(values)):
        s = float(starts[k])
        xs += [s, s + r]
        ys += [float(values[k - 1]), float(values[k])]
    return np.interp(np.arange(n, dtype=np.float64), xs, ys)


def _oscillators(p: dict, freq: np.ndarray, sr: int, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """Mixed oscillator section -> (stereo (n,2), is_stereo)."""
    n = freq.shape[0]
    out = np.zeros((n, 2))
    stereo = False
    t = np.arange(n) / sr
    for o in p.get("oscs", [{"shape": "saw", "level": 1.0}]):
        lvl = float(o.get("level", 1.0))
        if lvl <= 0:
            continue
        cents = float(o.get("semi", 0.0)) * 100.0 + float(o.get("cents", 0.0))
        f = freq * 2.0 ** (cents / 1200.0)
        dc = float(o.get("drift_cents", 0.0))
        if dc > 0:
            # Slow detune drift (reese phasing / analog instability).
            f = f * 2.0 ** (dc * np.sin(2 * math.pi * float(o.get("drift_rate", 0.2)) * t + rng.random() * 6.28) / 1200.0)
        nv = int(o.get("voices", 1))
        ratios = supersaw_offsets(nv, float(o.get("detune", 0.0))) if nv > 1 else np.ones(1)
        spread = float(o.get("spread", 0.0)) if nv > 1 else 0.0
        pans = spread_pans(nv, spread)
        stereo |= spread > 0
        shape = SHAPES[o.get("shape", "saw")]
        # Phase reset (sub / 808): every note starts its cycle at phase 0.
        phases = np.zeros(nv) if p.get("phase_reset", False) else rng.random(nv)
        args = (shape, ratios, pans, phases, float(o.get("pw", 0.5)), float(o.get("pwm_depth", 0.0)),
                float(o.get("pwm_rate", 0.5)))
        if shape != 3 and float(f.max()) * float(ratios.max()) > OVERSAMPLE_ABOVE_HZ:
            # High notes: PolyBLEP at 2x + FIR decimation (in-band aliases
            # of a C7 saw drop from about -37 dB to about -58 dB).
            x2 = stack_osc(np.ascontiguousarray(np.repeat(f, 2)), float(2 * sr), *args)
            x = signal.resample_poly(x2, 1, 2, axis=0)[:n]
        else:
            x = stack_osc(np.ascontiguousarray(f), float(sr), *args)
        out += lvl * x
    sub = float(p.get("sub", 0.0))
    if sub > 0:
        shape = 1 if p.get("sub_shape", "sine") == "square" else 3
        x = stack_osc(np.ascontiguousarray(freq * 0.5), float(sr), shape, np.ones(1), np.zeros(1),
                      np.zeros(1), 0.5, 0.0, 0.0)
        out += sub * x
    nz = float(p.get("noise", 0.0))
    if nz > 0:
        w = white_noise(n, int(rng.integers(0, 2**31 - 1)))
        out += nz * w[:, None]
    return out, stereo


def release_s(p: dict) -> float:
    """Amp release time (s, to -60 dB) of a subtractive preset."""
    return max(float(p.get("amp", {}).get("r", 0.1)), 0.004)


def render_chain(p: dict, sr: int, offsets_s: list[float], pitches: list[float], vels: list[float],
                 accents: list[bool], gate_s: float, start_pitch: float | None, seed: int,
                 held: bool = False) -> np.ndarray:
    """Render one voice for a chain of notes (offsets relative to the chain start).

    Returns mono (m,) or stereo (m,2); sample 0 is the first note's onset.
    `held=True` renders only `gate_s` seconds of the held sound (no release;
    used by `HeldCache`, which adds the release itself).
    """
    rng = np.random.default_rng(seed)
    amp = p.get("amp", {})
    a, d, s, r = (max(float(amp.get("a", 0.002)), MIN_ATTACK_S), float(amp.get("d", 0.3)),
                  float(amp.get("s", 0.8)), release_s(p))
    n = int(gate_s * sr) + 1 if held else int((gate_s + r + 0.005) * sr) + 1
    starts = np.round(np.asarray(offsets_s) * sr).astype(np.int64)
    pit = np.asarray(pitches, dtype=np.float64)
    # ── Pitch: glide + vibrato ──
    track = _pitch_track(n, sr, starts, pit, float(p.get("glide_s", 0.0)), start_pitch)
    vib = p.get("vibrato")
    t = np.arange(n) / sr
    if vib and vib.get("cents", 0) > 0:
        ramp = np.clip((t - vib.get("delay", 0.2)) / 0.3, 0.0, 1.0)
        track = track + vib["cents"] / 100.0 * ramp * np.sin(2 * math.pi * vib.get("rate", 5.0) * t)
    freq = dsp.midi_to_hz(track)
    x, stereo = _oscillators(p, freq, sr, rng)
    if not stereo:
        x = x[:, 0]
    # ── Filter ──
    flt = p.get("filter", {})
    vel_arr = _steps(n, sr, starts, np.asarray(vels))
    acc0 = 1.0 if accents[0] else 0.0
    acc = p.get("accent", {})
    fe = p.get("fenv", {})
    fenv = dsp.adsr(n, sr, max(float(fe.get("a", 0.001)), 0.0005), float(fe.get("d", 0.3)),
                    float(fe.get("s", 0.0)), float(fe.get("r", 0.2)), gate_s)
    if acc0:
        # Accented 303 notes: the filter envelope decays faster and goes higher.
        fenv = fenv ** 1.5
    oct_ = (math.log2(float(flt.get("cutoff_hz", 2000.0)))
            + float(flt.get("keytrack", 0.5)) * (track - 60.0) / 12.0
            + (float(flt.get("env_oct", 2.0)) + acc0 * float(acc.get("env_oct", 0.0))) * fenv
            + float(flt.get("vel_oct", 1.0)) * (vel_arr - 0.75))
    if flt.get("lfo_oct", 0.0) > 0:
        oct_ = oct_ + flt["lfo_oct"] * np.sin(2 * math.pi * flt.get("lfo_rate", 0.2) * t + rng.random() * 6.28)
    fc = np.clip(np.power(2.0, oct_), 20.0, 0.45 * sr)
    res = min(float(flt.get("res", 0.2)) + acc0 * float(acc.get("res", 0.0)), 0.97)
    q = 0.7071 + 14.0 * res * res
    y = dsp.svf(x, fc, q, sr, flt.get("mode", "lp"), int(flt.get("stages", 2)))
    # ── Drive ──
    drv = float(p.get("drive", 0.0))
    if drv > 0:
        y = dsp.saturate(y / 1.5, drv, p.get("drive_kind", "tanh")) * 1.5
    # ── VCA ──
    env = dsp.adsr(n, sr, a, d, s, r, gate_s)
    vs = p.get("vel", {})
    lvl = np.array([vel_gain(v, float(vs.get("sens", 0.7)), float(vs.get("curve", 1.6))) for v in vels])
    if acc.get("gain_db", 0.0):
        lvl = lvl * np.where(np.asarray(accents), dsp.db_to_amp(acc["gain_db"]), 1.0)
    g = env * _steps(n, sr, starts, lvl)
    y = y * (g if y.ndim == 1 else g[:, None])
    return dsp.fade_edges(y, sr, 0.0, 3.0)
