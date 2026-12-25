"""Per-layer effect chain: dry engine output -> finished stem.

Order (all rendered INTO the stem, so stems sum to the pre-master mix):

    static HPF/LPF -> EQ -> compressor -> drive (static or `drive` automation)
    -> post-drive LPF (`post_lpf_hz`, cabinet)
    -> automated LP filter (`cutoff`/`resonance`) -> automated HPF (`hpf`)
    -> chorus -> stereo width -> level (levels.py mix level + preset trim + layer
    gain_db + `gain_db` automation) -> sidechain ducking -> pan (static or
    `pan` automation) -> + tempo-synced delay -> + reverb send (static or
    `reverb` automation) -> DC block

Automation semantics (score.py conventions): `gain_db` is an offset added to
the static level; `cutoff`, `hpf`, `resonance`, `drive`, `reverb` and `pan`
are absolute values that replace the preset/static value while present.
Curves are interpolated per sample (piecewise linear), so changes are smooth.
"""

from __future__ import annotations

import math

import numpy as np

from gen.render import dsp, fx_kernels
from gen.render.levels import DEFAULT_LEVEL_DB, ROLE_LEVEL_DB
from gen.score import Layer


def cutoff_to_hz(c):
    """Normalised cutoff 0..1 -> Hz (0 = 100 Hz, 1 = 20 kHz, exponential)."""
    return 100.0 * np.power(200.0, np.clip(c, 0.0, 1.0))


def hpf_to_hz(h):
    """Normalised high-pass 0..1 -> Hz (0 = 20 Hz i.e. off, 1 = 2 kHz)."""
    return 20.0 * np.power(100.0, np.clip(h, 0.0, 1.0))


def sidechain_env(source: Layer, n: int, sr: int, depth_db: float, release_s: float) -> np.ndarray:
    """Ducking gain curve (n,) triggered by the source layer's note onsets.

    Each source note pulls the gain down to -depth_db (scaled by velocity)
    within ~4 ms and recovers with a smooth (raised-cosine-ish) curve over
    `release_s`; the most recent trigger wins.
    """
    if not source.notes or depth_db <= 0:
        return np.ones(n)
    onsets = np.array([int(round(nt.t * sr)) for nt in source.notes])
    vels = np.array([nt.vel for nt in source.notes])
    order = np.argsort(onsets, kind="stable")
    onsets, vels = onsets[order], vels[order]
    idx = np.arange(n)
    k = np.searchsorted(onsets, idx, side="right") - 1
    valid = k >= 0
    since = np.where(valid, idx - onsets[np.maximum(k, 0)], 10 ** 9) / sr
    att = 0.004
    rel = max(release_s, 0.02)
    # Shape: 0 -> 1 (full duck) in `att`, then back to 0 over `rel`.
    shape = np.where(since < att, since / att,
                     np.where(since < att + rel, 0.5 * (1 + np.cos(np.pi * (since - att) / rel)), 0.0))
    depth = 1.0 - dsp.db_to_amp(-depth_db * (0.6 + 0.4 * vels[np.maximum(k, 0)]))
    return 1.0 - depth * shape * valid


def tail_seconds(fx: dict, tempo_bpm: float) -> float:
    """How long the chain keeps sounding after the dry input stops (reverb
    RT60, delay repeats down to -60 dB, filter/compressor ring-out)."""
    t = 0.3
    rv = fx.get("reverb") or {}
    t = max(t, float(rv.get("decay_s", 0.0)) + float(rv.get("predelay_ms", 0.0)) / 1000.0 + 0.2)
    dl = fx.get("delay")
    if dl:
        fb = min(max(float(dl["feedback"]), 0.05), 0.45)
        repeats = 60.0 / (-20.0 * math.log10(fb)) + 1.0
        t = max(t, repeats * dl["beats"] * 60.0 / tempo_bpm + 0.2)
    return t


def active_segments(x: np.ndarray, sr: int, tail_s: float, block_s: float = 0.05,
                    min_gap_s: float = 1.0) -> list[tuple[int, int]]:
    """Sample ranges [a, b) where the dry signal (plus the fx tail) is
    non-silent; gaps shorter than `min_gap_s` are merged."""
    n = x.shape[0]
    blk = max(int(block_s * sr), 1)
    nb = -(-n // blk)
    env = np.zeros(nb * blk)
    env[:n] = dsp.peak_env(x)
    act = env.reshape(nb, blk).max(axis=1) > 1e-7
    if not act.any():
        return []
    idx = np.flatnonzero(act)
    segs = []
    tail_b = int(math.ceil(tail_s / block_s)) + 1
    gap_b = int(min_gap_s / block_s)
    a, b = idx[0], idx[0] + 1 + tail_b
    for i in idx[1:]:
        if i > b + gap_b:
            segs.append((a, b))
            a = i
        b = max(b, i + 1 + tail_b)
    segs.append((a, b))
    return [(int(a * blk), int(min(b * blk, n))) for a, b in segs]


def apply_layer_fx(x: np.ndarray, layer: Layer, preset: dict, sr: int, tempo_bpm: float,
                   rng: np.random.Generator, duck: np.ndarray | None = None,
                   level_db: float | None = None) -> np.ndarray:
    """Run the whole per-layer chain on the dry `(n,2)` float64 signal `x`.

    For speed, only the non-silent regions (plus their fx tail) are processed,
    each as its own segment starting from zero filter state (exact up to the
    -60 dB tail cut-off, since the input is silent in between). Long segments
    are processed in chunks of CHUNK_S seconds, each preceded by a warm-up of
    one fx tail length whose output is discarded (same -60 dB approximation),
    which keeps the temporaries small (memory) and cache-friendly (speed).
    `level_db`: static mix gain of the layer from `levels.layer_level_db`
    (None = the peak-calibrated role level). Returns float32 `(n, 2)`.
    """
    if level_db is None:
        level_db = ROLE_LEVEL_DB.get(layer.role, DEFAULT_LEVEL_DB)
    fx = preset.get("fx", {}) or {}
    n = x.shape[0]
    out = np.zeros((n, 2), dtype=np.float32)
    phase = float(rng.random() * 6.28)  # chorus LFO phase (drawn once: segmentation-independent)
    tail = tail_seconds(fx, tempo_bpm)
    warm = int(tail * sr)
    step = int(CHUNK_S * sr)
    for a, b in active_segments(x, sr, tail):
        for c in range(a, b, step):
            e = min(b, c + step)
            s0 = max(a, c - warm)
            d = duck[s0:e] if duck is not None else None
            y = _chain(x[s0:e], layer, preset, sr, tempo_bpm, phase, d, s0, level_db)
            out[c:e] = y[c - s0:]
    return out


# Chunk length (s) of the chunked fx processing.
CHUNK_S = 20.0


def _chain(x: np.ndarray, layer: Layer, preset: dict, sr: int, tempo_bpm: float, phase: float,
           duck: np.ndarray | None, off: int, level_db: float) -> np.ndarray:
    """The effect chain on one segment `x` starting at absolute sample `off`."""
    fx = preset.get("fx", {}) or {}
    auto = layer.automation or {}
    n = x.shape[0]

    def curve(name, default):
        """Per-sample automation curve (for this segment) or None when not automated."""
        pts = auto.get(name)
        return dsp.curve_to_samples(pts, n, sr, default, start=off) if pts else None

    def vrange(name, default):
        """(min, max) of the WHOLE curve (or the static default), so bypass
        decisions are the same for every chunk / segment of the layer."""
        pts = auto.get(name)
        if not pts:
            return float(default), float(default)
        v = [float(p[1]) for p in pts]
        return min(v), max(v)

    # Static filters and EQ (one cascaded SOS pass).
    sos = []
    if fx.get("hpf_hz", 0) > 0:
        sos.append(dsp.biquad_section("hp", fx["hpf_hz"], sr, 0.7071))
    if fx.get("lpf_hz", 0) > 0:
        sos.append(dsp.biquad_section("lp", fx["lpf_hz"], sr, 0.7071))
    for band in list(fx.get("eq", []) or []) + list(fx.get("tone", []) or []):
        sos.append(dsp.biquad_section(band["type"], band["f"], sr, band.get("q", 0.7071), band.get("g_db", 0.0)))
    if sos:
        x = dsp.sos_apply(x, np.array(sos))

    # Compressor (stereo-linked, makeup restores roughly the lost level).
    comp = fx.get("comp")
    if comp:
        det = dsp.peak_env(x)
        gdb = fx_kernels.comp_gain_db(det, float(sr), comp["thresh_db"], comp["ratio"], 6.0,
                                      comp["attack_ms"], comp["release_ms"])
        makeup = -0.5 * comp["thresh_db"] * (1 - 1 / comp["ratio"]) * 0.5
        x = x * dsp.db_to_amp(gdb + makeup)[:, None]

    # Drive: automation replaces the static amount.
    drv = fx.get("drive") or {}
    d_curve = curve("drive", drv.get("amount", 0.0))
    amount = d_curve if d_curve is not None else drv.get("amount", 0.0)
    if vrange("drive", drv.get("amount", 0.0))[1] > 1e-3:
        x = dsp.saturate(x, np.clip(amount, 0, 1), drv.get("kind", "tanh"))
        x = dsp.onepole_hp(x, 8.0, sr)
    # Post-drive low-pass (24 dB/oct, "cabinet" after an amp-style drive).
    if fx.get("post_lpf_hz", 0) > 0:
        x = dsp.sos_apply(x, np.array([dsp.biquad_section("lp", fx["post_lpf_hz"], sr, 0.7071)] * 2))

    # Automated resonant low-pass.
    filt = fx.get("filter") or {}
    c_curve = curve("cutoff", filt.get("base", 1.0))
    r_curve = curve("resonance", filt.get("res", 0.1))
    if c_curve is not None or r_curve is not None:
        c = c_curve if c_curve is not None else np.full(n, filt.get("base", 1.0))
        r = r_curve if r_curve is not None else np.full(n, filt.get("res", 0.1))
        if vrange("cutoff", filt.get("base", 1.0))[0] < 0.995 or r_curve is not None:
            x = dsp.svf(x, cutoff_to_hz(c), 0.7071 + 7.0 * np.clip(r, 0, 1) ** 2, sr, "lp",
                        stages=int(filt.get("stages", 2)))
    h_curve = curve("hpf", 0.0)
    if h_curve is not None and vrange("hpf", 0.0)[1] > 1e-3:
        x = dsp.svf(x, hpf_to_hz(h_curve), 0.7071, sr, "hp", stages=2)

    # Chorus.
    ch = fx.get("chorus")
    if ch:
        wet = fx_kernels.chorus(np.ascontiguousarray(x), float(sr), ch["rate_hz"], ch["depth_ms"],
                                ch["base_ms"], phase + 2 * math.pi * ch["rate_hz"] * off / sr)
        x = x * (1 - 0.5 * ch["mix"]) + wet * ch["mix"]

    # Stereo width (mid/side).
    w = float(fx.get("width", 1.0))
    if w < 0.999:
        mid = 0.5 * (x[:, 0] + x[:, 1])
        side = 0.5 * (x[:, 0] - x[:, 1]) * w
        x = np.stack([mid + side, mid - side], axis=1)

    # Level: role level + trim + static layer gain (+ automation offset).
    lvl_db = level_db + float(fx.get("level_db", 0.0)) + float(layer.gain_db)
    g_curve = curve("gain_db", 0.0)
    if g_curve is not None:
        x = x * dsp.db_to_amp(lvl_db + g_curve)[:, None]
    else:
        x = x * dsp.db_to_amp(lvl_db)
    if duck is not None:
        x = x * duck[:, None]

    # Pan.
    p_curve = curve("pan", layer.pan)
    gl, gr = dsp.pan_gains(p_curve if p_curve is not None else layer.pan)
    if np.ndim(gl):
        x = x * np.stack([gl, gr], axis=1)
    else:
        x = x * np.array([gl, gr])

    out = x.copy()
    # Tempo-synced delay (see presets_fx.py: quiet, on-grid, darkening).
    dl = fx.get("delay")
    if dl:
        d = max(int(round(dl["beats"] * 60.0 / tempo_bpm * sr)), 1)
        lp_a = math.exp(-2 * math.pi * dl.get("lp_hz", 4000) / sr)
        hp_a = math.exp(-2 * math.pi * dl.get("hp_hz", 200) / sr)
        wet = fx_kernels.feedback_delay(np.ascontiguousarray(x), d, min(dl["feedback"], 0.45),
                                        lp_a, hp_a, bool(dl.get("pingpong", False)))
        out += wet * dsp.db_to_amp(min(dl["mix_db"], -12.0))

    # Reverb send (automation replaces the static send).
    rv = fx.get("reverb") or {}
    s_curve = curve("reverb", rv.get("send", 0.0))
    send = s_curve if s_curve is not None else rv.get("send", 0.0)
    if vrange("reverb", rv.get("send", 0.0))[1] > 1e-3:
        src = x * (np.asarray(send)[:, None] if np.ndim(send) else send)
        wet = fx_kernels.fdn_reverb(src, sr, rv.get("decay_s", 1.5), rv.get("damp_hz", 6000),
                                    rv.get("predelay_ms", 5.0), rv.get("size", 0.6))
        out += dsp.onepole_hp(wet, 120.0, sr)

    out = dsp.onepole_hp(out, 5.0, sr)  # DC block
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
