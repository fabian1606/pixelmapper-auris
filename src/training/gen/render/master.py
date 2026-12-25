"""Master chain: pre-master mix -> final mix (randomised per track).

    subsonic HPF -> tonal balance (gentle linear-phase EQ towards the
    spectral shape of real mastered music, `tonal.py`) -> small random
    "character" EQ (low shelf / high shelf / presence) -> glue bus
    compressor -> gain to loudness target -> soft clip -> DC block ->
    look-ahead brick-wall limiter (guaranteed <= ceiling) -> final safety clip

Parameters are drawn per track from genre-dependent ranges (`draw_params`,
RNG derived from the score seed); keys present in `Score.master` override
the drawn values. Everything applied is returned in `master_info`.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from scipy import ndimage

from gen.render import dsp, fx_kernels, tonal
from gen.render.loudness import integrated_lufs

# Loudness target ranges (LUFS) per genre.
TARGET_LUFS = {
    "house": (-9.0, -6.0), "techno": (-9.0, -6.0), "dnb": (-8.5, -5.5),
    "hiphop": (-10.0, -7.0), "pop": (-10.0, -7.0), "band": (-12.0, -8.0),
}


# Tonal balance stage: share of the measured deviation that is corrected
# (range per track) and the largest correction per control band (dB).
TONAL_STRENGTH = (0.6, 0.85)
TONAL_MAX_DB = 5.0
# Largest mean limiter gain reduction (dB, over the whole track) the loudness
# search may cause; beyond it the track stays below its loudness target
# instead of being crushed (measured before: 10-12 dB on bass-heavy tracks).
MAX_LIMITER_GR_DB = {"house": 3.0, "techno": 3.0, "dnb": 3.0, "hiphop": 2.5, "pop": 2.5, "band": 2.0}
# Final static trim so the estimated true (inter-sample) peak stays below this.
TRUE_PEAK_MAX_DB = -0.05
# One-pole high-pass after the soft clipper (clipping asymmetric material creates DC).
DC_HP_HZ = 8.0


def _u(rng, lo, hi) -> float:
    """Uniform float as plain Python float."""
    return float(lo + (hi - lo) * rng.random())


def draw_params(genre: str, rng: np.random.Generator) -> dict:
    """Random master parameters for `genre`."""
    lo, hi = TARGET_LUFS.get(genre, (-11.0, -7.0))
    edm = genre in ("house", "techno", "dnb")
    return {
        "hpf_hz": _u(rng, 18, 32),
        # Tonal balance: partial correction towards the real-music shape plus
        # a per-track random target offset (natural spread); None/{} = off.
        "tonal": {"strength": _u(rng, TONAL_STRENGTH[0], TONAL_STRENGTH[1]), "max_db": TONAL_MAX_DB,
                  "offset": [float(v) for v in tonal.random_offset(rng)]},
        # Small zero-mean character EQ on top (the tonal stage does the tilt).
        "low_shelf": {"f": _u(rng, 60, 160), "g_db": _u(rng, -1.0, 1.0)},
        "high_shelf": {"f": _u(rng, 5000, 10000), "g_db": _u(rng, -1.0, 1.0)},
        "presence": {"f": _u(rng, 1500, 5000), "g_db": _u(rng, -1.0, 1.0), "q": _u(rng, 0.5, 1.2)},
        "glue": {"thresh_rel_db": _u(rng, -10.0, -3.0), "ratio": _u(rng, 1.5, 4.0),
                 "attack_ms": _u(rng, 3.0, 30.0), "release_ms": _u(rng, 60.0, 300.0)},
        "target_lufs": _u(rng, lo, hi),
        "softclip": _u(rng, 0.0, 0.6 if edm else 0.35),
        "ceiling_db": _u(rng, -1.0, -0.1),
        "limiter_release_ms": _u(rng, 30.0, 200.0),
        "lookahead_ms": _u(rng, 1.5, 5.0),
    }


def limiter(x: np.ndarray, sr: int, ceiling: float, lookahead_ms: float, release_ms: float):
    """Offline look-ahead brick-wall limiter; returns (y, gain curve).

    Required gain g_req = min(1, ceiling/|peak|) is min-filtered over
    +-L samples, then box-averaged over a window <= L (so every averaged
    value is still <= g_req at the centre sample), then smoothed with an
    instant-attack/one-pole-release follower that never exceeds its input.
    Hence |y| <= ceiling by construction (up to float rounding).
    """
    peak = dsp.peak_env(x)
    g_req = np.minimum(1.0, ceiling / np.maximum(peak, 1e-12))
    L = max(int(lookahead_ms * 1e-3 * sr), 1)
    gmin = ndimage.minimum_filter1d(g_req, size=2 * L + 1, mode="nearest")
    M = 2 * (L // 2) + 1
    gavg = ndimage.uniform_filter1d(gmin, size=M, mode="nearest")
    gavg = np.minimum(gavg, g_req)  # guard against float error of the box filter
    g = fx_kernels.release_smooth_min(gavg, float(sr), release_ms)
    return x * g[:, None], g


@nb.njit(cache=True)
def _softclip_kernel(x: np.ndarray, gain: float, amount: float) -> np.ndarray:
    """gain * x blended with tanh(gain * x); tanh only evaluated where it matters."""
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        for c in range(x.shape[1]):
            v = x[i, c] * gain
            if amount > 1e-3 and (v > 0.05 or v < -0.05):
                v = (1.0 - amount) * v + amount * math.tanh(v)
            elif amount > 1e-3:
                # tanh(v) ~ v - v^3/3 for |v| <= 0.05 (error < 1e-8)
                v = v - amount * v * v * v / 3.0
            out[i, c] = v
    return out


def softclip(x: np.ndarray, amount: float, gain: float = 1.0) -> np.ndarray:
    """Blend of (gain * x) and a tanh clipper at 0 dBFS (amount 0..1)."""
    return _softclip_kernel(np.ascontiguousarray(x, dtype=np.float64), float(gain), float(amount))


def true_peak_db(y: np.ndarray, sr: int, n_win: int = 12, win_s: float = 0.5) -> float:
    """Estimated true peak (dBFS, 4x oversampled) from the `n_win` windows
    with the highest sample peaks (one per 1/n_win of the track)."""
    from scipy.signal import resample_poly

    n = y.shape[0]
    w = min(int(win_s * sr), n)
    mag = np.abs(y).max(axis=1)
    best = 0.0
    for part in np.array_split(np.arange(n), n_win if n >= n_win * w else 1):
        if part.size == 0:
            continue
        i = int(part[0] + np.argmax(mag[part[0]:part[-1] + 1]))
        a = max(0, min(i - w // 2, n - w))
        best = max(best, float(np.abs(resample_poly(y[a:a + w], 4, 1, axis=0)).max()))
    return float(dsp.amp_to_db(max(best, 1e-12)))


def _excerpt(x: np.ndarray, sr: int, seg_s: float = 3.0, every: int = 3) -> np.ndarray:
    """Every `every`-th `seg_s` segment of x, concatenated (short tracks: all)."""
    seg = int(seg_s * sr)
    if x.shape[0] < seg * every * 4:
        return x
    parts = [x[i:i + seg] for i in range(0, x.shape[0] - seg + 1, seg * every)]
    return np.concatenate(parts, axis=0)


def master_chain(pre: np.ndarray, sr: int, genre: str, rng: np.random.Generator,
                 overrides: dict | None = None) -> tuple[np.ndarray, dict]:
    """Apply the master chain to the pre-master `(n,2)`; returns (mix, info)."""
    p = draw_params(genre, rng)
    for k, v in (overrides or {}).items():
        p[k] = v
    x = pre.astype(np.float64)
    info: dict = {"params": p}
    info["lufs_premaster"] = integrated_lufs(x, sr)
    if not np.any(x):
        info.update(gain_db=0.0, lufs=-120.0, peak_db=-120.0)
        return x.astype(np.float32), info

    # Subsonic filter, then the tonal balance correction measured on its output.
    x = dsp.sos_apply(x, np.array([dsp.biquad_section("hp", p["hpf_hz"], sr, 0.7071)]))
    tn = p.get("tonal") or {}
    if tn and float(tn.get("strength", 0.0)) > 0:
        shape = tonal.mel_shape(x, sr)
        if shape is not None:
            curve = tonal.match_curve(shape, tn["strength"], tn.get("max_db", TONAL_MAX_DB), tn.get("offset"))
            x = tonal.apply_curve(x, sr, curve)
            info["tonal"] = {"deviation_db": [float(v) for v in tonal.control(shape) - tonal.control(tonal.TARGET_SHAPE)],
                             "curve_db": [float(v) for v in curve]}

    # Character EQ.
    x = dsp.sos_apply(x, np.array([
        dsp.biquad_section("lowshelf", p["low_shelf"]["f"], sr, 0.7071, p["low_shelf"]["g_db"]),
        dsp.biquad_section("highshelf", p["high_shelf"]["f"], sr, 0.7071, p["high_shelf"]["g_db"]),
        dsp.biquad_section("peak", p["presence"]["f"], sr, p["presence"]["q"], p["presence"]["g_db"]),
    ]))

    # Glue compressor: threshold relative to the loud parts (95th pct of the peak envelope).
    gl = p["glue"]
    det = dsp.peak_env(x)
    env = ndimage.maximum_filter1d(det, size=int(0.05 * sr))
    loud_db = float(dsp.amp_to_db(np.percentile(env, 95)))
    thresh = loud_db + gl["thresh_rel_db"]
    gdb = fx_kernels.comp_gain_db(det, float(sr), thresh, gl["ratio"], 6.0, gl["attack_ms"], gl["release_ms"])
    x = x * dsp.db_to_amp(gdb)[:, None]
    info["glue_thresh_db"] = thresh
    info["glue_gr_db_mean"] = float(-gdb.mean())
    info["glue_gr_db_max"] = float(-gdb.min())

    # Loudness normalisation through soft clip + limiter; iterate the gain
    # because limiting lowers the loudness below the linear prediction. The
    # iterations run on an excerpt (every 3rd 3-s segment) to save time and
    # memory; one final full-length pass follows.
    ceiling = float(dsp.db_to_amp(p["ceiling_db"]))
    target = p["target_lufs"]
    gain_db = float(np.clip(target - integrated_lufs(x, sr), -30.0, 36.0))
    max_gr = float(p.get("max_limiter_gr_db", MAX_LIMITER_GR_DB.get(genre, 2.5)))
    ex = _excerpt(x, sr)
    capped = False
    for _ in range(6):
        z = dsp.onepole_hp(softclip(ex, p["softclip"], float(dsp.db_to_amp(gain_db))), DC_HP_HZ, sr)
        yy, _g = limiter(z, sr, ceiling, p["lookahead_ms"], p["limiter_release_ms"])
        over = float(-dsp.amp_to_db(_g).mean()) - max_gr
        err = target - integrated_lufs(yy, sr)
        if over > 0.2:  # too much limiting: back off and never push up again
            gain_db = float(np.clip(gain_db - max(over, 0.5), -30.0, 36.0))
            capped = True
            continue
        if capped or abs(err) < 0.15:
            break
        gain_db = float(np.clip(gain_db + err, -30.0, 36.0))
    del ex
    x = dsp.onepole_hp(softclip(x, p["softclip"], float(dsp.db_to_amp(gain_db))), DC_HP_HZ, sr)
    y, g = limiter(x, sr, ceiling, p["lookahead_ms"], p["limiter_release_ms"])
    del x
    y = np.clip(y, -ceiling, ceiling)  # safety; the limiter already guarantees it
    # Inter-sample peaks: static trim from the estimated true peak of the hottest windows.
    tp_db = true_peak_db(y, sr)
    trim_db = min(0.0, TRUE_PEAK_MAX_DB - tp_db)
    if trim_db < 0.0:
        y = y * float(dsp.db_to_amp(trim_db))
    info.update(true_peak_db=tp_db + trim_db, true_peak_trim_db=trim_db, loudness_capped=capped)
    gr = -dsp.amp_to_db(g)
    info.update(
        gain_db=gain_db,
        lufs=float(integrated_lufs(y, sr)),
        peak_db=float(dsp.amp_to_db(np.abs(y).max())),
        limiter_gr_db_mean=float(gr.mean()),
        limiter_gr_db_max=float(gr.max()),
        limiter_active_frac=float((gr > 0.1).mean()),
    )
    return y.astype(np.float32), info
