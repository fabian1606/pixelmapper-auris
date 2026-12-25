"""Mix levels: how loud every layer sits in the pre-master (gain staging).

Drum roles keep the engines' peak calibration ("a hit at vel 1 peaks at
-6 dBFS") plus `ROLE_LEVEL_DB`: a drum's level is its transient.

Pitched and fx roles are balanced by LOUDNESS, like a mixing engineer does
by ear: the dry layer's loud-part loudness (`loud_part_lufs`: K-weighted
400 ms blocks, mean of the loudest quarter of the active blocks) is brought
to `ROLE_TARGET_LUFS`. Bass roles are measured WITHOUT the K-weighting
(plain RMS): the weighting discounts everything below ~100 Hz, so a pure
sub would be pushed ~5 dB hotter than a bright bass and eat the master's
headroom (measured: limiter gain reduction of 10-12 dB on sub-heavy tracks). Peak calibration is useless there: a sampled bass
guitar note at the same peak is ~6 dB quieter than a synth bass (crest 12 dB
vs 6 dB), a mono synth lead ~10 dB louder than a plucked guitar, and chords
add up with polyphony. Measured 2026-12-19 on single notes at peak -6 dBFS
(momentary LUFS): synth lead -7, sub -9, vocal -10.5, organ -11, synth bass
-12, pad/chords -14.5, pluck -15, synth piano -18, guitar -19; sampled bass
-18, sampled guitar -19, sampled piano -17.

Kick, snare and clap ("hit roles") are staged by the level of their strong
HITS (`hit_trim_db`, applied to the finished stem by the mixer): the peak
calibration left them almost random from track to track — measured on the
60-track set, the kick's hit level (RMS of the first 50 ms) spread over
11-29 dB inside one genre (techno -23.6 .. -12.9 dB, band -37.8 .. -8.5 dB)
because sample choice, velocity-layer pools, the composer's mean velocity
(0.7 ** gamma = -4..-6 dB), per-layer compressor and the mud dip all moved
it; kicks at -20 dB and below were buried and the beat tracker lost the beat.
`HIT_TARGET_DB` holds the target per role and genre (the former medians, with
the kick of house / techno raised so that it carries the beat).

`STYLE_LEVEL_DB` holds genre offsets per role (e.g. quieter kick and sub in
house / techno / hip-hop, louder cymbals where the mix was dull), tuned with
render/tune_levels.py against the frame statistics of real music.
Everything is static per layer: velocity dynamics inside a layer stay.
"""

from __future__ import annotations

import numpy as np

from gen.render.loudness import block_power

# Peak-calibrated drum roles: dB on top of "vel 1 peaks at -6 dBFS".
ROLE_LEVEL_DB = {
    "kick": -2.0, "snare": -2.0, "clap": -3.0, "rim": -7.0, "hat_closed": -6.0, "hat_open": -8.0,
    "ride": -9.0, "crash": -8.0, "tom_low": -5.0, "tom_mid": -5.0, "tom_high": -6.0,
    "shaker": -11.0, "perc": -8.0, "tambourine": -11.0,
}
DEFAULT_LEVEL_DB = -8.0

# Loudness-balanced roles: target loud-part loudness of the layer (LUFS re
# full scale, before the master; the kick peaks at -8 dBFS in the same mix).
ROLE_TARGET_LUFS = {
    "bass": -17.5, "sub_bass": -17.0, "vocal": -19.0, "lead": -18.5,
    "guitar_riff": -19.5, "guitar_strum": -20.0, "piano": -20.0, "chords": -21.0, "organ": -22.0,
    "pluck": -21.0, "arp": -22.5, "pad": -23.0,
    "fx_riser": -22.0, "fx_downlifter": -23.0, "fx_impact": -19.0, "fx_noise_sweep": -24.0,
}
MAX_AUTO_GAIN_DB = 30.0  # safety limit of the loudness gain (either direction)
UNWEIGHTED_ROLES = ("bass", "sub_bass")  # targets are plain RMS (dB, both channels summed)

# Genre offsets (dB) per role, added to the role level / target (kick, snare and clap entries only
# set the starting level: their final level comes from HIT_TARGET_DB).
_CYMS = ("hat_closed", "hat_open", "ride", "crash", "shaker", "tambourine")
STYLE_LEVEL_DB: dict[str, dict[str, float]] = {
    "house": {"kick": -2.0, "bass": -1.0, "sub_bass": -1.0},
    # Techno cymbals were +4 dB (for the tonal balance); with sampled hats on the off-beat that made
    # the off-beat the strongest mid / high event and the beat tracker followed it -> +1.5 dB, bass -2 dB.
    "techno": {"kick": -3.0, "bass": -2.0, "sub_bass": -2.0, "arp": -2.0, **{r: 1.5 for r in _CYMS}},
    "dnb": {"kick": 1.0, "snare": 0.0, "lead": -2.0, **{r: 1.5 for r in _CYMS}},
    "hiphop": {"kick": -3.0, "bass": -1.5, "sub_bass": -1.5, "snare": 1.0, "clap": 1.0, "fx_riser": -4.0,
               "fx_downlifter": -4.0, "fx_impact": -4.0, "fx_noise_sweep": -4.0},
    "pop": {"kick": 1.0, "bass": -1.0, "fx_riser": -5.0, "fx_downlifter": -5.0, "fx_impact": -5.0,
            "fx_noise_sweep": -5.0},
    "band": {"kick": 2.0, "bass": 1.0, "guitar_riff": -2.0, "guitar_strum": -1.0, **{r: 3.5 for r in _CYMS}},
}


# Hit-staged drum roles: target level (dB re full scale) of the strong hits of
# the finished stem = RMS over the first HIT_WIN_S of a hit, both channels
# summed. Per genre; "default" for unknown styles.
HIT_WIN_S = 0.05
HIT_TARGET_DB: dict[str, dict[str, float]] = {
    "kick": {"house": -13.5, "techno": -12.5, "dnb": -16.5, "hiphop": -16.5, "pop": -14.0, "band": -14.0,
             "default": -15.0},
    "snare": {"house": -13.0, "techno": -14.5, "dnb": -15.0, "hiphop": -15.0, "pop": -13.5, "band": -16.5,
              "default": -14.5},
    "clap": {"house": -14.0, "techno": -17.0, "dnb": -16.0, "hiphop": -16.5, "pop": -18.0, "band": -17.0,
             "default": -16.5},
}
MAX_HIT_TRIM_DB = 24.0  # safety limit of the hit staging gain (either direction)


def hit_level_db(stem: np.ndarray, notes: list, sr: int) -> float | None:
    """Level (dB) of the strong hits of a drum stem, None when it cannot be measured.

    For every note of the louder half (by velocity): RMS (channels summed)
    of the first `HIT_WIN_S`. The result is the 75th percentile, so hits that
    are faded in by automation or ducked do not pull the measure down.
    """
    if not notes:
        return None
    n = stem.shape[0]
    w = int(HIT_WIN_S * sr)
    vel = np.array([nt.vel for nt in notes])
    idx = np.array([int(round(nt.t * sr)) for nt in notes])
    keep = (vel >= np.median(vel)) & (idx >= 0) & (idx + w <= n)
    idx = idx[keep]
    if idx.size == 0:
        return None
    if idx.size > 400:  # plenty for a percentile; keeps long tracks cheap
        idx = idx[np.linspace(0, idx.size - 1, 400).astype(int)]
    p = np.array([float((stem[i:i + w].astype(np.float64) ** 2).sum(axis=1).mean()) for i in idx])
    lvl = float(np.percentile(p, 75))
    return None if lvl <= 1e-14 else float(10.0 * np.log10(lvl))


def hit_trim_db(role: str, style: str, stem: np.ndarray, notes: list, sr: int, offset_db: float = 0.0) -> tuple[float, dict]:
    """Gain (dB) that brings a hit-role stem to its target, and a report.

    `offset_db`: what the layer is meant to deviate from the role target
    (preset trim `fx.level_db` + the composer's `Layer.gain_db`). Roles
    without a hit target and silent stems get 0 dB.
    """
    table = HIT_TARGET_DB.get(role)
    if table is None:
        return 0.0, {}
    lvl = hit_level_db(stem, notes, sr)
    if lvl is None:
        return 0.0, {}
    target = table.get(style, table["default"]) + offset_db
    trim = float(np.clip(target - lvl, -MAX_HIT_TRIM_DB, MAX_HIT_TRIM_DB))
    return trim, {"level_mode": "hit", "hit_db": round(lvl, 2), "hit_trim_db": round(trim, 2)}


def _plain_block_power(x: np.ndarray, sr: int, block_s: float, hop_s: float) -> np.ndarray:
    """Mean-square power (summed over channels) of overlapping blocks, unweighted."""
    p = (x ** 2) if x.ndim == 1 else (x ** 2).sum(axis=1)
    b, h = int(block_s * sr), int(hop_s * sr)
    if p.shape[0] < b:
        return np.array([p.mean()]) if p.size else np.array([0.0])
    c = np.concatenate([[0.0], np.cumsum(p)])
    starts = np.arange(0, p.shape[0] - b + 1, h)
    return (c[starts + b] - c[starts]) / b


def loud_part_lufs(x: np.ndarray, sr: int, weighted: bool = True) -> float | None:
    """Loudness (LUFS) of the loud parts of a dry layer, None when silent.

    K-weighted (or, `weighted` False, plain) 400 ms blocks (200 ms hop);
    blocks more than 30 dB below the loudest one count as pauses; the result
    is the mean power of the loudest quarter of the remaining blocks.
    Independent of how much of the track the layer plays in, and close to its
    sustained level in full sections.
    """
    z = block_power(x, sr, 0.4, 0.2) if weighted else _plain_block_power(x, sr, 0.4, 0.2)
    if z.size == 0 or z.max() <= 1e-14:
        return None
    act = np.sort(z[z > z.max() * 1e-3])
    top = act[int(0.75 * act.size):] if act.size >= 4 else act
    return float(-0.691 + 10.0 * np.log10(top.mean()))


# Bass ring-out: shortest release (s, range per genre) of bass / sub-bass notes.
# The presets cut a note 20-150 ms (synth) or 80-400 ms (samples) after its
# written end, so between the composer's short bass notes the band below
# 120 Hz was silent and only the kick produced onsets there. Real basses and
# 808s ring: measured on new-composer tracks (diag_beats.py, onsets per beat
# below 120 Hz, real FMA in brackets) a release of 0.5 / 1.0 s gives hip-hop
# 1.7 -> 2.7 / 4.1 (5.7), pop 3.0 -> 4.2 / 4.9 (4.9), band 4.7 -> 5.9 / 6.4 (5.2).
# House / techno / dnb are inside the real range already and keep tight basses.
BASS_RING_S = {"hiphop": (0.6, 1.1), "pop": (0.4, 0.8), "band": (0.25, 0.45)}


def ring_out(preset: dict, role: str, style: str, rng: np.random.Generator) -> dict:
    """Preset with the bass ring-out applied (a copy; other roles / genres: unchanged).

    Raises the amp release of synth basses (`params.amp.r`) and the release
    of sampled basses (`params.release_s`), in the preset and its fallback.
    """
    rng_range = BASS_RING_S.get(style)
    if role not in ("bass", "sub_bass") or rng_range is None:
        return preset
    sec = float(rng.uniform(*rng_range))

    def patch(p: dict) -> dict:
        par = dict(p.get("params") or {})
        if isinstance(par.get("amp"), dict):
            par["amp"] = {**par["amp"], "r": max(float(par["amp"].get("r", 0.0)), sec)}
        if "release_s" in par:
            par["release_s"] = max(float(par["release_s"]), sec)
        out = {**p, "params": par}
        if isinstance(p.get("fallback"), dict):
            out["fallback"] = patch(p["fallback"])
        return out

    return patch(preset)


# Second voices: a layer whose id ends in one of these names sits below its lead.
SUPPORT_SUFFIX_DB = {"double": -5.0, "harmony": -5.0, "backing": -5.0, "adlib": -4.0}


def layer_level_db(role: str, style: str, dry: np.ndarray, sr: int, layer_id: str = "") -> tuple[float, dict]:
    """Static mix gain (dB) of a layer and a small report for `layer_info`.

    `dry` is the engine output (n, 2). Preset trim (`fx.level_db`), the
    composer's `Layer.gain_db` and automation are added by the fx chain.
    """
    off = STYLE_LEVEL_DB.get(style, {}).get(role, 0.0) + SUPPORT_SUFFIX_DB.get(layer_id.rsplit(".", 1)[-1], 0.0)
    target = ROLE_TARGET_LUFS.get(role)
    if target is None:
        return ROLE_LEVEL_DB.get(role, DEFAULT_LEVEL_DB) + off, {"level_mode": "peak"}
    lufs = loud_part_lufs(dry, sr, weighted=role not in UNWEIGHTED_ROLES)
    if lufs is None:
        return DEFAULT_LEVEL_DB + off, {"level_mode": "silent"}
    gain = float(np.clip(target + off - lufs, -MAX_AUTO_GAIN_DB, MAX_AUTO_GAIN_DB))
    return gain, {"level_mode": "loudness", "dry_lufs": round(lufs, 2), "level_db": round(gain, 2)}
