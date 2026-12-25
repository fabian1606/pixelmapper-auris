"""Offline label derivation for the live model (Harmonix Set).

Turns one Harmonix track (80-band mel power spectrogram + human beats, downbeats
and functional sections) into the per-frame targets of the cache contract
(`CONTRACT.md`): beat / downbeat / boundary impulses, the lighting state
(groove, breakdown, build-up, drop, silence), the build-up tension ramp, the
bars-to-drop countdown and a perceived lighting energy.

The labels are derived OFFLINE: the code may look into the future of the track
(a build-up is only a build-up because a drop follows). How and why every rule
works, all thresholds and the known weaknesses are documented in `LABELS.md`.

Mel band → Hz mapping (`info.json` of the archive): librosa 0.7.0,
SR 22050, N_FFT 2048, HOP 1024, 80 mels, fmin 0, fmax None (= SR / 2 = 11025 Hz),
librosa defaults → Slaney mel scale (htk=False, linear below 1 kHz, logarithmic
above), Slaney area normalisation. `mel_band_centers()` reproduces the centre
frequencies; band 0 ≈ 41 Hz … band 79 ≈ 10.6 kHz (≈ 41 Hz spacing below 1 kHz).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d

# ── Signal constants ────────────────────────────────────────────────────────

SR = 22050  # sample rate of the source audio (info.json)
HOP = 1024  # hop length in samples (info.json)
FPS = SR / HOP  # ≈ 21.533 frames per second
N_MELS = 80  # mel bands (info.json)
MEL_FMIN = 0.0  # lowest mel edge in Hz (info.json)
MEL_FMAX = SR / 2.0  # MEL_FMAX = null in info.json → librosa uses SR / 2

# Band groups in Hz (by mel band centre frequency).
BASS_HZ = (40.0, 250.0)  # kick fundamentals + bass line
MID_HZ = (250.0, 4000.0)  # vocals, guitars, snare body, keys
HIGH_HZ = (4000.0, 11025.0)  # hats, cymbals, snare noise, risers

# dB floor below the track's loud reference: anything quieter counts as floor
# (keeps spectral flux of near-silent noise from looking percussive).
DB_FLOOR_BELOW_REF = 60.0
# Weights of the band-group fluxes in the percussive onset strength: kick
# (low) and hats / snare noise (high) dominate, the mid band (vocals) counts less.
PERC_W_LOW, PERC_W_MID, PERC_W_HIGH = 0.45, 0.2, 0.35
# Power-law compression of the mel power for the percussive flux.
PERC_GAMMA = 0.3
# Onset peak picking: a peak must exceed the local mean (±ONSET_WIN_S) times
# ONSET_REL plus ONSET_ABS dB, and be the maximum within ±ONSET_NMS frames.
ONSET_WIN_S = 0.5
ONSET_REL = 1.25
ONSET_ABS = 0.4
ONSET_NMS = 2

# ── Dataset calibration (track-independent energy) ──────────────────────────
# Dataset-wide 5th / 95th percentiles of the bar-level raw features over all
# non-silent bars of all 912 Harmonix tracks (measured with
# `build_dataset.py --calibrate`, see LABELS.md). Each feature is mapped
# linearly p5 → 0, p95 → 1 and clipped, so the calibrated values are comparable
# across tracks. All features are gain invariant (relative dB / dB differences).
CALIB = {
    # bass level in dB relative to the track's loud reference (p95 frame level)
    'bass_rel': (-23.094, -4.054),
    # percussive onset strength (weighted rectified flux of (P / ref)^0.3 per frame)
    'perc': (0.008124, 0.03249),
    # onsets per beat (subdivision feel)
    'density': (0.762, 2.744),
    # high band level relative to the loud reference
    'high_rel': (-43.905, -22.652),
}
# Drive / energy mix of the calibrated features (sums to 1).
W_BASS, W_PERC, W_DENS = 0.45, 0.4, 0.15

# ── Label rule constants ────────────────────────────────────────────────────

# Section labels (lower case, numeric / underscore suffix stripped).
DROP_TARGET_LABELS = {
    'chorus', 'postchorus', 'inst', 'instrumental', 'drop', 'altchorus',
    'instchorus', 'chorusinst', 'intchorus', 'mainriff', 'refrain', 'solo',
}
BUILD_LABELS = {'prechorus', 'build', 'buildup', 'transition', 'preverse'}
BREAK_LABELS = {'break', 'breakdown', 'bridge', 'quiet', 'quietchorus', 'slow'}
SILENCE_LABELS = {'silence', 'end'}

# Drop detection (bar-level, track-relative drive normalised to p10..p90).
DROP_PRE_BARS = 2  # bars before the candidate averaged as "before"
DROP_POST_BARS = 4  # bars from the candidate averaged as "after"
# Drive is normalised by the track's groove level (drive / groove): a jump of
# 0.5 means "drive rises by half the track's typical groove drive".
DROP_MIN_GROOVE = 0.2  # floor of the groove level used for normalising
DROP_BASS_WEIGHT = 0.5  # score = norm. drive jump + this × calibrated bass jump
DROP_SCORE_PREFERRED = 0.5  # jump score at a boundary into a chorus-like section
DROP_SCORE_BOUNDARY = 0.6  # jump score at any other annotated boundary
DROP_SCORE_FREE = 0.85  # jump score at a non-boundary downbeat
DROP_AFTER_BREAK_BONUS = 0.1  # boundary thresholds are lowered by this right after a breakdown
DROP_MIN_POST = 0.75  # normalised drive after the drop must reach this (near the groove level)
DROP_MIN_ABS_JUMP = 0.15  # calibrated drive jump (track independent) minimum
DROP_CONTEXT_BARS = 6  # longer look-back: the drop must also beat the median of these bars…
DROP_MIN_CONTEXT_JUMP = 0.20  # …by this much (normalised) → no 1-bar stop-time hits
DROP_MIN_LEAD_BARS = 8  # live bars of music needed before a drop (the band entering after a short intro is no drop)
DROP_MIN_BASS_JUMP = 0.05  # calibrated bass must rise at least this much
DROP_MIN_GAP_BARS = 8  # min distance between two drops
DROP_BARS = 4  # state=drop for this many bars after the drop moment
DROP_MAX_PER_TRACK = 6  # safety cap (keeps the strongest)
BOUNDARY_SNAP_BEATS = 2.0  # an annotated boundary within 2 beats counts (pickups)

# Build-up extent.
BUILD_MIN_BARS = 2  # always at least this many bars before a drop
BUILD_MAX_BARS = 8  # measured build-ups extend at most this far back
BUILD_LABEL_MAX_BARS = 8  # labelled prechorus / build sections: at most their last 8 bars
BUILD_BASS_MARGIN = 0.12  # bass below the groove bass level by this → tension
BUILD_BASS_ABSENT_BARS = 4  # …but only within this many bars before the drop
BUILD_RISE_BARS = 2  # compare highs / density with the bar this far back
BUILD_HIGH_RISE = 0.06  # calibrated high level rise → riser present
BUILD_DENS_RISE = 0.25  # onsets per beat rise → rolls / subdivision rising
BARS_TO_DROP_CAP = 16.0

# Breakdown detection.
GROOVE_PCT = 75  # track groove level = this percentile of bar drive
BREAK_REL = 0.45  # drive below groove by this fraction of the track range…
BREAK_ABS = 0.18  # …and by at least this much in calibrated units
BREAK_LABEL_REL = 0.3  # relaxed fraction for break/bridge/quiet-labelled sections
BREAK_LABEL_ABS = 0.15
BREAK_BASS_DROP = 0.25  # bass dropout: smoothed bass below groove bass − this
BREAK_PERC_FRAC = 0.5  # drum dropout: smoothed perc below this × groove perc
BREAK_MIN_RANGE = 0.12  # min track drive range (p90 - p10) used for the relative margin
BREAK_MIN_BARS = 4  # measured breakdown runs need at least this many bars
BREAK_LABEL_MIN_BARS = 2  # runs inside a break-labelled section need this many
BREAK_SMOOTH_BARS = 3  # median filter over bars before thresholding (rock stop-time hits)

# Silence.
SILENCE_DB_BELOW_REF = 45.0  # frame level this far below the loud reference
SILENCE_MIN_S = 0.3  # minimum silent run

# Energy smoothing (beats).
ENERGY_SMOOTH_BEATS = 4
# Final energy scale: the smoothed drive is divided by this and clipped. 0.88 is
# the dataset-wide 99th percentile of the unscaled energy over non-silent frames
# (all 912 tracks), so the loudest ~1 % of music reaches 1.0 (see LABELS.md).
ENERGY_FULL_SCALE = 0.88

# State ids (cache contract).
GROOVE, BREAKDOWN, BUILDUP, DROP, SILENCE = 0, 1, 2, 3, 4
STATE_NAMES = ['groove', 'breakdown', 'buildup', 'drop', 'silence']


# ── Mel band mapping ────────────────────────────────────────────────────────

def _hz_to_mel_slaney(hz: np.ndarray) -> np.ndarray:
    """Slaney mel scale (librosa htk=False): linear below 1 kHz, log above."""
    hz = np.asarray(hz, dtype=np.float64)
    f_sp = 200.0 / 3  # Hz per mel in the linear part
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    mel = hz / f_sp
    log_part = hz >= min_log_hz
    mel[log_part] = min_log_mel + np.log(hz[log_part] / min_log_hz) / logstep
    return mel


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    """Inverse of `_hz_to_mel_slaney`."""
    mel = np.asarray(mel, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    hz = mel * f_sp
    log_part = mel >= min_log_mel
    hz[log_part] = min_log_hz * np.exp(logstep * (mel[log_part] - min_log_mel))
    return hz


def mel_band_centers(n_mels: int = N_MELS, fmin: float = MEL_FMIN, fmax: float = MEL_FMAX) -> np.ndarray:
    """Centre frequency (Hz) of each mel band, as librosa.mel_frequencies builds the filterbank."""
    edges = _mel_to_hz_slaney(
        np.linspace(_hz_to_mel_slaney(np.array([fmin]))[0], _hz_to_mel_slaney(np.array([fmax]))[0], n_mels + 2)
    )
    return edges[1:-1]


def band_mask(lo: float, hi: float) -> np.ndarray:
    """Boolean mask of the mel bands whose centre lies in [lo, hi)."""
    c = mel_band_centers()
    return (c >= lo) & (c < hi)


# ── Annotations ─────────────────────────────────────────────────────────────

@dataclass
class Annotations:
    """Human annotations of one Harmonix track."""

    track: str
    beats: np.ndarray  # beat times (s)
    beat_in_bar: np.ndarray  # 1 = downbeat
    segments: list[tuple[float, str]]  # (start time, normalised label)
    bpm: float = 0.0
    genre: str = 'Unknown'


def normalize_label(label: str) -> str:
    """Lower-case a section label and strip numeric / underscore suffixes (`chorus2` → `chorus`)."""
    return re.sub(r'[\d_\s]+$', '', label.strip().lower())


def load_metadata(path: Path) -> dict[str, dict[str, str]]:
    """Read metadata.csv (quoted CSV) into {track: row}."""
    with open(path, newline='', encoding='utf-8') as fh:
        return {row['File']: row for row in csv.DictReader(fh)}


def load_annotations(track: str, ann_dir: Path, meta: dict[str, dict[str, str]] | None = None) -> Annotations:
    """Load beats/downbeats + segments (+ genre/BPM from metadata) for one track."""
    beats_raw = np.loadtxt(ann_dir / 'beats_and_downbeats' / f'{track}.txt', ndmin=2)
    segments: list[tuple[float, str]] = []
    with open(ann_dir / 'segments' / f'{track}.txt', encoding='utf-8') as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            segments.append((float(parts[0]), normalize_label(' '.join(parts[1:]))))
    segments.sort(key=lambda s: s[0])
    row = (meta or {}).get(track, {})
    try:
        bpm = float(row.get('BPM', 0) or 0)
    except ValueError:
        bpm = 0.0
    return Annotations(
        track=track,
        beats=beats_raw[:, 0].astype(np.float64),
        beat_in_bar=beats_raw[:, 1].astype(np.int64),
        segments=segments,
        bpm=bpm,
        genre=(row.get('Genre') or 'Unknown').strip() or 'Unknown',
    )


# ── Frame features ──────────────────────────────────────────────────────────

def _db(power: np.ndarray) -> np.ndarray:
    """Power → dB with a tiny epsilon."""
    return 10.0 * np.log10(np.maximum(power, 1e-10))


def frame_features(mel_power: np.ndarray) -> dict[str, np.ndarray]:
    """Frame-level features from an (80, T) mel power spectrogram.

    Returns dB levels (total / bass / high, relative to the track's loud
    reference = p95 of the frame total level), half-wave rectified dB spectral
    flux per band group, the weighted percussive onset strength, onset peaks,
    and the reference level itself (scalar `ref_db`).
    """
    p = np.asarray(mel_power, dtype=np.float64)
    total_db = _db(p.sum(axis=0))
    ref_db = float(np.percentile(total_db, 95))
    # Per-band dB with a floor relative to the loudest band level of the track.
    band_db = _db(p)
    floor = band_db.max() - DB_FLOOR_BELOW_REF
    band_db = np.maximum(band_db, floor)
    bass, mid, high = band_mask(*BASS_HZ), band_mask(*MID_HZ), band_mask(*HIGH_HZ)
    # Half-wave rectified dB flux (frame t vs t-1), first frame 0: scale-free,
    # used for onset peak picking (density), where quiet hits must count too.
    diff = np.diff(band_db, axis=1, prepend=band_db[:, :1])
    flux = np.maximum(diff, 0.0)
    # Percussive strength: half-wave rectified flux of power-law compressed power
    # (P / ref)^PERC_GAMMA (loudness-like, gain invariant via the track reference).
    # Unlike dB flux it grows with the size of the hits in the mix, so a dense,
    # loud chorus is not "less percussive" than a sparse verse (see LABELS.md).
    comp = (p / (10.0 ** (ref_db / 10.0))) ** PERC_GAMMA
    cflux = np.maximum(np.diff(comp, axis=1, prepend=comp[:, :1]), 0.0)
    flux_low = cflux[bass].mean(axis=0)
    flux_mid = cflux[mid].mean(axis=0)
    flux_high = cflux[high].mean(axis=0)
    perc = PERC_W_LOW * flux_low + PERC_W_MID * flux_mid + PERC_W_HIGH * flux_high
    # Onset peaks on the broadband dB flux: local max above an adaptive threshold.
    onset = flux.mean(axis=0)
    win = max(3, int(round(2 * ONSET_WIN_S * FPS)) | 1)
    local = uniform_filter1d(onset, size=win, mode='nearest')
    is_max = onset >= maximum_filter1d(onset, size=2 * ONSET_NMS + 1, mode='nearest')
    peaks = is_max & (onset > local * ONSET_REL + ONSET_ABS)
    return {
        'total_rel': total_db - ref_db,
        'bass_rel': _db(p[bass].sum(axis=0)) - ref_db,
        'high_rel': _db(p[high].sum(axis=0)) - ref_db,
        'flux_low': flux_low,
        'flux_mid': flux_mid,
        'flux_high': flux_high,
        'perc': perc,
        'onset': onset,
        'peaks': peaks.astype(np.float64),
        'ref_db': np.array(ref_db),
    }


# ── Beat / bar grid ─────────────────────────────────────────────────────────

def _extend_grid(times: np.ndarray, period: float, t_end: float) -> tuple[np.ndarray, int]:
    """Extend a sorted grid backwards to ≤0 and forwards past t_end with `period`.

    Returns (extended grid, index of the first original element).
    """
    before = []
    t = times[0] - period
    while t > -period:
        before.append(t)
        t -= period
    after = []
    t = times[-1] + period
    while t < t_end + period:
        after.append(t)
        t += period
    grid = np.concatenate([np.array(before[::-1]), times, np.array(after)])
    return grid, len(before)


@dataclass
class Grid:
    """Beat and bar grid in frames covering the whole track (extrapolated at the ends)."""

    beat_frames: np.ndarray  # start frame of each beat interval (len nb + 1 edges)
    bar_frames: np.ndarray  # start frame of each bar interval (len nbar + 1 edges)
    bar_annotated: np.ndarray  # bool per bar: inside the annotated beat range
    bar_len_s: np.ndarray  # duration of each bar (s)
    beats_per_bar: int


def build_grid(ann: Annotations, n_frames: int) -> Grid:
    """Beat and bar edges (frames) from the human beats, extrapolated to cover [0, T)."""
    t_end = n_frames / FPS
    beats = ann.beats
    downs = beats[ann.beat_in_bar == 1]
    if len(beats) < 2:
        beats = np.array([0.0, 0.5])
    if len(downs) < 2:
        downs = beats[::4] if len(beats) >= 8 else np.array([beats[0], beats[0] + 2.0])
    beat_period = float(np.median(np.diff(beats)))
    bar_period = float(np.median(np.diff(downs)))
    beat_grid, _ = _extend_grid(beats, beat_period, t_end)
    bar_grid, first = _extend_grid(downs, bar_period, t_end)
    annotated = np.zeros(len(bar_grid) - 1, dtype=bool)
    annotated[first:first + len(downs) - 1] = True
    # Bars per beats: median beats per bar of the annotation.
    counts = np.bincount(np.cumsum(ann.beat_in_bar == 1))[1:] if len(ann.beat_in_bar) else np.array([4])
    bpb = int(np.median(counts)) if len(counts) else 4
    to_frames = lambda t: np.clip(np.round(t * FPS).astype(np.int64), 0, n_frames)  # noqa: E731
    return Grid(
        beat_frames=to_frames(beat_grid),
        bar_frames=to_frames(bar_grid),
        bar_annotated=annotated,
        bar_len_s=np.diff(bar_grid),
        beats_per_bar=max(bpb, 1),
    )


def aggregate(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of a frame curve inside each [edges[i], edges[i+1]) interval (NaN when empty)."""
    out = np.full(len(edges) - 1, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(values)])
    lo, hi = edges[:-1], edges[1:]
    ok = hi > lo
    out[ok] = (csum[hi[ok]] - csum[lo[ok]]) / (hi[ok] - lo[ok])
    return out


def interval_index(edges: np.ndarray, n_frames: int) -> np.ndarray:
    """Interval index per frame (-1 outside the grid)."""
    idx = np.searchsorted(edges, np.arange(n_frames), side='right') - 1
    idx[(idx < 0) | (idx >= len(edges) - 1)] = -1
    return idx


def calibrate(name: str, values: np.ndarray) -> np.ndarray:
    """Map a raw feature with the dataset-wide p5/p95 calibration to 0..1."""
    lo, hi = CALIB[name]
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


# ── Label derivation ────────────────────────────────────────────────────────

@dataclass
class TrackLabels:
    """All per-frame targets plus bar-level debug information for rendering."""

    beat: np.ndarray
    downbeat: np.ndarray
    boundary: np.ndarray
    state: np.ndarray
    tension: np.ndarray
    bars_to_drop: np.ndarray
    energy: np.ndarray
    debug: dict = field(default_factory=dict)


def _impulses(times: np.ndarray, n_frames: int) -> np.ndarray:
    """uint8 impulse train: 1 at the frame nearest to each time inside the track."""
    out = np.zeros(n_frames, dtype=np.uint8)
    idx = np.round(np.asarray(times) * FPS).astype(np.int64)
    out[idx[(idx >= 0) & (idx < n_frames)]] = 1
    return out


def _segment_spans(ann: Annotations, n_frames: int) -> list[tuple[int, int, str]]:
    """Segments as (start frame, end frame, label); the `end` label closes the last section."""
    spans = []
    segs = ann.segments
    for i, (t, lab) in enumerate(segs):
        t_next = segs[i + 1][0] if i + 1 < len(segs) else n_frames / FPS
        a, b = int(round(t * FPS)), int(round(t_next * FPS))
        if lab == 'end':
            b = n_frames
        a, b = max(0, min(a, n_frames)), max(0, min(b, n_frames))
        if b > a:
            spans.append((a, b, lab))
    return spans


def _silence_mask(feat: dict, spans: list[tuple[int, int, str]], n_frames: int) -> np.ndarray:
    """Near-silent frames (long enough runs) plus frames inside silence/end sections."""
    quiet = feat['total_rel'] < -SILENCE_DB_BELOW_REF
    mask = np.zeros(n_frames, dtype=bool)
    min_len = int(round(SILENCE_MIN_S * FPS))
    i = 0
    while i < n_frames:
        if quiet[i]:
            j = i
            while j < n_frames and quiet[j]:
                j += 1
            if j - i >= min_len:
                mask[i:j] = True
            i = j
        else:
            i += 1
    for a, b, lab in spans:
        if lab in SILENCE_LABELS:
            mask[a:b] = True
    return mask


def _bar_label(spans: list[tuple[int, int, str]], bar_frames: np.ndarray) -> list[str]:
    """Section label covering the majority of each bar ('' when none)."""
    labels = []
    for i in range(len(bar_frames) - 1):
        a, b = bar_frames[i], bar_frames[i + 1]
        best, best_ov = '', 0
        for sa, sb, lab in spans:
            ov = min(b, sb) - max(a, sa)
            if ov > best_ov:
                best, best_ov = lab, ov
        labels.append(best)
    return labels


def derive_labels(mel_power: np.ndarray, ann: Annotations) -> TrackLabels:
    """Derive all cache targets for one track (see module docstring and LABELS.md)."""
    n = mel_power.shape[1]
    feat = frame_features(mel_power)
    grid = build_grid(ann, n)
    spans = _segment_spans(ann, n)
    silent = _silence_mask(feat, spans, n)

    # ── Bar features (raw → calibrated) ──
    bf = grid.bar_frames
    nbar = len(bf) - 1
    fpb = max(np.diff(grid.beat_frames).mean() if len(grid.beat_frames) > 1 else 1.0, 1.0)  # frames per beat
    bar_sil = np.nan_to_num(aggregate(silent.astype(np.float64), bf), nan=1.0)
    raw = {k: aggregate(feat[k], bf) for k in ('bass_rel', 'perc', 'high_rel', 'peaks')}
    # Onsets per beat: peaks per frame × frames per beat.
    raw['density'] = raw.pop('peaks') * fpb
    cal = {k: np.nan_to_num(calibrate(k, raw[k]), nan=0.0) for k in ('bass_rel', 'perc', 'density', 'high_rel')}
    drive = W_BASS * cal['bass_rel'] + W_PERC * cal['perc'] + W_DENS * cal['density']
    drive[bar_sil > 0.5] = 0.0
    live = (bar_sil <= 0.5) & (np.diff(bf) > 0)
    live_drive = drive[live] if live.any() else drive
    p10, p90 = np.percentile(live_drive, 10), np.percentile(live_drive, 90)
    rng = max(p90 - p10, BREAK_MIN_RANGE)
    groove = float(np.percentile(live_drive, GROOVE_PCT))
    groove_bass = float(np.percentile(cal['bass_rel'][live] if live.any() else cal['bass_rel'], GROOVE_PCT))
    dnorm = drive / max(groove, DROP_MIN_GROOVE)
    bar_lab = _bar_label(spans, bf)

    # Annotated boundary frames (section starts, excluding t=0 and `end`).
    bnd_times = np.array([t for t, lab in ann.segments if t > 0 and lab != 'end'])
    beat_period = float(np.median(np.diff(ann.beats))) if len(ann.beats) > 1 else 0.5
    snap = BOUNDARY_SNAP_BEATS * beat_period * FPS

    # ── Breakdown bars ──
    bar_state = np.full(nbar, GROOVE, dtype=np.int64)
    thr_meas = groove - max(BREAK_ABS, BREAK_REL * rng)
    thr_lab = groove - max(BREAK_LABEL_ABS, BREAK_LABEL_REL * rng)
    drive_s = median_filter(drive, size=BREAK_SMOOTH_BARS, mode='nearest')
    # A breakdown needs bass or drums to actually drop out (not just a lighter,
    # half-time groove): smoothed bass clearly below the groove bass level, or
    # percussive flux below a fraction of the groove percussive level.
    groove_perc = float(np.percentile(cal['perc'][live] if live.any() else cal['perc'], GROOVE_PCT))
    bass_s = median_filter(cal['bass_rel'], size=BREAK_SMOOTH_BARS, mode='nearest')
    perc_s = median_filter(cal['perc'], size=BREAK_SMOOTH_BARS, mode='nearest')
    comp_out = (bass_s < groove_bass - BREAK_BASS_DROP) | (perc_s < BREAK_PERC_FRAC * groove_perc)
    low = live & (drive_s < thr_meas) & comp_out
    lab_low = np.zeros(nbar, dtype=bool)
    # Labelled break sections (whole section) when the measured drive agrees.
    for sa, sb, lab in spans:
        if lab not in BREAK_LABELS:
            continue
        bars = [i for i in range(nbar) if live[i] and sa <= bf[i] < sb]
        if bars and drive[bars].mean() < thr_lab:
            # Only the bars that are themselves below the relaxed threshold (a
            # bridge that builds back up is not a breakdown to its end).
            sel = [i for i in bars if drive_s[i] < thr_lab and comp_out[i]]
            low[sel] = True
            lab_low[sel] = True
    # Close single-bar gaps, then keep runs ≥ BREAK_MIN_BARS.
    for i in range(1, nbar - 1):
        if not low[i] and low[i - 1] and low[i + 1] and live[i]:
            low[i] = True
    i = 0
    while i < nbar:
        if low[i]:
            j = i
            while j < nbar and low[j]:
                j += 1
            if j - i >= BREAK_MIN_BARS or (lab_low[i:j].any() and j - i >= BREAK_LABEL_MIN_BARS):
                bar_state[i:j] = BREAKDOWN
            i = j
        else:
            i += 1

    # ── Drops ──
    candidates = []
    near_miss = []  # (frame, score) of rejected boundary candidates with a clear jump (review only)
    for b in range(DROP_PRE_BARS, nbar):
        # Silent pre bars are allowed (build → gap → drop); the context and lead
        # checks below keep stop-time gaps and the track start out.
        if not live[b]:
            continue
        # Enough music before it (the first beat of a track is no drop).
        if live[:b].sum() < DROP_MIN_LEAD_BARS:
            continue
        pre = slice(b - DROP_PRE_BARS, b)
        post = slice(b, min(nbar, b + DROP_POST_BARS))
        post_live = live[post]
        if post_live.sum() < 2:
            continue
        pre_d, post_d = dnorm[pre].mean(), dnorm[post][post_live].mean()
        jump_norm = post_d - pre_d
        ctx = slice(max(0, b - DROP_CONTEXT_BARS), b)
        # Median of the context: robust to 1–2 bar stop-time gaps right before b.
        ctx_vals = dnorm[ctx][live[ctx]]
        ctx_jump = post_d - (np.median(ctx_vals) if len(ctx_vals) else 0.0)
        jump_abs = drive[post][post_live].mean() - drive[pre].mean()
        jump_bass = cal['bass_rel'][post][post_live].mean() - cal['bass_rel'][pre].mean()
        score = jump_norm + DROP_BASS_WEIGHT * jump_bass
        # Annotated boundary near this downbeat, or inside the bar before it (the
        # section starts with a pickup / vocal lead-in, the band hits on the next "1").
        bnd_f = bnd_times * FPS
        dist = np.min(np.abs(bnd_f - bf[b])) if len(bnd_f) else np.inf
        if len(bnd_f) and np.any((bnd_f >= bf[b - 1]) & (bnd_f < bf[b])):
            dist = 0.0
        after_break = bool((bar_state[pre] == BREAKDOWN).any())
        if dist <= snap:
            thr = DROP_SCORE_PREFERRED if bar_lab[b] in DROP_TARGET_LABELS else DROP_SCORE_BOUNDARY
            thr -= DROP_AFTER_BREAK_BONUS if after_break else 0.0
            at_boundary = True
        else:
            # Off-boundary: strict, unless the music returns from a detected breakdown.
            thr = DROP_SCORE_BOUNDARY if after_break else DROP_SCORE_FREE
            at_boundary = False
        # Classic "prechorus / build → (gap) → chorus" entries skip the context check:
        # their build-up often has a high drive itself (snare rolls), the drop is
        # still the payoff. Other boundaries must beat the context median.
        from_build = at_boundary and bar_lab[b] in DROP_TARGET_LABELS and (
            bar_lab[b - 1] in BUILD_LABELS or bar_lab[b - 2] in BUILD_LABELS
            or (b >= 3 and bar_lab[b - 3] in BUILD_LABELS)
        )
        ok = (
            score >= thr and post_d >= DROP_MIN_POST and jump_abs >= DROP_MIN_ABS_JUMP
            and jump_bass >= DROP_MIN_BASS_JUMP and (from_build or ctx_jump >= DROP_MIN_CONTEXT_JUMP)
        )
        if ok:
            candidates.append((score, b, at_boundary))
        elif at_boundary and score >= 0.3:
            near_miss.append((int(bf[b]), float(score)))
    # Non-maximum suppression: strongest first, min gap in bars.
    drops: list[int] = []
    for score, b, _ in sorted(candidates, reverse=True):
        if all(abs(b - d) >= DROP_MIN_GAP_BARS for d in drops):
            drops.append(b)
    # `drops` is in descending score order here → the cap keeps the strongest.
    drops = sorted(drops[:DROP_MAX_PER_TRACK])
    cand_info = {b: (s, at) for s, b, at in candidates}

    # ── Build-ups + drops ──
    btd_start: dict[int, tuple[int, int]] = {}  # drop bar → (build start bar, drop bar)
    for d in drops:
        prev_drop = max([x for x in drops if x < d], default=-10**6)
        limit = max(prev_drop + DROP_BARS, 0)
        start = None
        # Labelled build section ending at the drop.
        for sa, sb, lab in spans:
            # A labelled build section may end up to one bar before the drop bar.
            if lab in BUILD_LABELS and abs(sb - bf[d]) <= max(snap, bf[d] - bf[max(d - 1, 0)]):
                s_bar = int(np.searchsorted(bf, sa - snap, side='left'))
                if 0 < d - s_bar:
                    # Long prechoruses: only their last BUILD_LABEL_MAX_BARS bars.
                    start = max(s_bar, d - BUILD_LABEL_MAX_BARS)
        if start is None:
            start = d - BUILD_MIN_BARS
            for k in range(BUILD_MIN_BARS + 1, BUILD_MAX_BARS + 1):
                b = d - k
                if b < 0 or not live[b]:
                    break
                # Tension present in bar b: bass clearly below the groove level, or
                # highs / onset density rising over the next BUILD_RISE_BARS bars.
                # Bass absence only counts close to the drop: a long bass-less verse
                # is a breakdown / calm groove, not a build-up.
                bass_gone = k <= BUILD_BASS_ABSENT_BARS and cal['bass_rel'][b] < groove_bass - BUILD_BASS_MARGIN
                later = min(b + BUILD_RISE_BARS, d - 1)
                rising = (cal['high_rel'][later] - cal['high_rel'][b] > BUILD_HIGH_RISE) or (
                    raw['density'][later] - raw['density'][b] > BUILD_DENS_RISE
                )
                if bass_gone or rising:
                    start = b
                else:
                    break
        start = max(start, limit, 0)
        while start < d and not live[start]:
            start += 1
        if start < d:
            bar_state[start:d] = BUILDUP
            btd_start[d] = (start, d)
        bar_state[d:min(nbar, d + DROP_BARS)] = DROP

    # ── Frames ──
    state = np.full(n, GROOVE, dtype=np.uint8)
    bar_idx = interval_index(bf, n)
    ok = bar_idx >= 0
    state[ok] = bar_state[bar_idx[ok]]
    tension = np.zeros(n, dtype=np.float32)
    bars_to_drop = np.full(n, -1.0, dtype=np.float32)
    for d, (s, _) in btd_start.items():
        a, b = bf[s], bf[d]
        if b <= a:
            continue
        tension[a:b] = np.linspace(0.0, 1.0, b - a, endpoint=False) + 1.0 / (b - a)
        bar_s = float(np.median(grid.bar_len_s[s:d]))
        t = np.arange(a, b) / FPS
        bars_to_drop[a:b] = np.minimum((b / FPS - t) / bar_s, BARS_TO_DROP_CAP)
    state[silent] = SILENCE
    tension[silent] = 0.0
    bars_to_drop[silent] = -1.0

    # ── Energy: beat-level drive, smoothed over ENERGY_SMOOTH_BEATS beats ──
    be = grid.beat_frames
    beat_cal = {
        'bass_rel': calibrate('bass_rel', aggregate(feat['bass_rel'], be)),
        'perc': calibrate('perc', aggregate(feat['perc'], be)),
        'density': calibrate('density', aggregate(feat['peaks'], be) * np.maximum(np.diff(be), 1)),
    }
    beat_drive = np.nan_to_num(
        W_BASS * beat_cal['bass_rel'] + W_PERC * beat_cal['perc'] + W_DENS * beat_cal['density'], nan=0.0
    )
    beat_drive = uniform_filter1d(beat_drive, size=ENERGY_SMOOTH_BEATS, mode='nearest') if len(beat_drive) else beat_drive
    energy = np.zeros(n, dtype=np.float32)
    bidx = interval_index(be, n)
    energy[bidx >= 0] = beat_drive[bidx[bidx >= 0]]
    energy = median_filter(energy, size=3, mode='nearest')
    energy[silent] = 0.0
    energy = np.clip(energy / ENERGY_FULL_SCALE, 0.0, 1.0).astype(np.float32)

    debug = {
        'bar_frames': bf,
        'bar_drive': drive,
        'bar_dnorm': dnorm,
        'bar_cal': cal,
        'bar_state': bar_state,
        'drops': [int(bf[d]) for d in drops],
        'drop_scores': [float(cand_info[d][0]) for d in drops],
        'drop_at_boundary': [bool(cand_info[d][1]) for d in drops],
        'near_miss': near_miss,
        'groove': groove,
        'range': rng,
        'feat': feat,
        'spans': spans,
    }
    return TrackLabels(
        beat=_impulses(ann.beats, n),
        downbeat=_impulses(ann.beats[ann.beat_in_bar == 1], n),
        boundary=_impulses(bnd_times, n),
        state=state,
        tension=tension.astype(np.float32),
        bars_to_drop=bars_to_drop.astype(np.float32),
        energy=energy,
        debug=debug,
    )


def raw_bar_features(mel_power: np.ndarray, ann: Annotations) -> dict[str, np.ndarray]:
    """Uncalibrated bar features of the non-silent bars (input of `--calibrate`)."""
    n = mel_power.shape[1]
    feat = frame_features(mel_power)
    grid = build_grid(ann, n)
    silent = _silence_mask(feat, _segment_spans(ann, n), n)
    bf = grid.bar_frames
    keep = (np.nan_to_num(aggregate(silent.astype(np.float64), bf), nan=1.0) <= 0.5) & (np.diff(bf) > 0)
    fpb = np.diff(grid.beat_frames).mean() if len(grid.beat_frames) > 1 else 1.0
    out = {k: aggregate(feat[k], bf)[keep] for k in ('bass_rel', 'perc', 'high_rel')}
    out['density'] = aggregate(feat['peaks'], bf)[keep] * fpb
    return out
