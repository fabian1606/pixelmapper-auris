"""Arrangement statistics: active layers over time and the loudness contour
(both from the common mel, level-free), plus chord-change rate (audio chroma)."""

from __future__ import annotations

import numpy as np

from gen.realism import frontend as fe
from gen.realism.feats.common import bar_power_db, has_grid, norm_hist
from gen.realism.feats.registry import register
from gen.realism.trackdata import TrackData, window_mean

LAYER_REL_DB = 15.0  # group active when within this many dB of its own p95
N_DECILES = 10

# ── Layers ───────────────────────────────────────────────────────────────────


@register("layers")
def layers(td: TrackData) -> dict:
    """Number of active octave groups per bar (0..8): histogram, mean share,
    change rate between bars, median run length and the share of changes that
    land on a 4-bar boundary."""
    if not has_grid(td):
        return {}
    db = bar_power_db(td, layer=True)  # (n_bars, 8)
    ref = np.percentile(db, 95, axis=0)
    floor = db.max() - 60.0  # groups that are essentially silent never count
    act = (db > ref[None, :] - LAYER_REL_DB) & (ref[None, :] > floor)
    cnt = act.sum(axis=1)
    ch = np.where(np.diff(cnt) != 0)[0] + 1  # bar index where the count changes
    runs = np.diff(np.concatenate([[0], ch, [len(cnt)]]))
    out = {
        "m.layers.hist": norm_hist(np.bincount(cnt, minlength=db.shape[1] + 1).astype(float)),
        "m.layers.mean": float(cnt.mean() / db.shape[1]),
        "m.layers.change": float(len(ch) / max(1, len(cnt) - 1)),
        "m.layers.run_med": float(np.median(runs)),
    }
    if len(ch) >= 2:
        out["m.layers.change_mod4"] = float((ch % 4 == 0).mean())
    return out


# ── Loudness contour ─────────────────────────────────────────────────────────


@register("loudness", segment=False)
def loudness(td: TrackData) -> dict:
    """Per-bar broadband level relative to the track median: p95-p5 range, std,
    bar-to-bar change std, rate of drops > 6 dB per 32 bars, lag-8 autocorrelation
    and the mean level of each tenth of the track (contour shape)."""
    if not has_grid(td, 16):
        return {}
    lvl = 10 * np.log10((10 ** (bar_power_db(td) / 10)).sum(axis=1) + 1e-10)
    lvl = lvl - np.median(lvl)
    d = np.diff(lvl)
    out = {
        "m.loud.range": float(np.percentile(lvl, 95) - np.percentile(lvl, 5)),
        "m.loud.std": float(lvl.std()),
        "m.loud.diff_std": float(d.std()),
        "m.loud.drops": float(32.0 * (d < -6.0).sum() / len(lvl)),
    }
    if len(lvl) > 16 and lvl.std() > 1e-6:
        out["m.loud.ac8"] = float(np.corrcoef(lvl[:-8], lvl[8:])[0, 1])
    for i, part in enumerate(np.array_split(lvl, N_DECILES)):
        out[f"m.loud.dec{i}"] = float(part.mean())
    return out


# ── Chord changes ────────────────────────────────────────────────────────────

CHORD_THR = 0.15  # cosine distance between beat chromas counted as a change


@register("chords", needs=("chroma",))
def chords(td: TrackData) -> dict:
    """Beat-synchronous chroma: chord changes per bar (cosine distance > 0.15),
    mean distance, and downbeat ratio (mean distance entering a downbeat /
    entering other beats; > 1 = harmony changes on the bar line)."""
    if not has_grid(td):
        return {}
    g = td.grid
    bt = g.tatum[:, :: g.tpb]  # (n_bars, bpb) beat starts
    be = np.concatenate([bt[:, 1:], g.bar_t1[:, None]], axis=1)
    c = window_mean(td.chroma, fe.CHROMA_FPS, bt, be).reshape(-1, 12)
    c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    dist = 1.0 - (c[1:] * c[:-1]).sum(axis=1)
    # Pairs of consecutive beats: same bar, or directly adjacent regular bars
    # (a jump over an irregular bar is not a musical neighbour).
    bar_idx = np.repeat(np.arange(g.n_bars), g.bpb)
    b0, b1 = bar_idx[:-1], bar_idx[1:]
    ok = (b0 == b1) | (g.bar_beat[b1] - g.bar_beat[b0] == g.bpb)
    is_db = (np.arange(1, len(c)) % g.bpb) == 0
    d_ok = dist[ok]
    out = {
        "a.chord.per_bar": float((d_ok > CHORD_THR).sum() / g.n_bars),
        "a.chord.dist_mean": float(d_ok.mean()),
    }
    a, b = dist[ok & is_db], dist[ok & ~is_db]
    if len(a) >= 2 and len(b) >= 2:
        out["a.chord.db_ratio"] = float(a.mean() / (b.mean() + 1e-6))
    return out
