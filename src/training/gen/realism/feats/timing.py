"""Micro-timing statistics (audio only): deviation of high-res onsets from the
tatum grid of the (smoothed) beat grid, per band, plus swing.

The tracker grid itself has bar-level phase errors of 5-25 ms (measured on
quantised fakes: it shifts when the arrangement changes), which would swamp
human micro-timing. Deviations are therefore re-centred per bar: the median
deviation of all onsets in a bar (all bands) is subtracted. What remains is
timing *inside* the bar: spread per band, band-vs-band offsets (e.g. hats
ahead of the kick) and swing."""

from __future__ import annotations

import numpy as np

from gen.realism.feats.common import has_grid, norm_hist
from gen.realism.feats.registry import register
from gen.realism.feats.rhythm import located_onsets
from gen.realism.frontend import BAND_NAMES
from gen.realism.trackdata import TrackData

DEV_BINS = np.linspace(-0.5, 0.5, 11)  # deviation histogram in tatum fractions


@register("microtiming", needs=("hr",), version=3)
def microtiming(td: TrackData) -> dict:
    """Per band: robust spread (ms, 1.4826 x MAD) of onset deviations from the
    nearest tatum; pooled deviation histogram (tatum fractions); swing = median
    deviation on odd minus even tatums. (Absolute per-band offsets are not
    reported: they depend on the attack of the sound = timbre.)"""
    if not has_grid(td):
        return {}
    g = td.grid
    tat_ms = 1000.0 * float(np.median(g.hi - g.lo))
    out: dict = {}
    lo = located_onsets(td)
    # Per-bar phase correction: median deviation of all onsets in the bar,
    # after removing each band's own median (bands have different detector
    # latencies, so the bar's band mix must not move the estimate).
    bars = np.concatenate([x[2] for x in lo]) if lo else np.zeros(0, int)
    devs = np.concatenate([x[4] - (np.median(x[4]) if len(x[4]) else 0.0) for x in lo]) if lo else np.zeros(0)
    shift = np.zeros(g.n_bars)
    for b in np.unique(bars):
        d = devs[bars == b]
        if len(d) >= 3:
            shift[b] = np.median(d)
    pooled, odd, even = [], [], []
    for (_, _, bar, pos, dev), name in zip(lo, BAND_NAMES):
        dev = dev - shift[bar]
        if len(dev) < 8:
            continue
        ms = dev * tat_ms
        med = float(np.median(ms))
        out[f"a.mt.spread.{name}"] = 1.4826 * float(np.median(np.abs(ms - med)))
        pooled.append(dev - np.median(dev))  # relative to the band's own median (attack latency = timbre)
        odd.append(dev[pos % 2 == 1])
        even.append(dev[pos % 2 == 0])
    if pooled:
        allv = np.concatenate(pooled)
        out["a.mt.hist"] = norm_hist(np.histogram(np.clip(allv, -0.499, 0.499), DEV_BINS)[0])
        o, e = np.concatenate(odd), np.concatenate(even)
        if len(o) >= 10 and len(e) >= 10 and len(o) >= 0.15 * (len(o) + len(e)):  # enough off-grid-16th mass
            out["a.mt.swing"] = float(np.median(o) - np.median(e))
    return out
