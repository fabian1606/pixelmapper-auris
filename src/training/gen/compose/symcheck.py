"""Symbolic pattern check: the realism benchmark's give-away statistics estimated from the notes.

The benchmark (`gen/realism/`) measures rendered audio. Several of its statistics depend mostly on
the notes, so a composition change can be checked here in seconds, without rendering:

  chords     share of chord changes on a bar line; `db_ratio` = change of the beat-synchronous
             pitch-class profile entering a downbeat / entering another beat (same definition as
             `a.chord.db_ratio`, but on note pitch classes instead of audio chroma)
  bars       cosine similarity of bar pattern vectors 1 / 4 / 8 bars apart, share of near-exact
             copies (cos > 0.97 against 1, 2, 4 or 8 bars earlier), binary bar-to-bar change
             (`m.ssim.*`, `m.var.hamming`); Foote novelty contrast (`m.nov.contrast`)
  layers     median run of bars without a change in the set of sounding layers; the same for the
             arranged line-up (drum kit as one instrument; median and longest run); share of bars
             with a low-end source (kick or bass)
  onsets     onsets per beat per band, share of mid-band onset strength on beat 1, mid-band
             syncopation (Longuet-Higgins & Lee, as `feats.common.syncopation`)
  vocal      median note length (s) and notes per second of sung vocal layers

These are proxies: a role is mapped to fixed frequency bands, a note counts with its velocity and
its level / filter automation, and nothing of the sound (attack shape, reverb, samples with several
transients) is modelled. Use them for direction and for large shifts, the benchmark for the verdict.

CLI:  $PY src/training/gen/compose/symcheck.py [--genres all] [--seeds 12] [--seed0 0] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import numpy as np

from gen.score import Score

BANDS = ("sub", "low", "mid", "himid", "high")
# Role -> bands it mainly excites (kick / bass | bass body | snare body, harmony, vocals | snare crack, claps | hats).
ROLE_BANDS = {
    "kick": (0,), "sub_bass": (0,), "bass": (0, 1), "tom_low": (1,), "tom_mid": (1, 2), "tom_high": (2,),
    "snare": (2, 3), "clap": (3,), "rim": (2, 3), "perc": (2, 3), "hat_closed": (4,), "hat_open": (4,),
    "ride": (4,), "crash": (4,), "shaker": (4,), "tambourine": (3, 4),
    "pad": (2,), "chords": (2,), "piano": (2,), "organ": (2,), "pluck": (2,), "arp": (2,), "lead": (2,),
    "guitar_strum": (2, 3), "guitar_riff": (1, 2), "vocal": (2,),
}
COPY_THR = 0.97  # as realism/feats/structure.py
NOVELTY_HALF = 4


# ── Helpers ──────────────────────────────────────────────────────────────────


def _auto(curve: list, t: float, default: float) -> float:
    """Automation value at t (piecewise linear, held outside)."""
    if not curve:
        return default
    return float(np.interp(t, [p[0] for p in curve], [p[1] for p in curve]))


def _level(lay, t: float) -> float:
    """Level factor of a layer at t from its gain and filter automation (crude loudness proxy)."""
    gain = _auto(lay.automation.get("gain_db", []), t, 0.0)
    cut = _auto(lay.automation.get("cutoff", []), t, 1.0)
    hpf = _auto(lay.automation.get("hpf", []), t, 0.0)
    return float(10 ** (gain / 20.0) * (0.3 + 0.7 * cut) * (1.0 - 0.6 * hpf))


def _bar_grid(score: Score) -> tuple[np.ndarray, int, int]:
    """(bar line times incl. the final one, beats per bar, positions per bar)."""
    bpb = int(max(score.beat_in_bar))
    bt = np.asarray(score.beat_times + [score.meta["grid_end"]], dtype=np.float64)
    tpb = 4 if score.time_signature[1] == 4 else 6
    return bt, bpb, bpb * tpb


def _metrical_weights(bpb: int, tpb: int) -> np.ndarray:
    """Position weights as realism/feats/common.metrical_weights."""
    P = bpb * tpb
    w = np.full(P, -4.0)
    for p in range(P):
        if p == 0:
            w[p] = 0
        elif bpb % 2 == 0 and p == P // 2:
            w[p] = -1
        elif p % tpb == 0:
            w[p] = -2
        elif tpb >= 2 and p % (tpb // 2) == 0:
            w[p] = -3
    return w


def _syncopation(pattern: np.ndarray, w: np.ndarray) -> float:
    """LHL syncopation per onset of one binary bar pattern (NaN if empty)."""
    on = np.where(pattern)[0]
    if len(on) == 0:
        return float("nan")
    s = 0.0
    for p, n in zip(on, list(on[1:]) + [len(pattern)]):
        if n > p + 1 and w[p + 1:n].max() > w[p]:
            s += w[p + 1:n].max() - w[p]
    return s / len(on)


def _scaled(x: np.ndarray) -> np.ndarray:
    """(n, P, B) -> (n, P*B), each band centred by its mean and scaled by its std."""
    mu = x.mean(axis=(0, 1), keepdims=True)
    sd = x.std(axis=(0, 1), keepdims=True) + 1e-6
    return ((x - mu) / sd).reshape(len(x), -1)


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity."""
    return (a * b).sum(axis=1) / ((np.linalg.norm(a, axis=1) + 1e-9) * (np.linalg.norm(b, axis=1) + 1e-9))


# ── Representations ──────────────────────────────────────────────────────────


def pattern_tensors(score: Score) -> tuple[np.ndarray, np.ndarray]:
    """(onset strength, sounding level), both (n_bars, P, 5): velocity x automation level per bar
    position and band; the second tensor also counts notes that are held over a position."""
    bt, bpb, P = _bar_grid(score)
    nb = score.meta["n_bars"]
    tpb = P // bpb
    pos_t = np.interp(np.arange(nb * P + 1) / tpb, np.arange(len(bt)), bt)  # time of every position
    ons = np.zeros((nb * P, 5))
    lvl = np.zeros((nb * P, 5))
    for lay in score.layers:
        bands = ROLE_BANDS.get(lay.role)
        if not bands:
            continue
        for n in lay.notes:
            i = int(np.clip(np.searchsorted(pos_t, n.grid_t + 1e-6, side="right") - 1, 0, nb * P - 1))
            v = n.vel * _level(lay, n.t)
            j = int(np.clip(np.searchsorted(pos_t, n.grid_t + n.dur - 1e-6, side="left"), i + 1, nb * P))
            for b in bands:
                ons[i, b] += v
                lvl[i:j, b] += v
    return ons.reshape(nb, P, 5), lvl.reshape(nb, P, 5)


def bar_vectors(score: Score) -> np.ndarray:
    """Bar pattern vectors like the benchmark's mel view: onset strengths + sounding levels."""
    ons, lvl = pattern_tensors(score)
    s = ons / (ons.mean(axis=(0, 1), keepdims=True) + 1e-9)
    return np.concatenate([_scaled(np.log1p(s)), _scaled(np.log1p(4.0 * lvl))], axis=1)


def beat_chroma(score: Score) -> np.ndarray:
    """(n_beats, 12) pitch-class profile per beat: velocity x seconds sounding, pitched layers only."""
    bt = np.asarray(score.beat_times + [score.meta["grid_end"]], dtype=np.float64)
    c = np.zeros((len(bt) - 1, 12))
    for lay in score.layers:
        if lay.group in ("drums", "fx"):
            continue
        for n in lay.notes:
            a, e = n.t, n.t + n.dur
            i = max(0, int(np.searchsorted(bt, a, side="right") - 1))
            while i < len(bt) - 1 and bt[i] < e:
                ov = min(e, bt[i + 1]) - max(a, bt[i])
                if ov > 0:
                    c[i, n.pitch % 12] += n.vel * ov
                i += 1
    return c


# ── Statistics ───────────────────────────────────────────────────────────────


def chord_stats(score: Score) -> dict:
    """Chord-change placement from the chord list and from the sounding pitch classes."""
    bpb = int(max(score.beat_in_bar))
    db = np.asarray(score.downbeat_times)
    ch = [c["t"] for c in score.chords[1:]]
    on_line = [bool(np.min(np.abs(db - t)) < 1e-6) for t in ch]
    out = {"chord.changes_per_bar": len(ch) / score.meta["n_bars"],
           "chord.on_bar_line": float(np.mean(on_line)) if ch else float("nan")}
    c = beat_chroma(score)
    c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    ok = (np.linalg.norm(c[1:], axis=1) > 0) & (np.linalg.norm(c[:-1], axis=1) > 0)
    dist = 1.0 - (c[1:] * c[:-1]).sum(axis=1)
    is_db = (np.arange(1, len(c)) % bpb) == 0
    a, b = dist[ok & is_db], dist[ok & ~is_db]
    if len(a) >= 2 and len(b) >= 2:
        out["chord.db_ratio"] = float(a.mean() / (b.mean() + 1e-6))
        out["chord.pc_changes_per_bar"] = float((dist[ok] > 0.15).sum() / score.meta["n_bars"])
    return out


def bar_stats(score: Score) -> dict:
    """Bar similarity at lags, copies, binary change and novelty contrast."""
    v = bar_vectors(score)
    out = {}
    best = np.full(len(v), -1.0)
    for L in (1, 2, 4, 8):
        if len(v) > L + 1:
            cs = _cos(v[L:], v[:-L])
            best[L:] = np.maximum(best[L:], cs)
            if L != 2:
                out[f"bars.sim_lag{L}"] = float(cs.mean())
    out["bars.copies"] = float((best[1:] > COPY_THR).mean())
    ons, _ = pattern_tensors(score)
    s = ons / (ons.mean(axis=(0, 1), keepdims=True) + 1e-9)
    act = s > 0.5 * (np.median(s, axis=(0, 1)) + np.percentile(s, 95, axis=(0, 1)))[None, None, :]
    flat = act.reshape(len(act), -1)
    out["bars.hamming"] = float((flat[1:] != flat[:-1]).mean())
    # Foote novelty contrast (mean peak / median), as realism/feats/structure.py.
    vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    ssm = vn @ vn.T
    h = NOVELTY_HALF
    k = np.arange(-h, h) + 0.5
    tap = np.exp(-0.5 * (k / (0.5 * h)) ** 2)
    kern = np.outer(tap, tap) * np.sign(k)[:, None] * np.sign(k)[None, :]
    nov = np.zeros(len(v))
    for i in range(h, len(v) - h + 1):
        nov[i] = max(0.0, (ssm[i - h:i + h, i - h:i + h] * kern).sum())
    if nov.max() > 0:
        nov /= nov.max()
        pk = [i for i in range(1, len(nov) - 1) if nov[i] > nov[i - 1] and nov[i] >= nov[i + 1] and nov[i] > 0.15]
        if pk:
            out["bars.novelty_contrast"] = float(nov[pk].mean() / (np.median(nov[h:-h]) + 1e-3))
    # Mid-band position shape and syncopation, onset density.
    bpb = int(max(score.beat_in_bar))
    P = act.shape[1]
    w = _metrical_weights(bpb, P // bpb)
    for bi, name in ((0, "sub"), (2, "mid"), (3, "himid"), (4, "high")):
        out[f"onsets.per_beat.{name}"] = float((ons[:, :, bi] > 0).sum() / (len(ons) * bpb))
    mid = s[:, :, 2].mean(axis=0)
    out["onsets.mid_on_beat1"] = float(mid[0] / (mid.sum() + 1e-9))
    sy = [_syncopation(act[i, :, 2], w) for i in range(len(act))]
    sy = [x for x in sy if np.isfinite(x)]
    out["onsets.mid_syncopation"] = float(np.mean(sy)) if sy else float("nan")
    return out


def layer_stats(score: Score) -> dict:
    """Runs of bars with an unchanged set of sounding layers, low-end coverage."""
    nb = score.meta["n_bars"]
    db = np.asarray(score.downbeat_times + [score.meta["grid_end"]])
    sets: list[set] = [set() for _ in range(nb)]
    low = np.zeros(nb, dtype=bool)
    for lay in score.layers:
        if lay.group == "fx" or lay.role == "crash":
            continue
        for n in lay.notes:
            a = int(np.clip(np.searchsorted(db, n.grid_t + 1e-6, side="right") - 1, 0, nb - 1))
            e = int(np.clip(np.searchsorted(db, n.grid_t + n.dur - 1e-3, side="right") - 1, a, nb - 1))
            for b in range(a, e + 1):
                sets[b].add(lay.id)
                if lay.role in ("kick", "bass", "sub_bass"):
                    low[b] = True
    ch = [i for i in range(1, nb) if sets[i] != sets[i - 1]]
    runs = np.diff([0] + ch + [nb])
    # Line-up = arranged layers per bar (the drum kit as one instrument, one-shots left out).
    rows: dict[str, np.ndarray] = {}
    for lid, f in score.meta["facets"].items():
        if f["oneshot"] or lid.startswith("fx."):
            continue
        key = "drums" if lid.startswith("drums.") else lid
        rows[key] = rows.get(key, np.zeros(nb, dtype=bool)) | np.asarray(f["on"], dtype=bool)
    mat = np.array([rows[k] for k in sorted(rows)])
    lch = [i for i in range(1, nb) if np.any(mat[:, i] != mat[:, i - 1])]
    lruns = np.diff([0] + lch + [nb])
    return {"layers.run_median": float(np.median(runs)), "layers.changes_per_32": 32.0 * len(ch) / nb,
            "layers.low_end_share": float(low.mean()), "layers.lineup_run_median": float(np.median(lruns)),
            "layers.lineup_run_max": float(lruns.max())}


def vocal_stats(score: Score) -> dict:
    """Note length and rate of sung vocal layers (rap and chops are other styles)."""
    out = {}
    durs, rate = [], []
    for lay in score.layers:
        info = score.meta["facets"][lay.id].get("info", {})
        if lay.role != "vocal" or info.get("style") not in ("vocal",):
            continue
        durs += [n.dur for n in lay.notes]
        on = score.meta["facets"][lay.id]["on"]
        secs = sum(score.downbeat_times[b + 1] - score.downbeat_times[b] for b in range(len(on) - 1) if on[b])
        if secs > 0:
            rate.append(len(lay.notes) / secs)
    if durs:
        out["vocal.note_s_median"] = float(np.median(durs))
        out["vocal.notes_per_s"] = float(np.mean(rate)) if rate else float("nan")
    return out


def track_stats(score: Score) -> dict:
    """All symbolic statistics of one score."""
    return {**chord_stats(score), **bar_stats(score), **layer_stats(score), **vocal_stats(score)}


def genre_table(genres: list[str], seeds: list[int]) -> dict[str, dict[str, float]]:
    """Median of every statistic per genre over the seeds."""
    from gen.compose import compose

    table: dict[str, dict[str, float]] = {}
    for g in genres:
        rows = [track_stats(compose(g, s)) for s in seeds]
        keys = sorted({k for r in rows for k in r})
        table[g] = {k: float(np.nanmedian([r[k] for r in rows if k in r])) for k in keys}
    return table


def main() -> None:
    """Print the per-genre medians as a table (and optionally write them as JSON)."""
    from gen.compose import GENRES

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--genres", default="all")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    genres = list(GENRES) if a.genres == "all" else a.genres.split(",")
    table = genre_table(genres, list(range(a.seed0, a.seed0 + a.seeds)))
    keys = sorted({k for t in table.values() for k in t})
    print(f"{'statistic':28s}" + "".join(f"{g:>9s}" for g in genres))
    for k in keys:
        print(f"{k:28s}" + "".join(f"{table[g].get(k, float('nan')):9.2f}" for g in genres))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"seeds": a.seeds, "seed0": a.seed0, "table": table}, fh, indent=1)


if __name__ == "__main__":
    main()
