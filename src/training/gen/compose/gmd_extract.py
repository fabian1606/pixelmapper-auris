"""Groove MIDI Dataset (GMD) -> groove library + micro-timing / velocity statistics.

Run from the repo root:
    $PY src/training/gen/compose/gmd_extract.py [--raw DIR] [--out DIR] [--show N]

Input:  data/gen/gmd/raw/groove/ (unzipped groove-v1.0.0-midionly.zip, CC BY 4.0,
        Gillick, Roberts, Engel, Eck, Bamman 2019, see data/gen/gmd/SOURCE.md).
Output: data/gen/gmd/{grooves.json, grooves_other_ts.json, stats.json} (atomic writes).
This script needs `mido`; the generator only reads the JSON files (plain `json`, no mido).

Conventions used in every output file
-------------------------------------
* "beat" always means the MIDI quarter note (GMD files carry one constant tempo; "bpm" is the
  quarter-note bpm from the MIDI set_tempo event, float, 3 decimals). A bar has
  numerator * 4 / denominator beats (4/4 -> 4, 3/4 -> 3, 6/8 -> 3, 5/8 -> 2.5).
* Time 0 of every GMD file is a downbeat (verified: kick mass on 16th position 0, snare on 4/12),
  so the bar grid is simply t_beats = 0, bar_beats, 2*bar_beats, ...

grooves.json (4/4 only) and grooves_other_ts.json (3/4, 6/8, 5/4, 5/8): a JSON list of entries
    {"id": "drummer1/session1/1_funk_80_beat_4-4#c0",   # midi path without .mid + "#c<k>" (beat
                                                         # chunk k of that file) or "#f" (fill)
     "style": "funk",               # primary GMD style (before "/")
     "substyle": "funk/groove1",    # full GMD style string
     "bpm": 80.0,                   # quarter-note tempo
     "ts": [4, 4],                  # time signature [numerator, denominator]
     "kind": "beat" | "fill",
     "n_bars": 4,                   # beat chunks: 4 (or 2 if the file is shorter); fills: 1
     "grid": 4 | 3,                 # tatums per beat: 4 = 16ths, 3 = 8th triplets
     "swing": 1.23 | null,          # 16th swing ratio of the hats/ride (long/short of a 16th
                                    # pair, 1.0 = straight, < 1 = pushed off-16ths); null for
                                    # grid 3 or when hats/ride play < 6 off-16ths
     "hits": [[tatum, role, offset_beats, vel], ...]}
  tatum        int, index from the chunk start on that entry's grid (tatum / grid = beat position)
  role         "kick" "snare" "hat_closed" "hat_open" "tom_low" "tom_mid" "tom_high" "crash" "ride"
               (GMD paper 9-class mapping; x-stick 37 and rim 40 -> snare, hat pedal 44 ->
               hat_closed, exactly as in the paper)
  offset_beats float, (t - tatum_time) in beats, 4 decimals; ms = offset_beats * 60000 / bpm
  vel          float, MIDI velocity / 127, 3 decimals
  Hits are sorted by (tatum, role); one hit per (tatum, role) - duplicates (flams, double
  triggers) keep the loudest.

stats.json:
    {"meta": {...field docs...},
     "cells": {style|"all": {bucket: {role: {pos16: [n, mean_ms, mean_beats, std_ms, mean_vel, std_vel]}}}},
        bucket in "<90", "90-120", ">120", "all"; pos16 = "0".."15" (16th position within a 4/4 bar);
        only 4/4 "beat" files whose file-level grid is 16ths; cells with n < 20 are dropped
     "swing": {style|"all": {"n": int, "p10".."p90": float, "triplet_frac": float}},
        from the grid-4 beat chunks of grooves.json (+ fraction of chunks that chose grid 3)
     "drift": {style|"all": {"n_files", "bar_std_ms", "beat_std_ms", "hit_std_ms", "bar_icc",
               "bar_lag1"}}
        per file: residual r = offset_ms - mean offset of that (role, pos16) in that file;
        bar_std_ms = std of per-bar mean r (whole-kit drift per bar), beat_std_ms = same per beat,
        hit_std_ms = std of r minus its bar mean (per-hit jitter), bar_icc = bar variance / total
        variance, bar_lag1 = lag-1 autocorrelation of bar means (drift persistence);
        values are medians over files
     "tempo": {style: [min_bpm, median_bpm, max_bpm, n_files]}}
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import csv
import json
from collections import Counter, defaultdict

import numpy as np

# ── Constants ────────────────────────────────────────────────────────────

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
DEFAULT_RAW = os.path.join(REPO, "data", "gen", "gmd", "raw", "groove")
DEFAULT_OUT = os.path.join(REPO, "data", "gen", "gmd")

# GMD paper (Gillick et al. 2019, table on the GMD page) 9-class reduction of the Roland TD-11
# pitches, mapped onto our role names.
PITCH_TO_ROLE = {
    36: "kick", 35: "kick",
    38: "snare", 40: "snare", 37: "snare",
    42: "hat_closed", 22: "hat_closed", 44: "hat_closed",
    46: "hat_open", 26: "hat_open",
    43: "tom_low", 58: "tom_low",
    47: "tom_mid", 45: "tom_mid",
    48: "tom_high", 50: "tom_high",
    49: "crash", 55: "crash", 57: "crash", 52: "crash",
    51: "ride", 59: "ride", 53: "ride",
}
ROLES = ["kick", "snare", "hat_closed", "hat_open", "tom_low", "tom_mid", "tom_high", "crash", "ride"]
ROLE_ORDER = {r: i for i, r in enumerate(ROLES)}

MAX_CHUNKS_PER_FILE = 6       # beat files: at most this many loops, spread over the file
MIN_HITS_PER_CHUNK = 8        # skip sparse chunks
MAX_GAP_BAR_FRAC = 0.5        # skip chunks with a silence longer than half a bar
TRIPLET_GAIN = 0.7            # choose grid 3 only if its mean |residual| < 0.7 * grid 4's
MIN_SWING_HITS = 6            # time-keeper off-16th hits needed for a swing estimate
TIMEKEEPERS = ("hat_closed", "hat_open", "ride")
MIN_CELL_N = 20               # stats cells with fewer hits are dropped


# ── Small helpers ────────────────────────────────────────────────────────

def atomic_write_json(path, obj, one_entry_per_line=False):
    """Write JSON via tmp file + rename; lists can be written one compact entry per line."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        if one_entry_per_line and isinstance(obj, list):
            f.write("[\n" + ",\n".join(json.dumps(e, separators=(",", ":")) for e in obj) + "\n]\n")
        else:
            json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


def tempo_bucket(bpm):
    """Tempo bucket label used in stats.json."""
    return "<90" if bpm < 90 else ("90-120" if bpm <= 120 else ">120")


def load_midi(path):
    """Return (bpm, hits) with hits = [(t_beats, role, vel_0_1)], sorted by time.

    GMD files have one constant tempo, so beats = ticks / ticks_per_beat exactly.
    Unknown pitches are counted in the returned Counter and dropped.
    """
    import mido  # only the extractor needs mido
    m = mido.MidiFile(path)
    tempo = None
    hits, unknown = [], Counter()
    for tr in m.tracks:
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo" and tempo is None:
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                role = PITCH_TO_ROLE.get(msg.note)
                if role is None:
                    unknown[msg.note] += 1
                    continue
                hits.append((tick / m.ticks_per_beat, role, msg.velocity / 127.0))
    hits.sort(key=lambda h: h[0])
    bpm = 60e6 / tempo if tempo else None
    return bpm, hits, unknown


def mean_abs_residual(times, grid):
    """Mean |t - nearest grid point| in beats for a tatum grid of `grid` per beat."""
    if len(times) == 0:
        return 0.0
    t = np.asarray(times) * grid
    return float(np.mean(np.abs(t - np.round(t))) / grid)


def choose_grid(times):
    """4 (16ths) unless the 8th-triplet grid fits clearly better (TRIPLET_GAIN)."""
    r4, r3 = mean_abs_residual(times, 4), mean_abs_residual(times, 3)
    return 3 if r3 < TRIPLET_GAIN * r4 else 4


def quantise(hits, grid, start_beat, end_beat):
    """Quantise hits in [start, end) onto a grid relative to start_beat.

    A hit belongs to the tatum it rounds to; hits rounding to a tatum at/after end_beat are
    dropped (they belong to the next chunk), hits slightly before start_beat that round onto
    tatum 0 are kept. Duplicate (tatum, role) keep the loudest. Returns sorted hit lists.
    """
    n_tatums = int(round((end_beat - start_beat) * grid))
    best = {}
    for t, role, vel in hits:
        if t < start_beat - 0.5 / grid or t >= end_beat + 0.5 / grid:
            continue
        idx = int(round((t - start_beat) * grid))
        if idx < 0 or idx >= n_tatums:
            continue
        off = (t - start_beat) - idx / grid
        key = (idx, role)
        if key not in best or vel > best[key][3]:
            best[key] = [idx, role, round(off, 4), round(vel, 3)]
    return sorted(best.values(), key=lambda h: (h[0], ROLE_ORDER[h[1]]))


def estimate_swing(qhits):
    """16th swing ratio from 16th-quantised hits of the time keepers (hats, ride).

    Swing ratio = (0.25 + d) / (0.25 - d) with d = median offset of the time keepers' odd 16ths
    minus the median offset of their even 16ths (removes global push/drag). Only time keepers are
    used because kick/snare anticipations on odd 16ths would read as "negative swing". None if the
    time keepers play fewer than MIN_SWING_HITS off-16ths (e.g. 8th-note hats: 16th swing undefined).
    """
    keep = [h for h in qhits if h[1] in TIMEKEEPERS]
    odd = [h[2] for h in keep if h[0] % 2 == 1]
    even = [h[2] for h in keep if h[0] % 2 == 0]
    if len(odd) < MIN_SWING_HITS or not even:
        return None
    d = float(np.median(odd) - np.median(even))
    d = min(max(d, -0.2), 0.2)  # keep the ratio finite
    return round((0.25 + d) / (0.25 - d), 3)


def max_gap_beats(qhits, grid, n_beats):
    """Longest silence (beats) in a chunk, including chunk start -> first hit and last hit -> end."""
    pos = sorted({h[0] / grid for h in qhits})
    if not pos:
        return n_beats
    gaps = [pos[0]] + [b - a for a, b in zip(pos, pos[1:])] + [n_beats - pos[-1]]
    return max(gaps)


# ── Library building ─────────────────────────────────────────────────────

def beat_chunks(row, bpm, hits, ts, bar_beats):
    """Cut a beat file into up to MAX_CHUNKS_PER_FILE 4-bar (else 2-bar) loops spread over it."""
    total_beats = (hits[-1][0] if hits else 0.0) + 0.5  # last hit + tolerance
    n_full = int(total_beats // bar_beats)
    chunk_bars = 4 if n_full >= 4 else (2 if n_full >= 2 else 0)
    if chunk_bars == 0:
        return []
    starts = list(range(0, n_full - chunk_bars + 1, chunk_bars))
    out = []
    candidates = []
    for k, sb in enumerate(starts):
        s, e = sb * bar_beats, (sb + chunk_bars) * bar_beats
        times = [t - s for t, _, _ in hits if s - 0.125 <= t < e - 0.125]
        grid = choose_grid(times)
        q = quantise(hits, grid, s, e)
        if len(q) < MIN_HITS_PER_CHUNK:
            continue
        if max_gap_beats(q, grid, chunk_bars * bar_beats) > MAX_GAP_BAR_FRAC * bar_beats:
            continue
        candidates.append((k, grid, q))
    # Spread the kept chunks evenly over the valid candidates.
    if len(candidates) > MAX_CHUNKS_PER_FILE:
        idx = np.unique(np.round(np.linspace(0, len(candidates) - 1, MAX_CHUNKS_PER_FILE)).astype(int))
        candidates = [candidates[i] for i in idx]
    base = row["midi_filename"][:-4]
    for k, grid, q in candidates:
        out.append(make_entry(f"{base}#c{k}", row, bpm, ts, "beat", chunk_bars, grid, q))
    return out


def fill_entry(row, bpm, hits, ts, bar_beats):
    """Pick the one bar of a fill file that holds the fill (most toms/snares/hits)."""
    if not hits:
        return None
    last = hits[-1][0]
    n_bars = max(1, int(np.ceil(last / bar_beats - 0.25)))
    best, best_score = None, -1.0
    for b in range(n_bars):
        s, e = b * bar_beats, (b + 1) * bar_beats
        times = [t - s for t, _, _ in hits if s - 0.125 <= t < e - 0.125]
        if len(times) < 4:
            continue
        grid = choose_grid(times)
        q = quantise(hits, grid, s, e)
        roles = Counter(h[1] for h in q)
        score = len(q) + 2 * (roles["tom_low"] + roles["tom_mid"] + roles["tom_high"]) + roles["snare"]
        score += 0.01 * b  # ties -> later bar (fills lead into the next downbeat)
        if score > best_score:
            best, best_score = (grid, q), score
    if best is None:
        return None
    grid, q = best
    return make_entry(row["midi_filename"][:-4] + "#f", row, bpm, ts, "fill", 1, grid, q)


def make_entry(eid, row, bpm, ts, kind, n_bars, grid, q):
    """Assemble one compact library entry (see module docstring)."""
    return {
        "id": eid,
        "style": row["style"].split("/")[0],
        "substyle": row["style"],
        "bpm": round(bpm, 3),
        "ts": list(ts),
        "kind": kind,
        "n_bars": n_bars,
        "grid": grid,
        "swing": estimate_swing(q) if grid == 4 else None,
        "hits": q,
    }


# ── Statistics ───────────────────────────────────────────────────────────

class CellAcc:
    """Running sums for one (style, bucket, role, pos16) cell."""
    __slots__ = ("n", "s_off", "s_off2", "s_vel", "s_vel2")

    def __init__(self):
        self.n = 0
        self.s_off = self.s_off2 = self.s_vel = self.s_vel2 = 0.0

    def add(self, off_ms, vel):
        self.n += 1
        self.s_off += off_ms
        self.s_off2 += off_ms * off_ms
        self.s_vel += vel
        self.s_vel2 += vel * vel

    def row(self, bpm_ref):
        """[n, mean_ms, mean_beats, std_ms, mean_vel, std_vel]; bpm_ref = mean bpm of the cell."""
        m = self.s_off / self.n
        sd = max(self.s_off2 / self.n - m * m, 0.0) ** 0.5
        mv = self.s_vel / self.n
        sv = max(self.s_vel2 / self.n - mv * mv, 0.0) ** 0.5
        return [self.n, round(m, 2), round(m * bpm_ref / 60000.0, 4), round(sd, 2), round(mv, 3), round(sv, 3)]


def file_drift(q, bpm):
    """Bar/beat-level drift vs per-hit jitter for one 16th-quantised 4/4 file (see docstring)."""
    if len(q) < 64:
        return None
    ms = 60000.0 / bpm
    off = np.array([h[2] * ms for h in q])
    key = [(h[1], h[0] % 16) for h in q]
    groups = defaultdict(list)
    for i, k in enumerate(key):
        groups[k].append(i)
    r = off.copy()
    for idx in groups.values():
        r[idx] -= off[idx].mean()
    bar = np.array([h[0] // 16 for h in q])
    beat = np.array([h[0] // 4 for h in q])

    def level_means(lab):
        u = np.unique(lab)
        return u, np.array([r[lab == x].mean() for x in u])

    ub, bm = level_means(bar)
    if len(ub) < 4:
        return None
    _, btm = level_means(beat)
    within = r - bm[np.searchsorted(ub, bar)]
    tot = r.var()
    lag1 = float(np.corrcoef(bm[:-1], bm[1:])[0, 1]) if len(bm) > 3 and bm.std() > 0 else 0.0
    return {"bar_std_ms": float(bm.std()), "beat_std_ms": float(btm.std()),
            "hit_std_ms": float(within.std()), "bar_icc": float(bm[np.searchsorted(ub, bar)].var() / tot) if tot > 0 else 0.0,
            "bar_lag1": lag1}


# ── Main ─────────────────────────────────────────────────────────────────

def render_grid(entry):
    """Text grid of one entry: rows = roles, columns = tatums; X >= .7, x >= .4, o below."""
    num, den = entry["ts"]
    bar_t = int(round(num * 4 / den * entry["grid"]))
    n = entry["n_bars"] * bar_t
    lines = [f"{entry['id']}  {entry['substyle']}  {entry['bpm']} bpm  grid={entry['grid']}  swing={entry['swing']}"]
    for role in ROLES:
        row = ["." if i % entry["grid"] else ":" for i in range(n)]
        hit = False
        for t, r, _, v in entry["hits"]:
            if r == role:
                row[t] = "X" if v >= 0.7 else ("x" if v >= 0.4 else "o")
                hit = True
        if hit:
            cells = "".join(c if (i + 1) % bar_t else c + "|" for i, c in enumerate(row))
            lines.append(f"  {role:10s} |{cells}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=DEFAULT_RAW, help="unzipped GMD 'groove' directory")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output directory")
    ap.add_argument("--show", type=int, default=3, help="print this many grooves as text grids")
    args = ap.parse_args()

    with open(os.path.join(args.raw, "info.csv")) as f:
        rows = list(csv.DictReader(f))

    lib44, lib_other = [], []
    cells = defaultdict(CellAcc)            # (style, bucket, role, pos) -> acc
    cell_bpm = defaultdict(list)            # same key -> bpm sum helper (mean bpm for beats conv.)
    drifts = defaultdict(list)              # style -> [drift dicts]
    tempos = defaultdict(list)              # style -> bpm of every 4/4 file
    unknown = Counter()
    pos_check = Counter()                   # (role, pos16) over all 4/4 beat files: downbeat check
    n_files = Counter()

    for row in rows:
        num, den = (int(x) for x in row["time_signature"].split("-"))
        bar_beats = num * 4.0 / den
        bpm, hits, unk = load_midi(os.path.join(args.raw, row["midi_filename"]))
        unknown.update(unk)
        if bpm is None or not hits:
            continue
        style = row["style"].split("/")[0]
        n_files[(style, row["beat_type"], row["time_signature"])] += 1
        target = lib44 if (num, den) == (4, 4) else lib_other
        if row["beat_type"] == "fill":
            e = fill_entry(row, bpm, hits, (num, den), bar_beats)
            if e:
                target.append(e)
            continue
        target.extend(beat_chunks(row, bpm, hits, (num, den), bar_beats))
        if (num, den) != (4, 4):
            continue
        tempos[style].append(bpm)
        # File-level stats on the full 4/4 beat performance (only straight/16th-grid files).
        n_beats = int(np.ceil(hits[-1][0] / 4.0 + 0.01)) * 4
        if choose_grid([h[0] for h in hits]) != 4:
            continue
        q = quantise(hits, 4, 0.0, float(n_beats))
        ms = 60000.0 / bpm
        for t, role, off, vel in q:
            pos = t % 16
            pos_check[(role, pos)] += 1
            for st in (style, "all"):
                for bk in (tempo_bucket(bpm), "all"):
                    cells[(st, bk, role, pos)].add(off * ms, vel)
                    cell_bpm[(st, bk, role, pos)].append(bpm)
        d = file_drift(q, bpm)
        if d:
            drifts[style].append(d)
            drifts["all"].append(d)

    # Assemble stats.json.
    stats_cells = {}
    for (st, bk, role, pos), acc in cells.items():
        if acc.n < MIN_CELL_N:
            continue
        stats_cells.setdefault(st, {}).setdefault(bk, {}).setdefault(role, {})[str(pos)] = \
            acc.row(float(np.mean(cell_bpm[(st, bk, role, pos)])))
    swing = {}
    by_style = defaultdict(list)
    for e in lib44:
        if e["kind"] == "beat":
            by_style[e["style"]].append(e)
            by_style["all"].append(e)
    for st, es in by_style.items():
        sw = [e["swing"] for e in es if e["swing"] is not None]
        tri = sum(e["grid"] == 3 for e in es) / len(es)
        d = {"n": len(sw), "triplet_frac": round(tri, 3)}
        if sw:
            for p in (10, 25, 50, 75, 90):
                d[f"p{p}"] = round(float(np.percentile(sw, p)), 3)
        swing[st] = d
    drift = {st: {"n_files": len(ds), **{k: round(float(np.median([d[k] for d in ds])), 3) for k in ds[0]}}
             for st, ds in drifts.items()}
    tempo = {st: [round(min(b), 1), round(float(np.median(b)), 1), round(max(b), 1), len(b)]
             for st, b in tempos.items()}
    stats = {
        "meta": {
            "source": "Groove MIDI Dataset v1.0.0 (CC BY 4.0), see SOURCE.md",
            "cell_fields": ["n", "mean_offset_ms", "mean_offset_beats", "std_offset_ms", "mean_vel", "std_vel"],
            "cells_index": "cells[style|all][bucket][role][pos16]",
            "buckets": ["<90", "90-120", ">120", "all"],
            "min_cell_n": MIN_CELL_N,
            "offset_sign": "positive = late (behind the grid)",
            "scope": "4/4 beat files with 16th file-level grid, full performances",
        },
        "cells": stats_cells, "swing": swing, "drift": drift, "tempo": tempo,
    }

    os.makedirs(args.out, exist_ok=True)
    atomic_write_json(os.path.join(args.out, "grooves.json"), lib44, one_entry_per_line=True)
    atomic_write_json(os.path.join(args.out, "grooves_other_ts.json"), lib_other, one_entry_per_line=True)
    atomic_write_json(os.path.join(args.out, "stats.json"), stats)

    # ── Summary print ────────────────────────────────────────────────
    print(f"unknown pitches dropped: {dict(unknown) or 'none'}")
    print("\nentries per style/kind (4/4 library)  [files beat/fill]  tempo min/median/max")
    cnt = Counter((e["style"], e["kind"]) for e in lib44)
    for st in sorted({e["style"] for e in lib44}):
        fb = n_files[(st, "beat", "4-4")]
        ff = n_files[(st, "fill", "4-4")]
        print(f"  {st:14s} beat {cnt[(st, 'beat')]:4d} fill {cnt[(st, 'fill')]:4d}  [{fb}/{ff}]  {tempo.get(st)}")
    print(f"  total 4/4 entries {len(lib44)}, other-ts entries {len(lib_other)} "
          f"{dict(Counter((tuple(e['ts']), e['kind']) for e in lib_other))}")
    print("\nper role (4/4 library): median |offset| ms, vel mean/std, n")
    for role in ROLES:
        offs = [abs(h[2]) * 60000.0 / e["bpm"] for e in lib44 for h in e["hits"] if h[1] == role]
        vels = [h[3] for e in lib44 for h in e["hits"] if h[1] == role]
        if vels:
            print(f"  {role:10s} {np.median(offs):6.1f} ms  vel {np.mean(vels):.3f} / {np.std(vels):.3f}  n={len(vels)}")
    print("\nswing per style (p10/p50/p90, triplet chunk fraction)")
    for st, d in sorted(swing.items()):
        print(f"  {st:14s} n={d['n']:4d} {d.get('p10')} / {d.get('p50')} / {d.get('p90')}  tri={d['triplet_frac']}")
    print("\ndrift (median over files): bar_std / beat_std / hit_std ms, bar_icc, bar_lag1")
    for st, d in sorted(drift.items()):
        print(f"  {st:14s} n={d['n_files']:3d} {d['bar_std_ms']:.1f} / {d['beat_std_ms']:.1f} / {d['hit_std_ms']:.1f}  "
              f"icc={d['bar_icc']:.3f} lag1={d['bar_lag1']:.2f}")
    # Downbeat check: where do kicks and snares land in the bar?
    for role in ("kick", "snare"):
        tot = sum(v for (r, _), v in pos_check.items() if r == role)
        top = sorted(((v, p) for (r, p), v in pos_check.items() if r == role), reverse=True)[:4]
        print(f"downbeat check {role}: " + ", ".join(f"pos{p}={v / tot:.2f}" for v, p in top))

    # ── Sanity grids ─────────────────────────────────────────────────
    picks = []
    for want in ("rock", "funk", "jazz"):
        picks += [e for e in lib44 if e["style"] == want and e["kind"] == "beat"][:1]
    picks += [e for e in lib44 if e["kind"] == "fill"][:1]
    picks += lib_other[:1]
    for e in picks[: args.show + 2]:
        print("\n" + render_grid(e))


if __name__ == "__main__":
    main()
