"""
Build-up → drop detection on bar-level curves (offline, may look ahead).

A **drop** is a bar where the groove comes back at full level after at least
`MIN_LOW_BARS` bars clearly below it, and stays up for the following bars.
Two curves are watched (E2, 2026-12-19):

* the **low end** of the mix (sub band < 90 Hz: kick + bass fundamentals) —
  the defining event of a drop;
* the **rhythm section** level (drums + bass stems; the first version's only
  criterion), which also catches a band coming in where the sub band is weak.

The rhythm level alone fails on the usual build-up: the drums are already
back during it (snare roll, risers), so "drums + bass return" fires at the
*build-up start* and the drop itself shows no jump (measured: 0 of 13 true
drops within ±1 bar on the stand-in + generator smoke set). Hence: a rhythm
return while the low end is still out, followed within `MAX_BUILD_BARS` by a
low-end return, is that drop's build-up start and not a drop of its own.

A **build-up** is otherwise the stretch before a drop over which a rise score
(loudness + brightness + onset density, z-scored over the track) climbs; its
start is where the last rising stretch before the drop begins (at most
`MAX_BUILD_BARS` back).

A return without any build-up and without the low end having been there
before is the groove's *first entry* (intro → verse), not a drop: it is left
to the section and layer_enter events (`need_context`).
"""
import numpy as np

#: Jump of the rhythm level (dB) from the bars before to the bars after a drop.
MIN_JUMP_DB = 6.0
#: The rhythm level after the drop must reach this close (dB) to its loud level (80th percentile).
NEAR_LOUD_DB = 4.0
#: Bars before the drop that must be low (≥ MIN_JUMP_DB under the bars after).
MIN_LOW_BARS = 2
#: Bars after the drop that must stay high.
HOLD_BARS = 3
#: Longest build-up looked for (bars).
MAX_BUILD_BARS = 16
#: Minimum rise of the score (z units) and minimum length (bars) of a build-up.
MIN_RISE = 1.0
MIN_BUILD_BARS = 2
#: A step back that is up to this much (z units) higher still counts as part of the rise (noise).
DIP_TOL = 0.25


def _smooth(x: np.ndarray, width: int = 2) -> np.ndarray:
    """Moving average over `width` bars (same length)."""
    if width <= 1 or len(x) < width:
        return x
    return np.convolve(np.pad(x, (width - 1, 0), mode="edge"), np.ones(width) / width, mode="valid")


def find_drops(level_db: np.ndarray, relaxed: bool = False) -> list[tuple[int, float]]:
    """
    Bars where a level curve comes back (bar index, jump in dB): every one of
    the `HOLD_BARS` bars after is ≥ `MIN_JUMP_DB` above the `MIN_LOW_BARS` bars
    before, and the bars after are near the curve's loud level (their minimum;
    with `relaxed` their mean — the sub band of a real mix varies more from
    bar to bar than a stem level).
    """
    n = len(level_db)
    loud = np.percentile(level_db, 80) if n else 0
    out = []
    for d in range(MIN_LOW_BARS, n - HOLD_BARS + 1):
        before = level_db[d - MIN_LOW_BARS:d].max()
        after = level_db[d:d + HOLD_BARS]
        jump = after.min() - before
        near = (after.mean() if relaxed else after.min()) >= loud - NEAR_LOUD_DB
        if jump >= MIN_JUMP_DB and near:
            out.append((d, float(jump)))
    # Non-maximum suppression within 4 bars (keep the larger jump).
    kept: list[tuple[int, float]] = []
    for d, j in sorted(out, key=lambda e: -e[1]):
        if all(abs(d - k) >= 4 for k, _ in kept):
            kept.append((d, j))
    return sorted(kept)


def rise_score(energy: np.ndarray) -> np.ndarray:
    """Sum of z-scored loudness, brightness and onset density per bar (energy: n_bars × 3)."""
    z = (energy - energy.mean(axis=0)) / (energy.std(axis=0) + 1e-8)
    return _smooth(z.sum(axis=1), 2)


def find_buildup(score: np.ndarray, drop: int, earliest: int) -> tuple[int | None, float]:
    """Start bar of the build-up before `drop` (None when there is no rising stretch) and its rise.

    Walks back from the bar before the drop while the score keeps falling (going
    backwards) within a tolerance of `DIP_TOL`, so the build-up is the *last*
    rising stretch, not an earlier minimum (e.g. a quiet intro long before).
    """
    lo = max(earliest, drop - MAX_BUILD_BARS)
    if drop - lo < 3:
        return None, 0.0
    start = drop - 1
    while start - 1 >= lo and score[start - 1] <= score[start] + DIP_TOL:
        start -= 1
    # Skip a flat head: begin where the rise actually starts.
    while start < drop - 1 and score[start + 1] <= score[start]:
        start += 1
    rise = float(score[drop - 1] - score[start])
    if drop - start < MIN_BUILD_BARS or rise < MIN_RISE:
        return None, rise
    return start, rise


def merge_returns(rhythm_db: np.ndarray, low_db: np.ndarray) -> tuple[dict[int, float], dict[int, int]]:
    """
    Drops from both curves: ({drop bar: jump dB}, {drop bar: build-up start bar}).

    Every low-end return is a drop. A rhythm return is a drop too, unless the
    low end is still out there and returns within `MAX_BUILD_BARS` — then it
    starts that drop's build-up — or a low-end drop lies within 4 bars (same event).
    """
    drops = dict(find_drops(low_db, relaxed=True))
    build_of: dict[int, int] = {}
    for r, jump in find_drops(rhythm_db):
        later = [d for d in drops if r + 1 < d <= r + MAX_BUILD_BARS
                 and low_db[r:d].max() <= low_db[d:d + HOLD_BARS].min() - MIN_JUMP_DB]
        if later:
            build_of.setdefault(min(later), r)
        elif not any(abs(r - d) < 4 for d in drops):
            drops[r] = jump
    return drops, build_of


def detect(rhythm_db: np.ndarray, energy: np.ndarray, low_db: np.ndarray | None = None,
           need_context: bool = True) -> list[dict]:
    """
    Drops (+ their build-ups) as dicts with bar indices and a confidence.

    `low_db`: per-bar level of the mix's sub band; None = rhythm level only
    (the first version's behaviour). `need_context`: drop returns that have
    neither a build-up nor an earlier loud low end (first entries).
    """
    score = rise_score(energy) if len(energy) else np.zeros(len(rhythm_db))
    if low_db is None:
        drops, build_of, ref = dict(find_drops(rhythm_db)), {}, rhythm_db
    else:
        drops, build_of = merge_returns(rhythm_db, low_db)
        ref = low_db
    loud = np.percentile(ref, 80) if len(ref) else 0.0
    out, prev = [], 0
    for d in sorted(drops):
        jump = drops[d]
        start, rise = find_buildup(score, d, prev)
        if d in build_of:
            start = build_of[d]
        was_loud = bool((ref[:max(0, d - MIN_LOW_BARS)] >= loud - NEAR_LOUD_DB).any())
        if low_db is not None and need_context and start is None and not was_loud:
            continue
        # Confidence: jump size saturating at 18 dB, raised when a build-up precedes it.
        conf = float(np.clip((jump - MIN_JUMP_DB) / 12 + 0.4, 0, 1))
        if start is not None:
            conf = min(1.0, conf + 0.2 * (1.0 if d in build_of else min(rise / 3, 1)))
        out.append({"drop_bar": d, "buildup_bar": start, "jump_db": round(jump, 2), "rise": round(rise, 2),
                    "conf": round(conf, 3)})
        prev = d + 1
    return out
