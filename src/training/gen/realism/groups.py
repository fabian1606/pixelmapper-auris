"""Feature groups, so a discriminator accuracy can be attributed:

  grid        statistics of the beat grid itself (m.tempo.jitter, m.tempo.drift).
              They depend on WHO made the grid (beat_this vs human annotation vs
              generator ground truth); measured on the FMA-vs-Harmonix gap they are
              the strongest source signature (single-feature AUC 0.93-0.98), so
              they are excluded whenever the two sides use different grid sources.
  production  level / mix dependent statistics (loudness contour, active layers
              from band levels, accent spread of onset strengths): they mix
              arrangement with mixing / mastering.
  pattern     everything else: onset positions, syncopation, bar variation,
              self-similarity, repetition, novelty / sections, tempo, onset
              density, micro-timing, chord changes.
"""

from __future__ import annotations

GROUPS = ("pattern", "production", "grid")

_GRID = ("m.tempo.jitter", "m.tempo.drift")
_PRODUCTION = ("m.loud.", "m.layers.", "a.accent.")


def feature_group(key: str) -> str:
    """Group of a feature key."""
    if key in _GRID:
        return "grid"
    if key.startswith(_PRODUCTION):
        return "production"
    return "pattern"


def restrict(space: dict, include: tuple[str, ...] = GROUPS) -> dict:
    """Feature space limited to the given groups."""
    return {k: v for k, v in space.items() if feature_group(k) in include}
