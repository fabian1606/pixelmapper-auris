"""
Bar positions of a beat sequence: a small Viterbi HMM over (meter, position).

Input: one downbeat probability per beat (from beat_this' downbeat logits).
Output: the position of every beat inside its bar (0 = downbeat) and the
meter (beats per bar) of the bar it belongs to.

Why not just take beat_this' downbeat peaks: they are sometimes missing (a
break without drums), doubled (a strong snare on beat 3) or off by a beat.
The HMM keeps counting through such stretches, allows 3/4 and other meters,
a rare meter switch at a bar line and a rare truncated bar (a "skipped" beat
in edits / live sets), and otherwise follows the activations.
"""
import numpy as np

# ── Model constants ──────────────────────────────────────────────────────────

#: Candidate meters (beats per bar) and their prior weights (4/4 dominates pop / EDM).
#: 2 is deliberately absent: beat_this often fires its downbeat head on beat 3 as
#: well, and a 2-beat "bar" is then preferred although annotators write 4/4.
METER_PRIOR = {3: 0.18, 4: 0.7, 5: 0.03, 6: 0.06, 7: 0.03}
#: Probability that a bar ends early (truncated bar, e.g. a missing beat in a live edit).
P_RESET = 0.004
#: Probability that the meter changes at a bar line.
P_SWITCH = 0.003
#: Clip range of the downbeat probabilities (so one confident frame never forbids a path).
P_CLIP = (0.02, 0.98)


def _states(meters: list[int]) -> list[tuple[int, int]]:
    """All (meter, position) states."""
    return [(m, k) for m in meters for k in range(m)]


def bar_positions(down_prob: np.ndarray, meter_prior: dict[int, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Viterbi decoding of the bar position of each beat.

    Args:
        down_prob: P(beat i is a downbeat), shape (n_beats,).
        meter_prior: optional override of METER_PRIOR (e.g. {4: 1.0} to force 4/4).
    Returns:
        (position per beat, meter per beat) as int arrays.
    """
    prior = meter_prior or METER_PRIOR
    meters = sorted(prior)
    states = _states(meters)
    n_states = len(states)
    n = len(down_prob)
    if n == 0:
        return np.zeros(0, int), np.zeros(0, int)
    p = np.clip(np.asarray(down_prob, float), *P_CLIP)
    is_down = np.array([k == 0 for _, k in states])
    # Emission log-likelihoods per beat and state.
    emit = np.where(is_down[None, :], np.log(p)[:, None], np.log(1 - p)[:, None])

    # Transition matrix (from, to) in log space.
    trans = np.full((n_states, n_states), -np.inf)
    index = {s: i for i, s in enumerate(states)}
    for (m, k), i in index.items():
        if k < m - 1:
            trans[i, index[(m, k + 1)]] = np.log(1 - P_RESET)
            # Truncated bar: jump to a new bar of any meter.
            for m2 in meters:
                trans[i, index[(m2, 0)]] = np.logaddexp(trans[i, index[(m2, 0)]], np.log(P_RESET * prior[m2]))
        else:
            for m2 in meters:
                stay = 1 - P_SWITCH if m2 == m else P_SWITCH * prior[m2] / (1 - prior[m])
                trans[i, index[(m2, 0)]] = np.log(stay)

    # Initial: any meter (by prior), any position (pickup beats before the first downbeat).
    init = np.array([np.log(prior[m] / m) for m, _ in states])
    score = init + emit[0]
    back = np.zeros((n, n_states), dtype=np.int32)
    for i in range(1, n):
        cand = score[:, None] + trans
        back[i] = cand.argmax(axis=0)
        score = cand.max(axis=0) + emit[i]
    path = np.empty(n, dtype=np.int32)
    path[-1] = int(score.argmax())
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    pos = np.array([states[s][1] for s in path])
    met = np.array([states[s][0] for s in path])
    return pos, met
