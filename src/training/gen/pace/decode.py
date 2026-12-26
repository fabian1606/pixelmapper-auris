"""From the network's curves to the pace, live (the app does the same: rs-engine/autopilot/src/pace_steps.rs).

The pace holds its level. It moves when the network reports a step, or when the level it hears stays elsewhere for a second.
"""

from __future__ import annotations

import numpy as np

from gen.pace.features import FPS

STEP_P = 0.8  # a step is reported from this probability on ...
STEP_FALL = 0.6  # ... again only after the curve fell to this share of its peak
FOLLOW_S = 0.6  # after a report the level follows what is heard for this long
AWAY = 0.5  # octaves: heard this far from the held level ...
AWAY_S = 0.9  # ... for this long moves it without a report
PULSE_ON, PULSE_OFF = 0.6, 0.35


def decode(p: np.ndarray, step_p: float = STEP_P) -> dict[str, np.ndarray]:
    """p (5, T) with probabilities and the level in octaves -> held level (NaN = no pulse), frames of the steps up / down."""
    _, pulse, level, up, down = p
    n = len(level)
    held, on, h = np.full(n, np.nan), False, 0.0
    follow, away, ups, downs = 0, 0, [], []
    armed = {0: True, 1: True}
    top = [0.0, 0.0]
    for i in range(n):
        if not on and pulse[i] > PULSE_ON:
            on, h, follow = True, level[i], int(FOLLOW_S * FPS)
        elif on and pulse[i] < PULSE_OFF:
            on = False
        for k, (c, out) in enumerate(((up, ups), (down, downs))):
            if armed[k] and c[i] >= step_p:
                armed[k], top[k], follow = False, c[i], int(FOLLOW_S * FPS)
                out.append(i)
            elif not armed[k]:
                top[k] = max(top[k], c[i])
                armed[k] = c[i] < STEP_FALL * min(top[k], step_p / STEP_FALL)
        if not on:
            continue
        away = away + 1 if abs(level[i] - h) > AWAY else 0
        if away > AWAY_S * FPS:
            follow, away = int(0.2 * FPS), 0
        if follow > 0:
            follow -= 1
            h += (level[i] - h) * 0.12
        else:
            h += (level[i] - h) * 0.004
        held[i] = h
    return {"level": held, "faster": np.array(ups, int), "slower": np.array(downs, int)}
