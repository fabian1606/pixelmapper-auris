"""Review mode: the question types and what a model version "answers" at a spot.

One place for the rules, used by the candidate builder (which spots are worth
asking), the answer store (what every version said when the user answered),
the scoring of later versions against his answers, and the weak-label
fine-tuning. A model's answer at a spot is computed from its stored per-frame
probabilities, so any future version can be scored on old answers.

Question types (key -> text, clip lengths in seconds around the mark):
    tension    "Is tension building here?"                 span of 6 s
    release    "Does the tension release here?"            moment
    switch     "Does the pattern change here?"             moment
    deviation  "Is this bar a fill or a one-off change?"   span of one bar
    enter      "Does something new join here?"             moment
    leave      "Does something drop out here?"             moment
    salience   "Which is the bigger change, A or B?"       two moments of the same event type
    light      "Would you change the light here?"          moment — the end use; answers yes (small) /
               yes_big / no / unsure. The model has no light output: its "answer" is whether ANY
               behaviour change (switch, enter, leave, release, section change) is detected there.
"bad" is always a possible answer (the excerpt is cut wrongly / the question makes no sense here).
"""

from __future__ import annotations

import numpy as np

from gen.pattern.common import CHANNELS, FPS
from gen.pattern.feedback import EVENT_TOL_S, TENSION_MARGIN

EVENT_QUESTIONS = ("release", "switch", "deviation", "enter", "leave")
# text, lead-in before the mark, tail after it (seconds). Tension needs a long lead-in (what was it
# like before?), a pattern change needs a few bars on both sides to hear the old and the new loop.
QUESTIONS = {
    "tension": {"text": "Is tension building here?", "lead": 10.0, "tail": 1.0, "span": 6.0},
    "release": {"text": "Does the tension release here?", "lead": 10.0, "tail": 3.0},
    "switch": {"text": "Does the pattern change here?", "lead": 8.0, "tail": 6.0},
    "deviation": {"text": "Is this bar a fill or a one-off change of the pattern?", "lead": 6.0, "tail": 1.5},
    "enter": {"text": "Does something new join here?", "lead": 6.0, "tail": 5.0},
    "leave": {"text": "Does something drop out here?", "lead": 6.0, "tail": 5.0},
    "salience": {"text": "Which is the bigger change, A or B?", "lead": 5.0, "tail": 4.0},
    "light": {"text": "Would you change the light here?", "lead": 8.0, "tail": 4.0},
}
ANSWERS = {"yes", "yes_big", "no", "unsure", "a", "b", "bad"}
LIGHT_TYPES = ("switch", "enter", "leave", "release", "boundary")  # outputs that may call for a light change


def ch(name: str) -> int:
    """Channel index."""
    return CHANNELS.index(name)


def _window(row: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Frames of a row between two times (at least one frame)."""
    a = int(max(0, round(t0 * FPS)))
    return row[a : max(a + 1, int(round(t1 * FPS)) + 1)]


def vote(question: str, prob: np.ndarray, thr: dict, mark: dict) -> dict:
    """What a model says at a spot: {"answer": "yes" | "no" | "a" | "b", "score": float, "margin": float}.
    prob: (C, T) probabilities 0..1; mark: {"t"} (moment), {"t0", "t1"} (span) or {"a": t, "b": t, "type"} (pair).
    score = the quantity compared with the threshold; margin = distance from the decision (small = unsure)."""
    if question == "tension":
        ten = prob[ch("tension")]
        level = float(_window(ten, mark["t0"], mark["t1"]).mean() - np.median(ten))
        return {"answer": "yes" if level > TENSION_MARGIN else "no", "score": level, "margin": abs(level - TENSION_MARGIN)}
    if question == "salience":
        typ = mark["type"]
        sal = []
        for t in (mark["a"], mark["b"]):
            p = _window(prob[ch(typ)], t - EVENT_TOL_S, t + EVENT_TOL_S)
            f = int(max(0, round((t - EVENT_TOL_S) * FPS))) + int(p.argmax())
            sal.append(float(prob[ch(f"sal.{typ}")][min(f, prob.shape[1] - 1)]))
        return {"answer": "a" if sal[0] > sal[1] else "b", "score": sal[0] - sal[1], "margin": abs(sal[0] - sal[1])}
    if question == "light":
        # Any detected behaviour change within the tolerance; score = the largest margin over its threshold.
        over = [float(_window(prob[ch(e)], mark["t"] - EVENT_TOL_S, mark["t"] + EVENT_TOL_S).max()) - float(thr.get(e, 0.5)) for e in LIGHT_TYPES]
        return {"answer": "yes" if max(over) >= 0 else "no", "score": max(over), "margin": abs(max(over))}
    t0, t1 = (mark["t0"] - 0.3, mark["t1"]) if "t0" in mark else (mark["t"] - EVENT_TOL_S, mark["t"] + EVENT_TOL_S)
    score = float(_window(prob[ch(question)], t0, t1).max())
    limit = float(thr.get(question, 0.5))
    return {"answer": "yes" if score >= limit else "no", "score": score, "margin": abs(score - limit)}


def agrees(question: str, answer: str, model_answer: str) -> bool | None:
    """Does a model's answer match the user's? None when the user was unsure or flagged the question (not scored)."""
    if answer in ("unsure", "bad"):
        return None
    return ("yes" if answer == "yes_big" else answer) == model_answer


def mark_time(mark: dict) -> float:
    """One time that stands for the mark (for de-duplication and sorting)."""
    return float(mark.get("t", mark.get("t0", mark.get("a", 0.0))))
