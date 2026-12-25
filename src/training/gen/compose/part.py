"""Part = one layer under construction plus its label bookkeeping.

Generators write *planned* events per bar (`Ev`: position in counted beats,
length, pitch, accent class) together with the **base pattern keys** in force
for that bar. Micro-timing and velocities are added later by `humanize.py`,
so the grid content of a bar is a pure function of (base keys, deviation):

    same rhythm base key and no rhythm deviation  ->  same onset grid
    same pitch base key and no pitch deviation    ->  same notes

That discipline is what makes the facet labels exact (tests check it).

Base keys are strings `"<pattern name>@<phase>"`; the name before `@` is the
pattern in force (a change of name = a *switch*), the phase is the bar index
inside the pattern's period. Deviations are one-off changes in a bar after
which the base pattern continues ("fill", "extra", "omit", "roll",
"pickup", "ending", "variation").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from gen.score import ROLE_GROUP

def sub_scale(ts: tuple[int, int]) -> float:
    """Factor turning simple-meter subdivisions (0.5 = 8th, 0.25 = 16th of a counted beat)
    into the meter's own: in 6/8 the counted beat is a dotted quarter, so an 8th is 1/3 beat."""
    return 2.0 / 3.0 if tuple(ts) == (6, 8) else 1.0


# Accent classes.
GHOST, NORMAL, ACCENT = 0, 1, 2


@dataclass
class Ev:
    """One planned note relative to its bar."""

    pos: float  # counted beats from the bar line (grid position)
    dur: float  # length in counted beats
    pitch: int
    acc: int = NORMAL  # GHOST / NORMAL / ACCENT
    tags: tuple[str, ...] = ()
    off: float | None = None  # explicit micro-timing in counted beats (GMD); None -> humaniser
    vel: float | None = None  # explicit base velocity 0..1 (GMD); None -> accent class
    strum: float = 0.0  # extra fixed offset (s) for strummed strings (part of micro-timing)


@dataclass
class Part:
    """A layer being composed."""

    id: str
    role: str
    n_bars: int
    oneshot: bool = False  # sparse hit layers (crash, impacts, risers): no enter/leave events
    swing: float = 0.5  # swing ratio applied to this part's 16th (or 8th) off-beats
    swing_unit: float = 0.25  # beats of the swung subdivision
    gain_db: float = 0.0
    pan: float = 0.0
    sidechain: dict[str, Any] | None = None
    bars: dict[int, list[Ev]] = field(default_factory=dict)
    on: list[bool] = field(default_factory=list)
    rhythm: list[str | None] = field(default_factory=list)
    pitch: list[str | None] = field(default_factory=list)
    period: list[int] = field(default_factory=list)
    dev: list[list[str]] = field(default_factory=list)
    automation: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)  # generator style etc. (copied to meta)

    def __post_init__(self):
        n = self.n_bars
        self.on = [False] * n
        self.rhythm = [None] * n
        self.pitch = [None] * n
        self.period = [0] * n
        self.dev = [[] for _ in range(n)]

    @property
    def group(self) -> str:
        """Label group (part before the dot)."""
        return self.id.split(".", 1)[0]

    @property
    def pitched(self) -> bool:
        """True for layers whose pitch carries musical content."""
        return ROLE_GROUP.get(self.role) not in ("drums", "fx")

    # ── Writing ──
    def put(self, bar: int, evs: list[Ev], rkey: str, pkey: str | None = None, period: int = 1) -> None:
        """Set the planned content of a bar with its base keys."""
        if not (0 <= bar < self.n_bars):
            return
        self.bars[bar] = list(evs)
        self.on[bar] = True
        self.rhythm[bar] = rkey
        self.pitch[bar] = pkey if self.pitched else None
        self.period[bar] = period

    def deviate(self, bar: int, kind: str, keep: Callable[[Ev], bool] | None = None,
                add: list[Ev] | None = None) -> None:
        """One-off change of a bar: drop events failing `keep`, add `add`.

        The base keys stay (the pattern continues afterwards). Added events
        get the deviation kind as a tag so every deviating note is visible.
        """
        if bar not in self.bars:
            return
        evs = self.bars[bar]
        if keep is not None:
            evs = [e for e in evs if keep(e)]
        for e in add or []:
            e.tags = tuple(dict.fromkeys(e.tags + (kind,)))
            evs.append(e)
        evs.sort(key=lambda e: (e.pos, e.pitch))
        self.bars[bar] = evs
        if kind not in self.dev[bar]:
            self.dev[bar].append(kind)

    def clear(self, bar: int) -> None:
        """Remove a bar's content (layer off in this bar)."""
        self.bars.pop(bar, None)
        self.on[bar] = False
        self.rhythm[bar] = None
        self.pitch[bar] = None
        self.period[bar] = 0
        self.dev[bar] = []

    def automate(self, param: str, points: list[tuple[float, float]]) -> None:
        """Append automation breakpoints (seconds, value), kept sorted."""
        pts = self.automation.setdefault(param, [])
        pts.extend((float(t), float(v)) for t, v in points)
        pts.sort(key=lambda p: p[0])

    def bookkeeping(self) -> dict[str, Any]:
        """Per-bar base keys etc. for Score.meta["facets"]."""
        return {"role": self.role, "oneshot": self.oneshot, "on": [int(x) for x in self.on],
                "rhythm": self.rhythm, "pitch": self.pitch, "period": self.period, "dev": self.dev,
                "info": self.info}
