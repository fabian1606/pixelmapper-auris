"""Arrangement: which layer plays in which bar.

Rules (all randomised inside the template):
  - Layer sets are drawn once per section kind (choruses share instruments),
    a repeated section may add one more layer (songs grow over time).
  - DJ-friendly intros add layers one phrase at a time in `LayerSpec.dj`
    order (kick + hats first); outros remove them in reverse order.
  - Entries / exits mostly sit on section or phrase boundaries; with a small
    probability a layer enters 1-4 bars late (mid-phrase) or leaves 1 bar
    early (e.g. the kick drops out a bar before a breakdown).
  - Live drum kits (GMD performances) switch as a whole: all drum layers
    follow the kick's decision, the groove decides which drums actually play.
  - Real forms (skeleton.py) flag instrumental sections "inst" (interludes,
    solos, instrumental verses / choruses): vocals rest there; a "solo"
    brings in a lead instrument of the roster when there is one.
"""

from __future__ import annotations

import numpy as np

from gen.compose.form import SectionPlan
from gen.compose.rand import chance, pick
from gen.compose.roster import LayerSpec
from gen.compose.stagger import buildup_bed, stagger


# Layers that can carry an instrumental solo, in order of preference.
LEAD_LAYERS = ("synth.lead", "guitar.riff", "synth.pluck", "synth.arp", "keys.piano")


def arrange(rng: np.random.Generator, sections: list[SectionPlan], roster: list[tuple[LayerSpec, str]],
            live_kit: bool, genre: str | None = None, fades: list | None = None) -> dict[str, np.ndarray]:
    """Per layer a bool array (n_bars) of arrangement activity. `fades` (optional list) receives
    the early entries of sustained layers as (layer, first bar, boundary bar), see stagger.py."""
    n_bars = sum(s.n_bars for s in sections)
    specs = [sp for sp, _ in roster if not sp.oneshot]
    on = {sp.id: np.zeros(n_bars, dtype=bool) for sp, _ in roster}
    kind_sets: dict[str, set[str]] = {}
    seen_kind: dict[str, int] = {}

    for si, sec in enumerate(sections):
        if sec.kind not in kind_sets:
            kind_sets[sec.kind] = {sp.id for sp in specs if chance(rng, sp.probs.get(sec.kind, 0.0))}
        cur = set(kind_sets[sec.kind])
        seen_kind[sec.kind] = seen_kind.get(sec.kind, 0) + 1
        if seen_kind[sec.kind] > 1 and chance(rng, 0.3):  # songs grow: one more layer
            extra = [sp.id for sp in specs if sp.id not in cur and sp.probs.get(sec.kind, 0) > 0.15]
            if extra:
                cur.add(pick(rng, extra))
        if "inst" in sec.flags:
            # Instrumental section: no vocals; a solo is carried by a lead instrument.
            cur = {lid for lid in cur if not lid.startswith("vocal.")}
            if "solo" in sec.flags:
                lead = [sp.id for sp in specs if sp.id in LEAD_LAYERS]
                if lead:
                    cur.add(min(lead, key=LEAD_LAYERS.index))
        # Something must play: fall back to the most likely layer of the kind.
        if not cur and specs:
            pool = [sp for sp in specs if not ("inst" in sec.flags and sp.id.startswith("vocal."))] or specs
            cur.add(max(pool, key=lambda sp: sp.probs.get(sec.kind, 0.0)).id)
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        for lid in cur:
            on[lid][a:b] = True

        # DJ staging (club intros / outros): layers enter / leave by phrase.
        if "dj" in sec.flags:
            staged = sorted([sp for sp in specs if sp.id in cur and sp.dj is not None], key=lambda sp: sp.dj)
            unit = sec.phrase_len if sec.n_bars // sec.phrase_len >= 2 else 4
            n_ph = max(1, sec.n_bars // unit)
            if staged and n_ph > 1:
                # Phrase index where each staged layer enters (intro) / leaves (outro).
                per = max(1, int(np.ceil(len(staged) / n_ph)))
                for k, sp in enumerate(staged):
                    ph = min(n_ph - 1, k // per + (1 if k >= 1 and chance(rng, 0.3) else 0))
                    if k < 1:
                        ph = 0
                    if sec.kind == "outro":
                        # Reverse: the first staged layer stays to the end.
                        stop = a + (n_ph - ph) * unit if k > 0 else b
                        on[sp.id][min(stop, b):b] = False
                    else:
                        on[sp.id][a:a + ph * unit] = False
        elif sec.kind == "intro" and sec.n_bars >= 8 and chance(rng, 0.35):
            # Song intro: drums / bass enter after the first phrase.
            for sp in specs:
                if sp.id.startswith(("drums.", "bass.")) and on[sp.id][a]:
                    on[sp.id][a:a + sec.phrase_len] = False

        # Mid-phrase entries and early exits.
        for sp in specs:
            arr = on[sp.id]
            if arr[a] and (a == 0 or not arr[a - 1]) and sec.n_bars >= 8 and chance(rng, 0.08):
                arr[a:a + pick(rng, [1, 2, 4], [0.3, 0.3, 0.4])] = False
            nxt = sections[si + 1] if si + 1 < len(sections) else None
            if nxt is not None and arr[b - 1] and sp.id.startswith(("drums.kick", "bass.")) \
                    and nxt.kind in ("break", "buildup") and chance(rng, 0.15):
                arr[b - 1] = False

    # Build-ups never run on a roll alone; single layers enter and leave around the boundaries.
    ids = [sp.id for sp in specs]
    moved = stagger(rng, sections, on, ids, genre or "")
    if fades is not None:
        fades.extend(moved)
    buildup_bed(sections, on, ids, {sp.id: sp.probs for sp in specs})

    if live_kit:  # all drum layers follow the kit decision of the kick
        kit = on.get("drums.kick")
        if kit is not None:
            for sp, _ in roster:
                if sp.id.startswith("drums.") and not sp.oneshot:
                    on[sp.id] = kit.copy()

    # No section may be silent: the late-entry rules and the live-kit rule above can switch off
    # everything a short section had. Then its most likely layer plays (no vocal in "inst"
    # sections; with a live kit a drum choice means the kick, which carries the whole kit).
    for sec in sections:
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        if not specs or any(on[sp.id][a:b].any() for sp in specs):
            continue
        cands = [sp for sp in specs if not ("inst" in sec.flags and sp.id.startswith("vocal."))] or specs
        if live_kit and "drums.kick" in on:
            cands = [sp for sp in cands if not sp.id.startswith("drums.") or sp.id == "drums.kick"]
        best = max(cands, key=lambda sp: sp.probs.get(sec.kind, 0.0))
        on[best.id][a:b] = True
        if live_kit and best.id == "drums.kick":
            for sp in specs:
                if sp.id.startswith("drums."):
                    on[sp.id][a:b] = True
    return on
