"""Arrangement inside and around sections: staggered entries and exits, line-up changes.

`arrange.py` / `band.arrange_band` decide which layers a section has. Real arrangements do not
switch all of them on the section's first downbeat and keep them to its last bar:

  stagger         (club, pop, hip-hop) around a boundary a layer may come in a few bars early
                  (pads and other sustained layers fade in), come in a phrase late, leave a few
                  bars early or ring on into the next section. A drop keeps its impact: its core
                  (kick, bass, snare / clap) enters on the 1, only the extras may come later.
  build-up bed    a build-up always has something sustained under the roll (pad, chords, arp,
                  bass or lead); a snare roll alone is not a build.
  band_dynamics   (band) instruments drop out and come in inside sections: the second guitar or
                  the keys enter on the repeat of a verse, the rhythm guitar rests for half a
                  verse, the bass enters late in the first verse, lead guitar and vocal double
                  enter on the repeat of a chorus, a bridge starts without drums, keys or the
                  second guitar only answer in the second half of each phrase, the guitars rest
                  for a bar at a phrase end, the last chorus starts stripped (no drums and bass
                  for a few bars), and the band stops for the bar before a chorus (drum fill and
                  voice alone, or a full stop).

All probabilities are estimates from arrangement practice (no annotated corpus of layer entries on
this machine); they are chosen so that most boundaries keep some layers aligned and move others.
"""

from __future__ import annotations

import numpy as np

from gen.compose.form import SectionPlan
from gen.compose.rand import chance, pick

# Layers that carry a drop / chorus entry and must not be moved off its first downbeat.
CORE = ("drums.kick", "drums.snare", "drums.clap", "bass.main", "bass.sub", "vocal.lead")
# Sustained layers: they can fade in early and ring on after their section.
SUSTAINED = ("keys.pad", "keys.chords", "keys.piano", "keys.organ", "synth.arp", "synth.pluck")
BED = ("keys.pad", "keys.chords", "synth.arp", "keys.piano", "bass.main", "synth.lead", "bass.sub")
# (early entry, late entry, early exit, ring on) probabilities per layer and boundary.
STAGGER_P = {"house": (0.3, 0.25, 0.35, 0.2), "techno": (0.3, 0.25, 0.35, 0.2), "dnb": (0.25, 0.25, 0.3, 0.2),
             "pop": (0.12, 0.15, 0.12, 0.1), "hiphop": (0.1, 0.15, 0.15, 0.1)}


def stagger(rng: np.random.Generator, sections: list[SectionPlan], on: dict[str, np.ndarray], ids: list[str],
            genre: str) -> list[tuple[str, int, int]]:
    """Move entries and exits of single layers off the section boundaries (in place).

    Returns the fade-ins [(layer, first bar, boundary bar)] of sustained layers that enter early
    (the composer turns them into level ramps)."""
    fades: list[tuple[str, int, int]] = []
    if genre not in STAGGER_P:
        return fades
    p_early, p_late, p_out, p_ring = STAGGER_P[genre]
    for i in range(1, len(sections)):
        prev, nxt = sections[i - 1], sections[i]
        b = nxt.start_bar
        drop = nxt.drop or nxt.kind == "drop"
        for lid in ids:
            arr = on[lid]
            enters, leaves = bool(arr[b] and not arr[b - 1]), bool(arr[b - 1] and not arr[b])
            core = lid in CORE
            if enters and "dj" not in nxt.flags:
                r = rng.random()
                if r < p_early and not drop and not core and prev.n_bars >= 8 and prev.state != "buildup":
                    k = int(pick(rng, [1, 2, 4], [0.2, 0.4, 0.4]))
                    arr[b - k:b] = True
                    if lid in SUSTAINED and k >= 2:
                        fades.append((lid, b - k, b))
                elif r < p_early + p_late and not core and nxt.n_bars >= 16 and nxt.state != "buildup":
                    # Second phrase of the section (or a few bars in): layers are added one by one.
                    k = int(pick(rng, [2, 4, 8], [0.2, 0.45, 0.35]))
                    arr[b:b + min(k, nxt.n_bars // 2)] = False
            elif leaves and "dj" not in prev.flags:
                r = rng.random()
                if r < p_out and prev.n_bars >= 8 and not (core and drop):
                    k = int(pick(rng, [1, 2, 4], [0.35, 0.4, 0.25]))
                    if arr[b - prev.n_bars:b - k].any():  # never remove the layer from the whole section
                        arr[b - k:b] = False
                elif r < p_out + p_ring and lid in SUSTAINED and nxt.n_bars >= 8 and not drop:
                    arr[b:b + int(pick(rng, [1, 2]))] = True
    return fades


def buildup_bed(sections: list[SectionPlan], on: dict[str, np.ndarray], ids: list[str], probs: dict[str, dict]) -> None:
    """Every build-up gets a sustained layer when it has none (in place)."""
    beds = [lid for lid in BED if lid in ids]
    for sec in sections:
        if sec.state != "buildup" or not beds:
            continue
        a, b = sec.start_bar, sec.start_bar + sec.n_bars
        if any(on[lid][a:b].all() for lid in beds):
            continue
        best = max(beds, key=lambda lid: probs.get(lid, {}).get(sec.kind, 0.0))
        on[best][a:b] = True


# ── Band ─────────────────────────────────────────────────────────────────────


def band_dynamics(rng: np.random.Generator, sections: list[SectionPlan], on: dict[str, np.ndarray]) -> list[dict]:
    """Line-up changes inside the sections of a band track (in place; rules in the module docstring).

    Works on the kick row for the whole kit (the kit switches as one, see `arrange_band`).
    Returns a record of what was done (`Score.meta["band_dynamics"]`)."""
    log: list[dict] = []
    seen: dict[str, int] = {}
    keys = [lid for lid in on if lid.startswith("keys.")]

    def is_on(lid: str, bar: int) -> bool:
        return lid in on and bool(on[lid][bar])

    def off(lid: str, a: int, b: int, what: str) -> bool:
        if lid not in on or b <= a or not on[lid][a:b].any():
            return False
        on[lid][a:b] = False
        log.append({"layer": lid, "bars": [int(a), int(b)], "what": what})
        return True

    for i, sec in enumerate(sections):
        a, n = sec.start_bar, sec.n_bars
        b = a + n
        k = sec.kind
        seen[k] = seen.get(k, 0) + 1
        half = a + (n // 2 if n < 8 else (n // 2) // 4 * 4 or n // 2)  # phrase-aligned middle
        if n >= 4 and k in ("verse", "groove") and "inst" not in sec.flags:
            thick = False
            if chance(rng, 0.5):
                thick |= off("guitar.power", a, half, "second guitar enters on the repeat")
            if chance(rng, 0.4):
                for lid in keys:
                    thick |= off(lid, a, half, "keys enter on the repeat")
            if not thick and (is_on("guitar.power", a) or any(is_on(lid, a) for lid in keys)) and chance(rng, 0.3):
                off("guitar.rhythm", a, half, "rhythm guitar rests for half a verse")
            if seen[k] == 1 and n >= 8:
                if chance(rng, 0.3):
                    off("bass.main", a, a + int(pick(rng, [2, 4])), "bass enters late")
                elif chance(rng, 0.25) and is_on("guitar.rhythm", a):
                    off("drums.kick", a, half, "drums enter in the middle of the first verse")
        elif n >= 8 and k in ("chorus", "drop"):
            last_chorus = not any(s.kind in ("chorus", "drop") for s in sections[i + 1:])
            if last_chorus and seen[k] > 1 and chance(rng, 0.25):
                # Stripped start of the last chorus: voice and guitar alone, the band comes back in.
                for lid in ("drums.kick", "bass.main", "guitar.power"):
                    off(lid, a, a + min(4, n // 2), "last chorus starts stripped")
            if chance(rng, 0.45):
                off("guitar.lead", a, half, "lead guitar enters on the repeat")
            if chance(rng, 0.4):
                off("vocal.double", a, half, "vocal double enters on the repeat")
        elif n >= 8 and k == "bridge" and "solo" not in sec.flags:
            if chance(rng, 0.35):
                off("drums.kick", a, half, "bridge starts without drums")
            elif chance(rng, 0.3):
                off("bass.main", a, half, "bridge starts without bass")
        elif n >= 8 and k in ("prechorus", "buildup") and chance(rng, 0.25):
            off("guitar.power", a, half, "second guitar enters in the middle of the pre-chorus")
        # Phrase-level ins and outs: an overdub that only answers in the second half of every phrase
        # (keys or second guitar between the vocal lines), and a bar of rest for the guitars at the
        # end of a phrase inside the section.
        if n >= 8 and k in ("verse", "groove", "prechorus", "chorus", "bridge") and "solo" not in sec.flags:
            L = max(4, sec.phrase_len)
            for lid in ("guitar.power", *keys):
                if is_on(lid, b - 1) and chance(rng, 0.22 if k != "chorus" else 0.1):
                    for ph in range(a, b, L):
                        if on[lid][ph:min(b, ph + L)].all():
                            off(lid, ph, min(b, ph + L // 2), "answers in the second half of each phrase")
            for ph in range(a + L - 1, b - 1, L):
                if chance(rng, 0.12):
                    for lid in ("guitar.rhythm", "guitar.power"):
                        off(lid, ph, ph + 1, "guitars rest for a bar at the phrase end")
        # The stop before a chorus: guitars, bass and keys rest for the last bar (the drum fill and the
        # voice lead in), sometimes the drums stop too.
        nxt = sections[i + 1] if i + 1 < len(sections) else None
        if nxt is not None and nxt.kind == "chorus" and k in ("verse", "prechorus", "bridge", "groove") and n >= 4:
            r = rng.random()
            if r < 0.3:
                for lid in ("guitar.rhythm", "guitar.power", "guitar.lead", "bass.main", *keys):
                    off(lid, b - 1, b, "stop before the chorus")
                if r < 0.08 and "vocal.lead" in on and on["vocal.lead"][b - 1]:
                    off("drums.kick", b - 1, b, "full stop before the chorus")
    return log
