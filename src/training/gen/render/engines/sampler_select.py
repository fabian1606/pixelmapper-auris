"""Deterministic sample selection for the sampler engine (drum mode).

Kit choice ("one kit per track"): every kit of the preferred library styles
that has the role gets a key `u ** (1 / w)` (weighted rendezvous hashing) with
`u = crc32(score_seed:kit_id)` mapped to (0, 1) and `w` = style weight
(STYLE_WEIGHTS by preference order) times COMPLETE_KIT_BONUS for kits that
hold kick + snare + closed hat. The layer uses the kit with the largest key.
`u` only depends on the track and the kit, so all drum layers of one track
share a kit whenever that kit has their roles, independent of the layer RNG,
while different tracks spread over all kits of the preferred styles (not
only over the handful of kits of the first style). When no preferred style
has the role, any style is used as the last resort (a real sample of the
"wrong" style still beats a synthesised drum). Without kits (or `use_kit`
False) the `pick` float selects one sample from all role samples of the
first preferred style that has any.

Pool: the anchor sample plus its most similar same-kit siblings (centroid,
duration, distance < MAX_RR_DIST) up to `pool` items, used as round robins
(the engine adds tiny synthetic pitch/level variants when the pool has only
one sample). When the anchor has a velocity
layer, the pool instead holds the role samples with a velocity layer whose
centroid is within a factor 2 of the anchor's, grouped by layer.
"""

from __future__ import annotations

import math
import zlib

# Max timbre distance (see `_dist`) of a round-robin sibling to the anchor
# (~ centroid within 20 %, duration within ~50 %).
MAX_RR_DIST = 0.3

# Kit weights by position in the preset's style preference list.
STYLE_WEIGHTS = (1.0, 0.5, 0.3, 0.2)
# Weight factor of kits that hold kick + snare + closed hat (consistent sets).
COMPLETE_KIT_BONUS = 2.0
_CORE_ROLES = ("kick", "snare", "hat_closed")


def _kit_u(score_seed: int, kit_id: str) -> float:
    """Uniform (0, 1) hash of (track, kit)."""
    return (zlib.crc32(f"{score_seed & 0xFFFFFFFF}:{kit_id}".encode()) + 0.5) / 2 ** 32


def _best_kit(lib, role: str, styles: list, full: bool, score_seed: int):
    """(key, kit id, role sample infos) of the best-ranked kit, or None."""
    best = None
    for pos, st in enumerate(styles):
        w = STYLE_WEIGHTS[min(pos, len(STYLE_WEIGHTS) - 1)]
        for kit, roles in lib.kits(st).items():
            ids = roles.get(role)
            if not ids:
                continue
            infos = [lib.info(i) for i in ids]
            if full:
                infos = [i for i in infos if _fullband(i)]
            if not infos:
                continue
            wk = w * (COMPLETE_KIT_BONUS if all(roles.get(r) for r in _CORE_ROLES) else 1.0)
            key = _kit_u(score_seed, kit) ** (1.0 / wk)
            if best is None or (key, kit) > (best[0], best[1]):
                best = (key, kit, infos)
    return best


def candidates(lib, role: str, styles: list[str], any_style: bool, use_kit: bool, score_seed: int,
               pick: float) -> tuple[list, str | None]:
    """(role samples to choose from, kit id or None).

    `any_style` is kept for preset compatibility and ignored: any style is
    always the last resort after the preferred `styles`.
    """
    full = _want_fullband(role, score_seed, pick)
    passes = [list(styles)] if styles else []
    passes.append([None])  # any style (last resort, or the only pass)
    for style_list in passes:
        if use_kit:
            best = _best_kit(lib, role, style_list, full, score_seed)
            if best is not None:
                return best[2], best[1]
        for st in style_list:
            infos = lib.list(role, st)
            if full:
                infos = [i for i in infos if _fullband(i)]
            if infos:
                return infos, None
    return [], None


# Band-limited sources: samples tagged "sr16k" (Freesound one-shot dataset,
# NSynth) have no content above 8 kHz. They dominate the library counts, so
# unfiltered picks make mixes lack "air" (measured -7 dB at 7-11 kHz vs
# Harmonix). Roles whose character lives above 8 kHz always use full-band
# samples; other roles mostly do (P_FULLBAND), low-only roles are unrestricted.
HF_ROLES = ("hat_closed", "hat_open", "ride", "crash", "shaker", "tambourine")
P_FULLBAND = {"snare": 0.8, "clap": 0.8, "rim": 0.75, "perc": 0.7, "tom_high": 0.6, "tom_mid": 0.5,
              "tom_low": 0.3, "kick": 0.3}


def _fullband(info) -> bool:
    """True when the sample is not from a 16 kHz source."""
    return "sr16k" not in (getattr(info, "tags", None) or [])


def _want_fullband(role: str, score_seed: int, pick: float) -> bool:
    """Deterministic per (track, role, pick) decision to require full-band samples."""
    if role in HF_ROLES:
        return True
    u = zlib.crc32(f"{score_seed & 0xFFFFFFFF}:{role}:{pick:.6f}".encode()) / 2 ** 32
    return u < P_FULLBAND.get(role, 0.5)


def _dist(a, b) -> float:
    """Timbre distance of two samples (log centroid + log duration)."""
    d = 0.0
    if a.centroid_hz and b.centroid_hz:
        d += abs(math.log(max(a.centroid_hz, 1.0) / max(b.centroid_hz, 1.0)))
    d += 0.5 * abs(math.log(max(a.duration_s, 1e-3) / max(b.duration_s, 1e-3)))
    return d


def build_pool(cands: list, pick: float, pool: int) -> list[list]:
    """Sample groups by velocity layer (softest first), each a round-robin list."""
    if not cands:
        return []
    anchor = cands[min(int(pick * len(cands)), len(cands) - 1)]
    if anchor.velocity_layer is not None:
        sib = [c for c in cands if c.velocity_layer is not None and c.kit == anchor.kit
               and (not anchor.centroid_hz or not c.centroid_hz
                    or 0.5 < c.centroid_hz / anchor.centroid_hz < 2.0)]
        layers: dict[int, list] = {}
        for c in sib:
            layers.setdefault(int(c.velocity_layer), []).append(c)
        if len(layers) > 1:
            return [sorted(layers[k], key=lambda c: _dist(c, anchor))[: max(pool, 1)] for k in sorted(layers)]
    # Round robins: only close siblings from the same kit (never alternate
    # between clearly different drums).
    sib = [c for c in cands if c.id != anchor.id and anchor.kit is not None and c.kit == anchor.kit
           and _dist(c, anchor) < MAX_RR_DIST]
    others = sorted(sib, key=lambda c: (_dist(c, anchor), c.id))
    return [[anchor] + others[: max(pool, 1) - 1]]
