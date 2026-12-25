"""How audible is a layer, and how big is a change — the instrument-agnostic
salience of behaviour changes.

The model never says which instrument changed, but a hi-hat variation and the
whole groove switching must not look alike. So every change gets a salience:
the audible share of the music that changed,

    salience = sum(weight of the changing layers * factor) / max(sum(weight of all layers
               playing in this or the previous bar), FLOOR)

Layer weights are MEASURED when the track has `layer_levels.npz` (written by
generate.py: per layer and bar the pre-master RMS and peak in dB): a loudness
proxy `10 ** (0.03 * (rms_db + peak_db) / 2)` — Stevens' power law (loudness ~
power ** 0.3) on the level halfway between RMS and peak, because a kick has a
tiny RMS over a bar but is as present as a bass line. Tracks without that
file (the first 504-track set) fall back to a role prior times mean velocity.
Simultaneous changes of several layers are ONE event whose salience is the sum.
"""

from __future__ import annotations

# ── Layer weights ────────────────────────────────────────────────────────────

# Prominence prior per role (1 = carries the track). Unknown roles: DEFAULT_WEIGHT.
ROLE_WEIGHT = {
    "kick": 1.0, "snare": 0.8, "clap": 0.7, "bass": 1.0, "sub_bass": 0.6,
    "hat_closed": 0.35, "hat_open": 0.35, "ride": 0.35, "crash": 0.3,
    "perc": 0.25, "rim": 0.25, "shaker": 0.25, "tambourine": 0.25,
    "tom_high": 0.4, "tom_mid": 0.4, "tom_low": 0.4,
    "chords": 0.7, "piano": 0.7, "pad": 0.6, "organ": 0.6, "guitar_strum": 0.7, "guitar_riff": 0.8,
    "arp": 0.6, "pluck": 0.6, "lead": 0.9, "vocal": 1.0,
}
DEFAULT_WEIGHT = 0.5
ID_WEIGHT = {"vocal.double": 0.5}  # a doubled voice adds little of its own
FLOOR = 1.5  # role prior: a lone quiet layer changing is not "everything changed"
FLOOR_SHARE = 0.35  # measured: the same floor as a share of the track's typical full texture (90th percentile bar sum)
SILENT_DB = -100.0

# Factor per deviation kind: how much of the bar departs from the pattern.
KIND_FACTOR = {"fill": 1.0, "roll": 1.0, "ending": 1.0, "variation": 0.7, "extra": 0.4, "omit": 0.4}
PITCH_ONLY_FACTOR = 0.6  # the notes change but the rhythm stays


def layer_weight(layer: dict) -> float:
    """Audibility weight of a labels.json layer (role prior * mean velocity, 0.7 = neutral velocity)."""
    w = ID_WEIGHT.get(layer["id"], ROLE_WEIGHT.get(layer.get("role", ""), DEFAULT_WEIGHT))
    vel = (layer.get("velocity") or {}).get("mean")
    return w * (float(vel) / 0.7 if vel else 1.0)


def bar_weights(labels: dict, levels: dict | None) -> dict[str, list[float]]:
    """Per layer: its weight in every bar. Measured loudness proxy when
    `levels` (layer_levels.npz: layer_ids, rms_db, peak_db) is given, else the
    role prior in every bar."""
    n = len(labels["bars"])
    out = {}
    row = {str(lid): i for i, lid in enumerate(levels["layer_ids"])} if levels is not None else {}
    for la in labels["layers"]:
        i = row.get(la["id"])
        if i is None:
            out[la["id"]] = [layer_weight(la)] * n
            continue
        rms, peak = levels["rms_db"][i][:n], levels["peak_db"][i][:n]
        out[la["id"]] = [0.0 if r <= SILENT_DB else float(10 ** (0.03 * (r + p) / 2)) for r, p in zip(rms, peak)]
    return out


def bar_weight_sums(layers: list[dict], weights: dict[str, list[float]], n_bars: int) -> list[float]:
    """Per bar: summed weight of the layers arranged in it (one-shots excluded)."""
    out = [0.0] * n_bars
    for la in layers:
        if la.get("oneshot"):
            continue
        for b, on in enumerate(la["active"][:n_bars]):
            if on:
                out[b] += weights[la["id"]][b]
    return out


def floor_of(sums: list[float], measured: bool) -> float:
    """Smallest denominator of a share (see FLOOR / FLOOR_SHARE)."""
    if not measured:
        return FLOOR
    top = sorted(sums)[int(0.9 * (len(sums) - 1))] if sums else 0.0
    return max(FLOOR_SHARE * top, 1e-6)


def share(changed: float, bar_sums: list[float], bar: int, floor: float = FLOOR) -> float:
    """Salience of `changed` weight at `bar`: share of what plays in this or the previous bar."""
    around = max(bar_sums[bar], bar_sums[bar - 1] if bar > 0 else 0.0, floor)
    return min(1.0, changed / around)


def change_weight(weights: list[float], bar: int) -> float:
    """Weight of a layer for a change at `bar`: what it sounds like in this
    bar or, when it is silent now (it left), in the bar before."""
    return max(weights[bar], weights[bar - 1] if bar > 0 else 0.0)


# ── "Established" ────────────────────────────────────────────────────────────


def base_name(key: str | None) -> str | None:
    """Pattern name of a facet `base` key (`<name>@<phase>`; the phase is not a new pattern)."""
    return None if key is None else key.split("@")[0]


def switch_is_established(layer: dict, facet: str, bar: int) -> bool:
    """A switch needs an established pattern on both sides: the old pattern ran
    in the two bars before, and the new one is still there in the next bar
    (or the layer / track ends there). A layer that plays something new every
    bar (rhythm `period` 0: rap, free lines) has no pattern to switch."""
    fac = layer["facets"][facet]
    base, act = fac["base"], layer["active"]
    period = layer["facets"]["rhythm"].get("period")
    if period and period[bar] == 0:
        return False
    if bar < 2 or not (act[bar - 1] and act[bar - 2]):
        return False
    if base_name(base[bar - 1]) != base_name(base[bar - 2]) or base_name(base[bar]) == base_name(base[bar - 1]):
        return False
    nxt = bar + 1
    return nxt >= len(base) or not act[nxt] or base_name(base[nxt]) == base_name(base[bar])


def deviation_is_established(layer: dict, bar: int) -> bool:
    """A deviation needs a pattern to depart from: the layer played in the bar
    before (a deviation in a layer's very first bar is just its entry), or it is
    not arranged at all in this bar (extra notes of a silent layer: toms in a fill)."""
    act = layer["active"]
    return not act[bar] or (bar >= 1 and bool(act[bar - 1]))
