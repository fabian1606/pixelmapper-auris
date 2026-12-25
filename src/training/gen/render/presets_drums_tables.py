"""Parameter range tables of the drum synth presets (engine "drum_synth").

Each kind maps param -> (lo, hi) for a uniform draw, or a plain value. The
kind weights per style live in `KIND_WEIGHTS`. Used by `presets_drums.py`.
"""

from __future__ import annotations

# ── Kicks ───────────────────────────────────────────────────────────────────
KICK = {
    "808": dict(f_end=(40, 56), sweep=(1.6, 3.5), sweep_tau=(0.03, 0.09), decay=(0.5, 2.0), hold=(0.0, 0.03),
                tri=(0.0, 0.15), phase0=0.0, click=(0.0, 0.15), click_decay=0.002, click_hp=2500.0,
                beater=0.0, drive=(0.0, 0.35), drive_kind="tanh", sub=0.0, choke=True),
    "909": dict(f_end=(45, 62), sweep=(3.0, 7.0), sweep_tau=(0.012, 0.03), decay=(0.25, 0.6), hold=0.0,
                tri=(0.0, 0.2), phase0=(0.12, 0.25), click=(0.3, 0.8), click_decay=(0.002, 0.005),
                click_hp=(1500, 4000), beater=(0.0, 0.3), beater_hz=(1500, 3000), drive=(0.1, 0.5),
                drive_kind="tanh", choke=True),
    "rumble": dict(f_end=(42, 55), sweep=(3.0, 6.0), sweep_tau=(0.015, 0.04), decay=(0.5, 1.0), hold=(0.0, 0.02),
                   tri=(0.0, 0.3), phase0=(0.1, 0.25), click=(0.2, 0.6), click_decay=0.003, click_hp=(1500, 3000),
                   beater=0.0, drive=(0.5, 0.85), sub=(0.0, 0.3), choke=True),
    "punchy": dict(f_end=(50, 65), sweep=(4.0, 8.0), sweep_tau=(0.008, 0.02), decay=(0.2, 0.4), hold=0.0,
                   tri=(0.0, 0.2), phase0=(0.0, 0.25), click=(0.2, 0.5), click_decay=(0.0015, 0.004),
                   click_hp=(2000, 5000), beater=(0.2, 0.5), beater_hz=(1200, 2500), drive=(0.0, 0.3),
                   drive_kind="tanh", choke=True),
    "acoustic": dict(f_end=(50, 70), sweep=(1.4, 2.2), sweep_tau=(0.01, 0.03), decay=(0.15, 0.35), hold=0.0,
                     tri=(0.1, 0.3), phase0=(0.0, 0.1), click=(0.15, 0.4), click_decay=0.003,
                     click_hp=(800, 2000), beater=(0.3, 0.7), beater_hz=(800, 2000), shell=(0.15, 0.4),
                     drive=(0.0, 0.15), drive_kind="asym", choke=False),
}

# ── Snares / claps / rims ───────────────────────────────────────────────────
SNARE = {
    "909": dict(f0=(180, 240), modes=2, body_decay=(0.08, 0.15), noise_decay=(0.15, 0.3), noise_hp=(1000, 2500),
                noise_lp=(6000, 11000), tone=(0.35, 0.55), click=(0.2, 0.4), drop=(0.1, 0.2), drive=(0.0, 0.4)),
    "808": dict(f0=(160, 230), modes=2, body_decay=(0.1, 0.2), noise_decay=(0.1, 0.2), noise_hp=(1500, 3000),
                noise_lp=(7000, 10000), tone=(0.3, 0.5), click=(0.1, 0.3), drop=(0.05, 0.15), drive=0.0),
    "acoustic": dict(f0=(170, 260), modes=5, body_decay=(0.08, 0.18), noise_decay=(0.18, 0.35),
                     noise_hp=(300, 900), noise_lp=(5000, 9000), tone=(0.3, 0.5), wires=(0.4, 0.9),
                     click=(0.3, 0.6), drop=(0.05, 0.1), drive=(0.0, 0.1)),
    "tight": dict(f0=(220, 320), modes=4, body_decay=(0.06, 0.12), noise_decay=(0.12, 0.22), noise_hp=(600, 1500),
                  noise_lp=(6500, 11000), tone=(0.35, 0.55), wires=(0.2, 0.6), click=(0.5, 0.8), drop=(0.08, 0.15),
                  drive=(0.0, 0.3)),
    "snappy": dict(f0=(190, 280), modes=3, body_decay=(0.05, 0.1), noise_decay=(0.12, 0.25),
                   noise_hp=(1200, 3000), noise_lp=(7000, 12000), tone=(0.3, 0.5), click=(0.3, 0.6),
                   drop=(0.1, 0.2), drive=(0.0, 0.25)),
}
CLAP = {
    "clap": dict(bursts=(3, 5), spacing_ms=(6.0, 14.0), burst_ms=(3.0, 8.0), tail=(0.1, 0.35), bp_hz=(900, 1800),
                 q=(0.8, 2.5), air=(0.03, 0.2)),
}
RIM = {
    "808": dict(f1=(420, 560), f2=(1450, 1900), a2=(0.8, 1.4), decay=(0.02, 0.05), click=(0.2, 0.5)),
    "acoustic": dict(f1=(550, 900), f2=(1600, 2600), a2=(0.7, 1.3), decay=(0.025, 0.06), click=(0.4, 0.8)),
}

# ── Cymbals ─────────────────────────────────────────────────────────────────
HAT_CLOSED = {
    "808": dict(scale=(0.9, 1.25), detune=(0.003, 0.012), bp_hz=(7500, 10500), bp_q=(0.8, 2.0), hp_hz=(6500, 9000),
                lp_hz=(13000, 18000), metal=(0.5, 0.85), decay=(0.03, 0.09), snap=(0.2, 0.5), width=(0.05, 0.2)),
    "noise": dict(scale=1.0, detune=0.01, bp_hz=9000.0, bp_q=1.0, hp_hz=(7000, 10000), lp_hz=(14000, 19000),
                  metal=(0.0, 0.25), decay=(0.025, 0.08), snap=(0.2, 0.6), width=(0.1, 0.3)),
    "acoustic": dict(scale=(1.1, 1.6), detune=(0.01, 0.03), bp_hz=(6000, 9000), bp_q=(0.7, 1.5), hp_hz=(4500, 7000),
                     lp_hz=(12000, 17000), metal=(0.2, 0.45), decay=(0.05, 0.12), snap=(0.3, 0.6), width=(0.1, 0.3)),
}
HAT_OPEN = {
    k: {**v, "decay": (0.25, 0.9) if k != "acoustic" else (0.4, 1.2), "snap": (0.05, 0.25), "choke": True,
        "choke_fade_ms": (4.0, 25.0), "vel_buckets": 8}
    for k, v in HAT_CLOSED.items()
}
RIDE = {
    "ride": dict(scale=(1.3, 2.0), detune=(0.005, 0.02), bp_hz=(4000, 8000), bp_q=(0.7, 1.5), hp_hz=(2500, 5000),
                 bell_lo=(500, 900), bell_hi=(4000, 9000), partials=(10, 20), bell=(0.2, 0.5), wash=(0.4, 0.9),
                 lp_hz=(10000, 16000), decay=(1.0, 3.5), ping=(0.3, 0.8), width=(0.2, 0.4), choke=True,
                 choke_fade_ms=(120.0, 300.0), vel_buckets=5),
}
CRASH = {
    "crash": dict(scale=(1.1, 1.6), detune=(0.01, 0.03), bp_hz=(5000, 9000), bp_q=(0.6, 1.2), hp_hz=(1500, 4000),
                  lp_hz=(10000, 17000), metal=(0.2, 0.6), decay=(1.5, 4.5), width=(0.3, 0.6), choke=True,
                  choke_fade_ms=(250.0, 600.0), vel_buckets=5),
}

# ── Toms / hand percussion ──────────────────────────────────────────────────
TOM_F0 = {"tom_low": (75, 110), "tom_mid": (110, 160), "tom_high": (160, 240)}
TOM = {
    "electronic": dict(modes=1, sweep=(0.3, 0.8), sweep_tau=(0.04, 0.1), decay=(0.3, 0.7), noise=0.0,
                       click=(0.1, 0.3)),
    "acoustic": dict(modes=(3, 4), sweep=(0.05, 0.2), sweep_tau=(0.03, 0.08), decay=(0.3, 0.8), noise=(0.1, 0.3),
                     click=(0.2, 0.5)),
}
SHAKER = {
    "shaker": dict(decay=(0.04, 0.15), bp_hz=(4500, 9000), q=(0.7, 2.0), grains=(8, 20), grain_ms=(3.0, 9.0),
                   width=(0.2, 0.5)),
}
TAMBOURINE = {
    "tambourine": dict(decay=(0.12, 0.45), jingle_lo=(4000, 6000), jingle_hi=(9000, 13000), jingles=(8, 16),
                       noise=(0.3, 0.8), hand=(0.1, 0.4), grains=(4, 12), width=(0.15, 0.35)),
}
PERC = {
    "conga": dict(f0=(180, 330), decay=(0.2, 0.45), slap=(0.1, 0.5), click=(0.1, 0.3)),
    "bongo": dict(f0=(330, 520), decay=(0.1, 0.25), slap=(0.1, 0.5), click=(0.1, 0.3)),
    "cowbell": dict(f0=(460, 650), decay=(0.2, 0.5), click=(0.05, 0.2)),
    "woodblock": dict(f0=(700, 1300), decay=(0.03, 0.08), click=(0.1, 0.3)),
    "clave": dict(f0=(2000, 2800), decay=(0.03, 0.07), click=(0.05, 0.2)),
    "agogo": dict(f0=(600, 1000), decay=(0.2, 0.5), click=(0.1, 0.3)),
}

# Role -> (table, voice name).
ROLE_TABLE = {
    "kick": (KICK, "kick"), "snare": (SNARE, "snare"), "clap": (CLAP, "clap"), "rim": (RIM, "rim"),
    "hat_closed": (HAT_CLOSED, "hat"), "hat_open": (HAT_OPEN, "hat"), "ride": (RIDE, "ride"),
    "crash": (CRASH, "crash"), "tom_low": (TOM, "tom"), "tom_mid": (TOM, "tom"), "tom_high": (TOM, "tom"),
    "shaker": (SHAKER, "shaker"), "tambourine": (TAMBOURINE, "tambourine"), "perc": (PERC, "perc"),
}

# Kind weights per (table voice, style); missing -> uniform over the table.
KIND_WEIGHTS = {
    "kick": {"house": {"909": 0.6, "808": 0.2, "punchy": 0.2}, "techno": {"909": 0.4, "rumble": 0.4, "808": 0.2},
             "dnb": {"acoustic": 0.5, "punchy": 0.5}, "hiphop": {"808": 0.7, "acoustic": 0.3},
             "pop": {"punchy": 0.5, "808": 0.25, "acoustic": 0.25}, "band": {"acoustic": 1.0}},
    "snare": {"house": {"909": 0.7, "808": 0.3}, "techno": {"909": 0.7, "808": 0.3},
              "dnb": {"tight": 0.7, "acoustic": 0.3}, "hiphop": {"snappy": 0.5, "808": 0.3, "acoustic": 0.2},
              "pop": {"snappy": 0.4, "acoustic": 0.4, "909": 0.2}, "band": {"acoustic": 1.0}},
    "rim": {"house": {"808": 0.8, "acoustic": 0.2}, "techno": {"808": 0.8, "acoustic": 0.2},
            "band": {"acoustic": 1.0}, "dnb": {"acoustic": 0.6, "808": 0.4}},
    "hat": {"house": {"808": 0.5, "noise": 0.4, "acoustic": 0.1}, "techno": {"808": 0.5, "noise": 0.5},
            "dnb": {"acoustic": 0.6, "noise": 0.4}, "hiphop": {"808": 0.5, "noise": 0.3, "acoustic": 0.2},
            "pop": {"noise": 0.4, "acoustic": 0.4, "808": 0.2}, "band": {"acoustic": 1.0}},
    "tom": {"house": {"electronic": 0.8, "acoustic": 0.2}, "techno": {"electronic": 0.9, "acoustic": 0.1},
            "hiphop": {"electronic": 0.6, "acoustic": 0.4}, "pop": {"electronic": 0.3, "acoustic": 0.7},
            "dnb": {"acoustic": 0.8, "electronic": 0.2}, "band": {"acoustic": 1.0}},
    "perc": {"house": {"cowbell": 0.2, "clave": 0.2, "conga": 0.25, "bongo": 0.15, "woodblock": 0.1, "agogo": 0.1},
             "techno": {"cowbell": 0.3, "clave": 0.3, "woodblock": 0.2, "conga": 0.2},
             "hiphop": {"cowbell": 0.3, "conga": 0.3, "bongo": 0.2, "woodblock": 0.2},
             "dnb": {"conga": 0.4, "bongo": 0.3, "woodblock": 0.3},
             "pop": {"conga": 0.3, "bongo": 0.2, "woodblock": 0.2, "cowbell": 0.2, "agogo": 0.1},
             "band": {"conga": 0.35, "bongo": 0.25, "cowbell": 0.25, "woodblock": 0.15}},
}

# Kinds that count as acoustic-ish (bigger round-robin variation).
ACOUSTIC_KINDS = ("acoustic", "tight", "conga", "bongo", "woodblock", "agogo", "shaker", "tambourine", "ride", "crash")
