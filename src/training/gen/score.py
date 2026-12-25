"""Score data model of the synthetic music generator (the contract between
composition and rendering).

The composition side (`compose/`) builds a `Score`: global timing (beats,
bars, tempo, sections, key, chords) plus a list of `Layer`s, each holding the
exact notes it plays and automation curves for its gradual changes. The
rendering side (`render/`) turns every layer into one stereo stem; the stems
sum to the pre-master mix, the master chain turns that into the final mix.
Labels (`labels.py`) are derived from the score plus the composition's
pattern bookkeeping (`Score.meta["facets"]`, `Score.events`), never from audio.

Conventions
- All times are in seconds from the start of the track, float64. A note's
  exact onset sample is `round(t * sr)`; renderers must start the sound at
  exactly that sample (no pre-delay, no random offsets added in rendering).
- `grid_t` is the nominal (quantised) time of the note; `t - grid_t` is its
  micro-timing deviation (swing + humanisation).
- Velocities are 0..1 (MIDI velocity / 127).
- Layer ids are unique, dotted `<group>.<name>` (e.g. `drums.kick`,
  `bass.main`, `keys.chords`); `group` is the part before the first dot.
- Automation curves are piecewise-linear breakpoints `[(t, value), ...]`,
  sorted by time, held constant before the first and after the last point.
  Standard parameter names (all optional, renderers ignore unknown ones):
    `gain_db`   level offset in dB (0 = preset level)
    `cutoff`    low-pass cutoff, 0..1 normalised (0 = ~100 Hz, 1 = fully open)
    `hpf`       high-pass cutoff, 0..1 normalised (0 = off, 1 = ~2 kHz)
    `resonance` filter resonance 0..1
    `drive`     saturation 0..1
    `reverb`    reverb send 0..1
    `pan`       -1..1
- Every `Layer.instrument` is a dict `{"role": str, "preset": dict}`; the
  preset is produced by `render.presets.make_preset(role, style, rng)` and is
  opaque to the composition side.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# ── Roles ───────────────────────────────────────────────────────────────────
# Sound roles a layer can have. The renderer must accept all of them; the
# composition side may only use these.
DRUM_ROLES = (
    "kick", "snare", "clap", "rim", "hat_closed", "hat_open", "ride", "crash",
    "tom_low", "tom_mid", "tom_high", "shaker", "perc", "tambourine",
)
PITCHED_ROLES = (
    "bass", "sub_bass", "pad", "chords", "piano", "organ", "pluck", "arp",
    "lead", "guitar_strum", "guitar_riff", "vocal",
)
FX_ROLES = ("fx_riser", "fx_downlifter", "fx_impact", "fx_noise_sweep")
ALL_ROLES = DRUM_ROLES + PITCHED_ROLES + FX_ROLES

# Grouping level of the label model (layer -> group).
ROLE_GROUP = {
    **{r: "drums" for r in DRUM_ROLES},
    "bass": "bass", "sub_bass": "bass",
    "pad": "keys", "chords": "keys", "piano": "keys", "organ": "keys",
    "pluck": "synth", "arp": "synth", "lead": "synth",
    "guitar_strum": "guitar", "guitar_riff": "guitar",
    "vocal": "vocal",
    **{r: "fx" for r in FX_ROLES},
}


# ── Data classes ────────────────────────────────────────────────────────────


@dataclass
class Note:
    """One sounding event of a layer."""

    t: float  # actual onset (s), including micro-timing
    dur: float  # duration (s); one-shot drums may ignore it
    pitch: int  # MIDI pitch; drums: any (ignored unless the preset uses it)
    vel: float  # 0..1
    grid_t: float  # nominal grid time (s) before micro-timing
    tags: list[str] = field(default_factory=list)  # e.g. "fill", "ghost", "extra", "accent", "strum"


@dataclass
class Layer:
    """Everything that sounds like one source (same timbre)."""

    id: str  # unique "<group>.<name>"
    role: str  # one of ALL_ROLES
    instrument: dict[str, Any]  # {"role": str, "preset": dict}
    notes: list[Note] = field(default_factory=list)
    automation: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    gain_db: float = 0.0  # static mix level
    pan: float = 0.0  # static pan -1..1
    # Sidechain ducking from another layer (house pump): {"source": layer id,
    # "depth_db": float, "release_s": float}; None = off.
    sidechain: dict[str, Any] | None = None

    @property
    def group(self) -> str:
        """Grouping level of the label model (part before the first dot)."""
        return self.id.split(".", 1)[0]


@dataclass
class Section:
    """One arrangement section, aligned to bar lines."""

    name: str  # e.g. "intro", "verse", "chorus", "buildup", "drop", "break", "outro"
    kind: str  # functional class: intro|verse|prechorus|chorus|bridge|buildup|drop|break|outro|groove
    start_bar: int
    n_bars: int
    t_start: float
    t_end: float
    energy: float  # 0..1 intended energy level


@dataclass
class Score:
    """A complete track before rendering."""

    seed: int
    genre: str  # template genre key, e.g. "house", "techno", "dnb", "hiphop", "pop", "band"
    sr: int  # 44100
    duration_s: float
    time_signature: tuple[int, int]  # (beats per bar, beat unit), e.g. (4, 4), (3, 4), (6, 8)
    beat_times: list[float]  # every beat (counted beat of the meter, i.e. dotted quarter in 6/8)
    beat_in_bar: list[int]  # 1-based position of each beat in its bar
    downbeat_times: list[float]
    tempo_bpm: float  # nominal tempo (beats per minute of the counted beat)
    tatum_per_beat: int  # finest grid subdivision used (e.g. 4 = 16ths in 4/4)
    key: dict[str, Any]  # {"tonic": 0..11, "mode": "major"|"minor"|..., "name": "A minor"}
    chords: list[dict[str, Any]]  # [{"t": s, "t_end": s, "root": 0..11, "quality": "min7", "symbol": "Am7", "pitches": [...]}]
    sections: list[Section]
    layers: list[Layer]
    # Discrete label events, see LABELS.md: {"t": s, "type": ..., "layer": id|None, ...}
    events: list[dict[str, Any]] = field(default_factory=list)
    master: dict[str, Any] = field(default_factory=dict)  # master chain parameters
    meta: dict[str, Any] = field(default_factory=dict)  # template params, facet bookkeeping, ...

    def layer(self, layer_id: str) -> Layer:
        """Look up a layer by id (KeyError when missing)."""
        for lay in self.layers:
            if lay.id == layer_id:
                return lay
        raise KeyError(layer_id)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict of the whole score."""
        return asdict(self)
