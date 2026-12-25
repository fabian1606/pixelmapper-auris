"""Loader API of the real-sound library (stable interface for the renderer).

Usage
    from gen.sounds.library import SampleLibrary
    lib = SampleLibrary()                      # root: data/gen/sounds
    lib.roles()                                # ["clap", "crash", "hat_closed", ..., "pitched"]
    lib.list("kick", style="electronic-808")   # [SampleInfo, ...] sorted by id
    lib.kits(style="acoustic")                 # {kit_id: {role: [sample_id, ...]}}
    lib.instruments(family="piano")            # [InstrumentInfo, ...] sorted by id
    inst.zone_for(60, 0.8)                     # nearest zone for MIDI pitch + velocity 0..1
    lib.load(sample_id)                        # float32 (n, 2), 44.1 kHz, onset at sample 0

Data model (one manifest line per file, see `SampleInfo` for all fields)
- Drum one-shots have `role` in `gen.score.DRUM_ROLES` (kick, snare, clap,
  rim, hat_closed, hat_open, ride, crash, tom_low/mid/high, shaker, perc,
  tambourine), a `kit` id (`<pack>:<kit>`, one consistent source) and a
  `style` (acoustic, electronic-808, electronic-909, electronic, lofi, ...).
- Pitched multi-sample zones have `role == "pitched"`, an `instrument` id,
  a `family` (piano, epiano, organ, bass, guitar, strings, pad, vocal,
  brass, reed, flute, mallet, ...), `pitch_midi` (root key, int) and
  `velocity_layer` (0 = softest; `n_velocity_layers` per instrument).
- Every file starts at its transient (sample 0 = onset; the cut position in
  the original is `onset_offset_s`), so a note at time t starts the sample at
  round(t * sr) exactly. Levels are NOT normalised: use `peak_db` (dBFS) or
  `loudness` (max momentary LUFS, 400 ms) to normalise.

Guarantees
- Works (empty) when no data exists. All listings are sorted by id, so the
  same manifest gives the same order (deterministic seeding).
- `load` returns a read-only float32 array of shape (n, 2) (mono files are
  duplicated to two channels; copy before modifying), resampled when
  `sr != 44100`, cached in a byte-bounded LRU (default 512 MB, `cache_mb`).
- Styles of drum kits: acoustic, lofi, electronic, electronic-808,
  electronic-909, electronic-vintage, found, unknown (Freesound sounds whose
  name gives no hint). A kit can mix styles only in the Freesound pack
  (kit = uploader); `kits(style=...)` filters per sample.
- Samples tagged "sr16k" (Freesound one-shot dataset, NSynth) come from
  16 kHz sources: no content above 8 kHz.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, fields

import numpy as np

from gen.sounds.paths import TARGET_SR, data_root, manifest_path

PITCHED = "pitched"


# ── Records ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SampleInfo:
    """One preprocessed file (one manifest line)."""

    id: str
    path: str  # relative to the library root
    role: str  # drum role, or "pitched"
    kit: str | None  # "<pack>:<kit>" for drum one-shots
    style: str | None
    source_pack: str
    original_file: str  # path inside the source pack
    licence: str
    licence_url: str
    attribution: str
    source_url: str
    sha256: str  # of the preprocessed file at `path`
    sr: int
    channels: int
    duration_s: float
    onset_offset_s: float
    peak_db: float
    loudness: float
    pitch_midi: int | None = None
    velocity_layer: int | None = None
    # Extras (optional in the manifest).
    family: str | None = None
    instrument: str | None = None
    n_velocity_layers: int | None = None
    round_robin: int | None = None
    pitch_est_midi: float | None = None
    rms_db: float | None = None
    centroid_hz: float | None = None
    decay_s: float | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Zone:
    """One sample of a pitched instrument."""

    pitch_midi: int
    velocity_layer: int
    sample_id: str
    round_robin: int = 0


@dataclass
class InstrumentInfo:
    """A pitched multi-sample instrument (zones sorted by pitch, velocity, rr)."""

    id: str
    family: str
    source_pack: str
    style: str | None
    licence: str
    attribution: str
    n_velocity_layers: int
    zones: list[Zone] = field(default_factory=list)

    @property
    def pitch_range(self) -> tuple[int, int]:
        """(lowest, highest) sampled root key."""
        ps = [z.pitch_midi for z in self.zones]
        return (min(ps), max(ps)) if ps else (0, -1)

    def zone_for(self, pitch: int, vel: float = 0.8, rr: int = 0) -> Zone:
        """Nearest-root zone for `pitch` at velocity `vel` (0..1); `rr` picks a round robin.

        The caller repitches the sample by `pitch - zone.pitch_midi` semitones.
        """
        if not self.zones:
            raise ValueError(f"instrument {self.id} has no zones")
        layer = min(self.n_velocity_layers - 1, int(vel * self.n_velocity_layers)) if self.n_velocity_layers else 0
        best = min(abs(z.pitch_midi - pitch) for z in self.zones)
        cands = [z for z in self.zones if abs(z.pitch_midi - pitch) == best]
        # Prefer the closest velocity layer among the nearest roots (ties -> lower root).
        dl = min(abs(z.velocity_layer - layer) for z in cands)
        cands = [z for z in cands if abs(z.velocity_layer - layer) == dl]
        root = min(z.pitch_midi for z in cands)
        cands = [z for z in cands if z.pitch_midi == root]
        return cands[rr % len(cands)]


_FIELDS = {f.name for f in fields(SampleInfo)}


def _info(d: dict) -> SampleInfo:
    """SampleInfo from a manifest dict (unknown keys ignored)."""
    kw = {k: v for k, v in d.items() if k in _FIELDS}
    kw["tags"] = tuple(kw.get("tags") or ())
    return SampleInfo(**kw)


# ── Library ─────────────────────────────────────────────────────────────────


class SampleLibrary:
    """Read-only view of `manifest.jsonl` plus a cached audio loader."""

    def __init__(self, root: str | None = None, cache_mb: float = 512.0):
        self.root = data_root(root)
        self._cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        self._cache_limit = int(cache_mb * 1e6)
        self._lock = threading.Lock()
        self._by_id: dict[str, SampleInfo] = {}
        path = manifest_path(self.root)
        if os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    if line.strip():
                        info = _info(json.loads(line))
                        self._by_id[info.id] = info
        self._ids = sorted(self._by_id)

    # ── Listings ────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._ids)

    def info(self, sample_id: str) -> SampleInfo:
        """Manifest record of one sample (KeyError when unknown)."""
        return self._by_id[sample_id]

    def all(self) -> list[SampleInfo]:
        """Every sample, sorted by id."""
        return [self._by_id[i] for i in self._ids]

    def roles(self) -> list[str]:
        """Sorted roles that have at least one sample."""
        return sorted({s.role for s in self._by_id.values()})

    def styles(self) -> list[str]:
        """Sorted styles that occur in the library."""
        return sorted({s.style for s in self._by_id.values() if s.style})

    def list(self, role: str, style: str | None = None) -> list[SampleInfo]:
        """Samples of `role` (optionally of one `style`), sorted by id."""
        return [
            s for s in self.all() if s.role == role and (style is None or s.style == style)
        ]

    def kits(self, style: str | None = None) -> dict[str, dict[str, list[str]]]:
        """Drum kits {kit_id: {role: [sample_id, ...]}} (sorted keys and ids)."""
        out: dict[str, dict[str, list[str]]] = {}
        for s in self.all():
            if s.kit is None or s.role == PITCHED or (style is not None and s.style != style):
                continue
            out.setdefault(s.kit, {}).setdefault(s.role, []).append(s.id)
        return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}

    def kit_style(self, kit_id: str) -> str | None:
        """Style tag of a kit (from its first sample)."""
        for s in self.all():
            if s.kit == kit_id:
                return s.style
        return None

    def instruments(self, family: str | None = None) -> list[InstrumentInfo]:
        """Pitched multi-sample instruments (optionally one family), sorted by id."""
        insts: dict[str, InstrumentInfo] = {}
        for s in self.all():
            if s.role != PITCHED or s.instrument is None or s.pitch_midi is None:
                continue
            if family is not None and s.family != family:
                continue
            inst = insts.get(s.instrument)
            if inst is None:
                inst = insts[s.instrument] = InstrumentInfo(
                    id=s.instrument,
                    family=s.family or "other",
                    source_pack=s.source_pack,
                    style=s.style,
                    licence=s.licence,
                    attribution=s.attribution,
                    n_velocity_layers=1,
                )
            vl = s.velocity_layer or 0
            inst.zones.append(Zone(int(s.pitch_midi), vl, s.id, s.round_robin or 0))
            inst.n_velocity_layers = max(inst.n_velocity_layers, s.n_velocity_layers or vl + 1)
        for inst in insts.values():
            inst.zones.sort(key=lambda z: (z.pitch_midi, z.velocity_layer, z.round_robin, z.sample_id))
        return [insts[k] for k in sorted(insts)]

    def families(self) -> list[str]:
        """Sorted instrument families present."""
        return sorted({s.family for s in self._by_id.values() if s.role == PITCHED and s.family})

    # ── Audio ───────────────────────────────────────────────────────────────

    def path(self, sample_id: str) -> str:
        """Absolute file path of a sample."""
        return os.path.join(self.root, self._by_id[sample_id].path)

    def load(self, sample_id: str, sr: int = TARGET_SR) -> np.ndarray:
        """Audio of a sample as read-only float32 (n, 2) at `sr` (LRU cached)."""
        key = (sample_id, int(sr))
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        import soundfile as sf  # lazy: listings work without audio deps

        x, file_sr = sf.read(self.path(sample_id), dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        elif x.shape[1] > 2:
            x = x[:, :2]
        if file_sr != sr:
            from scipy.signal import resample_poly

            g = math.gcd(int(file_sr), int(sr))
            x = resample_poly(x, sr // g, file_sr // g, axis=0).astype(np.float32)
        x = np.ascontiguousarray(x, dtype=np.float32)
        x.setflags(write=False)  # shared cache entry: callers must copy to modify
        with self._lock:
            if key not in self._cache:
                self._cache[key] = x
                self._cache_bytes += x.nbytes
            while self._cache_bytes > self._cache_limit and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes
        return x
