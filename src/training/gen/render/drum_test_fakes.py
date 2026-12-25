"""Test helpers for test_drums.py (not a test module itself): an in-memory fake SampleLibrary and
small audio measures (spectral centroid, -40 dB decay time)."""

from __future__ import annotations

import numpy as np

from gen.sounds.library import InstrumentInfo, SampleInfo, Zone

SR = 44100


# ── Measures ────────────────────────────────────────────────────────────────


def centroid(x: np.ndarray, sr: int) -> float:
    """Power-spectrum centroid (Hz) of a mono or stereo signal."""
    m = x if x.ndim == 1 else x.mean(axis=1)
    s = np.abs(np.fft.rfft(m)) ** 2
    f = np.fft.rfftfreq(m.shape[0], 1.0 / sr)
    return float((f * s).sum() / max(s.sum(), 1e-20))


def decay_s(x: np.ndarray, sr: int, db: float = -40.0) -> float:
    """Time from the peak until the 10 ms energy envelope stays below `db`."""
    m = np.abs(x if x.ndim == 1 else x.max(axis=1))
    e = np.convolve(m ** 2, np.ones(441) / 441, "same")
    lv = 10 * np.log10(e / max(e.max(), 1e-20) + 1e-20)
    pk = int(np.argmax(lv))
    above = np.nonzero(lv[pk:] > db)[0]
    return float(above[-1] / sr) if above.size else 0.0


# ── Fake library ────────────────────────────────────────────────────────────


def _info(sid: str, role: str, kit: str | None, style: str | None, **kw) -> SampleInfo:
    """SampleInfo with dummy provenance fields."""
    base = dict(id=sid, path=sid + ".flac", role=role, kit=kit, style=style, source_pack="fake",
                original_file=sid, licence="CC0", licence_url="", attribution="", source_url="",
                sha256="", sr=SR, channels=2, duration_s=0.5, onset_offset_s=0.0, peak_db=-3.0,
                loudness=-12.0)
    base.update(kw)
    return SampleInfo(**base)


def _drum_audio(role: str, seed: int) -> np.ndarray:
    """Synthetic one-shot with 10 ms of -70 dB noise BEFORE the transient."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(0.5 * SR)) / SR
    if role == "kick":
        body = np.sin(2 * np.pi * (50 * t + 2.0 * (1 - np.exp(-t / 0.02)))) * np.exp(-t / 0.15)
    else:
        body = rng.uniform(-1, 1, t.shape[0]) * np.exp(-t / 0.05)
    pre = rng.uniform(-1, 1, int(0.01 * SR)) * 10 ** (-70 / 20)
    x = np.concatenate([pre, 0.7 * body])
    return np.stack([x, x], axis=1).astype(np.float32)


def _piano_audio(root: int) -> np.ndarray:
    """Decaying harmonic tone at MIDI `root`."""
    f0 = 440.0 * 2 ** ((root - 69) / 12)
    t = np.arange(int(2.0 * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3)) * np.exp(-t / 0.8) * 0.4
    return np.stack([x, x], axis=1).astype(np.float32)


class FakeLibrary:
    """Minimal SampleLibrary stand-in (same method names and return types)."""

    def __init__(self, empty: bool = False):
        self.root = "fake://" + ("empty" if empty else "full")
        self._infos: dict[str, SampleInfo] = {}
        self._audio: dict[str, np.ndarray] = {}
        if empty:
            return
        seed = 0
        for kit in ("fake:a", "fake:b", "fake:c"):
            for role in ("kick", "snare"):
                for v in range(2):
                    sid = f"{kit}/{role}{v}"
                    self._infos[sid] = _info(sid, role, kit, "electronic-909", centroid_hz=100.0 if role == "kick" else 4000.0)
                    self._audio[sid] = _drum_audio(role, seed)
                    seed += 1
        for root in (60, 72):
            sid = f"piano/{root}"
            self._infos[sid] = _info(sid, "pitched", None, "acoustic", family="piano", instrument="fake_piano",
                                     pitch_midi=root, velocity_layer=0, n_velocity_layers=1)
            self._audio[sid] = _piano_audio(root)

    def info(self, sid: str) -> SampleInfo:
        """Record of one sample."""
        return self._infos[sid]

    def list(self, role: str, style: str | None = None) -> list[SampleInfo]:
        """Samples of a role (optionally one style), sorted by id."""
        return [self._infos[k] for k in sorted(self._infos)
                if self._infos[k].role == role and (style is None or self._infos[k].style == style)]

    def kits(self, style: str | None = None) -> dict:
        """{kit: {role: [ids]}} like SampleLibrary.kits."""
        out: dict = {}
        for k in sorted(self._infos):
            s = self._infos[k]
            if s.kit and (style is None or s.style == style):
                out.setdefault(s.kit, {}).setdefault(s.role, []).append(k)
        return out

    def instruments(self, family: str | None = None) -> list[InstrumentInfo]:
        """Pitched instruments like SampleLibrary.instruments."""
        zones = [Zone(s.pitch_midi, 0, s.id) for s in (self._infos[k] for k in sorted(self._infos))
                 if s.role == "pitched" and (family is None or s.family == family)]
        if not zones:
            return []
        return [InstrumentInfo(id="fake_piano", family="piano", source_pack="fake", style="acoustic",
                               licence="CC0", attribution="", n_velocity_layers=1, zones=zones)]

    def load(self, sid: str, sr: int = SR) -> np.ndarray:
        """Audio (read-only float32 (n, 2))."""
        x = self._audio[sid]
        x.setflags(write=False)
        return x
