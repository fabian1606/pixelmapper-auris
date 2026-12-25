"""Loading the model, analysing files and live audio."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .bars import BarTracker, Beat
from .features import FPS, AutoGain, MelStream
from .network import CueNet

WINDOW = 1600  # frames the network looks at while streaming (74 s; it needs 59.5 s), a multiple of 8


@dataclass
class Event:
    """A moment of change. `size` 0..1: how much of the music changed (not given for sections)."""

    time: float
    type: str
    probability: float
    size: float | None = None


@dataclass
class Analysis:
    """Result of a file. `curves`: name -> one value per frame at `fps`."""

    fps: float
    curves: dict[str, np.ndarray]
    events: list[Event] = field(default_factory=list)
    beats: list[Beat] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Plain numbers, for JSON."""
        return {"fps": self.fps, "curves": {k: np.round(v, 4).tolist() for k, v in self.curves.items()},
                "events": [vars(e) for e in self.events], "beats": [vars(b) for b in self.beats]}


class EventPicker:
    """Peaks of one curve as they can be delivered live: a peak is sure one frame later, then the curve must fall below `fall` of
    its height before the next event (one hump = one event), at least `gap` seconds apart."""

    def __init__(self, threshold: float, fall: float, gap: float) -> None:
        self.threshold, self.fall, self.gap = threshold, fall, int(round(gap * FPS))
        self.t, self.last, self.armed, self.top = 0, -10**9, True, 0.0
        self.two = self.one = -np.inf  # the values two frames and one frame ago

    def push(self, value: float) -> float | None:
        """Next value -> height of the peak that has just been confirmed, if any."""
        out, c = None, self.one
        if self.t > 0:
            if not self.armed:
                self.top = max(self.top, c)
                self.armed = c < self.fall * self.top
            if self.armed and c >= self.threshold and c > value and c >= self.two and self.t - self.last >= self.gap:
                out, self.last, self.armed, self.top = c, self.t, not self.fall, c
        self.two, self.one, self.t = c, value, self.t + 1
        return out


class CueModel:
    """The trained model with its settings."""

    def __init__(self, net: CueNet, config: dict, device: str = "cpu") -> None:
        self.net, self.config, self.device = net.to(device).eval(), config, device
        self.channels: list[str] = config["channels"]

    @classmethod
    def load(cls, folder: str | Path, device: str = "cpu") -> "CueModel":
        """From a folder with config.json and model.safetensors."""
        from safetensors.torch import load_file

        config = json.loads((Path(folder) / "config.json").read_text())
        net = CueNet(config)
        net.load_state_dict(load_file(str(Path(folder) / "model.safetensors")))
        return cls(net, config, device)

    @torch.no_grad()
    def probabilities(self, mel: np.ndarray) -> np.ndarray:
        """Normalised log mel (T, 80) -> (channels, T). Padding at the end never changes earlier values."""
        padded = np.pad(mel, ((0, -len(mel) % 8), (0, 0)))
        return self.net(torch.from_numpy(padded)[None].to(self.device))[0, :, : len(mel)].cpu().numpy()

    def analyze(self, audio: str | Path | np.ndarray, rate: int | None = None) -> Analysis:
        """A file, or mono samples with their sample rate."""
        if not isinstance(audio, np.ndarray):
            import soundfile as sf

            samples, rate = sf.read(str(audio), dtype="float64", always_2d=True)
            audio = samples.mean(axis=1)
        if rate is None:
            raise ValueError("samples need their sample rate")
        mel = MelStream(int(rate))
        p = self.probabilities(AutoGain().push(np.concatenate([mel.push(audio), mel.flush()])))
        reader = Reader(self)
        events, beats = reader.push(p)
        return Analysis(FPS, {name: p[i] for i, name in enumerate(self.channels)}, events, beats)

    def stream(self, rate: int) -> "Stream":
        """Live audio: `stream.push(samples)`."""
        return Stream(self, rate)


class Reader:
    """Turns rows of probabilities into events and beats, frame by frame."""

    def __init__(self, model: CueModel) -> None:
        c = model.config
        self.index = {n: i for i, n in enumerate(model.channels)}
        self.pickers = {n: EventPicker(t, c["fall"] if n != "section" else 0.0, c["gap"].get(n, 1.0)) for n, t in c["thresholds"].items()}
        self.tracker, self.frame, self.before = BarTracker(FPS), 0, np.zeros(len(model.channels))

    def push(self, p: np.ndarray) -> tuple[list[Event], list[Beat]]:
        """(channels, k) new frames -> what happened in them. An event carries the time at which it was known."""
        events, beats = [], []
        for k in range(p.shape[1]):
            for name, picker in self.pickers.items():
                height = picker.push(float(p[self.index[name], k]))
                if height is not None:
                    size = self.index.get(f"size.{name}")
                    events.append(Event(self.frame / FPS, name, float(height), None if size is None else float(self.before[size])))
            beat = self.tracker.push(float(p[self.index["beat"], k]), float(p[self.index["downbeat"], k]))
            if beat:
                beats.append(beat)
            self.before, self.frame = p[:, k], self.frame + 1
        return events, beats


class Stream:
    """Live analysis. Gives the same numbers as `analyze`: the network is run again over the last 74 s on every call, so push
    blocks of about 100 ms (an update takes about 40 ms on four laptop cores, 70 ms on one)."""

    def __init__(self, model: CueModel, rate: int) -> None:
        self.model, self.mel, self.gain, self.reader = model, MelStream(rate), AutoGain(), Reader(model)
        self.past = np.zeros((0, 80), np.float32)

    def push(self, samples: np.ndarray) -> Analysis:
        """New mono samples (-1..1) -> curves of the new frames, new events, new beats."""
        new = self.gain.push(self.mel.push(samples))
        k = len(new)
        if not k:
            return Analysis(FPS, {n: np.zeros(0, np.float32) for n in self.model.channels})
        self.past = np.concatenate([self.past, new])
        drop = max(0, (len(self.past) - WINDOW + 7) // 8 * 8)  # whole blocks: the slow trunk counts in eights
        self.past = self.past[drop:]
        p = self.model.probabilities(self.past)[:, -k:]
        events, beats = self.reader.push(p)
        return Analysis(FPS, {n: p[i] for i, n in enumerate(self.model.channels)}, events, beats)
