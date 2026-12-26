"""Live analysis for the viewer's live page (viewer/live.html): audio in, model rows out, frame by frame.

One session at a time. Audio comes either from the browser (microphone, line in, a loopback device, a shared
tab: PCM blocks through `push`) or from the Mac itself (`source="system"`: live/SystemAudio.swift, a Core Audio
tap that hears every app). The chain is the live model's own: StreamingLogMel -> StreamingAGC -> network.
The network has no streaming state here; it is re-run over the last `WINDOW` frames (longer than its receptive
field) and only the new frames are kept, so the rows are those of the offline analysis.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import json
import plistlib
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from gen.pattern.common import CHANNELS, DATA, FPS, RUNS

WINDOW = 1600  # frames, multiple of 8 (74 s; receptive field 59.5 s)
CPU_THREADS = 3
HERE = Path(__file__).resolve().parent
APP = DATA / "live" / "PatternLive.app"
TAPES = DATA / "live" / "recordings"  # the user's own test recordings, never training data
TAPE_S = 720.0
_models: dict[str, tuple] = {}
_lock = threading.Lock()
session: "Session | None" = None


def model_of(run: str) -> tuple:
    """(network, uses AGC) of a run, loaded once."""
    import torch

    from gen.pattern.pattern_model import load_checkpoint

    if run not in _models:
        if "/" in run or not (RUNS / run / "final.pt").exists():
            raise ValueError(f"unknown model {run}")
        torch.set_num_threads(CPU_THREADS)
        model, cfg = load_checkpoint(str(RUNS / run / "final.pt"))
        _models[run] = (model, bool(cfg.get("agc")))
    return _models[run]


def build_app() -> Path:
    """Compiles the system-audio helper into an app bundle (again only when its source changed)."""
    src, exe = HERE / "live" / "SystemAudio.swift", APP / "Contents" / "MacOS" / "PatternLive"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime or b"only while you press Record" not in (APP / "Contents" / "Info.plist").read_bytes():
        exe.parent.mkdir(parents=True, exist_ok=True)
        (APP / "Contents" / "Info.plist").write_bytes(plistlib.dumps({
            "CFBundleIdentifier": "local.pixelmapper-auris.pattern-live", "CFBundleName": "Pattern Live", "CFBundleExecutable": "PatternLive",
            "CFBundlePackageType": "APPL", "LSUIElement": True, "LSMinimumSystemVersion": "14.4",
            "NSAudioCaptureUsageDescription": "Pattern Live listens to the music your Mac plays to show the live analysis. Audio is stored only while you press Record, and only on this Mac."}))
        subprocess.run(["xcrun", "swiftc", "-O", str(src), "-o", str(exe)], check=True, capture_output=True, text=True)
        subprocess.run(["codesign", "--force", "--sign", "-", str(APP)], check=True, capture_output=True)
    return APP


class Session:
    """One running live analysis."""

    def __init__(self, run: str, source: str, rate: int) -> None:
        self.run, self.source = run, source
        model_of(run)
        self.id = f"{time.time():.3f}"
        self.mel_raw = np.zeros((0, 80), np.float32)  # mel power, last WINDOW + 8 frames
        self.mel = np.zeros((0, 80), np.float32)  # the same after the AGC, log
        self.first = 0  # absolute index of self.mel[0], multiple of 8
        self.rows = np.zeros((1 + len(CHANNELS), 0), np.uint8)
        self.queue: list[np.ndarray] = []
        self.error = ""
        self.heard = 0  # samples received
        self.tape: list[np.ndarray] | None = None  # audio of a running recording
        self.tape_start = 0.0
        self.peak = 0.0  # loudest sample since the last poll
        self.compute_ms = 0.0
        self.top = 1.0  # running maximum of the loudness lane
        self.touched = time.time()
        self.stopped = False
        self.server: socket.socket | None = None
        self._rate(rate)
        if source == "system":
            threading.Thread(target=self._system, daemon=True).start()
        threading.Thread(target=self._work, daemon=True).start()

    def _rate(self, rate: int) -> None:
        """(Re)starts the feature chain for an input sample rate."""
        import features

        if not 8000 <= rate <= 192000:
            raise ValueError(f"sample rate {rate}")
        self.rate = rate
        self.logmel, self.agc = features.StreamingLogMel(rate, log=False), features.StreamingAGC()

    def _system(self) -> None:
        """Starts the helper app and reads its samples."""
        try:
            self.server = socket.create_server(("127.0.0.1", 0))
            self.server.settimeout(25)
            subprocess.run(["open", "-n", "-g", str(build_app()), "--args", str(self.server.getsockname()[1])], check=True)
            conn, _ = self.server.accept()
            with conn:
                conn.settimeout(180)  # the first start waits for the user to answer the permission question
                self._rate(int(np.frombuffer(conn.recv(4), np.uint32)[0]))
                rest = b""
                while not self.stopped:
                    data = conn.recv(65536)
                    if not data:
                        break
                    data = rest + data
                    n = len(data) // 4 * 4
                    rest = data[n:]
                    self.push(np.frombuffer(data[:n], np.float32))
        except subprocess.CalledProcessError as exc:
            self.error = f"System audio helper: {(exc.stderr or exc)!s:.300}"
        except (OSError, ValueError, IndexError) as exc:
            if not self.stopped:
                self.error = f"System audio did not start ({exc}). Allow “Pattern Live” in System Settings → Privacy & Security → Screen & System Audio Recording."
        finally:
            if self.server:
                self.server.close()

    def push(self, x: np.ndarray) -> None:
        """Mono samples at the session's rate."""
        if x.size:
            self.peak = max(self.peak, float(np.abs(x).max()))
            if self.tape is not None and self.heard / self.rate - self.tape_start < TAPE_S:
                self.tape.append(x.astype(np.float32))
            self.heard += len(x)
            self.queue.append(np.nan_to_num(x.astype(np.float64)))

    def _work(self) -> None:
        """Audio -> frames -> model rows, about ten times a second."""
        import torch

        from gen.pattern.pattern_model import probabilities

        while not self.stopped and time.time() - self.touched < 30:  # ends when the page is gone
            blocks, self.queue = self.queue, []
            if not blocks:
                time.sleep(0.03)
                continue
            try:
                block = np.concatenate(blocks)
                power = self.logmel.push(block)
                k = power.shape[0]
                if not k:
                    continue
                t0 = time.time()
                model, agc = model_of(self.run)
                self.mel_raw = np.concatenate([self.mel_raw, power])
                self.mel = np.concatenate([self.mel, self.agc.push(power)])
                drop = max(0, (len(self.mel) - WINDOW + 7) // 8 * 8)
                self.mel, self.mel_raw, self.first = self.mel[drop:], self.mel_raw[drop:], self.first + drop
                x = self.mel if agc else np.log1p(self.mel_raw)
                pad = -len(x) % 8  # end padding never changes earlier outputs (causal)
                with torch.no_grad():
                    p = probabilities(model(torch.from_numpy(np.pad(x, ((0, pad), (0, 0))))[None]))[0].numpy()
                new = p[:, len(x) - k : len(x)]
                level = self.mel[-k:].mean(1)
                self.top = max(self.top * 0.9995**k, float(level.max()))
                self.rows = np.concatenate([self.rows, np.round(np.vstack([np.clip(level / self.top, 0, 1)[None], new]) * 255).astype(np.uint8)], 1)
                self.compute_ms = 0.8 * self.compute_ms + 0.2 * (time.time() - t0) * 1000
            except Exception as exc:  # show it on the page, keep the server alive
                self.error = f"{type(exc).__name__}: {exc}"
                self.stopped = True
            time.sleep(0.05)
        self.stop()

    def poll(self, start: int) -> dict:
        """Rows from frame `start` on (base64, channels x frames)."""
        import base64

        self.touched = time.time()
        rows = self.rows[:, max(0, start) :]
        peak, self.peak = self.peak, 0.0
        return {"id": self.id, "start": max(0, start), "frames": rows.shape[1], "rows": base64.b64encode(rows.tobytes()).decode(),
                "peak": round(peak, 4), "ms": round(self.compute_ms), "backlog": round(sum(map(len, self.queue)) / self.rate, 2),
                "error": self.error, "stopped": self.stopped}

    def record(self) -> dict:
        """Starts a recording (at most TAPE_S seconds, kept in memory until it is saved)."""
        self.tape, self.tape_start = [], self.heard / self.rate
        return {"start": self.tape_start}

    def save(self, title: str, taps: list[float]) -> dict:
        """Writes the recording and the user's taps (seconds since the start of the recording) to TAPES; nothing leaves this Mac."""
        import re

        import soundfile as sf

        tape, self.tape = self.tape or [], None
        if not tape:
            raise ValueError("nothing was recorded")
        x = np.concatenate(tape)
        TAPES.mkdir(parents=True, exist_ok=True)
        name = time.strftime("%Y-%m-%d_%H%M%S_") + (re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "song")
        sf.write(TAPES / f"{name}.flac", np.clip(x, -1, 1), self.rate, subtype="PCM_16")
        rows = [round(t, 3) for t in taps if 0 <= t <= len(x) / self.rate]
        (TAPES / f"{name}.json").write_text(json.dumps({"title": title, "seconds": round(len(x) / self.rate, 2), "taps": rows}, indent=1))
        return {"name": name, "seconds": round(len(x) / self.rate), "taps": len(rows)}

    def stop(self) -> None:
        """Ends the session (the helper app quits when its connection closes)."""
        self.stopped = True


def handle(action: str, query: dict, body: bytes) -> dict:
    """API of serve.py: /api/live/<action>."""
    global session
    if action == "start":
        with _lock:
            if session:
                session.stop()
            session = Session(query["run"], query.get("source", "browser"), int(float(query.get("rate", 48000))))
        return {"id": session.id, "fps": FPS, "channels": ["level", *CHANNELS]}
    s = session
    if s is None or query.get("id") != s.id:
        return {"error": "This live session has ended.", "stopped": True}
    if action == "push":
        s.push(np.frombuffer(body[: len(body) // 4 * 4], np.float32))
        return {"ok": True}
    if action == "poll":
        return s.poll(int(query.get("from", 0)))
    if action == "run":
        model_of(query["run"])
        s.run = query["run"]
        return {"ok": True}
    if action == "record":
        return s.record()
    if action == "save":
        d = json.loads(body or b"{}")
        return s.save(str(d.get("title", "")), [float(t) for t in d.get("taps", [])])
    if action == "stop":
        s.stop()
        return {"ok": True}
    raise ValueError(f"unknown action {action}")


def _selftest() -> None:
    """Streaming a recording in small blocks gives the rows of the offline analysis."""
    import features
    import torch

    from gen.pattern.agc import agc_logmel
    from gen.pattern.common import SAMPLES
    from gen.pattern.pattern_model import probabilities

    x, sr = features.load_mono(str(SAMPLES / "02-live-viva-la-vida.wav"))
    x = np.tile(x, 2)  # longer than WINDOW
    run = sys.argv[1] if len(sys.argv) > 1 else "v9.1"
    s = Session(run, "browser", sr)
    for i in range(0, len(x), sr // 5):
        s.push(x[i : i + sr // 5].astype(np.float32))
        while s.queue:
            time.sleep(0.002)
        s.touched = time.time()
    time.sleep(1)
    power = features.audio_to_logmel(x, sr, log=False)
    mel = agc_logmel(np.log1p(power))
    n = s.rows.shape[1]
    model, _ = model_of(run)
    with torch.no_grad():
        p = probabilities(model(torch.from_numpy(np.pad(mel, ((0, -len(mel) % 8), (0, 0))))[None]))[0].numpy()[:, :n]
    d = np.abs(p * 255 - s.rows[1:].astype(float))
    print(json.dumps({"frames": n, "seconds": round(n / FPS), "max_diff_of_255": round(float(d.max()), 1), "mean": round(float(d.mean()), 3),
                      "ms_per_update": round(s.compute_ms), "error": s.error}))


if __name__ == "__main__":
    _selftest()
