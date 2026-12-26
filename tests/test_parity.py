"""The released package gives the same numbers as the training code, and live audio gives the same numbers as a file.

Needs the training data folder (`data`) for the checkpoint of the run; skipped without it. The bar tracker is compared with the
TypeScript tracker that all published beat numbers were measured with, so `bun` must be installed for that one.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "training")]
os.environ.setdefault("PATTERN_SET", "v4")

from pixelmapper_auris import BarTracker, Auris  # noqa: E402
from pixelmapper_auris.features import FPS, AutoGain, MelStream, mel_filterbank  # noqa: E402

RUN = ROOT / "data" / "gen" / "pattern" / "runs" / "v9.1" / "final.pt"
needs_run = pytest.mark.skipif(not RUN.exists() or not (ROOT / "model" / "model.safetensors").exists(), reason="no trained run")


def song(seconds: float = 100, rate: int = 44100) -> np.ndarray:
    """A made-up loop with kick, noise and a tone, quiet at first; a change of pattern after 60 s."""
    rng, t = np.random.default_rng(0), np.arange(int(seconds * rate)) / rate
    beat = (t * 2) % 1
    x = np.sin(2 * np.pi * 55 * t) * np.exp(-beat * 9) + 0.2 * rng.normal(size=t.size) * np.exp(-((t * 4) % 1) * 20)
    x += 0.2 * np.sin(2 * np.pi * np.where((t // 2) % 2 == 0, 220, 330) * t) * (t > 60)
    return 0.1 * x * np.where(t < 10, 0.1, 1)


def test_features_equal_the_training_code():
    import gen.pattern.common  # noqa: F401  (puts train/ on sys.path)
    import features

    np.testing.assert_allclose(mel_filterbank(), features.mel_filterbank(), atol=1e-8)
    x = song(12)
    for rate in (44100, 48000, 22050):
        m = MelStream(rate)
        mine = np.concatenate([m.push(x), m.flush()])
        theirs = features.audio_to_logmel(x, rate, log=False)
        np.testing.assert_allclose(mine, theirs, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(AutoGain().push(mine), features.StreamingAGC().push(theirs), atol=1e-4)


@needs_run
def test_network_equals_the_training_code():
    from gen.pattern.pattern_model import load_checkpoint, probabilities

    m = MelStream(44100)
    mel = AutoGain().push(m.push(song(80)))
    mel = mel[: len(mel) // 8 * 8]
    net, _ = load_checkpoint(str(RUN))
    with torch.no_grad():
        theirs = probabilities(net(torch.from_numpy(mel)[None]))[0].numpy()
    np.testing.assert_allclose(Auris.load(ROOT / "model").probabilities(mel), theirs, atol=2e-5)


@needs_run
def test_events_equal_the_training_code():
    from gen.pattern.decode import FALL, stream_events

    model = Auris.load(ROOT / "model")
    r = model.analyze(song(), 44100)
    thr = model.config["thresholds"]
    for name, t in thr.items():
        low = min(t, float(np.quantile(r.curves[name], 0.97)))  # low enough to see events on a made-up loop
        want = stream_events(r.curves[name], low, 2.0 if name == "section" else 1.0, 0.0 if name == "section" else FALL)[0]
        model.config["thresholds"] = {name: low}
        from pixelmapper_auris.analyzer import Reader

        got = Reader(model).push(np.stack([r.curves[c] for c in model.channels]))[0]
        assert [round(e.time * FPS) for e in got] == want.tolist(), name
        model.config["thresholds"] = thr


@needs_run
def test_live_equals_file_and_never_changes():
    model, x = Auris.load(ROOT / "model"), song(90)
    whole, live = model.analyze(x, 44100), model.stream(44100)
    parts = [live.push(x[i : i + 9000]) for i in range(0, len(x), 9000)]
    tension = np.concatenate([p.curves["tension"] for p in parts])
    np.testing.assert_allclose(tension, whole.curves["tension"][: len(tension)], atol=3e-3)
    beats = [b for p in parts for b in p.beats]
    assert [(round(b.time, 3), b.in_bar) for b in beats[:-1]] == [(round(b.time, 3), b.in_bar) for b in whole.beats[: len(beats) - 1]]


def test_tracker_counts_a_steady_song():
    fps, t = FPS, np.arange(int(40 * FPS)) / FPS
    near = lambda period: np.exp(-0.5 * (((t + period / 2) % period - period / 2) * fps / 0.7) ** 2)  # noqa: E731
    tracker = BarTracker(fps)
    beats = [b for x, y in zip(near(0.5), near(2.0)) if (b := tracker.push(float(x), float(y)))]
    late = [b for b in beats if b.time > 10]
    assert abs(np.median(np.diff([b.time for b in late])) - 0.5) < 0.01
    assert all(abs((b.time - (b.in_bar - 1) * 0.5 + 1) % 2 - 1) < 0.06 for b in late)


@pytest.mark.skipif(not shutil.which("bun"), reason="bun is not installed")
@needs_run
def test_tracker_equals_the_viewer(tmp_path):
    preds = sorted((ROOT / "data" / "gen" / "pattern" / "real" / "pred" / "v9.1").glob("*.npz"))[::24]
    assert preds
    rows = {}
    for p in preds:
        with np.load(p) as z:
            rows[p.stem] = z["prob"][:2].astype(int).tolist()
    (tmp_path / "in.json").write_text(json.dumps(rows))
    ts = ROOT / "src" / "training" / "gen" / "pattern" / "viewer" / "src" / "bar_tracker"
    (tmp_path / "run.ts").write_text(f"""import {{ trackBars }} from '{ts}';
const s = await Bun.file('{tmp_path}/in.json').json(); const o: any = {{}};
for (const k in s) o[k] = trackBars({{ beat: Uint8Array.from(s[k][0]), downbeat: Uint8Array.from(s[k][1]) }}, 22050 / 1024);
await Bun.write('{tmp_path}/out.json', JSON.stringify(o));""")
    subprocess.run(["bun", str(tmp_path / "run.ts")], check=True)
    for name, want in json.loads((tmp_path / "out.json").read_text()).items():
        tracker = BarTracker(FPS)
        got = [b for x, y in zip(*rows[name]) if (b := tracker.push(x / 255, y / 255))]
        assert len(got) == len(want), name
        assert all(abs(a.time - b["t"]) < 1e-6 and (a.in_bar, a.bar, a.meter) == (b["inBar"], b["bar"], b["meter"]) for a, b in zip(got, want)), name
