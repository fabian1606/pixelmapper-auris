"""Tests of the model, data, augmentation, losses, metrics and a
tiny end-to-end training run on a synthetic cache.

Run (no pytest needed; pytest also works if installed):
    data/.tools/venv/bin/python src/training/train/test_model.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from augment import AugmentConfig, MicAugment, resample_time  # noqa: E402
from data import ChunkSampler, iter_full_tracks, load_cache, state_class_weights  # noqa: E402
from losses import LiveLoss, soft_boundary, widen_events  # noqa: E402
from metrics import MetricAccumulator, match_events, pick_peaks  # noqa: E402
from model import SIZES, build_model, count_parameters  # noqa: E402

FPS = 22050 / 1024

# ── Synthetic cache (same format as build_dataset.py) ────────────────────────


def write_synthetic_cache(out_dir: Path, n_tracks: int = 12, seed: int = 0, min_len: int = 1500,
                          max_len: int = 3000) -> list[str]:
    """Writes `n_tracks` fake tracks + splits.json: a click on every beat
    (louder on downbeats), a groove/breakdown/buildup/drop form with labels
    following CONTRACT.md. Returns the track names."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(n_tracks):
        t = int(rng.integers(min_len, max_len))
        bpm = float(rng.uniform(100, 140))
        beat_frames = np.arange(int(rng.integers(0, 10)), t, 60.0 / bpm * FPS)
        beat = np.zeros(t, np.uint8)
        down = np.zeros(t, np.uint8)
        bf = np.round(beat_frames).astype(int)
        bf = bf[bf < t]
        beat[bf] = 1
        down[bf[::4]] = 1
        power = rng.random((t, 80)).astype(np.float32) * 0.05
        power[bf, :20] += 5.0
        power[bf[::4], :10] += 10.0
        # Sections: groove, breakdown, buildup, drop, groove.
        cuts = np.sort(rng.choice(np.arange(200, t - 200), 4, replace=False))
        state = np.zeros(t, np.uint8)
        segs = [0, 1, 2, 3, 0]
        edges = [0, *cuts.tolist(), t]
        boundary = np.zeros(t, np.uint8)
        for k, s in enumerate(segs):
            state[edges[k] : edges[k + 1]] = s
            if k > 0:
                boundary[edges[k]] = 1
        tension = np.zeros(t, np.float32)
        btd = -np.ones(t, np.float32)
        b0, b1 = edges[2], edges[3]
        tension[b0:b1] = np.linspace(0, 1, b1 - b0)
        bar = 4 * 60 / bpm * FPS
        btd[b0:b1] = np.minimum((b1 - np.arange(b0, b1)) / bar, 16.0)
        power[b0:b1] *= np.linspace(0.5, 2.0, b1 - b0)[:, None]
        power[edges[3] : edges[4], :8] += 3.0  # bass-heavy drop
        power[edges[1] : edges[2]] *= 0.2  # quiet breakdown
        energy = np.clip(np.log1p(power[:, :20].mean(1)) / 3, 0, 1).astype(np.float32)
        name = f"synth{i:03d}"
        np.savez(out_dir / f"{name}.npz", mel=np.log1p(power).astype(np.float16), beat=beat, downbeat=down,
                 boundary=boundary, state=state, tension=tension, bars_to_drop=btd, energy=energy,
                 fps=np.float64(FPS), bpm=np.float64(bpm), track=np.str_(name), genre=np.str_("synth"))
        names.append(name)
    n_val = max(1, n_tracks // 6)
    splits = {"train": names[: -2 * n_val], "val": names[-2 * n_val : -n_val], "test": names[-n_val:]}
    (out_dir / "splits.json").write_text(json.dumps(splits))
    return names


# ── Model tests ──────────────────────────────────────────────────────────────


def test_param_counts() -> None:
    """Sizes stay near their targets (0.1 / 0.3 / 0.9 M)."""
    targets = {"tiny": 0.1e6, "small": 0.3e6, "base": 0.9e6}
    for size, target in targets.items():
        n = count_parameters(build_model(size))
        assert 0.7 * target < n < 1.3 * target, (size, n)


def test_output_shapes() -> None:
    """Forward returns all heads with per-frame shapes and valid ranges."""
    m = build_model("tiny").eval()
    out = m(torch.randn(2, 100, 80).abs())
    for k in ("beat", "downbeat", "boundary", "tension", "energy", "bars_to_drop"):
        assert out[k].shape == (2, 100), k
    assert out["state"].shape == (2, 100, 5)
    assert 0 <= out["tension"].min() and out["tension"].max() <= 1
    assert 0 <= out["bars_to_drop"].min() and out["bars_to_drop"].max() <= 16


def test_causality() -> None:
    """Changing future frames never changes past outputs (all sizes)."""
    torch.manual_seed(0)
    for size in SIZES:
        m = build_model(size).eval()
        x = torch.randn(1, 600, 80).abs()
        y = x.clone()
        cut = 333  # deliberately not block aligned
        y[:, cut:] = torch.randn_like(y[:, cut:]).abs() * 5
        with torch.no_grad():
            a, b = m(x), m(y)
        for k in a:
            diff = (a[k][:, :cut] - b[k][:, :cut]).abs().max().item()
            assert diff == 0.0, (size, k, diff)
            assert (a[k][:, cut:] - b[k][:, cut:]).abs().max().item() > 0, (size, k, "future ignored?")


def test_receptive_field() -> None:
    """Empirical receptive field (gradient support) equals the analytic one."""
    m = build_model("tiny").eval()
    rf = m.receptive_field()
    t = rf + 200
    worst = 0
    # Check the output frames whose slow-block phase gives the longest reach.
    for t_out in range(t - 16, t):
        x = torch.randn(1, t, 80).abs().requires_grad_(True)
        out = m(x)
        out["state"][0, t_out].sum().backward()
        g = x.grad[0].abs().sum(1)
        nz = torch.nonzero(g > 0)[:, 0]
        worst = max(worst, t_out - int(nz.min()) + 1)
    assert worst == rf, (worst, rf)


def test_streaming_equivalence() -> None:
    """Chunked streaming with carried state == one-shot inference, for
    irregular chunk sizes (incl. 1-frame steps and unaligned chunks)."""
    torch.manual_seed(1)
    for size in ("tiny", "small"):
        m = build_model(size).eval()
        x = torch.randn(2, 700, 80).abs()
        with torch.no_grad():
            full = m(x)
            state, outs, pos = None, [], 0
            sizes = [1, 1, 5, 7, 8, 13, 64, 1, 3, 200, 37]
            while pos < x.shape[1]:
                n = sizes[len(outs) % len(sizes)]
                o, state = m(x[:, pos : pos + n], state, return_state=True)
                outs.append(o)
                pos += n
        for k in full:
            cat = torch.cat([o[k] for o in outs], dim=1)
            diff = (cat - full[k]).abs().max().item()
            assert diff < 1e-4, (size, k, diff)


def stream_infer(model: torch.nn.Module, x: torch.Tensor, chunk: int) -> dict[str, torch.Tensor]:
    """Streaming-equivalence helper: runs `x` (B, T, 80) through the model in
    chunks of `chunk` frames with carried state and concatenates the outputs.
    Equal to `model(x)` (see test_streaming_equivalence)."""
    state, outs = None, []
    with torch.no_grad():
        for pos in range(0, x.shape[1], chunk):
            o, state = model(x[:, pos : pos + chunk], state, return_state=True)
            outs.append(o)
    return {k: torch.cat([o[k] for o in outs], dim=1) for k in outs[0]}


# ── Augmentation / losses / metrics ──────────────────────────────────────────


def test_augment() -> None:
    """Augmentation keeps shape, finiteness and non-negativity."""
    torch.manual_seed(2)
    x = torch.log1p(torch.rand(4, 300, 80) * 10)
    aug = MicAugment(AugmentConfig(prob=1.0))
    y = aug(x)
    assert y.shape == x.shape and torch.isfinite(y).all() and (y >= 0).all()
    assert (y - x).abs().mean() > 0.01
    off = MicAugment(AugmentConfig(enabled=False))
    assert torch.equal(off(x), x)


def test_tempo_resample() -> None:
    """Tempo resampling keeps every event exactly once and the -1 mask."""
    b = {"mel": torch.rand(2, 1080, 80), "beat": torch.zeros(2, 1080, dtype=torch.uint8),
         "state": torch.zeros(2, 1080, dtype=torch.long), "bars_to_drop": -torch.ones(2, 1080),
         "tension": torch.zeros(2, 1080)}
    b["beat"][:, ::10] = 1
    b["bars_to_drop"][:, 500:600] = 3.0
    out = resample_time(b, 1000)
    assert out["mel"].shape == (2, 1000, 80)
    assert int(out["beat"].sum()) == int(b["beat"].sum())
    assert ((out["bars_to_drop"] == -1) | (out["bars_to_drop"] >= 0)).all()


def test_loss_targets() -> None:
    """Label widening and soft boundaries have the documented shape."""
    y = torch.zeros(1, 20)
    y[0, 10] = 1
    w = widen_events(y, 0.5)[0]
    assert w[10] == 1 and w[9] == 0.5 and w[11] == 0.5 and w[8] == 0
    s = soft_boundary(y, 5.0, 11)[0]
    assert s[10] == 1 and 0 < s[0] < s[5] < 1


def test_metrics() -> None:
    """Perfect predictions score 1; matching respects the tolerance."""
    assert len(match_events(np.array([10, 20]), np.array([12, 40]), 2)) == 1
    p = np.zeros(100)
    p[[10, 30, 50]] = 1.0
    assert pick_peaks(p, 0.5, 5).tolist() == [10, 30, 50]
    t = 400
    ref = {"beat": np.zeros(t), "downbeat": np.zeros(t), "boundary": np.zeros(t),
           "state": np.zeros(t, np.int64), "tension": np.zeros(t, np.float32),
           "energy": np.full(t, 0.5, np.float32), "bars_to_drop": -np.ones(t, np.float32)}
    ref["beat"][::10] = 1
    ref["downbeat"][::40] = 1
    ref["boundary"][200] = 1
    ref["state"][200:] = 3
    pred = {"beat": ref["beat"].astype(float), "downbeat": ref["downbeat"].astype(float),
            "boundary": ref["boundary"].astype(float), "state": np.eye(5)[ref["state"]],
            "tension": ref["tension"], "energy": ref["energy"], "bars_to_drop": ref["bars_to_drop"]}
    acc = MetricAccumulator()
    acc.add_track(pred, ref, bpm=120)
    r = acc.result()
    for k in ("beat_f", "downbeat_f", "boundary_f_3s", "drop_f", "bar_phase_acc"):
        assert abs(r[k] - 1.0) < 1e-9, (k, r[k])
    assert r["energy_mae"] == 0.0


# ── End to end on a synthetic cache ──────────────────────────────────────────


def test_data_and_train_smoke() -> None:
    """Synthetic cache -> loader -> loss -> backward; then train.py for a few
    steps writes best.pt, last.pt, metrics.jsonl and the test report, and
    --resume continues."""
    import train  # local module

    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "cache"
        write_synthetic_cache(cache, n_tracks=12)
        # A corrupt file must be skipped, not crash.
        (cache / "broken.npz").write_bytes(b"not a zip")
        tracks, splits = load_cache(cache)
        assert len(tracks) == 12 and "broken" not in tracks
        train_tracks = [tracks[n] for n in splits["train"]]
        sw = state_class_weights(train_tracks, cache)
        assert sw.shape == (5,)
        sampler = ChunkSampler(train_tracks, batch_size=3, min_len=256, max_len=512, seed=0)
        batch = sampler.sample(torch.device("cpu"))
        assert batch["mel"].shape[1] % 8 == 0 and batch["beat"].shape == batch["mel"].shape[:2]
        model = build_model("tiny")
        out = model(MicAugment()(batch["mel"]))
        loss, parts = LiveLoss(state_weights=torch.from_numpy(sw))(out, batch)
        loss.backward()
        assert torch.isfinite(loss) and set(parts) >= {"beat", "state", "bars_to_drop"}
        groups = list(iter_full_tracks([tracks[n] for n in splits["val"]], torch.device("cpu"), 2))
        assert groups and groups[0][1].shape[1] % 8 == 0

        runs = Path(tmp) / "runs"
        common = ["--size", "tiny", "--cache", str(cache), "--runs", str(runs), "--name", "smoke",
                  "--batch-size", "2", "--min-len", "256", "--max-len", "512", "--steps-per-epoch", "3",
                  "--device", "cpu", "--log-every", "0"]
        assert train.main([*common, "--epochs", "2"]) == 0
        run = runs / "smoke"
        for f in ("best.pt", "last.pt", "metrics.jsonl", "test_report.json", "test_report.md"):
            assert (run / f).exists(), f
        assert len((run / "metrics.jsonl").read_text().splitlines()) == 2
        assert train.main([*common, "--epochs", "3", "--resume"]) == 0
        assert len((run / "metrics.jsonl").read_text().splitlines()) == 3
        ck = torch.load(run / "best.pt", weights_only=False)
        assert set(ck) == {"model", "config", "metrics"}
        # Missing cache must not crash.
        assert train.main(["--cache", str(Path(tmp) / "nothing"), "--runs", str(runs), "--device", "cpu"]) == 1


# ── Runner ───────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)")
        except Exception as exc:  # report and continue
            failed += 1
            import traceback

            traceback.print_exc()
            print(f"FAIL {name}: {exc!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
