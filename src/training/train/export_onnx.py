"""Exports a trained live model to ONNX and verifies it.

Two graphs are written to data/train/runs/<name>/:

  model.onnx       one-shot / offline graph: input `mel` (1, T, 80) log1p mel,
                   dynamic T >= 8 (the export traces model.forward's
                   "at least one slow block" branch), zero initial state
                   (= `model(x)`); outputs
                   beat, downbeat, boundary (logits, (1, T)), state (logits,
                   (1, T, 5)), tension, energy (0..1), bars_to_drop (bars)
  model-step.onnx  live graph, ONE frame per call with explicit state
                   tensors of fixed shape (no dynamic shapes, no control
                   flow): inputs `mel` (1, 1, 80), `count` (1,) frames already
                   in the current 8-frame slow block, `pool_sum` (1, Cf, 1),
                   `last_slow` (1, Cs, 1) and one `st_<layer>` buffer per
                   causal conv; outputs the same heads for that frame plus
                   `<input>_out` for every state input. The slow trunk is
                   evaluated every frame and its result / buffers are only
                   committed (Where) when the block completes, which keeps the
                   graph static; equal to model.forward's sample-and-hold.

Verification: onnxruntime vs PyTorch on a real recording (one-shot graph over
the whole file, step graph frame by frame over the first frames), single
thread CPU real-time factors, file sizes, and optionally a `tract` load/run
check (`--tract <path to tract CLI>`).

Ops used: Conv, BatchNormalization (folded by runtimes), Elu, MaxPool,
Concat, Reshape, ReduceMean, Gather, Sigmoid, Add/Mul/Div, Where, Greater
(step graph); opset 17.

Usage (repo root):
  PY=data/.tools/venv/bin/python
  $PY src/training/train/export_onnx.py --run small-v1
  $PY src/training/train/export_onnx.py --run rand-tiny --random tiny   # pipeline test
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as fx  # noqa: E402
from eval_recordings import load_run  # noqa: E402
from model import HEAD_LAYOUT, SLOW_FACTOR, split_heads  # noqa: E402

# ── Constants ────────────────────────────────────────────────────────────────

OPSET = 17
HEAD_NAMES = [name for name, _ in HEAD_LAYOUT]  # beat, downbeat, boundary, state, tension, energy, bars_to_drop
DEFAULT_WAV = os.path.join(fx.RECORDINGS, "01-techno.wav")


# ── Wrappers ─────────────────────────────────────────────────────────────────


class OneShot(nn.Module):
    """model(x) with the head dict flattened to a tuple (ONNX outputs)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model(mel)
        return tuple(out[k] for k in HEAD_NAMES)


def state_layout(model: nn.Module) -> list[tuple[str, tuple[int, ...]]]:
    """Names and shapes of the per-layer conv buffers of the streaming state
    (read from a short streaming run, so it follows model.py)."""
    with torch.no_grad():
        _, st = model(torch.zeros(1, SLOW_FACTOR, 80), return_state=True)
    skip = {"pool", "last_slow", "frame"}
    return [(k, tuple(v.shape)) for k, v in st.items() if k not in skip]


def onnx_name(key: str) -> str:
    """State key -> ONNX input name (`fast.3` -> `st_fast_3`)."""
    return "st_" + key.replace(".", "_")


class FrameStep(nn.Module):
    """One frame of the model with explicit, fixed-shape state (see module
    docstring). Mirrors LiveNet.forward using its submodules; verified
    against model.forward in `verify_step`."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.keys = [k for k, _ in state_layout(model)]
        self.slow_keys = [k for k in self.keys if k.startswith("slow.")]

    def forward(self, mel, count, pool_sum, last_slow, *buffers):  # noqa: ANN001, ANN201
        m = self.model
        state = dict(zip(self.keys, buffers))
        new: dict = {}
        # Fast path (frame rate): stem + fast TCN.
        h = m.stem(mel.transpose(1, 2), state, new)
        for blk in m.fast:
            h = blk(h, state, new)
        # Slow path: block sum; when this frame completes the block, the slow
        # TCN output and its buffers are committed, otherwise held.
        psum = pool_sum + h
        complete = (count + 1.0) > (SLOW_FACTOR - 0.5)  # (1,) bool
        cb = complete.view(1, 1, 1)
        s = F.elu(m.slow_in(psum / SLOW_FACTOR))
        for blk in m.slow:
            s = blk(s, state, new)
        last = torch.where(cb, s, last_slow)
        for k in self.slow_keys:
            c4 = cb.view([1] * new[k].dim())
            new[k] = torch.where(c4, new[k], state[k])
        pool_out = torch.where(cb, torch.zeros_like(psum), psum)
        count_out = torch.where(complete, torch.zeros_like(count), count + 1.0)
        # Heads (same as LiveNet.forward).
        z = torch.cat([h, last], dim=1)
        heads = split_heads(m.head_out(F.elu(m.head_hidden(z))))
        return (*[heads[k] for k in HEAD_NAMES], count_out, pool_out, last, *[new[k] for k in self.keys])


def step_inputs(model: nn.Module) -> tuple[list[str], list[torch.Tensor]]:
    """Input names and zero initial values of the step graph."""
    cf = model.cfg.fast_channels
    cs = model.cfg.slow_channels
    names = ["mel", "count", "pool_sum", "last_slow"]
    vals = [torch.zeros(1, 1, 80), torch.zeros(1), torch.zeros(1, cf, 1), torch.zeros(1, cs, 1)]
    for k, shape in state_layout(model):
        names.append(onnx_name(k))
        vals.append(torch.zeros(shape))
    return names, vals


# ── Export ───────────────────────────────────────────────────────────────────


def export(module: nn.Module, args: tuple, path: str, in_names: list[str], out_names: list[str], dynamic_t: bool) -> None:
    """torch.onnx.export with the TorchScript exporter (stable op set for
    tract); falls back to the dynamo exporter if that is unavailable."""
    dyn = {"mel": {1: "T"}, **{n: {1: "T"} for n in out_names}} if dynamic_t else None
    try:
        torch.onnx.export(module, args, path, input_names=in_names, output_names=out_names,
                          dynamic_axes=dyn, opset_version=OPSET, do_constant_folding=True, dynamo=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[export] TorchScript exporter failed ({exc}); trying dynamo")
        shapes = ({1: torch.export.Dim("T", min=1, max=1 << 20)},) if dynamic_t else None
        torch.onnx.export(module, args, path, input_names=in_names, output_names=out_names,
                          dynamic_shapes=shapes, opset_version=OPSET, dynamo=True)


def ort_session(path: str):  # noqa: ANN201
    """Single-threaded onnxruntime CPU session."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


# ── Verification ─────────────────────────────────────────────────────────────


@torch.no_grad()
def verify_oneshot(model: nn.Module, path: str, mel: np.ndarray) -> dict:
    """ORT one-shot vs PyTorch on the whole recording; RTF single thread."""
    sess = ort_session(path)
    ref = model(torch.from_numpy(mel)[None])
    t0 = time.perf_counter()
    out = sess.run(HEAD_NAMES, {"mel": mel[None]})
    dt = time.perf_counter() - t0
    diff = max(float(np.max(np.abs(o - ref[k].numpy()))) for o, k in zip(out, HEAD_NAMES))
    return {"maxdiff": diff, "rtf": dt / (len(mel) / fx.FPS), "seconds": dt}


@torch.no_grad()
def verify_step(model: nn.Module, step: FrameStep, path: str, mel: np.ndarray, n_frames: int) -> dict:
    """Step graph frame by frame (ORT and the PyTorch wrapper) vs the
    one-shot PyTorch model; per-frame latency / RTF single thread."""
    n = min(n_frames, len(mel))
    ref = model(torch.from_numpy(mel[:n])[None])
    sess = ort_session(path)
    in_names, vals = step_inputs(model)
    out_names = [o.name for o in sess.get_outputs()]
    feed = {k: v.numpy() for k, v in zip(in_names, vals)}
    tvals = list(vals)
    ort_out = {k: [] for k in HEAD_NAMES}
    pt_out = {k: [] for k in HEAD_NAMES}
    t_ort = 0.0
    nh = len(HEAD_NAMES)
    for i in range(n):
        frame = mel[i : i + 1][None]
        feed["mel"] = frame
        t0 = time.perf_counter()
        res = sess.run(out_names, feed)
        t_ort += time.perf_counter() - t0
        for k, r in zip(HEAD_NAMES, res[:nh]):
            ort_out[k].append(r)
        for name, r in zip(in_names[1:], res[nh:]):
            feed[name] = r  # state outputs follow the heads in input order
        # PyTorch wrapper (checks the wrapper itself, independent of ORT).
        tvals[0] = torch.from_numpy(frame)
        pres = step(*tvals)
        for k, r in zip(HEAD_NAMES, pres[:nh]):
            pt_out[k].append(r.numpy())
        tvals[1:] = list(pres[nh:])
    d_ort = max(float(np.max(np.abs(np.concatenate(ort_out[k], axis=1) - ref[k].numpy()))) for k in HEAD_NAMES)
    d_pt = max(float(np.max(np.abs(np.concatenate(pt_out[k], axis=1) - ref[k].numpy()))) for k in HEAD_NAMES)
    per_frame = t_ort / n
    return {"frames": n, "maxdiff_ort": d_ort, "maxdiff_torch_wrapper": d_pt,
            "ms_per_frame": 1000 * per_frame, "rtf": per_frame * fx.FPS}


def tract_check(tract: str, path: str, extra: list[str]) -> str:
    """Loads, optimises and runs a graph with the tract CLI (random input);
    `extra` sets the input fact or the T symbol. Returns a status line."""
    cmd = [tract, path, *extra, "-O", "run", "--allow-random-input"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"tract failed to start: {exc}"
    if r.returncode == 0:
        return "tract OK (load + optimise + run)"
    return "tract FAILED: " + (r.stderr.strip().splitlines() or ["?"])[-1][:300]


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name (data/train/runs/<name>)")
    ap.add_argument("--random", metavar="SIZE", help="randomly initialised model of SIZE (pipeline test)")
    ap.add_argument("--wav", default=DEFAULT_WAV, help="recording used for the verification")
    ap.add_argument("--step-frames", type=int, default=1500, help="frames checked with the step graph")
    ap.add_argument("--tract", default=os.environ.get("TRACT") or shutil.which("tract"), help="tract CLI for a load/run check")
    args = ap.parse_args()

    torch.set_num_threads(1)
    model, _, run_dir = load_run(args.run, args.random)
    mel = fx.wav_to_logmel(args.wav, "auto").astype(np.float32)
    print(f"[export] run {args.run}: {sum(p.numel() for p in model.parameters()):,} params; "
          f"verification on {os.path.basename(args.wav)} ({len(mel)} frames, AGC features)")

    # One-shot graph, dynamic T.
    one_path = os.path.join(run_dir, "model.onnx")
    export(OneShot(model).eval(), (torch.from_numpy(mel[:256])[None],), one_path, ["mel"], HEAD_NAMES, True)
    one = verify_oneshot(model, one_path, mel)

    # Step graph, fixed shapes.
    step = FrameStep(model).eval()
    in_names, vals = step_inputs(model)
    out_names = HEAD_NAMES + [f"{n}_out" for n in in_names[1:]]
    step_path = os.path.join(run_dir, "model-step.onnx")
    export(step, tuple(vals), step_path, in_names, out_names, False)
    st = verify_step(model, step, step_path, mel, args.step_frames)

    lines = [
        f"model.onnx       {os.path.getsize(one_path) / 1024:.0f} KiB  ORT vs PyTorch max |diff| {one['maxdiff']:.2e} "
        f"over {len(mel)} frames; single-thread RTF {one['rtf']:.4f} ({one['seconds']:.2f} s for {len(mel) / fx.FPS:.0f} s audio)",
        f"model-step.onnx  {os.path.getsize(step_path) / 1024:.0f} KiB  ORT step vs PyTorch one-shot max |diff| {st['maxdiff_ort']:.2e} "
        f"(wrapper {st['maxdiff_torch_wrapper']:.2e}) over {st['frames']} frames; {st['ms_per_frame']:.3f} ms/frame "
        f"single thread = RTF {st['rtf']:.4f}; state inputs: {len(in_names) - 1}",
    ]
    if args.tract:
        lines.append("tract model.onnx:      " + tract_check(args.tract, one_path, ["--set", "T=512"]))
        lines.append("tract model-step.onnx: " + tract_check(args.tract, step_path, ["-i", "1,1,80,f32"]))
    else:
        lines.append("tract: not checked (pass --tract <path> or set TRACT)")
    ok = one["maxdiff"] < 1e-3 and st["maxdiff_ort"] < 1e-3
    lines.append("VERIFY " + ("OK" if ok else "FAILED (diff > 1e-3)"))
    print("\n".join(lines))
    with open(os.path.join(run_dir, "export.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
