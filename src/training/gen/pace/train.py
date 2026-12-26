"""Trains the pace network and measures it.

    hit      cross-entropy (rare: positives count 4 times)
    pulse    cross-entropy
    level    smooth L1 in octaves where there is a pulse
    steps    cross-entropy on the fading targets, positives 12 times

The best checkpoint on the validation songs is kept. Waits on battery, resumes from last.pt.

Usage (repo root): $PY src/training/gen/pace/train.py --name p1 --minutes 60
                   $PY src/training/gen/pace/train.py --name p1 --test
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # -> src
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from gen.pace.data import FASTER, HIT, KNOWN, LEVEL, PULSE, SLOWER, SURE, Sampler, Song, load
from gen.pace.decode import decode
from gen.pace.features import FPS, normalise, to_power
from gen.pace.labels import OUT
from gen.pace.net import CONFIG, OUTPUTS, PaceNet, level_of
from gen.pattern.power import keep_awake, wait_for_ac

RUNS = OUT / "runs"
EVENT_POS, HIT_POS = 12.0, 4.0


def loss_of(z: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
    """Weighted sum of the parts (header)."""
    bce = lambda i, t, pos: F.binary_cross_entropy_with_logits(z[:, i], t, pos_weight=torch.tensor(pos, device=z.device), reduction="none")  # noqa: E731
    known = (y[:, :, SURE] > 0).float()
    hit = (bce(0, y[:, :, HIT], HIT_POS) * known).mean()
    pulse = (bce(1, y[:, :, PULSE], 1.0) * y[:, :, SURE]).mean()
    m = y[:, :, SURE] * y[:, :, PULSE]
    level = (F.smooth_l1_loss(level_of(z[:, 2]), y[:, :, LEVEL].clamp(-1.4, 4.4), beta=0.25, reduction="none") * m).sum() / m.sum().clamp_min(1)
    steps = ((bce(3, y[:, :, FASTER], EVENT_POS) + bce(4, y[:, :, SLOWER], EVENT_POS)) * y[:, :, KNOWN] * w[:, None]).mean()
    return 0.6 * hit + 1.2 * pulse + 2 * level + 1.0 * steps, [hit.item(), pulse.item(), level.item(), steps.item()]


# ── Measuring ────────────────────────────────────────────────────────────────


@torch.no_grad()
def curves(model: torch.nn.Module, song: Song, kind: str, dev: torch.device) -> np.ndarray:
    """(5, T) probabilities and level of a whole song."""
    x = normalise(to_power(torch.from_numpy(song.spec(kind, 0, song.length)).to(dev)[None]))
    x = F.pad(x, (0, 0, 0, -song.length % 256))  # fewer different shapes for the graphics chip
    z = model(x)[0, :, : song.length]
    p = torch.sigmoid(z)
    p[2] = level_of(z[2])
    return p.float().cpu().numpy()


def score(p: np.ndarray, y: np.ndarray, step_p: float) -> np.ndarray:
    """Counts of one song: held level (seconds, right within half an octave, sum of errors), pulse (seconds, right), steps up and
    down (matched, true, reported, sum of delays)."""
    d = decode(p, step_p)
    sure, pulse = y[:, SURE] >= 0.99, y[:, PULSE] > 0
    m = sure & pulse
    e = np.abs(np.where(np.isnan(d["level"]), 9.0, d["level"]) - y[:, LEVEL])[m]
    out = [m.sum(), (e < 0.5).sum(), np.minimum(e, 2).sum(), sure.sum(), (sure & (pulse == ~np.isnan(d["level"]))).sum()]
    for k, est in ((FASTER, d["faster"]), (SLOWER, d["slower"])):
        ref = np.nonzero((y[:, k] >= 0.999) & (np.roll(y[:, k], 1) < 0.999))[0]
        used, late = set(), 0.0
        for r in ref:
            c = [x for x in est if -0.25 * FPS <= x - r <= (1.3 if k == FASTER else 2.0) * FPS and x not in used]
            if c:
                used.add(c[0])
                late += c[0] - r
        out += [len(used), len(ref), len(est), late]
    return np.array(out, float)


def summary(c: np.ndarray) -> dict[str, float]:
    """Counts -> shares."""
    f = lambda a: 2 * a[0] / max(a[1] + a[2], 1)  # noqa: E731
    return {"level": c[1] / max(c[0], 1), "octaves_off": c[2] / max(c[0], 1), "pulse": c[4] / max(c[3], 1), "faster": f(c[5:9]), "slower": f(c[9:13]),
            "faster_s": c[8] / max(c[5], 1) / FPS, "slower_s": c[12] / max(c[9], 1) / FPS}


def measure(model: torch.nn.Module, songs: list[Song], dev: torch.device, kinds: tuple[str, ...] = ("clean", "room"), step_p: float | None = None) -> dict:
    """{kind: summary} and the threshold for the steps with the best F."""
    model.eval()
    P = {(s.name, k): curves(model, s, k, dev) for s in songs for k in kinds}
    model.train()
    best = None
    for thr in [step_p] if step_p else np.arange(0.3, 0.85, 0.1):
        r = {k: summary(sum(score(P[(s.name, k)], s.y, thr) for s in songs)) for k in kinds}
        v = np.mean([(r[k]["faster"] + r[k]["slower"]) / 2 for k in kinds])
        if best is None or v > best[0]:
            best = (v, thr, r)
    r = {k: {a: round(float(b), 3) for a, b in v.items()} for k, v in best[2].items()}
    r["threshold"] = round(float(best[1]), 2)
    r["score"] = round(float(np.mean([(r[k]["level"] + r[k]["pulse"] + r[k]["faster"] + r[k]["slower"]) / 4 for k in kinds])), 4)
    return r


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--frames", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-minutes", type=float, default=8)
    ap.add_argument("--test", action="store_true", help="measure the finished run on the held-out songs")
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = RUNS / args.name
    if args.test:
        ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
        model = PaceNet(ck["config"]["model"]).to(dev)
        model.load_state_dict(ck["model"])
        test = load("test")["test"]
        for source in sorted({s.source for s in test}):
            songs = [s for s in test if s.source == source]
            print(source, len(songs), json.dumps(measure(model, songs, dev, step_p=ck["config"]["best"]["threshold"])), flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    wait_for_ac()
    torch.manual_seed(1)
    songs = load("train", "val")
    val = sorted(songs["val"], key=lambda s: s.name)[::2]
    sampler = Sampler(songs["train"], args.batch, args.frames)
    model = PaceNet().to(dev).train()
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.dim() > 1], "weight_decay": 1e-2},
                             {"params": [p for p in model.parameters() if p.dim() <= 1], "weight_decay": 0.0}], lr=args.lr)
    config = {"model": CONFIG, "outputs": OUTPUTS, "fps": FPS, "params": sum(p.numel() for p in model.parameters()), "args": vars(args)}
    print(f"[pace] {args.name}: {config['params']} parameters | {len(songs['train'])} songs { {k: len(v) for k, v in sampler.pools.items()} } | validation {len(val)}", flush=True)
    step, spent, best = 0, 0.0, {"score": -1.0}
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        ema, step, spent, best = ck["ema"], ck["step"], ck["spent"], ck["best"]
    shadow = PaceNet().to(dev)
    budget, last_eval, parts, t_log = args.minutes * 60, spent, [], time.time()
    while spent < budget:
        t0 = time.time()
        q = spent / budget
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, (step + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * q)))
        x, y, w = sampler.sample(dev)
        loss, part = loss_of(model(x), y, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        d = min(0.999, (1 + step) / (10 + step))
        for k, v in model.state_dict().items():
            ema[k].lerp_(v.detach(), 1 - d) if v.is_floating_point() else ema[k].copy_(v)
        parts.append(part)
        spent += min(time.time() - t0, 30)
        if not np.isfinite(part).all():
            raise RuntimeError(f"loss is not finite at step {step}")
        if step % 200 == 0:
            print(f"[pace] {time.strftime('%H:%M')} step {step} {spent / 60:.0f} min | hit {np.mean(parts, 0)[0]:.3f} pulse {np.mean(parts, 0)[1]:.3f} "
                  f"level {np.mean(parts, 0)[2]:.3f} steps {np.mean(parts, 0)[3]:.3f} | {200 / (time.time() - t_log):.1f} steps/s", flush=True)
            parts, t_log = [], time.time()
        if spent - last_eval > args.eval_minutes * 60 or spent >= budget:
            last_eval = spent
            shadow.load_state_dict(ema)
            v = measure(shadow, val, dev)
            print(f"[pace] validation {json.dumps(v)}{' (best)' if v['score'] > best['score'] else ''}", flush=True)
            if v["score"] > best["score"]:
                best = {**v, "step": step}
                torch.save({"model": {k: a.cpu() for k, a in ema.items()}, "config": {**config, "best": best}}, out / "best.pt")
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "ema": ema, "step": step, "spent": spent, "best": best}, out / "last.pt")
            t_log = time.time()
        if step % 50 == 0:
            torch.mps.empty_cache() if dev.type == "mps" else None
            wait_for_ac()
    (out / "config.json").write_text(json.dumps({**config, "best": best, "steps_done": step}, indent=1))
    print(f"[pace] done: {step} steps, best {json.dumps(best)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
