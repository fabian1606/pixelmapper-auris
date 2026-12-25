"""Fine-tunes a behaviour network on real songs annotated by the listening model, mixed with generated tracks.

Half of every batch is generated (all heads, exact labels), half real (listener_data.py): Tension and events
only. A missing annotation is weak evidence (the listener overlooks things), so frames without an event count
only `--neg` as much on real songs. Writes runs/<name>/final.pt (LagNet, weight average).

`--multitrack SHARE`: that share of the real rows comes from songs with separate stems (gen/multitrack: joins and
drop-outs computed, everything else unknown). There the start network acts as teacher for Tension, switches and
releases, so what it already does well on real music is kept.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/finetune_listener.py --init v4-pattern --name v6-pattern --minutes 4
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from gen.pattern.agc import agc_batch
from gen.pattern.common import CHANNELS, EVENTS, FPS, REGS, RUNS, SL_EVENT, SL_SAL
from gen.pattern.listener_data import load_listener
from gen.pattern.pattern_data import COL, PatternSampler, load_gen
from gen.pattern.pattern_loss import EVENT_POS, PatternLoss
from gen.pattern.pattern_model import build_pattern_from_config
from gen.probe.train_probe import lr_factor

from augment import AugmentConfig, MicAugment  # noqa: E402  (train/augment.py)

TEN = CHANNELS.index("tension")


def listener_loss(z: torch.Tensor, lab: torch.Tensor, neg: float) -> torch.Tensor:
    """Tension + events + a little salience on annotated real rows."""
    y = lab[:, :, COL["soft"]].float().transpose(1, 2) / 255
    s = lab[:, :, COL["salw"]].float().transpose(1, 2) / 255
    b = F.binary_cross_entropy_with_logits(z[:, SL_EVENT], y, pos_weight=torch.tensor(EVENT_POS, device=z.device), reduction="none")
    use = torch.ones(len(EVENTS), 1, device=z.device)
    use[EVENTS.index("deviation")] = 0  # the listener times fills differently (0.6 s off on the controls)
    ev = (b * torch.where(y > 0, 1 + 2 * s, neg) * use).mean() * 2.5
    m = (s > 0) & (use > 0)
    sal = (F.smooth_l1_loss(torch.sigmoid(z[:, SL_SAL]), s, beta=0.1, reduction="none") * m).sum() / m.sum().clamp_min(1)
    t = lab[:, :, COL["reg"].start + REGS.index("tension")].float() / 255
    ten = (F.smooth_l1_loss(torch.sigmoid(z[:, TEN]), t, beta=0.1, reduction="none") * (1 + 3 * (t > 0.05))).mean()
    return ev + 0.8 * sal + 10 * ten


def artist_of() -> dict[str, str]:
    """Multitrack song id -> artist."""
    from gen.multitrack.multitrack_data import CATALOG

    return {x["id"]: x["artist"] for x in json.loads(CATALOG.read_text())}


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--minutes", type=float, default=4)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--neg", type=float, default=0.4)
    ap.add_argument("--n-real", type=int, default=8)
    ap.add_argument("--multitrack", type=float, default=0.0, metavar="SHARE")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    real, held = load_listener()
    gen = list(load_gen("train")[0].values())
    multi = []
    if args.multitrack:
        from gen.multitrack.multitrack_data import load_multitrack

        multi = load_multitrack()[0]
    sampler = PatternSampler(gen, real + multi, 16, args.n_real, seed=args.seed)
    if multi:
        # Length-weighted inside each source, but square-rooted per artist: three artists hold half of the stems set.
        w = np.array([t.length for t in real + multi], np.float64)
        w[: len(real)] *= (1 - args.multitrack) / w[: len(real)].sum()
        groups: dict[str, list[int]] = {}
        artists = artist_of()
        for i, t in enumerate(multi, len(real)):
            groups.setdefault(artists[t.name], []).append(i)
        for idx in groups.values():
            w[idx] /= np.sqrt(w[idx].sum())
        w[len(real) :] *= args.multitrack / w[len(real) :].sum()
        sampler.cum[False] = np.cumsum(w)
        print(f"[listener] {len(multi)} multitrack songs, {len(groups)} artists", flush=True)
    ck = torch.load(RUNS / args.init / "final.pt", map_location="cpu", weights_only=False)
    model = build_pattern_from_config(ck["config"]["model"])
    model.load_state_dict(ck["model"])
    teacher = build_pattern_from_config(ck["config"]["model"])
    teacher.load_state_dict(ck["model"])
    teacher.to(dev).eval()
    model.to(dev).train()
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    crit, aug = PatternLoss(FPS), MicAugment(AugmentConfig())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    print(f"[listener] {args.name}: {len(real)} real, {len(held)} held out, {len(gen)} generated, {dev}", flush=True)
    t0, step, tot = time.time(), 0, np.zeros(2)
    while step < args.steps and time.time() - t0 < args.minutes * 60:
        pos = max(step, int(args.steps * (time.time() - t0) / (args.minutes * 60))) if step > 100 else step
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(pos, args.steps, 100)
        b = sampler.sample(dev)
        with torch.no_grad():
            mel = agc_batch(aug(b["mel"]))
        z, g = model(mel), b["is_gen"]
        a = crit(z[g], b["lab"][g], torch.ones(int(g.sum()), dtype=torch.bool, device=dev))[0]
        # Multitrack rows are recognised by the label mask in their state column (multitrack_data.frame_mask).
        m = ~g & (b["lab"][:, :, COL["state"]] >= 8).any(dim=1).squeeze(-1)
        heard = ~g & ~m
        r = listener_loss(z[heard], b["lab"][heard], args.neg) if heard.any() else z.sum() * 0
        if m.any():
            from gen.multitrack.multitrack_loss import multitrack_loss

            with torch.no_grad():
                want = torch.sigmoid(teacher(mel[m]))
            keep = [TEN, *(CHANNELS.index(e) for e in ("switch", "release"))]
            r = r + multitrack_loss(z[m], b["lab"][m]) + 6 * F.smooth_l1_loss(torch.sigmoid(z[m][:, keep]), want[:, keep], beta=0.1)
        opt.zero_grad(set_to_none=True)
        (a + r).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in model.state_dict().items():
            ema[k].lerp_(v.detach(), 0.005) if v.is_floating_point() else ema[k].copy_(v)
        if step % 100 == 0:
            tot = np.array([a.item(), r.item()])
            print(f"[listener] step {step} generated {tot[0]:.2f} real {tot[1]:.2f} | {step / (time.time() - t0):.1f} steps/s", flush=True)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**ck["config"], "listener": {**vars(args), "steps_done": step, "train": [t.name for t in real], "held": [t.name for t in held]}}
    torch.save({"model": {k: v.cpu() for k, v in ema.items()}, "config": cfg}, out / "final.pt")
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"[listener] done, {step} steps", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
