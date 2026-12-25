"""Trains the larger behaviour network (v8) from scratch on all three sources at once.

Every batch: generated tracks (exact labels, all heads), songs annotated by the listening model (Tension, suspense,
events; every mark weighted by how often marks of its size are right, listener_data.TRUST) and songs with separate
stems (joins and drop-outs computed; a small teacher network guards Tension, switches and releases there).

A validation part of the TRAINING songs (never trained on, not the held-out test songs) picks the best checkpoint,
because the small network got worse with longer training. Waits while the Mac is on battery (power.py), resumes
from last.pt. Writes runs/<name>/{final.pt, last.pt, log.jsonl, config.json}; pack it with make_duo.py.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/train_large.py --name v8-pattern --minutes 240
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import collections
import json
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from gen.multitrack.multitrack_data import frame_mask, load_multitrack
from gen.multitrack.multitrack_loss import multitrack_loss
from gen.pattern.agc import agc_batch
from gen.pattern.astra_score import hits
from gen.pattern.common import CHANNELS, EVENTS, FPS, N_OUT, REGS, RUNS, SL_EVENT, SL_SAL
from gen.pattern.decode import FALL, stream_events
from gen.pattern.distill import load_taught, taught_loss
from gen.pattern.finetune_listener import artist_of
from gen.pattern.listener_data import load_listener
from gen.pattern.pattern_data import COL, PatternSampler, PTrack, iter_full_tracks, load_gen
from gen.pattern.pattern_loss import EVENT_POS, PatternLoss
from gen.pattern.pattern_model import build_pattern_from_config, load_checkpoint
from gen.pattern.rwc import RWC_ROW, load_rwc, rwc_loss
from gen.pattern.targets import salience_window, soft_events
from gen.pattern.power import keep_awake, wait_for_ac
from gen.probe.train_probe import atomic_save, lr_factor

from augment import AugmentConfig, MicAugment  # noqa: E402  (train/augment.py)
from model import ModelConfig, count_parameters  # noqa: E402  (train/model.py)

TEN_COL = COL["reg"].start + REGS.index("tension")
TEN, SUS = CHANNELS.index("tension"), N_OUT
KEEP = [TEN, *(CHANNELS.index(e) for e in ("switch", "release"))]  # what the teacher guards on stem songs
GUARD = [TEN, CHANNELS.index("release")]  # ... and on RWC, where switches are known
# How much "nothing marked here" counts per event type: the listener's measured share of found events.
NEG = {"switch": 0.7, "deviation": 0.4, "enter": 0.5, "leave": 0.45, "release": 0.3}
LEAST_FILL = 0.18  # smaller deviations of the generated tracks are heard by nobody (controls: 4-15 %) and are no targets
LOW = 2.5  # Tension that is too low costs this many times more than too high (v8 stayed far too flat before releases)
THRESHOLDS = np.arange(0.2, 0.95, 0.05)
TEACHER = {**ModelConfig(size="both-ways", stem_channels=12, fast_channels=112, slow_channels=160, head_channels=96, dropout=0.2).to_dict(),
           "arch": "both-ways", "lag_channels": 128, "wide": 160, "suspense": True}
MODEL = {**ModelConfig(size="large", stem_channels=16, fast_channels=144, slow_channels=208, head_channels=128, dropout=0.15).to_dict(),
         "arch": "lag", "lag_channels": 160, "wide": 192, "suspense": True}


# ── Loss on annotated songs ──────────────────────────────────────────────────


def tension_loss(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Smooth L1 that rather overshoots than misses a build-up."""
    p = torch.sigmoid(z)
    return (F.smooth_l1_loss(p, t, beta=0.1, reduction="none") * (1 + 3 * (t > 0.05)) * torch.where(p < t, LOW, 1.0)).mean()


def audible_fills(tracks: list[PTrack]) -> list[PTrack]:
    """Takes the inaudible deviations out of generated tracks (they become "nothing happens")."""
    k = EVENTS.index("deviation")
    for t in tracks:
        t.imp = t.imp.copy()
        t.imp[k][t.imp[k] < LEAST_FILL * 255] = 0
        t.lab[:, COL["soft"].start + k], t.lab[:, COL["salw"].start + k] = soft_events(t.imp)[k], salience_window(t.imp)[k]
    return tracks


def mask_bands(mel: torch.Tensor) -> torch.Tensor:
    """Half of the rows lose one random region of up to 14 mel bands (against learning songs by heart)."""
    out = mel.clone()
    for i in range(mel.shape[0]):
        if torch.rand(()) < 0.5:
            n = int(torch.randint(4, 15, ()))
            a = int(torch.randint(0, 80 - n, ()))
            out[i, :, a : a + n] = mel[i, :, a : a + n].mean()
    return out


def listener_loss(z: torch.Tensor, lab: torch.Tensor) -> torch.Tensor:
    """Tension, suspense and trusted events."""
    dev = z.device
    y = lab[:, :, COL["soft"]].float().transpose(1, 2) / 255
    s = lab[:, :, COL["salw"]].float().transpose(1, 2) / 255
    sure = lab[:, :, COL["trust"]].float().transpose(1, 2) / 255
    neg = torch.tensor([NEG[e] for e in EVENTS], device=dev)[:, None]
    use = (neg > 0).float()
    b = F.binary_cross_entropy_with_logits(z[:, SL_EVENT], y, pos_weight=torch.tensor(EVENT_POS, device=dev), reduction="none")
    ev = (b * torch.where(y > 0, 1 + 2 * s, neg) * sure * use).mean() * 2.5
    m = (s > 0) * use * sure
    sal = (F.smooth_l1_loss(torch.sigmoid(z[:, SL_SAL]), s, beta=0.1, reduction="none") * m).sum() / m.sum().clamp_min(1)
    t = lab[:, :, COL["reg"].start + REGS.index("tension")].float() / 255
    ten = tension_loss(z[:, TEN], t)
    q, known = lab[:, :, COL["suspense"]].float() / 255, lab[:, :, COL["suspense_known"]].float()
    sus = (F.smooth_l1_loss(torch.sigmoid(z[:, SUS]), q, beta=0.1, reduction="none") * (1 + 3 * (q > 0.05)) * known).sum() / known.sum().clamp_min(1)
    return ev + 0.8 * sal + 10 * ten + 5 * sus


def shift_bands(mel: torch.Tensor) -> torch.Tensor:
    """Half of the rows a little higher or lower (up to 2 mel bands): the real songs are few, timbre should not identify them."""
    k = torch.randint(-2, 3, (mel.shape[0],)) * (torch.rand(mel.shape[0]) < 0.5)
    out = mel.clone()
    for i, d in enumerate(k.tolist()):
        if d > 0:
            out[i, :, d:], out[i, :, :d] = mel[i, :, :-d], mel[i, :, :1]
        elif d < 0:
            out[i, :, :d], out[i, :, d:] = mel[i, :, -d:], mel[i, :, -1:]
    return out


# ── Validation ───────────────────────────────────────────────────────────────


def best_f(tracks: list[PTrack], P: dict, e: str, stems: bool) -> float:
    """Best F over all thresholds (+-1 s, causal decoder). Listener songs: only marks that are likely right count as references."""
    k, best = EVENTS.index(e), 0.0
    for thr in THRESHOLDS:
        h = n = m = 0
        for t in tracks:
            fr = np.nonzero(t.imp[k])[0]
            est = np.asarray(stream_events(P[t.name][CHANNELS.index(e)], thr, fall=FALL)[0], int)
            if stems:
                known = frame_mask(t.lab)[k].astype(bool)
                est = est[known[np.minimum(est, len(known) - 1)]]
            else:
                fr = fr[t.lab[fr, COL["trust"].start + k] >= 0.45 * 255]
            h, n, m = h + (hits(est / FPS, fr / FPS, 1.0) if len(fr) and len(est) else 0), n + len(fr), m + len(est)
        best = max(best, 2 * h / max(n + m, 1))
    return best


@torch.no_grad()
def tension_of(model: torch.nn.Module, tracks: list[PTrack], dev: torch.device) -> dict[str, np.ndarray]:
    """Track name -> Tension of a network."""
    out = {}
    for group, mel in iter_full_tracks(tracks, dev, batch_size=4, agc=True):
        p = torch.sigmoid(model(mel)[:, TEN]).float().cpu().numpy()
        out.update({t.name: p[b, : t.length] for b, t in enumerate(group)})
    return out


@torch.no_grad()
def validate(model: torch.nn.Module, liked: dict[str, np.ndarray], heard: list[PTrack], stems: list[PTrack], dev: torch.device) -> dict[str, float]:
    """Metrics on the validation songs and the mean that picks the checkpoint (`score`). `tension_liked_r`, the
    similarity to the teacher's Tension, is information only."""
    model.eval()
    P = {}
    for group, mel in iter_full_tracks(heard + stems, dev, batch_size=4, agc=True):
        p = torch.sigmoid(model(mel)).float().cpu().numpy()
        P.update({t.name: p[b, :, : t.length] for b, t in enumerate(group)})
    model.train()
    cat = lambda ts, f: np.concatenate([f(t) for t in ts])  # noqa: E731
    r = {"tension_r": np.corrcoef(cat(heard, lambda t: P[t.name][TEN]), cat(heard, lambda t: t.lab[:, COL["reg"].start + REGS.index("tension")]))[0, 1]}
    r["tension_liked_r"] = np.corrcoef(cat(heard, lambda t: P[t.name][TEN]), cat(heard, lambda t: liked[t.name]))[0, 1]
    sus = [t for t in heard if t.lab[0, COL["suspense_known"]]]
    r["suspense_r"] = np.corrcoef(cat(sus, lambda t: P[t.name][SUS]), cat(sus, lambda t: t.lab[:, COL["suspense"]]))[0, 1] if sus else 0.0
    r.update({e: best_f(heard, P, e, False) for e in ("switch", "release", "deviation")})
    r.update({f"{e}_stems": best_f(stems, P, e, True) for e in ("enter", "leave")})
    r["score"] = float(np.mean([r[k] for k in ("tension_r", "switch", "release", "deviation", "enter_stems", "leave_stems")]))
    return {k: round(float(v), 4) for k, v in r.items()}


# ── Data ─────────────────────────────────────────────────────────────────────


def is_val(name: str, share: int) -> bool:
    """One of `share` names, stable when songs are added."""
    return zlib.crc32(name.encode()) % share == 0


def source_weights(n_heard: int, multi: list[PTrack], tracks: list[PTrack], share: float) -> np.ndarray:
    """Sampling weights of the real rows: `share` for stem songs, length-weighted, square-rooted per artist there."""
    w = np.array([t.length for t in tracks], np.float64)
    w[:n_heard] *= (1 - share) / w[:n_heard].sum()
    artists, groups = artist_of(), {}
    for i, t in enumerate(multi, n_heard):
        groups.setdefault(artists[t.name], []).append(i)
    for idx in groups.values():
        w[idx] /= np.sqrt(w[idx].sum())
    w[n_heard:] *= share / w[n_heard:].sum()
    return w


# ── Training ─────────────────────────────────────────────────────────────────


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--both-ways", action="store_true", help="offline teacher that hears the whole song")
    ap.add_argument("--teacher", default="v7-pattern")
    ap.add_argument("--minutes", type=float, default=240, help="training time (waiting for the charger not counted)")
    ap.add_argument("--steps", type=int, default=32000)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-real", type=int, default=9)
    ap.add_argument("--multitrack", type=float, default=0.4, metavar="SHARE")
    ap.add_argument("--first-synthetic", type=float, default=0.0, metavar="PART",
                    help="in this first part of the training only 4 of 16 rows are real music, afterwards --n-real")
    ap.add_argument("--rwc", type=float, default=0.0, metavar="SHARE", help="share of the real rows from RWC (rwc.py)")
    ap.add_argument("--taught", metavar="TEACHER", help="also learn from songs this teacher has labelled (distill.py)")
    ap.add_argument("--taught-share", type=float, default=0.45, help="their share of the real rows")
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--eval-minutes", type=float, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ignore-battery", action="store_true")
    args = ap.parse_args()
    out = RUNS / args.name
    if (out / "final.pt").exists():
        print(f"[large] {args.name} is finished")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    if not args.ignore_battery:
        wait_for_ac()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)

    songs, held = load_listener()
    stems = load_multitrack()[0]
    artists = artist_of()
    val_h, heard = [t for t in songs if is_val(t.name, 11)], [t for t in songs if not is_val(t.name, 11)]
    per = collections.Counter(artists[t.name] for t in stems)
    val_a = {a for a in per if per[a] <= 8 and is_val(a, 4)}  # whole artists, not the few with very many songs
    val_m, multi = [t for t in stems if artists[t.name] in val_a], [t for t in stems if artists[t.name] not in val_a]
    gen = audible_fills(list(load_gen("train")[0].values()))
    taught = load_taught(args.taught) if args.taught else []
    played = load_rwc()[0] if args.rwc else []
    sampler = PatternSampler(gen, heard + multi + taught + played, args.batch_size, args.n_real, seed=args.seed, boost=1.5)
    assert len(sampler.pools[False]) == len(heard) + len(multi) + len(taught) + len(played)
    weights = source_weights(len(heard), multi, heard + multi, args.multitrack)
    if taught:
        w = np.array([t.length for t in taught], np.float64)
        weights = np.concatenate([weights * (1 - args.taught_share), w * args.taught_share / w.sum()])
    if played:
        w = np.array([t.length for t in played], np.float64)
        weights = np.concatenate([weights * (1 - args.rwc), w * args.rwc / w.sum()])
    sampler.cum[False] = np.cumsum(weights)

    arch = TEACHER if args.both_ways else MODEL
    model = build_pattern_from_config(arch).to(dev).train()
    teacher = load_checkpoint(str(RUNS / args.teacher / "final.pt"), dev)[0]
    crit, aug = PatternLoss(FPS), MicAugment(AugmentConfig())
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.dim() > 1], "weight_decay": args.weight_decay},
                             {"params": [p for p in model.parameters() if p.dim() <= 1], "weight_decay": 0.0}], lr=args.lr)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    config = {"model": arch, "agc": True, "augment": True, "fps": FPS, "params": count_parameters(model), "args": vars(args),
              "train": [t.name for t in heard + multi], "val": [t.name for t in val_h + val_m], "held": [t.name for t in held]}
    print(f"[large] {args.name}: {config['params']} parameters | generated {len(gen)}, annotated {len(heard)}, stems {len(multi)}, taught {len(taught)}, rwc {len(played)} "
          f"| validation {len(val_h)} + {len(val_m)}, held out {len(held)} | {dev}", flush=True)

    step, spent, best = 0, 0.0, {"score": -1.0}
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        ema, step, spent, best = ck["ema"], ck["step"], ck["spent"], ck["best"]
        sampler.rng.setstate(ck["rng"])
        print(f"[large] resumed at step {step}, {spent / 60:.0f} min", flush=True)
    log = (out / "log.jsonl").open("a")
    liked = tension_of(teacher, val_h, dev)
    shadow = build_pattern_from_config(arch).to(dev)
    last_eval, win, n_win, t_win = spent, np.zeros(3), 0, time.time()
    budget = args.minutes * 60
    while step < args.steps and spent < budget:
        t0 = time.time()
        for g in opt.param_groups:  # the schedule follows whichever budget runs out first
            g["lr"] = args.lr * lr_factor(max(step, int(args.steps * spent / budget)) if step > 500 else step, args.steps, 500)
        sampler.n_real = 4 if spent < args.first_synthetic * budget else args.n_real
        b = sampler.sample(dev)
        with torch.no_grad():
            mel = mask_bands(agc_batch(shift_bands(aug(b["mel"]))))
        z, g = model(mel), b["is_gen"]
        a = crit(z[g][:, :N_OUT], b["lab"][g], torch.ones(int(g.sum()), dtype=torch.bool, device=dev))[0]
        low = tension_loss(z[g][:, TEN], b["lab"][g][:, :, TEN_COL].float() / 255)
        a = a + 5 * low
        top = b["lab"][:, :, COL["state"]].amax(dim=(1, 2))
        own = ~g & (top == RWC_ROW)
        m = ~g & ~own & (top >= 8)  # stem songs carry their mask there
        tau = ~g & (b["lab"][:, :, COL["teach"]].amax(dim=(1, 2)) > 0) if taught else torch.zeros_like(g)
        h = ~g & ~m & ~tau & ~own
        zero = z.sum() * 0
        r = listener_loss(z[h], b["lab"][h]) if h.any() else zero
        c = zero
        if m.any():
            with torch.no_grad():
                want = torch.sigmoid(teacher(mel[m])[:, KEEP])
            c = multitrack_loss(z[m], b["lab"][m]) + 4 * F.smooth_l1_loss(torch.sigmoid(z[m][:, KEEP]), want, beta=0.1)
        if own.any():  # Tension and releases are not known there: stay close to the teacher
            with torch.no_grad():
                want = torch.sigmoid(teacher(mel[own])[:, GUARD])
            c = c + rwc_loss(z[own], b["lab"][own]) + 3 * F.smooth_l1_loss(torch.sigmoid(z[own][:, GUARD]), want, beta=0.1)
        loss = a + r + c + (taught_loss(z[tau], b["lab"][tau], LOW) if tau.any() else zero)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 5 == 0 and dev.type == "mps":
            torch.mps.empty_cache()  # 3 instead of 7 GB: the changing chunk lengths pile up in the cache
        d = min(args.ema, (1 + step) / (10 + step))
        for k, v in model.state_dict().items():
            ema[k].lerp_(v.detach(), 1 - d) if v.is_floating_point() else ema[k].copy_(v)
        if step % 10 == 0:
            vals = [a.item(), r.item(), c.item()]
            if not np.isfinite(vals).all():
                raise RuntimeError(f"loss is not finite at step {step}: {vals}")
            win, n_win = win + vals, n_win + 1
        spent += min(time.time() - t0, 30)  # a sleeping Mac does not use up training time
        if step % 200 == 0:
            print(f"[large] {time.strftime('%H:%M')} step {step} {spent / 60:.0f} min | generated {win[0] / n_win:.2f} annotated {win[1] / n_win:.2f} "
                  f"stems {win[2] / n_win:.2f} | {200 / (time.time() - t_win):.1f} steps/s", flush=True)
            log.write(json.dumps({"step": step, "min": spent / 60, "loss": (win / n_win).round(4).tolist()}) + "\n")
            win, n_win, t_win = np.zeros(3), 0, time.time()
        if spent - last_eval > args.eval_minutes * 60 or step == args.steps or spent >= budget:
            last_eval = spent
            shadow.load_state_dict(ema)
            v = validate(shadow, liked, val_h, val_m, dev)
            print(f"[large] validation {json.dumps(v)}{' (best)' if v['score'] > best['score'] else ''}", flush=True)
            log.write(json.dumps({"step": step, "min": spent / 60, "val": v}) + "\n")
            log.flush()
            if v["score"] > best["score"]:
                best = {**v, "step": step}
                atomic_save({"model": {k: x.cpu() for k, x in ema.items()}, "config": {**config, "best": best}}, out / "best.pt")
            atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "ema": ema, "step": step, "spent": spent, "best": best,
                         "rng": sampler.rng.getstate()}, out / "last.pt")
        if step % 50 == 0 and not args.ignore_battery:
            wait_for_ac()
    os.replace(out / "best.pt", out / "final.pt")
    (out / "config.json").write_text(json.dumps({**config, "best": best, "steps_done": step, "train_minutes": spent / 60}, indent=1))
    print(f"[large] done: {step} steps, {spent / 60:.0f} min, best {json.dumps(best)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
